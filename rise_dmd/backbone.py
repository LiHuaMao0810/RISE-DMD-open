"""Shared DMD2 mechanics used by DMD warm-up and RISE-DMD trainers.

This is a mechanism holder, not a template algorithm: it does not implement
``step()``.  Opening a subclass file must still be enough to see the full
update order of one global optimizer step.
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from rise_dmd.checkpoint import (
    CHECKPOINT_FORMAT,
    config_fingerprint,
    load_adapters,
    load_selected_training_state,
    load_training_state,
    save_checkpoint as write_training_checkpoint,
)
from rise_dmd.generator import Generator
from rise_dmd.losses import apply_teacher_guidance, expand_sigma, fake_score_loss
from rise_dmd.models.ema import EMAModuleWrapper
from rise_dmd.models.model_adapters import create_model_adapter
from rise_dmd.pipeline.scheduler import scheduler_metadata, set_scheduler_timesteps
from rise_dmd.utils.common import create_autocast_context, sample_sigmas


# ---------------------------------------------------------------------------
# Optimizer / gradient helpers
# ---------------------------------------------------------------------------

def compute_grad_stats(parameters=None):
    """Incremental gradient-norm collection; avoids concatenating all grads."""
    if parameters is None:
        return {}
    total_norm_sq = 0.0
    saw_gradient = False
    for parameter in parameters:
        if parameter.grad is not None:
            saw_gradient = True
            total_norm_sq += parameter.grad.detach().float().norm().item() ** 2
    if not saw_gradient:
        return {}
    return {"grad_norm": total_norm_sq ** 0.5}


def resolve_adam_beta1(global_beta1, override):
    """Resolve a per-adapter Adam beta1 override.

    ``-1.0`` inherits ``train.adam_beta1``. Zero is a meaningful value
    (DMD-style momentum-free fake-score fitting), so zero cannot be the
    inherit sentinel.
    """
    override = float(override)
    if override == -1.0:
        return float(global_beta1)
    if not 0.0 <= override < 1.0:
        raise ValueError(
            "per-adapter adam_beta1 must be -1.0 (inherit) or in [0.0, 1.0)"
        )
    return override


def override_optimizer_beta1(optimizer, beta1):
    """Force a resumed optimizer's beta1 after ``load_state_dict``.

    ``torch.optim.Optimizer.load_state_dict`` replaces live param-group
    hyperparameters with checkpointed values, so a configured beta1 must be
    re-applied immediately after state loading.
    """
    beta1 = float(beta1)
    if not 0.0 <= beta1 < 1.0:
        raise ValueError("adam_beta1 override must be in [0.0, 1.0)")
    raw_optimizer = getattr(optimizer, "optimizer", optimizer)
    for group in raw_optimizer.param_groups:
        betas = group.get("betas")
        if betas is None:
            continue
        group["betas"] = (beta1, betas[1])


def create_lr_lambda(warmup_steps, total_steps, scheduler_type):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        if scheduler_type in ("constant", "constant_with_warmup"):
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        if scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        if scheduler_type == "cosine":
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        return 1.0
    return lr_lambda


def patch_model_for_pipeline(wrapped_model, unwrapped_model):
    """Copy attributes DDP/FSDP wrappers do not proxy onto the wrapper."""
    for attr in ("config", "dtype", "in_channels"):
        if not hasattr(wrapped_model, attr) and hasattr(unwrapped_model, attr):
            setattr(wrapped_model, attr, getattr(unwrapped_model, attr))
    for attr in (
        "cache_context", "_reset_stateful_cache", "is_cache_enabled",
        "enable_cache", "disable_cache", "_cache_config",
    ):
        if not hasattr(wrapped_model, attr) and hasattr(unwrapped_model, attr):
            setattr(wrapped_model, attr, getattr(unwrapped_model, attr))


def validate_student_lora_metadata(state: dict, peft_config) -> None:
    """Reject silent LoRA rank/alpha/target_modules mismatches on inference load."""
    lora = state.get("lora")
    if not isinstance(lora, dict):
        return
    if "rank" in lora and int(lora["rank"]) != int(peft_config.r):
        raise RuntimeError(
            f"checkpoint LoRA rank {lora['rank']} does not match model rank {peft_config.r}"
        )
    if "alpha" in lora and int(lora["alpha"]) != int(peft_config.lora_alpha):
        raise RuntimeError(
            f"checkpoint LoRA alpha {lora['alpha']} does not match model alpha {peft_config.lora_alpha}"
        )
    if "target_modules" in lora:
        expected_targets = set(peft_config.target_modules)
        recorded_targets = set(lora["target_modules"])
        if recorded_targets != expected_targets:
            raise RuntimeError(
                f"checkpoint LoRA target_modules {sorted(recorded_targets)} "
                f"do not match model target_modules {sorted(expected_targets)}"
            )


@dataclass(frozen=True)
class DMDTargets:
    xt: torch.Tensor
    sigma_expanded: torch.Tensor
    timestep: torch.Tensor
    teacher_prediction: torch.Tensor
    fake_prediction: torch.Tensor
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Shared backbone
# ---------------------------------------------------------------------------

class BaseTrainer(Generator):
    """Shared LoRA topology, generator operations and DMD training primitives."""

    checkpoint_adapters = ("default", "fake_score")
    required_state_keys = ()

    def __init__(self, config, accelerator, run_dir):
        self.config = config
        self.accelerator = accelerator
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.algorithm_state = {}
        self.optimizers = {}
        self.schedulers = {}
        self.resolved_adam_beta1 = {}
        self.ema = None
        self.pipeline = None
        self.transformer = None
        self.model_adapter = None
        self.student_params = []
        self.fake_params = []
        self.adapter_params = {}
        self._unwrapped_transformer = None
        self.negative_kwargs = None
        self.dtype = None
        self.device = None

    def setup(self):
        self._setup_shared()
        self._finish_setup()

    def setup_inference(self):
        """Load the pipeline and student adapter only. No optimizers or scorers."""
        self._load_pipeline()
        self._init_student_adapter()
        self.pipeline.transformer = self.transformer
        self.transformer.eval()
        self._activate("default", trainable=False)

    # -- construction helpers ------------------------------------------------

    def _load_pipeline(self):
        if self.accelerator is not None:
            self.device = self.accelerator.device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16 if self.config.mixed_precision == "bf16" else torch.float16
        )
        self.model_adapter = create_model_adapter(self.config.base_model, self.config)
        self.pipeline = self.model_adapter.load_pipeline(
            self.config.pretrained.model, torch_dtype=self.dtype
        )
        self.model_adapter.freeze_non_trainable(self.pipeline)
        self.pipeline.vae.to(
            self.device,
            dtype=self.model_adapter.get_vae_dtype(self.dtype),
        )
        for encoder in self.model_adapter.get_text_encoders(self.pipeline):
            encoder.to(self.device, dtype=self.dtype)

    def _lora_config(self, rank, alpha):
        return LoraConfig(
            r=int(rank),
            lora_alpha=int(alpha),
            init_lora_weights="gaussian",
            target_modules=self.model_adapter.get_lora_target_modules(
                self.config.student.lora_include_ff
            ),
        )

    def _init_student_adapter(self):
        if not self.config.student.use_lora:
            raise ValueError("DMD2 requires student.use_lora=True")
        transformer = self.pipeline.transformer.to(self.device)
        lora_path = self.config.student.lora_path
        if lora_path:
            path = Path(lora_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"student.lora_path does not exist: {path}")
            transformer = PeftModel.from_pretrained(
                transformer, str(path), is_trainable=True
            )
        else:
            transformer = get_peft_model(
                transformer,
                self._lora_config(self.config.student.lora_rank, self.config.student.lora_alpha),
            )
        transformer.set_adapter("default")
        self.transformer = transformer
        self.pipeline.transformer = transformer
        self.student_params = self._collect_adapter_params("default")
        self.adapter_params["default"] = self.student_params

    def _setup_shared(self):
        if not self.config.student.use_lora or not self.config.fake_score.use_lora:
            raise ValueError("DMD2 requires LoRA for both student and fake score")
        self._load_pipeline()
        self._init_student_adapter()
        self.transformer.add_adapter(
            "fake_score",
            self._lora_config(
                self.config.fake_score.lora_rank, self.config.fake_score.lora_alpha
            ),
        )
        self.fake_params = self._collect_adapter_params("fake_score")
        self.adapter_params["fake_score"] = self.fake_params
        self.transformer.set_adapter("default")
        if self.config.student.gradient_checkpointing:
            from torch.utils.checkpoint import checkpoint

            self.transformer.base_model.model.enable_gradient_checkpointing(
                partial(checkpoint, use_reentrant=True)
            )
        self.resolved_adam_beta1 = {
            "student": self._adapter_beta1(self.config.student.adam_beta1),
            "fake_score": self._adapter_beta1(self.config.fake_score.adam_beta1),
        }
        self.optimizers["student"] = self._make_optimizer(
            self.student_params,
            self.config.student.learning_rate,
            beta1=self.resolved_adam_beta1["student"],
        )
        self.optimizers["fake_score"] = self._make_optimizer(
            self.fake_params,
            self.config.fake_score.learning_rate,
            beta1=self.resolved_adam_beta1["fake_score"],
        )
        self.schedulers = {
            "student": self._make_scheduler(
                self.optimizers["student"],
                warmup_steps=int(getattr(self.config.student, "warmup_steps", 0)),
                scheduler_type=str(getattr(self.config.student, "lr_scheduler_type", "constant")),
            ),
            "fake_score": self._make_scheduler(
                self.optimizers["fake_score"],
                warmup_steps=int(getattr(self.config.fake_score, "warmup_steps", 0)),
                scheduler_type=str(getattr(self.config.fake_score, "lr_scheduler_type", "constant")),
            ),
        }

    def _finish_setup(self):
        # DDP must register every adapter parameter in its reducer. Runtime
        # routing below still ensures that only the active adapter gets grads.
        for params in self.adapter_params.values():
            for parameter in params:
                parameter.requires_grad_(True)
        prepare_items = [self.transformer, *[self.optimizers[name] for name in self.optimizers]]
        prepared = list(self.accelerator.prepare(*prepare_items))
        self.transformer = prepared.pop(0)
        for name in list(self.optimizers):
            self.optimizers[name] = prepared.pop(0)
        self._unwrapped_transformer = None
        patch_model_for_pipeline(self.transformer, self._unwrapped())
        self.pipeline.transformer = self.transformer
        if self.config.student.ema:
            self.ema = EMAModuleWrapper(
                self.student_params,
                decay=self.config.student.ema_decay,
                update_step_interval=1,
                device=self.device,
            )
        batch_size = int(self.config.sample.per_device_batch_size)
        negative = self.model_adapter.compute_negative_embeddings(
            self.model_adapter.get_text_encoders(self.pipeline),
            self.model_adapter.get_tokenizers(self.pipeline),
            batch_size,
            self.device,
        )
        self.negative_kwargs = self.model_adapter.prepare_forward_kwargs(
            negative["prompt_embeds"].to(self.dtype),
            negative["auxiliary_text_embeds"].to(self.dtype),
        )

    def _collect_adapter_params(self, name):
        self.transformer.set_adapter(name)
        return [parameter for parameter in self.transformer.parameters() if parameter.requires_grad]

    def _make_optimizer(self, parameters, lr, *, beta1=None):
        if beta1 is None:
            beta1 = float(self.config.train.adam_beta1)
        return torch.optim.AdamW(
            parameters,
            lr=float(lr),
            betas=(float(beta1), self.config.train.adam_beta2),
            weight_decay=self.config.train.adam_weight_decay,
            eps=self.config.train.adam_epsilon,
        )

    def _adapter_beta1(self, override):
        """Resolve one adapter's effective Adam beta1."""
        return resolve_adam_beta1(self.config.train.adam_beta1, override)

    def _live_adam_beta1(self, name):
        """Read one optimizer's actual beta1 from its live param groups."""
        optimizer = self.optimizers.get(name)
        if optimizer is None:
            return float("nan")
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        for group in raw_optimizer.param_groups:
            betas = group.get("betas")
            if betas is not None:
                return float(betas[0])
        return float("nan")

    def _reapply_resolved_adam_beta1(self, names=None):
        """Restore configured beta1 after any optimizer state load."""
        resolved = getattr(self, "resolved_adam_beta1", None)
        if not resolved:
            return
        for name, beta1 in resolved.items():
            if names is not None and name not in names:
                continue
            optimizer = self.optimizers.get(name)
            if optimizer is not None:
                override_optimizer_beta1(optimizer, beta1)

    def _make_scheduler(self, optimizer, *, warmup_steps=0, scheduler_type="constant"):
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            create_lr_lambda(int(warmup_steps), int(self.config.train.max_steps), str(scheduler_type)),
        )

    def _unwrapped(self):
        if self._unwrapped_transformer is None:
            if self.accelerator is None:
                self._unwrapped_transformer = self.transformer
            else:
                self._unwrapped_transformer = self.accelerator.unwrap_model(self.transformer)
        return self._unwrapped_transformer

    def add_lora_adapter(self, name, rank, alpha, *, init_from=None, trainable=True):
        self.transformer.add_adapter(name, self._lora_config(rank, alpha))
        params = self._collect_adapter_params(name)
        if init_from is not None:
            source = self.adapter_params[init_from]
            if len(params) != len(source):
                raise ValueError(f"{name} and {init_from} adapters must have matching parameter counts")
            with torch.no_grad():
                for target, src in zip(params, source):
                    if target.shape != src.shape:
                        raise ValueError(f"{name} and {init_from} adapters must use matching LoRA shapes")
                    target.copy_(src)
        for parameter in params:
            parameter.requires_grad_(trainable)
        self.adapter_params[name] = params
        self.transformer.set_adapter("default")
        return params

    # -- adapter routing -----------------------------------------------------

    def _activate(self, name, *, trainable):
        unwrapped = self._unwrapped()
        unwrapped.set_adapter(name)
        for adapter_name, params in self.adapter_params.items():
            enable = bool(trainable and adapter_name == name)
            for parameter in params:
                parameter.requires_grad_(enable)

    def _model_forward(self, hidden_states, timestep, **model_kwargs):
        return self.model_adapter.model_forward(
            self.transformer, hidden_states, timestep, **model_kwargs
        )

    def forward(self, adapter_name, hidden_states, timestep, *, requires_grad=True, **model_kwargs):
        self._activate(adapter_name, trainable=requires_grad)
        if requires_grad:
            return self._model_forward(hidden_states, timestep, **model_kwargs)
        with torch.no_grad():
            result = self._model_forward(hidden_states, timestep, **model_kwargs)
        return result.detach()

    def teacher(self, hidden_states, timestep, **model_kwargs):
        unwrapped = self._unwrapped()
        with torch.no_grad(), unwrapped.disable_adapter():
            result = self._model_forward(hidden_states, timestep, **model_kwargs)
        self._activate("default", trainable=False)
        return result.detach()

    def teacher_cfg(self, hidden_states, timestep, cond_kwargs, uncond_kwargs):
        unwrapped = self._unwrapped()
        with torch.no_grad(), unwrapped.disable_adapter():
            uncond, cond = self.model_adapter.model_forward_cfg_batched(
                self.transformer, hidden_states, timestep, cond_kwargs, uncond_kwargs
            )
        self._activate("default", trainable=False)
        return uncond.detach(), cond.detach()

    # -- rollout and sampling ------------------------------------------------

    def move_text_encoders(self, device):
        """Move only frozen text encoders, preserving dtype and module state."""
        encoders = self.model_adapter.get_text_encoders(self.pipeline)
        if any(p.requires_grad for module in encoders for p in module.parameters()):
            raise RuntimeError("text encoder placement requires frozen parameters")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
        before = torch.cuda.memory_allocated(self.device) if cuda else 0
        started = time.perf_counter()
        for encoder in encoders:
            encoder.to(device=device)
        target = torch.device(device)
        if any(
            p.device.type != target.type
            or (target.index is not None and p.device.index != target.index)
            for encoder in encoders
            for p in encoder.parameters()
        ):
            raise RuntimeError("text encoder placement did not reach its target device")
        if cuda:
            torch.cuda.synchronize(self.device)
        return {
            "seconds": time.perf_counter() - started,
            "allocated_before": before,
            "allocated_after": torch.cuda.memory_allocated(self.device) if cuda else 0,
        }

    def encode_prompts(self, prompts):
        embeds, pooled = self.model_adapter.compute_text_embeddings(
            prompts,
            self.model_adapter.get_text_encoders(self.pipeline),
            self.model_adapter.get_tokenizers(self.pipeline),
            self.model_adapter.get_max_sequence_length(),
            self.device,
        )
        return self.model_adapter.prepare_forward_kwargs(
            embeds.to(self.dtype), pooled.to(self.dtype)
        )

    def negative_prompt_kwargs(self, batch_size):
        """Broadcast the cached empty prompt to an arbitrary training batch."""
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("negative prompt batch size must be positive")
        return {
            key: (
                value[:1].expand(batch_size, *value.shape[1:])
                if torch.is_tensor(value)
                else value
            )
            for key, value in self.negative_kwargs.items()
        }

    def sample_target_index(self, num_steps):
        target = torch.empty((), device=self.device, dtype=torch.long)
        if self.accelerator.is_main_process:
            target.random_(0, int(num_steps))
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(target, 0)
        return int(target.item())

    # -- DMD / fake-score helpers --------------------------------------------

    def sample_sigma(self, batch_size, method=None, **kwargs):
        return sample_sigmas(
            batch_size,
            method or self.config.dmd.sigma_method,
            self.device,
            sigma_min=self.config.dmd.sigma_min,
            sigma_max=self.config.dmd.sigma_max,
            **kwargs,
        )

    def construct_noisy_xt(self, x0, sigma, noise=None):
        sigma_expanded = expand_sigma(sigma, x0.ndim)
        if noise is None:
            noise = torch.randn_like(x0)
        xt = (1.0 - sigma_expanded) * x0 + sigma_expanded * noise
        timestep = (sigma * 1000.0).float()
        return xt, sigma_expanded, timestep, noise

    def dmd_targets(self, sampled_x0, model_kwargs, *, sigma=None, noise=None):
        sampled_x0 = sampled_x0.detach()
        batch_size = sampled_x0.shape[0]
        if sigma is None:
            sigma = self.sample_sigma(batch_size)
        xt, sigma_expanded, timestep, _noise = self.construct_noisy_xt(sampled_x0, sigma, noise)
        fake_prediction = self.forward(
            "fake_score",
            xt.to(self.dtype),
            timestep,
            requires_grad=False,
            **model_kwargs,
        )
        guidance = float(self.config.dmd.teacher_guidance_scale)
        negative_kwargs = self.negative_prompt_kwargs(batch_size)
        if guidance == 1.0:
            teacher_prediction = self.teacher(xt.to(self.dtype), timestep, **model_kwargs)
        else:
            uncond, cond = self.teacher_cfg(
                xt.to(self.dtype), timestep, model_kwargs, negative_kwargs
            )
            teacher_prediction = apply_teacher_guidance(uncond, cond, guidance)
        return DMDTargets(
            xt=xt,
            sigma_expanded=sigma_expanded,
            timestep=timestep,
            teacher_prediction=teacher_prediction,
            fake_prediction=fake_prediction,
        )

    def fake_score_update(
        self,
        x0,
        model_kwargs,
        *,
        loss_scale,
        sync,
        sigma=None,
        noise=None,
    ):
        """Backward the fake-score FM loss. Optimizer stepping is left to the caller."""
        x0 = x0.detach().to(self.dtype)
        batch_size = x0.shape[0]
        if sigma is None:
            sigma = sample_sigmas(
                batch_size,
                self.config.fake_score.sigma_sampling_method,
                self.device,
                sigma_min=self.config.dmd.sigma_min,
                sigma_max=self.config.dmd.sigma_max,
            )
        xt, sigma_expanded, timestep, noise = self.construct_noisy_xt(x0, sigma, noise)
        context = self._sync_context(sync)
        with context, create_autocast_context(self.accelerator):
            prediction = self.forward(
                "fake_score", xt, timestep, requires_grad=True, **model_kwargs
            )
            loss, info = fake_score_loss(prediction, x0, noise)
            self.accelerator.backward(loss * loss_scale)
        return {
            "loss": loss,
            "info": info,
            "sigma": sigma,
            "sigma_expanded": sigma_expanded,
            "timestep": timestep,
            "noise": noise,
            "xt": xt,
            "prediction": prediction,
        }

    # -- optimizer / metric helpers ------------------------------------------

    def _sync_context(self, sync, module=None):
        if sync or self.accelerator is None:
            return nullcontext()
        return self.accelerator.no_sync(module if module is not None else self.transformer)

    def _zero_grad(self):
        if self.transformer is not None:
            self.transformer.train()
        for optimizer in self.optimizers.values():
            optimizer.zero_grad()

    def _clip_and_step(self, name, parameters):
        minimal = (
            getattr(self.config, "method", None) == "dmd"
            and getattr(self.config.train, "logging_profile", "standard") == "minimal"
        )
        if minimal:
            parameters = list(parameters)
            if not any(parameter.grad is not None for parameter in parameters):
                raise RuntimeError(f"{name} loss did not produce gradients")
            grad_norm = self.accelerator.clip_grad_norm_(
                parameters, self.config.train.max_grad_norm
            )
            if grad_norm is None:
                raise RuntimeError("minimal DMD requires a clipping norm")
            grad_norm = float(grad_norm)
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"nonfinite {name} gradient norm")
        else:
            stats = compute_grad_stats(parameters)
            grad_norm = stats.get("grad_norm")
            if grad_norm is None:
                raise RuntimeError(f"{name} loss did not produce gradients")
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"nonfinite {name} gradient norm")
            self.accelerator.clip_grad_norm_(parameters, self.config.train.max_grad_norm)
        self.optimizers[name].step()
        self.schedulers[name].step()
        self.optimizers[name].zero_grad()
        return float(grad_norm)

    def _update_student_ema(self, global_step):
        if self.ema is not None:
            self.ema.step(self.student_params, global_step + 1)

    def _mean_scalars(self, records):
        """Average metrics over local groups, then over distributed ranks."""
        if not records:
            return {}
        keys = []
        seen = set()
        for record in records:
            for key in record:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        result = {}
        pending = []
        for key in keys:
            values = [record[key] for record in records if record.get(key) is not None]
            if not values:
                result[key] = None
                continue
            converted = []
            for value in values:
                if torch.is_tensor(value):
                    converted.append(float(value.detach().float().mean().cpu()))
                else:
                    converted.append(float(value))
            local_mean = sum(converted) / len(converted)
            if self.accelerator is not None and self.accelerator.num_processes > 1:
                pending.append((key, local_mean))
            else:
                result[key] = local_mean
        if pending:
            values = torch.tensor(
                [value for _, value in pending],
                device=self.device,
                dtype=torch.float32,
            )
            values = self.accelerator.reduce(values, reduction="mean")
            values = values.detach().float().cpu().tolist()
            result.update({key: float(value) for (key, _), value in zip(pending, values)})
        return result

    def _prepare_group(self, prompts):
        batch_size = len(prompts)
        model_kwargs = self.encode_prompts(prompts)
        set_scheduler_timesteps(
            self.pipeline.scheduler, int(self.config.sample.num_steps), self.device
        )
        timesteps = self.pipeline.scheduler.timesteps.clone()
        target_index = self.sample_target_index(len(timesteps))
        initial = self.prepare_latents(batch_size)
        return batch_size, model_kwargs, timesteps, target_index, initial

    # -- checkpoint / resume -------------------------------------------------

    def _student_lora_metadata(self) -> dict:
        unwrapped = self._unwrapped()
        peft_cfg = unwrapped.peft_config["default"]
        return {
            "rank": int(peft_cfg.r),
            "alpha": int(peft_cfg.lora_alpha),
            "target_modules": sorted(peft_cfg.target_modules),
            "include_ff": bool(self.config.student.lora_include_ff),
        }

    def save_checkpoint(self, path, global_step, runtime_state=None):
        write_training_checkpoint(
            path,
            model=self._unwrapped(),
            adapters=self.checkpoint_adapters,
            state={
                "format": CHECKPOINT_FORMAT,
                "method": self.config.method,
                "base_model": self.config.base_model,
                "global_step": int(global_step),
                "resolution": [int(self.config.height), int(self.config.width)],
                "prompt_encoding": str(self.config.prompt_encoding),
                "max_sequence_length": int(self.config.max_sequence_length),
                "lora": self._student_lora_metadata(),
                "scheduler": scheduler_metadata(self.pipeline.scheduler),
                "config_fingerprint": config_fingerprint(self.config),
                **self.algorithm_state,
            },
            optimizers=self.optimizers,
            schedulers=self.schedulers,
            ema=self.ema,
            reward_fake_ema=getattr(self, "reward_fake_ema", None),
            init_fake_score_ema=getattr(self, "init_fake_score_ema", None),
            runtime_state=runtime_state,
        )

    def load_checkpoint(self, path):
        state = load_adapters(
            path,
            self._unwrapped(),
            adapters=self.checkpoint_adapters,
            expected_method=self.config.method,
            expected_base_model=self.config.base_model,
        )
        for key in self.required_state_keys:
            if key not in state:
                raise RuntimeError(f"checkpoint is missing required state key {key!r}")
            self.algorithm_state[key] = state[key]
        load_training_state(
            path,
            optimizers=self.optimizers,
            schedulers=self.schedulers,
            ema=self.ema,
            reward_fake_ema=getattr(self, "reward_fake_ema", None),
            init_fake_score_ema=getattr(self, "init_fake_score_ema", None),
        )
        self._reapply_resolved_adam_beta1()
        return int(state["global_step"])

    def initialize_from_checkpoint(self, path):
        """Warm-start common student/fake state from a clean-DMD checkpoint."""
        state = load_adapters(
            path,
            self._unwrapped(),
            adapters=("default", "fake_score"),
            expected_method="dmd",
            expected_base_model=self.config.base_model,
        )
        load_selected_training_state(
            path,
            optimizer_names=("student", "fake_score"),
            optimizers=self.optimizers,
            schedulers=self.schedulers,
            ema=self.ema,
        )
        self._reapply_resolved_adam_beta1(names=("student", "fake_score"))
        return int(state["global_step"])

    def load_student_adapter(self, path, *, expected_method=None):
        """Load the shared student adapter, validating recorded LoRA metadata."""
        state = load_adapters(
            path,
            self._unwrapped(),
            adapters=("default",),
            expected_method=expected_method or self.config.method,
            expected_base_model=self.config.base_model,
        )
        validate_student_lora_metadata(state, self._unwrapped().peft_config["default"])
        self._activate("default", trainable=False)
        return state
