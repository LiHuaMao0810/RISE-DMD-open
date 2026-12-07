"""RISE-DMD reward-field training and one-sided Reward-DMD student projection."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import torch

from rise_dmd.backbone import BaseTrainer
from rise_dmd.checkpoint import load_adapters, load_selected_training_state
from rise_dmd.losses import dmd_loss, fake_score_loss
from rise_dmd.models.ema import EMAModuleWrapper
from rise_dmd.pipeline.scheduler import set_scheduler_timesteps
from rise_dmd.rewards.rewards import multi_score
from rise_dmd.utils.benchmark import BenchmarkPhases
from rise_dmd.utils.common import create_autocast_context, return_decay


@dataclass(frozen=True)
class DiffusionNFTLossConfig:
    beta: float = 1.0
    advantage_clip_max: float = 5.0
    reference_weight: float = 0.01
    normalization_floor: float = 1e-5


@dataclass
class RewardBufferEntry:
    x0: torch.Tensor
    trajectory_states: torch.Tensor
    trajectory_timesteps: torch.Tensor
    model_kwargs: dict[str, torch.Tensor]
    global_rewards: Optional[torch.Tensor] = None
    global_reward_components: dict[str, torch.Tensor] = field(default_factory=dict)
    advantages: Optional[torch.Tensor] = None
    prompts: Optional[list] = None
    metadata: Optional[list] = None
    group_index: int = -1


# Keep historical stage IDs intact so phase-local RNG streams remain reproducible.
_FIELD_RNG_STAGE_IDS = {
    "fake_fit": 1,
    "reward_fit": 2,
    "student_reward": 4,
}
_TORCH_SEED_MASK = (1 << 63) - 1

SUPPORTED_TRAINING_REWARDS = frozenset(
    {"geneval", "ocr", "pickscore", "clipscore", "hpsv2"}
)


def resolve_reward_weights(reward_name, reward_weights=None):
    """Resolve single-reward or explicit multi-reward component weights."""
    weights = {
        str(name): float(weight)
        for name, weight in (reward_weights or {}).items()
    }
    if reward_name == "multi":
        if not weights:
            raise ValueError("multi-reward training requires reward weights")
    elif weights:
        raise ValueError("reward weights require reward_name='multi'")
    else:
        weights = {str(reward_name): 1.0}
    unknown = set(weights).difference(SUPPORTED_TRAINING_REWARDS)
    if unknown:
        raise ValueError(f"unsupported training rewards: {sorted(unknown)}")
    if any(not math.isfinite(weight) or weight <= 0.0 for weight in weights.values()):
        raise ValueError("reward weights must be finite and positive")
    return weights


def diffusion_nft_ema_decay_type(prompt_type: str, configured_type: str = "auto") -> int:
    """Resolve the dataset default or explicit DiffusionNFT EMA decay type."""
    configured_type = str(configured_type)
    if configured_type == "auto":
        return 2 if str(prompt_type) == "general_ocr" else 1
    explicit_types = {"type1": 1, "type2": 2}
    try:
        return explicit_types[configured_type]
    except KeyError as error:
        raise ValueError(
            "reward_fake EMA decay type must be auto, type1, or type2"
        ) from error


def diffusion_nft_old_policy_decay(optimization_step: int, decay_type: int = 1) -> float:
    """Official DiffusionNFT rollout old-policy EMA decay schedule.

    Type 1 uses ``min(0.001 * i, 0.5)``. Type 2 stays at 0 through step 75 and
    then uses ``min(0.0075 * (i - 75), 0.999)``. ``i`` is the one-based
    completed reward optimizer update count.
    """
    step = int(optimization_step)
    if step < 0:
        raise ValueError("optimization_step must be non-negative")
    if int(decay_type) not in {1, 2}:
        raise ValueError("DiffusionNFT EMA decay type must be 1 or 2")
    return float(return_decay(step, int(decay_type)))


def field_rng_seed(
    *,
    seed: int,
    global_step: int,
    process_index: int,
    stage: str,
    inner_step: int = 0,
    microbatch_index: int = 0,
    time_index: int = 0,
) -> int:
    """Derive a stable phase-local seed without relying on Python hashing."""
    if stage not in _FIELD_RNG_STAGE_IDS:
        raise ValueError(f"unknown field RNG stage: {stage}")
    components = (
        seed,
        global_step,
        process_index,
        _FIELD_RNG_STAGE_IDS[stage],
        inner_step,
        microbatch_index,
        time_index,
    )
    if any(int(value) < 0 for value in components):
        raise ValueError("field RNG seed components must be non-negative")
    mixed = 0x1E35A7BD4C2F8091 & _TORCH_SEED_MASK
    for component in components:
        mixed ^= (
            int(component)
            + 0x9E3779B97F4A7C15
            + ((mixed << 6) & _TORCH_SEED_MASK)
            + (mixed >> 2)
        ) & _TORCH_SEED_MASK
        mixed &= _TORCH_SEED_MASK
    return mixed


def sample_field_sigmas(
    batch_size: int,
    *,
    method: str,
    shift: float,
    device: torch.device,
    sigma_min: float,
    sigma_max: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample continuous flow times, optionally using the SD3 shift transform."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if method not in {"uniform", "shifted_uniform"}:
        raise ValueError("field time sampling must be uniform or shifted_uniform")
    if shift <= 0:
        raise ValueError("field time shift must be positive")
    sigma = torch.rand(
        batch_size,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    if method == "shifted_uniform":
        sigma = float(shift) * sigma / (1.0 + (float(shift) - 1.0) * sigma)
    return sigma.clamp(float(sigma_min), float(sigma_max))


def advantages_to_probability(
    advantages: torch.Tensor, advantage_clip_max: float
) -> torch.Tensor:
    if advantage_clip_max <= 0:
        raise ValueError("advantage_clip_max must be positive")
    clipped = advantages.clamp(-advantage_clip_max, advantage_clip_max)
    return ((clipped / advantage_clip_max) / 2.0 + 0.5).clamp(0.0, 1.0)


def validate_full_reward_group(
    rewards: torch.Tensor, expected_group_size: int
) -> torch.Tensor:
    expected_group_size = int(expected_group_size)
    if expected_group_size < 2:
        raise ValueError("reward groups must contain at least two samples")
    values = rewards.detach().float().flatten()
    if values.numel() != expected_group_size:
        raise ValueError(
            "reward normalization requires the complete gathered group: "
            f"{values.numel()} != {expected_group_size}"
        )
    return values


def diffusion_nft_direction_metrics(
    *,
    advantages: torch.Tensor,
    positive_loss: torch.Tensor,
    negative_loss: torch.Tensor,
    advantage_clip_max: float,
):
    """Compact preference statistics computed from existing NFT loss tensors."""
    if advantage_clip_max <= 0:
        raise ValueError("advantage_clip_max must be positive")
    advantages = advantages.detach().float().flatten()
    positive_loss = positive_loss.detach().float().flatten()
    negative_loss = negative_loss.detach().float().flatten()
    if not (advantages.shape == positive_loss.shape == negative_loss.shape):
        raise ValueError("advantages and NFT per-sample losses must have equal shape")

    clipped = advantages.clamp(-advantage_clip_max, advantage_clip_max)
    return {
        "nft_advantage_abs_mean": clipped.abs().mean(),
        "nft_advantage_clip_fraction": (
            advantages.abs() >= float(advantage_clip_max)
        ).float().mean(),
        "nft_preference_strength": (clipped.abs() / float(advantage_clip_max)).mean(),
    }


def diffusion_nft_loss(
    *,
    forward_prediction: torch.Tensor,
    old_prediction: torch.Tensor,
    xt: torch.Tensor,
    x0: torch.Tensor,
    sigma_expanded: torch.Tensor,
    advantages: torch.Tensor,
    config: DiffusionNFTLossConfig = DiffusionNFTLossConfig(),
    reference_prediction: Optional[torch.Tensor] = None,
):
    """DiffusionNFT positive/implicit-negative forward-process objective in x0 space."""
    if config.beta <= 0:
        raise ValueError("beta must be positive")
    if config.reference_weight and reference_prediction is None:
        raise ValueError("reference_prediction is required when reference_weight is non-zero")

    old_prediction = old_prediction.detach()
    probability = advantages_to_probability(
        advantages, config.advantage_clip_max
    ).to(device=forward_prediction.device, dtype=torch.float32)
    probability = probability.reshape(
        probability.shape[0], *([1] * (forward_prediction.ndim - 1))
    )

    forward_prediction_float = forward_prediction.float()
    old_prediction_float = old_prediction.float()
    positive_prediction = (
        config.beta * forward_prediction_float
        + (1.0 - config.beta) * old_prediction_float
    )
    implicit_negative_prediction = (
        (1.0 + config.beta) * old_prediction_float
        - config.beta * forward_prediction_float
    )

    sigma = sigma_expanded.float()
    xt_float = xt.float()
    x0_float = x0.float()
    positive_x0 = xt_float - sigma * positive_prediction
    negative_x0 = xt_float - sigma * implicit_negative_prediction
    spatial_dims = tuple(range(1, x0.ndim))

    with torch.no_grad():
        positive_weight = (positive_x0 - x0_float).abs().mean(
            dim=spatial_dims, keepdim=True
        ).clamp(min=config.normalization_floor)
        negative_weight = (negative_x0 - x0_float).abs().mean(
            dim=spatial_dims, keepdim=True
        ).clamp(min=config.normalization_floor)

    positive_loss = ((positive_x0 - x0_float).square() / positive_weight).mean(
        dim=spatial_dims
    )
    negative_loss = ((negative_x0 - x0_float).square() / negative_weight).mean(
        dim=spatial_dims
    )
    probability_per_sample = probability.flatten(1)[:, 0]
    policy_loss = (
        probability_per_sample * positive_loss / config.beta
        + (1.0 - probability_per_sample) * negative_loss / config.beta
    ).mean()
    direction_info = diffusion_nft_direction_metrics(
        advantages=advantages,
        positive_loss=positive_loss,
        negative_loss=negative_loss,
        advantage_clip_max=config.advantage_clip_max,
    )

    reference_loss = forward_prediction.new_zeros((), dtype=torch.float32)
    if config.reference_weight:
        reference_loss = torch.nn.functional.mse_loss(
            forward_prediction.float(), reference_prediction.detach().float()
        )
    total_loss = policy_loss + config.reference_weight * reference_loss
    info = {
        "policy_loss": policy_loss.detach(),
        "reference_loss": reference_loss.detach(),
        "positive_loss": positive_loss.detach().mean(),
        "negative_loss": negative_loss.detach().mean(),
        "probability": probability_per_sample.detach().mean(),
        "advantage": advantages.detach().float().mean(),
        **direction_info,
        "online_old_mse": torch.nn.functional.mse_loss(
            forward_prediction.detach().float(), old_prediction.float()
        ),
        "online_reference_mse": (
            torch.nn.functional.mse_loss(
                forward_prediction.detach().float(),
                reference_prediction.detach().float(),
            )
            if reference_prediction is not None
            else forward_prediction.new_zeros((), dtype=torch.float32)
        ),
    }
    return total_loss, info


@torch.no_grad()
def copy_adapter_parameters(target_parameters, source_parameters):
    """Copy one LoRA adapter into another with strict topology checks."""
    target_parameters = list(target_parameters)
    source_parameters = list(source_parameters)
    if len(target_parameters) != len(source_parameters):
        raise ValueError("adapter parameter counts must match")
    for index, (target, source) in enumerate(
        zip(target_parameters, source_parameters, strict=True)
    ):
        if target.shape != source.shape:
            raise ValueError(f"adapter parameter {index} shapes must match")
        target.copy_(source.to(device=target.device, dtype=target.dtype))


def buffered_prompt_advantages(
    rewards: torch.Tensor,
    epsilon: float = 1e-4,
    normalization: str = "group_std",
):
    """Compute prompt-centered advantages over the complete gathered buffer."""
    if rewards.ndim != 2 or rewards.shape[0] < 1 or rewards.shape[1] < 2:
        raise ValueError("rewards must have shape [prompt_groups, group_size>=2]")
    if normalization not in {"global_std", "group_std"}:
        raise ValueError("normalization must be global_std or group_std")
    rewards = rewards.float()
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    global_std = rewards.std(unbiased=False).clamp(min=0.0) + float(epsilon)
    if normalization == "global_std":
        normalizer = global_std
    else:
        normalizer = (
            rewards.std(dim=1, unbiased=False, keepdim=True).clamp(min=0.0)
            + float(epsilon)
        )
    advantages = centered / normalizer
    return advantages, {
        "reward_mean": rewards.mean().detach(),
        "reward_global_std": global_std.detach(),
        "reward_group_std_mean": rewards.std(dim=1, unbiased=False).mean().detach(),
        "reward_advantage_normalizer_mean": normalizer.mean().detach(),
        "reward_advantage_normalization_group": float(normalization == "group_std"),
        "reward_global_group_size": float(rewards.shape[1]),
        "reward_prompt_group_count": float(rewards.shape[0]),
        "advantage_mean": advantages.mean().detach(),
        "advantage_std": advantages.std(unbiased=False).detach(),
    }


def outer_step_counts(*, buffer_groups: int, local_group_size: int, train_batch_size: int):
    """Return local samples, microbatches, and updates/model for one outer step."""
    if buffer_groups <= 0 or local_group_size <= 0 or train_batch_size <= 0:
        raise ValueError("outer-step counts must be positive")
    local_samples = buffer_groups * local_group_size
    if local_samples % train_batch_size:
        raise ValueError("local buffer must divide evenly by train batch size")
    return local_samples, local_samples // train_batch_size, 1


def resolve_reward_target(reward_name, reward_target):
    targets = {
        "shaped": ("avg", True),
        "accuracy": ("accuracy", False),
        "strict_accuracy": ("strict_accuracy", True),
    }
    if reward_target not in targets:
        raise ValueError("rise.reward_target must be shaped, accuracy, or strict_accuracy")
    if reward_target != "shaped" and reward_name != "geneval":
        raise ValueError("accuracy reward targets are only available for the GenEval scorer")
    return targets[reward_target]


def _to_uint8(images):
    return (images.detach().float().clamp(0, 1) * 255).round().to(torch.uint8)


class RISEDMDTrainer(BaseTrainer):
    """Joint-trajectory RISE-DMD trainer.

    One outer ``step()`` executes in strict order:
    1. Detached 4-NFE student rollout caching final x0 and all 4 trajectory inputs.
    2. Full-group black-box reward scoring and prompt-centered advantage normalization.
    3. Flow-matching update of ``fake_score``.
    4. DiffusionNFT update of ``reward_fake`` (with ``v_old = reward_fake_ema``
       and frozen-base reference MSE), immediately followed by ``reward_fake_ema``
       update.
    5. One-sided Reward-DMD student update toward ``reward_fake_ema`` against
       ``fake_score`` on ``joint_train_timesteps`` uniformly sampled cached states.
    """

    checkpoint_adapters = ("default", "fake_score", "reward_fake")
    required_state_keys = ("reward_optimizer_step",)

    def setup(self):
        rise = self.config.rise
        if str(rise.reference) != "frozen_init_fake_score":
            raise ValueError(
                "RISE-DMD requires rise.reference=frozen_init_fake_score "
                "(frozen initial clean-DMD fake_score snapshot)"
            )
        if str(rise.mode) not in {"alternating_reward_dmd", "joint_buffer_nft_dmd"}:
            raise ValueError(
                "RISE-DMD supports only alternating_reward_dmd or joint_buffer_nft_dmd"
            )
        self.reward_weights = resolve_reward_weights(rise.reward, rise.reward_weights)
        self.reward_component_names = tuple(self.reward_weights)
        self.reward_detail_key, self.reward_only_strict = resolve_reward_target(
            rise.reward, rise.reward_target
        )
        self.reward_fake_ema_decay_type = diffusion_nft_ema_decay_type(
            self.config.data.prompt_type, rise.reward_fake_ema_decay_type
        )
        if str(self.config.data.prompt_type) == "general_ocr" and "ocr" not in self.reward_weights:
            raise ValueError("general_ocr prompt data requires an OCR reward component")

        self.reward_fn = multi_score(self.accelerator.device, self.reward_weights)
        self.accelerator.wait_for_everyone()

        self._setup_shared()
        self.reward_params = self.add_lora_adapter(
            "reward_fake",
            rise.reward_fake_rank,
            rise.reward_fake_alpha,
            init_from="fake_score",
            trainable=True,
        )
        self.resolved_adam_beta1["reward_fake"] = self._adapter_beta1(
            rise.reward_fake_adam_beta1
        )
        self.optimizers["reward_fake"] = self._make_optimizer(
            self.reward_params,
            rise.reward_fake_lr,
            beta1=self.resolved_adam_beta1["reward_fake"],
        )
        self.schedulers["reward_fake"] = self._make_scheduler(
            self.optimizers["reward_fake"]
        )
        self._finish_setup()

        # DiffusionNFT's detached old policy and student Reward-DMD teacher are
        # always the lagged reward-field EMA.
        self.reward_fake_ema = EMAModuleWrapper(
            self.reward_params,
            decay=0.5,
            update_step_interval=1,
            device=self.device,
            warmup=False,
        )
        # Mandatory frozen initial clean-DMD fake_score snapshot (v_init):
        # captured once at warm start and never updated during RISE training.
        self.init_fake_score_ema = EMAModuleWrapper(
            self.fake_params,
            decay=1.0,
            update_step_interval=1,
            device=self.device,
            warmup=False,
        )
        self.nft_config = DiffusionNFTLossConfig(
            beta=float(rise.beta),
            advantage_clip_max=float(rise.advantage_clip_max),
            reference_weight=float(rise.reference_weight),
        )
        self.reward_buffer: list[RewardBufferEntry] = []
        self.algorithm_state["reward_optimizer_step"] = 0
        if str(rise.mode) == "alternating_reward_dmd":
            self.required_state_keys = (
                *self.required_state_keys,
                "initialization_global_step",
                "alternating_completed_globals",
                "alternating_completed_dmd_rounds",
                "alternating_cycle_complete",
                "alternating_dmd_subround",
                "rise_mode",
            )
            self.algorithm_state["rise_mode"] = "alternating_reward_dmd"
            self.algorithm_state["alternating_dmd_rounds_per_global"] = int(
                rise.alternating_dmd_rounds
            )
            self.algorithm_state["alternating_student_update_ratio"] = int(
                self.config.train.student_update_ratio
            )

    def initialize_from_checkpoint(self, path):
        """Warm-start student/fake-score state from a clean-DMD checkpoint."""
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
            reward_fake_ema=getattr(self, "reward_fake_ema", None),
        )
        self._reapply_resolved_adam_beta1(names=("student", "fake_score"))
        if getattr(self, "init_fake_score_ema", None) is not None:
            # Capture the frozen initial clean-DMD fake_score exactly once.
            self.init_fake_score_ema.sync_with_model(self.fake_params)
        copy_adapter_parameters(self.reward_params, self.fake_params)
        if getattr(self, "reward_fake_ema", None) is not None:
            self.reward_fake_ema.sync_with_model(self.reward_params)
        self.reward_buffer.clear()
        self.algorithm_state["reward_optimizer_step"] = 0
        if str(self.config.rise.mode) == "alternating_reward_dmd":
            self.algorithm_state.update(
                initialization_global_step=int(state["global_step"]),
                alternating_completed_globals=0,
                alternating_completed_dmd_rounds=0,
                alternating_cycle_complete=True,
                alternating_dmd_subround=0,
            )
            return 0
        return int(state["global_step"])

    def load_checkpoint(self, path):
        if str(self.config.rise.mode) == "alternating_reward_dmd":
            import json
            from pathlib import Path
            state = json.loads((Path(path) / "state.json").read_text(encoding="utf-8"))
            rounds = int(self.config.rise.alternating_dmd_rounds)
            if (
                state.get("rise_mode") != "alternating_reward_dmd"
                or not state.get("alternating_cycle_complete")
                or state.get("alternating_dmd_subround", 0) != 0
                or state.get("alternating_completed_globals") != state.get("global_step")
                or state.get("alternating_completed_dmd_rounds") != rounds * state.get("global_step", -1)
                or state.get("reward_optimizer_step") != state.get("global_step")
            ):
                raise RuntimeError("checkpoint is not a complete matching alternating cycle")
        global_step = super().load_checkpoint(path)
        self.reward_buffer.clear()
        return global_step

    # -- rollout & scoring ---------------------------------------------------

    def _rollout_phase(self, name):
        self.runtime_phase = name
        timer = getattr(self, "benchmark_phase_timer", None)
        if timer is not None and timer.accumulate:
            timer.mark(name)

    def _rollout_reward_details(self, images, prompts, metadata):
        self._rollout_phase("rollout_reward_preprocessing")
        timer = getattr(self, "benchmark_phase_timer", None)
        options = {"only_strict": self.reward_only_strict}
        if timer is not None and timer.accumulate:
            options["phase_callback"] = self._rollout_phase
        with torch.no_grad():
            details, _ = self.reward_fn(
                _to_uint8(images).float().cpu() / 255.0,
                list(prompts),
                list(metadata),
                **options,
            )
        self._rollout_phase("rollout_reward_collection")
        return details

    def _score_buffer_group(self, images, prompts, metadata):
        if len(set(prompts)) != 1:
            raise RuntimeError("one reward group must repeat exactly one prompt")
        details = self._rollout_reward_details(images, prompts, metadata)
        local_rewards = torch.as_tensor(
            details[self.reward_detail_key], device=self.device
        ).float()
        global_rewards = self.accelerator.gather(local_rewards).detach().cpu()
        global_components = {}
        for name in getattr(self, "reward_component_names", ()):
            local_component = torch.as_tensor(details[name], device=self.device).float()
            global_components[name] = self.accelerator.gather(local_component).detach().cpu()
        expected_group_size = int(self.config.sample.group_size)
        if global_rewards.numel() != expected_group_size:
            raise RuntimeError(
                "gathered reward group size does not match sample.group_size: "
                f"{global_rewards.numel()} != {expected_group_size}"
            )
        if any(values.numel() != expected_group_size for values in global_components.values()):
            raise RuntimeError("gathered reward component size does not match sample.group_size")
        return local_rewards.detach(), global_rewards, global_components

    @staticmethod
    def _compact_model_kwargs(model_kwargs):
        return {
            key: value[:1].detach().cpu()
            for key, value in model_kwargs.items()
            if torch.is_tensor(value)
        }

    def _generate_group_batch(self, groups, *, first_group_index=0):
        local_group = int(self.config.sample.per_device_batch_size)
        if not groups or any(
            len(p) != local_group or len(m) != local_group or len(set(p)) != 1
            for p, m in groups
        ):
            raise ValueError("rollout requires complete repeated-prompt local groups")
        prompts = [p for group_prompts, _ in groups for p in group_prompts]
        self._rollout_phase("rollout_text_encoding")
        model_kwargs = self.encode_prompts(prompts)
        set_scheduler_timesteps(
            self.pipeline.scheduler, int(self.config.sample.num_steps), self.device
        )
        timesteps = self.pipeline.scheduler.timesteps.clone()
        # Preserve per-group initial noise draw boundaries and order.
        initial = torch.cat([self.prepare_latents(local_group) for _ in groups], dim=0)
        self._rollout_phase("rollout_transformer_generation")
        with create_autocast_context(self.accelerator):
            x0, states = self._student_sample_with_trajectory(
                initial, timesteps, model_kwargs
            )
        self._rollout_phase("rollout_cpu_cache")
        x0_cpu = x0.detach().to(device="cpu")
        states_cpu = states.detach().to(device="cpu", dtype=self.dtype)
        for index, (group_prompts, metadata) in enumerate(groups):
            start, end = index * local_group, (index + 1) * local_group
            kwargs = {key: value[start:end] for key, value in model_kwargs.items()}
            self.reward_buffer.append(
                RewardBufferEntry(
                    x0=x0_cpu[start:end],
                    trajectory_states=states_cpu[start:end],
                    trajectory_timesteps=timesteps.detach().float().cpu(),
                    model_kwargs=self._compact_model_kwargs(kwargs),
                    prompts=list(group_prompts),
                    metadata=list(metadata),
                    group_index=first_group_index + index,
                )
            )
        self.generated_group_count = len(self.reward_buffer)

    def _collect_rollout_buffer(self, groups):
        if len(groups) != int(self.config.rise.buffer_groups):
            raise ValueError("rollout requires the complete configured group buffer")
        count = int(getattr(self.config.rise, "rollout_groups_per_batch", 1))
        if count <= 0 or len(groups) % count:
            raise ValueError("rollout group batch must divide the full buffer")
        self.reward_buffer.clear()
        self.generated_group_count = self.scored_group_count = 0
        self.decoded_sample_count = self.decoded_batch_count = 0
        for start in range(0, len(groups), count):
            self._generate_group_batch(
                groups[start : start + count], first_group_index=start
            )

    def _decode_rollout_entries(self, entries):
        self._rollout_phase("rollout_vae_decode")
        latents = torch.cat([e.x0 for e in entries]) if len(entries) > 1 else entries[0].x0
        limit = int(getattr(self.config.rise, "vae_decode_batch_size_per_device", 0))
        if limit < 0:
            raise ValueError("VAE decode batch size must be nonnegative")
        limit = limit or latents.shape[0]
        images = []
        with torch.no_grad(), create_autocast_context(self.accelerator):
            for start in range(0, latents.shape[0], limit):
                part = self.model_adapter.decode_latents(
                    latents[start : start + limit].to(self.device),
                    self.pipeline.vae,
                    self.pipeline.image_processor,
                    "pt",
                )
                images.append(part)
                self.decoded_sample_count = int(getattr(self, "decoded_sample_count", 0)) + part.shape[0]
                self.decoded_batch_count = int(getattr(self, "decoded_batch_count", 0)) + 1
        return images[0] if len(images) == 1 else torch.cat(images)

    def _score_cached_group(self, entry):
        if entry.global_rewards is not None:
            raise RuntimeError("cached rollout group must be scored exactly once")
        local_group = int(self.config.sample.per_device_batch_size)
        if entry.prompts is None or entry.metadata is None or entry.x0.shape[0] != local_group:
            raise RuntimeError("cached rollout is missing its complete local prompt group")
        images = self._decode_rollout_entries([entry])
        self.runtime_phase = "rollout_reward_scoring"
        local, rewards, components = self._score_buffer_group(
            images, entry.prompts, entry.metadata
        )
        validate_full_reward_group(rewards, expected_group_size=int(self.config.sample.group_size))
        entry.global_rewards, entry.global_reward_components = rewards, components
        self.scored_group_count = int(getattr(self, "scored_group_count", 0)) + 1
        return local

    def _score_cached_groups(self, entries):
        if len(entries) == 1:
            return [self._score_cached_group(entries[0]).mean()]
        local_group = int(self.config.sample.per_device_batch_size)
        for entry in entries:
            if entry.global_rewards is not None:
                raise RuntimeError("cached rollout group must be scored exactly once")
            if (
                entry.prompts is None
                or entry.metadata is None
                or entry.x0.shape[0] != local_group
                or len(entry.prompts) != local_group
                or len(entry.metadata) != local_group
                or len(set(entry.prompts)) != 1
            ):
                raise RuntimeError("scoring requires complete repeated-prompt local groups")
        images = self._decode_rollout_entries(entries)
        details = self._rollout_reward_details(
            images,
            [p for e in entries for p in e.prompts],
            [m for e in entries for m in e.metadata],
        )
        count = len(entries)
        local_rewards = torch.as_tensor(details[self.reward_detail_key], device=self.device).float()

        def gather_groups(values):
            if values.ndim != 1 or values.numel() != count * local_group:
                raise RuntimeError("scorer batch size does not match the cached group batch")
            gathered = self.accelerator.gather(values).detach().cpu()
            expected = count * int(self.config.sample.group_size)
            if gathered.numel() != expected:
                raise RuntimeError("gathered reward batch size does not match full prompt groups")
            return gathered.reshape(-1, count, local_group).permute(1, 0, 2).reshape(count, -1)

        rewards = gather_groups(local_rewards)
        components = {
            name: gather_groups(torch.as_tensor(details[name], device=self.device).float())
            for name in getattr(self, "reward_component_names", ())
        }
        for index, entry in enumerate(entries):
            validate_full_reward_group(
                rewards[index], expected_group_size=int(self.config.sample.group_size)
            )
            entry.global_rewards = rewards[index]
            entry.global_reward_components = {
                name: values[index] for name, values in components.items()
            }
        self.scored_group_count = int(getattr(self, "scored_group_count", 0)) + count
        return list(local_rewards.detach().reshape(count, local_group).mean(dim=1).unbind())

    def _score_rollout_buffer(self):
        count = int(getattr(self.config.rise, "score_groups_per_batch", 1))
        if count <= 0 or len(self.reward_buffer) % count:
            raise ValueError("score group batch must divide the full buffer")
        local_means = []
        for start in range(0, len(self.reward_buffer), count):
            local_means.extend(
                self._score_cached_groups(self.reward_buffer[start : start + count])
            )
        return local_means

    def _finalize_buffer_advantages(self):
        if any(entry.global_rewards is None for entry in self.reward_buffer):
            raise RuntimeError("all rollout groups must be scored before advantage normalization")
        raw_rewards = torch.stack(
            [entry.global_rewards for entry in self.reward_buffer], dim=0
        )
        advantages, info = buffered_prompt_advantages(
            raw_rewards,
            normalization=str(self.config.rise.advantage_normalization),
        )
        info["reward_mean"] = raw_rewards.mean().detach()
        info["reward_global_std"] = (raw_rewards.std(unbiased=False) + 1e-4).detach()
        info["reward_group_std_mean"] = raw_rewards.std(dim=1, unbiased=False).mean().detach()
        for name in getattr(self, "reward_component_names", ()):
            component_rewards = torch.stack(
                [entry.global_reward_components[name] for entry in self.reward_buffer],
                dim=0,
            ).float()
            info[f"reward_component_{name}_mean"] = component_rewards.mean().detach()
            info[f"reward_component_{name}_global_std"] = (
                component_rewards.std(unbiased=False).detach()
            )
        local_batch = int(self.config.sample.per_device_batch_size)
        start = int(self.accelerator.process_index) * local_batch
        end = start + local_batch
        for entry, group_advantages in zip(self.reward_buffer, advantages, strict=True):
            entry.advantages = group_advantages[start:end].contiguous()
        return info

    def _collate_entries(self, entries):
        if not entries:
            raise ValueError("cannot collate an empty reward-buffer microbatch")
        if any(entry.advantages is None for entry in entries):
            raise RuntimeError("buffer advantages must be finalized before training")
        local_group = int(self.config.sample.per_device_batch_size)
        if any(
            e.x0.shape[0] != local_group
            or e.trajectory_states.shape[0] != local_group
            or e.advantages.shape[0] != local_group
            for e in entries
        ):
            raise ValueError("training requires complete local prompt groups")
        x0 = torch.cat([entry.x0 for entry in entries], dim=0).to(
            self.device, dtype=self.dtype
        )
        reference_timesteps = entries[0].trajectory_timesteps
        for entry in entries[1:]:
            if not torch.equal(entry.trajectory_timesteps, reference_timesteps):
                raise RuntimeError("buffer entries use different inference timestep grids")
        trajectory_states = torch.cat(
            [entry.trajectory_states for entry in entries], dim=0
        ).to(self.device, dtype=self.dtype)
        trajectory_timesteps = reference_timesteps.to(self.device).float()
        model_kwargs = {}
        for key in entries[0].model_kwargs:
            values = []
            for entry in entries:
                local_batch = int(entry.x0.shape[0])
                single = entry.model_kwargs[key].to(self.device, dtype=self.dtype)
                values.append(single.expand(local_batch, *single.shape[1:]))
            model_kwargs[key] = torch.cat(values, dim=0)
        advantages = torch.cat([entry.advantages for entry in entries], dim=0).to(
            self.device
        )
        return x0, trajectory_states, trajectory_timesteps, model_kwargs, advantages

    def _make_microbatches(self, global_step):
        local_group = int(self.config.sample.per_device_batch_size)
        train_batch = int(self.config.rise.train_batch_size_per_device)
        if train_batch < local_group or train_batch % local_group:
            raise ValueError("training microbatches must contain complete local prompt groups")
        groups_per_microbatch = train_batch // local_group
        _samples, num_microbatches, _updates = outer_step_counts(
            buffer_groups=len(self.reward_buffer),
            local_group_size=local_group,
            train_batch_size=train_batch,
        )
        generator = torch.Generator(device="cpu").manual_seed(
            int(self.config.seed) + int(global_step) * 10_007
        )
        order = torch.randperm(len(self.reward_buffer), generator=generator).tolist()
        return [
            [
                self.reward_buffer[index]
                for index in order[
                    microbatch * groups_per_microbatch : (microbatch + 1) * groups_per_microbatch
                ]
            ]
            for microbatch in range(num_microbatches)
        ]

    # -- frozen field evaluations & RNG --------------------------------------

    def _frozen_adapter_forward(self, adapter_name, hidden, timestep, model_kwargs):
        """Evaluate a target field on the unwrapped module without DDP tracking."""
        self._activate(adapter_name, trainable=False)
        with torch.no_grad():
            prediction = self.model_adapter.model_forward(
                self._unwrapped(), hidden, timestep, **model_kwargs
            )
        return prediction.detach()

    def _frozen_init_fake_score_forward(self, hidden, timestep, model_kwargs):
        """Evaluate the frozen initial clean-DMD fake_score snapshot (v_init)
        without mutating the online fake_score adapter."""
        if getattr(self, "init_fake_score_ema", None) is None:
            raise RuntimeError("frozen_init_fake_score reference is not initialized")
        self.init_fake_score_ema.copy_ema_to(self.fake_params, store_temp=True)
        try:
            return self._frozen_adapter_forward(
                "fake_score", hidden, timestep, model_kwargs
            )
        finally:
            self.init_fake_score_ema.copy_temp_to(self.fake_params)

    def _frozen_reward_fake_ema_forward(self, hidden, timestep, model_kwargs):
        """Evaluate the lagged reward-field EMA while restoring online parameters."""
        if self.reward_fake_ema is None:
            raise RuntimeError("reward fake EMA is not initialized")
        self.reward_fake_ema.copy_ema_to(self.reward_params, store_temp=True)
        try:
            return self._frozen_adapter_forward(
                "reward_fake", hidden, timestep, model_kwargs
            )
        finally:
            self.reward_fake_ema.copy_temp_to(self.reward_params)

    def _field_generator(
        self,
        *,
        global_step,
        stage,
        inner_step=0,
        microbatch_index=0,
        time_index=0,
    ):
        process_index = int(getattr(self.accelerator, "process_index", 0))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(
            field_rng_seed(
                seed=int(self.config.seed),
                global_step=int(global_step),
                process_index=process_index,
                stage=str(stage),
                inner_step=int(inner_step),
                microbatch_index=int(microbatch_index),
                time_index=int(time_index),
            )
        )
        return generator

    def _sample_field_sigmas(self, batch_size, *, generator=None):
        return sample_field_sigmas(
            batch_size,
            method=str(self.config.rise.field_time_sampling),
            shift=float(self.config.rise.field_time_shift),
            device=self.device,
            sigma_min=float(self.config.dmd.sigma_min),
            sigma_max=float(self.config.dmd.sigma_max),
            generator=generator,
        )

    def _sample_field_state(self, x0, *, generator=None):
        sigma = self._sample_field_sigmas(x0.shape[0], generator=generator)
        noise = torch.randn(
            x0.shape, device=x0.device, dtype=x0.dtype, generator=generator
        )
        xt, sigma_expanded, timestep, _ = self.construct_noisy_xt(x0, sigma, noise)
        return xt, sigma, sigma_expanded, timestep, noise

    # -- score-field updates -------------------------------------------------

    def _fit_reward_and_fake(self, microbatches, *, global_step, fit_fake: bool = True):
        """Fit ``fake_score`` (FM, unless ``fit_fake=False``), then ``reward_fake`` (DiffusionNFT) and update EMA."""
        count = len(microbatches)
        if count <= 0:
            raise ValueError("joint-buffer fitting requires microbatches")
        num_times = int(self.config.rise.joint_train_timesteps)
        inner_steps = int(self.config.rise.nft_inner_steps)
        backwards_per_step = count * num_times
        timer = getattr(self, "benchmark_phase_timer", None)

        fake_grad_norms = []
        fake_records = []
        if fit_fake:
            if timer is not None:
                timer.mark("fake_score_fit")
            for inner_step in range(inner_steps):
                self.optimizers["fake_score"].zero_grad()
                for microbatch_index, entries in enumerate(microbatches):
                    x0, _states, _times, model_kwargs, _advantages = self._collate_entries(
                        entries
                    )
                    for time_index in range(num_times):
                        generator = self._field_generator(
                            global_step=global_step,
                            stage="fake_fit",
                            inner_step=inner_step,
                            microbatch_index=microbatch_index,
                            time_index=time_index,
                        )
                        xt, sigma, _sigma_expanded, timestep, noise = self._sample_field_state(
                            x0, generator=generator
                        )
                        sync = microbatch_index + 1 == count and time_index + 1 == num_times
                        with self._sync_context(sync), create_autocast_context(self.accelerator):
                            fake_prediction = self.forward(
                                "fake_score",
                                xt.to(self.dtype),
                                timestep,
                                requires_grad=True,
                                **model_kwargs,
                            )
                            fake_loss, fake_info = fake_score_loss(fake_prediction, x0, noise)
                            self.accelerator.backward(fake_loss / backwards_per_step)
                        fake_records.append(
                            {
                                "fake_score_loss": fake_loss.detach(),
                                "fake_fit_sigma": sigma.detach().mean(),
                                "fake_fit_timestep": timestep.detach().mean(),
                                **fake_info,
                            }
                        )
                fake_grad_norms.append(self._clip_and_step("fake_score", self.fake_params))

        if timer is not None:
            timer.mark("reward_score_fit_and_ema")
        reward_records = []
        pre_nft_mse = []
        reward_grad_norms = []
        reward_step = int(self.algorithm_state["reward_optimizer_step"])
        for inner_step in range(inner_steps):
            self.optimizers["reward_fake"].zero_grad()
            for microbatch_index, entries in enumerate(microbatches):
                x0, _states, _times, model_kwargs, advantages = self._collate_entries(
                    entries
                )
                for time_index in range(num_times):
                    generator = self._field_generator(
                        global_step=global_step,
                        stage="reward_fit",
                        inner_step=inner_step,
                        microbatch_index=microbatch_index,
                        time_index=time_index,
                    )
                    xt, sigma, sigma_expanded, timestep, _noise = self._sample_field_state(
                        x0, generator=generator
                    )
                    base_prediction = None
                    if self.nft_config.reference_weight:
                        base_prediction = self._frozen_init_fake_score_forward(
                            xt.to(self.dtype), timestep, model_kwargs
                        )
                    old_prediction = self._frozen_reward_fake_ema_forward(
                        xt.to(self.dtype), timestep, model_kwargs
                    )
                    sync = microbatch_index + 1 == count and time_index + 1 == num_times
                    with self._sync_context(sync), create_autocast_context(self.accelerator):
                        reward_prediction = self.forward(
                            "reward_fake",
                            xt.to(self.dtype),
                            timestep,
                            requires_grad=True,
                            **model_kwargs,
                        )
                        delta_v = reward_prediction.float() - old_prediction.float()
                        reward_loss, reward_info = diffusion_nft_loss(
                            forward_prediction=reward_prediction,
                            old_prediction=old_prediction,
                            reference_prediction=base_prediction,
                            xt=xt,
                            x0=x0,
                            sigma_expanded=sigma_expanded,
                            advantages=advantages,
                            config=self.nft_config,
                        )
                        self.accelerator.backward(reward_loss / backwards_per_step)
                    if inner_step == 0:
                        pre_nft_mse.append(
                            torch.nn.functional.mse_loss(
                                reward_prediction.detach().float(),
                                old_prediction.float(),
                            )
                        )
                    reward_records.append(
                        {
                            "reward_fake_loss": reward_loss.detach(),
                            "reward_fit_sigma": sigma.detach().mean(),
                            "reward_fit_timestep": timestep.detach().mean(),
                            "reward_delta_v_rms": delta_v.detach().square().mean().sqrt(),
                            **reward_info,
                        }
                    )
            reward_grad_norms.append(self._clip_and_step("reward_fake", self.reward_params))
            ema_decay = diffusion_nft_old_policy_decay(
                reward_step + 1, int(getattr(self, "reward_fake_ema_decay_type", 1))
            )
            self.reward_fake_ema.step(
                self.reward_params,
                reward_step,
                decay_override=ema_decay,
            )
            reward_step += 1
            self.algorithm_state["reward_optimizer_step"] = reward_step

        if timer is not None:
            timer.mark("field_metrics_and_cleanup")
        reward_grad_norm = sum(float(v) for v in reward_grad_norms) / len(reward_grad_norms)
        fake_grad_norm = (
            sum(float(v) for v in fake_grad_norms) / len(fake_grad_norms)
            if fake_grad_norms
            else 0.0
        )

        metrics = self._mean_scalars(fake_records)
        metrics.update(self._mean_scalars(reward_records))
        metrics["reward_fake_vs_v_old_mse_pre_nft"] = torch.stack(pre_nft_mse).mean()
        metrics["fit_sigma"] = (
            0.5 * (metrics["reward_fit_sigma"] + metrics["fake_fit_sigma"])
            if fit_fake
            else metrics["reward_fit_sigma"]
        )
        raw_reward_optimizer = getattr(
            self.optimizers["reward_fake"], "optimizer", self.optimizers["reward_fake"]
        )
        raw_fake_optimizer = getattr(
            self.optimizers["fake_score"], "optimizer", self.optimizers["fake_score"]
        )
        metrics.update(
            {
                "reward_fake_grad_norm": reward_grad_norm,
                "fake_score_grad_norm": fake_grad_norm,
                "reward_optimizer_step": float(reward_step),
                "reward_fake_ema_decay_current": float(
                    diffusion_nft_old_policy_decay(
                        reward_step, int(getattr(self, "reward_fake_ema_decay_type", 1))
                    )
                ),
                "reward_fake_ema_decay_type": float(
                    getattr(self, "reward_fake_ema_decay_type", 1)
                ),
                "adam_beta1_student": self._live_adam_beta1("student"),
                "adam_beta1_fake_score": self._live_adam_beta1("fake_score"),
                "adam_beta1_reward_fake": self._live_adam_beta1("reward_fake"),
                "reward_fake_learning_rate": float(raw_reward_optimizer.param_groups[0]["lr"]),
                "fake_score_learning_rate": float(raw_fake_optimizer.param_groups[0]["lr"]),
                "reward_fake_updates": float(inner_steps),
                "fake_score_updates": float(inner_steps if fit_fake else 0),
                "reward_fake_backwards": float(backwards_per_step * inner_steps),
                "fake_score_backwards": float(backwards_per_step * inner_steps if fit_fake else 0),
                "fit_backwards": float(
                    (2 if fit_fake else 1) * backwards_per_step * inner_steps
                ),
                "field_train_timesteps": float(num_times),
            }
        )
        return metrics

    # -- student projection --------------------------------------------------

    def _sample_trajectory_indices(self, global_step, num_steps, count):
        if num_steps <= 0:
            raise ValueError("trajectory must contain at least one state")
        if not 1 <= count <= num_steps:
            raise ValueError("trajectory timestep count must be in [1, num_steps]")
        targets = torch.zeros(count, device=self.device, dtype=torch.long)
        is_main = bool(getattr(self.accelerator, "is_main_process", True))
        if is_main:
            generator = torch.Generator(device="cpu").manual_seed(
                int(self.config.seed) + int(global_step) * 65_537
            )
            selected = torch.randperm(num_steps, generator=generator)[:count]
            targets.copy_(selected.to(device=self.device))
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(targets, 0)
        return [int(item) for item in targets.tolist()]

    def _project_student_trajectory_reward(
        self, microbatches, *, global_step, target_indices
    ):
        """One-sided Reward-DMD student projection toward ``reward_fake_ema``."""
        count = len(microbatches)
        num_times = int(self.config.rise.joint_train_timesteps)
        if count <= 0 or len(target_indices) != num_times:
            raise ValueError("student projection requires every configured timestep")
        total_backwards = count * num_times
        self.optimizers["student"].zero_grad()
        records = []
        for microbatch_index, entries in enumerate(microbatches):
            (
                buffer_x0,
                trajectory_states,
                trajectory_timesteps,
                model_kwargs,
                _advantages,
            ) = self._collate_entries(entries)
            batch_size = trajectory_states.shape[0]
            indices = torch.as_tensor(target_indices, device=self.device).expand(
                batch_size, -1
            )
            for time_index in range(num_times):
                target_index = indices[:, time_index]
                student_input = trajectory_states[
                    torch.arange(batch_size, device=self.device), target_index
                ].detach()
                target_timestep = trajectory_timesteps[target_index]
                sigma_in_expanded = (target_timestep.float() / 1000.0).view(
                    target_timestep.shape[0], *([1] * (student_input.ndim - 1))
                )
                sync = microbatch_index + 1 == count and time_index + 1 == num_times
                with self._sync_context(sync), create_autocast_context(self.accelerator):
                    student_velocity = self.forward(
                        "default",
                        student_input.to(self.dtype),
                        target_timestep,
                        requires_grad=True,
                        **model_kwargs,
                    )
                    student_x0 = (
                        student_input.float()
                        - sigma_in_expanded.float() * student_velocity.float()
                    )
                    xt_dmd, sigma_dmd, sigma_dmd_expanded, timestep_dmd, _noise = (
                        self._sample_field_state(
                            student_x0.detach(),
                            generator=self._field_generator(
                                global_step=global_step,
                                stage="student_reward",
                                microbatch_index=microbatch_index,
                                time_index=time_index,
                            ),
                        )
                    )
                    fake_prediction = self._frozen_adapter_forward(
                        "fake_score",
                        xt_dmd.to(self.dtype),
                        timestep_dmd,
                        model_kwargs,
                    )
                    reward_teacher_prediction = self._frozen_reward_fake_ema_forward(
                        xt_dmd.to(self.dtype), timestep_dmd, model_kwargs
                    )
                    self._activate("default", trainable=True)
                    reward_loss, reward_info = dmd_loss(
                        student_x0=student_x0,
                        xt=xt_dmd,
                        sigma=sigma_dmd_expanded,
                        teacher_prediction=reward_teacher_prediction,
                        fake_prediction=fake_prediction,
                        norm_clip_min=self.config.dmd.norm_clip_min,
                    )
                    reward_weight = float(self.config.rise.reward_field_strength)
                    generation_loss = reward_weight * reward_loss
                    dmd_info = {
                        "reward_dmd_loss": reward_loss.detach(),
                        "reward_dmd_weight": torch.as_tensor(
                            reward_weight,
                            device=student_x0.device,
                            dtype=torch.float32,
                        ),
                        "reward_dm_effect_norm": reward_info["dm_effect_norm"],
                        "reward_raw_effect_norm": reward_info["x0_real_x0_fake_norm"],
                        "reward_teacher_vs_fake_mse": torch.nn.functional.mse_loss(
                            reward_teacher_prediction.detach().float(),
                            fake_prediction.detach().float(),
                        ),
                        "reward_teacher_norm": reward_teacher_prediction.detach().float().square().mean().sqrt(),
                        "fake_score_norm": fake_prediction.detach().float().square().mean().sqrt(),
                        "reward_teacher_fake_cosine": torch.nn.functional.cosine_similarity(
                            reward_teacher_prediction.detach().float().flatten(1),
                            fake_prediction.detach().float().flatten(1),
                            dim=1,
                        ).mean(),
                    }
                    self.accelerator.backward(generation_loss / total_backwards)
                rollout_gap = student_x0.detach().float() - buffer_x0.detach().float()
                records.append(
                    {
                        "generator_loss": generation_loss.detach(),
                        "student_x0_mean": student_x0.detach().float().mean(),
                        "student_x0_var": student_x0.detach().float().var(),
                        "student_x0_to_rollout_l1": rollout_gap.abs().mean(),
                        **dmd_info,
                    }
                )

        student_grad_norm = self._clip_and_step("student", self.student_params)
        metrics = self._mean_scalars(records)
        metrics["student_grad_norm"] = student_grad_norm
        metrics["student_updated"] = 1.0
        metrics["student_updates"] = 1.0
        metrics["student_backwards"] = float(total_backwards)
        metrics["student_target_timesteps"] = float(num_times)
        metrics["dmd_train_timesteps"] = float(num_times)
        return metrics

    def _step_alternating_reward_dmd(self, groups, global_step, dmd_groups):
        """1:3 alternating RISE-DMD outer step:
        1 reward_fake update (DiffusionNFT + frozen_init_fake_score anchor) on the
        full on-policy rollout buffer, followed by ``alternating_dmd_rounds`` (3)
        fresh mixed-prompt online DMD rounds (each updating student & fake_score).
        """
        from rise_dmd.losses import should_update_student
        from rise_dmd.pipeline.scheduler import set_scheduler_timesteps

        expected = int(self.config.rise.buffer_groups)
        if len(groups) != expected:
            raise ValueError(f"RISE requires exactly {expected} groups per outer step")
        rounds = int(self.config.rise.alternating_dmd_rounds)
        ratio = int(self.config.train.student_update_ratio)
        if rounds <= 0 or ratio <= 0 or rounds % ratio:
            raise ValueError("alternating RISE requires positive alternating_dmd_rounds divisible by student_update_ratio")
        if dmd_groups is None or len(dmd_groups) != rounds:
            raise ValueError(f"alternating RISE requires {rounds} fresh mixed-prompt batches")
        dmd_batch = (
            int(getattr(self.config.rise, "alternating_dmd_batch_size_per_device", 0))
            or int(self.config.rise.train_batch_size_per_device)
        )
        if any(len(prompts) != dmd_batch for prompts, _ in dmd_groups):
            raise ValueError(f"each alternating DMD batch must contain {dmd_batch} prompts")
        if int(self.algorithm_state["reward_optimizer_step"]) != int(global_step):
            raise RuntimeError("reward counter must match completed alternating globals")

        self.algorithm_state.update(
            alternating_cycle_complete=False,
            alternating_dmd_subround=0,
            alternating_dmd_rounds_per_global=rounds,
            alternating_student_update_ratio=ratio,
        )
        timer = (
            BenchmarkPhases(self.device)
            if getattr(self, "benchmark_phase_timing", False)
            else None
        )
        self.benchmark_phase_timer = timer
        if timer is not None:
            timer.mark("rollout_generation")
        self.runtime_phase = "alternating_reward_rollout"
        self._collect_rollout_buffer(groups)
        if timer is not None:
            timer.mark("decode_and_reward_scoring")
        self.runtime_phase = "alternating_reward_scoring"
        local_reward_means = self._score_rollout_buffer()
        reward_stats = self._finalize_buffer_advantages()
        microbatches = self._make_microbatches(global_step)

        # Pre-encode fresh DMD mixed prompts before optional text-encoder offload.
        conditions = [self.encode_prompts(prompts) for prompts, _ in dmd_groups]
        transfer_metrics = {}
        offload_text = bool(getattr(self.config.rise, "text_encoder_offload", False))
        if offload_text:
            if timer is not None:
                timer.mark("text_encoder_offload")
            self.runtime_phase = "text_encoder_offload"
            moved = self.move_text_encoders("cpu")
            transfer_metrics.update(
                {
                    "text_encoder_offload_seconds": moved["seconds"],
                    "text_encoder_allocated_before_offload": moved["allocated_before"],
                    "text_encoder_allocated_after_offload": moved["allocated_after"],
                }
            )

        self.runtime_phase = "alternating_reward_fit"
        fit_metrics = self._fit_reward_and_fake(
            microbatches, global_step=global_step, fit_fake=False
        )
        self.reward_buffer.clear()
        del microbatches

        if timer is not None:
            timer.mark("alternating_dmd_rounds")
        records = []
        student_norms = []
        fake_norms = []
        for subround, kwargs in enumerate(conditions):
            self.algorithm_state["alternating_dmd_subround"] = subround + 1
            self.runtime_phase = f"alternating_dmd_{subround + 1}"
            update_student = should_update_student(subround + 1, ratio)
            self._zero_grad()
            set_scheduler_timesteps(
                self.pipeline.scheduler, int(self.config.sample.num_steps), self.device
            )
            times = self.pipeline.scheduler.timesteps.clone()
            target = self.sample_target_index(len(times))
            initial = self.prepare_latents(dmd_batch)
            with create_autocast_context(self.accelerator):
                rollout = self.student_rollout(initial, times, kwargs, target)
                if update_student:
                    xt, _sigma, expanded, timestep, _ = self._sample_field_state(
                        rollout.x0.detach(),
                        generator=self._field_generator(
                            global_step=global_step,
                            stage="student_reward",
                            inner_step=subround,
                        ),
                    )
                    fake_target = self._frozen_adapter_forward(
                        "fake_score", xt.to(self.dtype), timestep, kwargs
                    )
                    teacher = self._frozen_reward_fake_ema_forward(
                        xt.to(self.dtype), timestep, kwargs
                    )
            info = {}
            loss = None
            prediction = rollout.x0
            if update_student:
                with self._sync_context(True), create_autocast_context(self.accelerator):
                    prediction = self.student_x0_forward(rollout, kwargs)
                    loss, info = dmd_loss(
                        student_x0=prediction,
                        xt=xt,
                        sigma=expanded,
                        teacher_prediction=teacher,
                        fake_prediction=fake_target,
                        norm_clip_min=self.config.dmd.norm_clip_min,
                    )
                    loss = float(self.config.rise.reward_field_strength) * loss
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("nonfinite alternating student loss")
                    self.accelerator.backward(loss)
            _fake_xt, fake_sigma, _expanded, _time, fake_noise = self._sample_field_state(
                rollout.x0.detach(),
                generator=self._field_generator(
                    global_step=global_step, stage="fake_fit", inner_step=subround
                ),
            )
            fake = self.fake_score_update(
                rollout.x0,
                kwargs,
                loss_scale=1.0,
                sync=True,
                sigma=fake_sigma,
                noise=fake_noise,
            )
            if not bool(torch.isfinite(fake["loss"])):
                raise FloatingPointError("nonfinite alternating fake loss")
            if update_student:
                student_norms.append(self._clip_and_step("student", self.student_params))
            fake_norms.append(self._clip_and_step("fake_score", self.fake_params))
            self.algorithm_state["alternating_completed_dmd_rounds"] += 1
            records.append(
                {
                    "generator_loss": loss.detach() if loss is not None else None,
                    "fake_score_loss": fake["loss"].detach(),
                    "student_x0_mean": prediction.detach().float().mean(),
                    "student_x0_var": prediction.detach().float().var(),
                    **info,
                }
            )

        self._update_student_ema(global_step)
        if offload_text:
            if timer is not None:
                timer.mark("text_encoder_restore")
            self.runtime_phase = "text_encoder_restore"
            moved = self.move_text_encoders(self.device)
            transfer_metrics.update(
                {
                    "text_encoder_restore_seconds": moved["seconds"],
                    "text_encoder_allocated_after_restore": moved["allocated_after"],
                    "text_encoder_gpu_restored": 1.0,
                }
            )
        if timer is not None:
            timer.finish()
        self.algorithm_state["alternating_completed_globals"] += 1
        self.algorithm_state["alternating_cycle_complete"] = True
        self.algorithm_state["alternating_dmd_subround"] = 0
        self.runtime_phase = "complete"

        dmd_metrics = self._mean_scalars(records)
        student_updates = float(len(student_norms))
        return {
            "phase": "alternating_reward_dmd_outer_step",
            "buffer_groups": float(expected),
            "buffer_local_samples": float(
                expected * int(self.config.sample.per_device_batch_size)
            ),
            "reward": torch.stack(local_reward_means).mean().detach(),
            **reward_stats,
            **fit_metrics,
            **dmd_metrics,
            "student_grad_norm": (
                sum(student_norms) / len(student_norms) if student_norms else 0.0
            ),
            "fake_score_grad_norm": sum(fake_norms) / len(fake_norms),
            "student_updated": 1.0 if student_norms else 0.0,
            "student_updates": student_updates,
            "student_backwards": student_updates,
            "fake_score_updates": float(rounds),
            "fake_score_backwards": float(rounds),
            "dmd_training_samples": float(
                rounds * dmd_batch * int(self.accelerator.num_processes)
            ),
            "alternating_completed_globals": float(
                self.algorithm_state["alternating_completed_globals"]
            ),
            "alternating_completed_dmd_rounds": float(
                self.algorithm_state["alternating_completed_dmd_rounds"]
            ),
            **transfer_metrics,
            **(
                {"phase_seconds_" + k: v["seconds"] for k, v in timer.rows.items()}
                if timer is not None
                else {}
            ),
        }

    # -- complete outer step -------------------------------------------------

    def step(self, groups, global_step, *, dmd_groups=None):
        if str(self.config.rise.mode) == "alternating_reward_dmd":
            return self._step_alternating_reward_dmd(groups, global_step, dmd_groups)
        expected = int(self.config.rise.buffer_groups)
        if len(groups) != expected:
            raise ValueError(f"RISE requires exactly {expected} groups per outer step")
        timer = (
            BenchmarkPhases(self.device)
            if getattr(self, "benchmark_phase_timing", False)
            else None
        )
        self.benchmark_phase_timer = timer
        if timer is not None:
            timer.mark("rollout_generation")
        self._collect_rollout_buffer(groups)
        if timer is not None:
            timer.mark("decode_and_reward_scoring")
        local_reward_means = self._score_rollout_buffer()
        reward_stats = self._finalize_buffer_advantages()
        if timer is not None:
            timer.mark("buffer_preparation")
        microbatches = self._make_microbatches(global_step)

        transfer_metrics = {}
        offload_text = bool(getattr(self.config.rise, "text_encoder_offload", False))
        if offload_text:
            if timer is not None:
                timer.mark("text_encoder_offload")
            self.runtime_phase = "text_encoder_offload"
            self.text_encoder_transfer_metrics = transfer_metrics
            moved = self.move_text_encoders("cpu")
            transfer_metrics.update(
                {
                    "text_encoder_offload_seconds": moved["seconds"],
                    "text_encoder_allocated_before_offload": moved["allocated_before"],
                    "text_encoder_allocated_after_offload": moved["allocated_after"],
                }
            )
            self.runtime_phase = "field_fit"

        fit_metrics = self._fit_reward_and_fake(microbatches, global_step=global_step)
        first = self.reward_buffer[0]
        if timer is not None:
            timer.mark("student_projection")
        target_indices = self._sample_trajectory_indices(
            global_step,
            int(first.trajectory_timesteps.numel()),
            int(self.config.rise.joint_train_timesteps),
        )
        if offload_text:
            self.runtime_phase = "student_projection"
        student_metrics = self._project_student_trajectory_reward(
            microbatches,
            global_step=global_step,
            target_indices=target_indices,
        )
        if timer is not None:
            timer.mark("student_ema_and_cleanup")
        self._update_student_ema(global_step)
        self.reward_buffer.clear()

        if offload_text:
            if timer is not None:
                timer.mark("text_encoder_restore")
            self.runtime_phase = "text_encoder_restore"
            moved = self.move_text_encoders(self.device)
            transfer_metrics.update(
                {
                    "text_encoder_restore_seconds": moved["seconds"],
                    "text_encoder_allocated_after_restore": moved["allocated_after"],
                    "text_encoder_gpu_restored": 1.0,
                }
            )
            self.runtime_phase = "complete"
        if timer is not None:
            timer.finish()

        return {
            "phase": "joint_trajectory_reward_outer_step",
            "buffer_groups": float(expected),
            "buffer_local_samples": float(
                expected * int(self.config.sample.per_device_batch_size)
            ),
            "reward": torch.stack(local_reward_means).mean().detach(),
            **reward_stats,
            **fit_metrics,
            **student_metrics,
            **transfer_metrics,
            **(
                {"phase_seconds_" + k: v["seconds"] for k, v in timer.rows.items()}
                if timer is not None
                else {}
            ),
        }
