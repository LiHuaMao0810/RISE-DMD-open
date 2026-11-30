#!/usr/bin/env python3
"""Runtime shell for RISE-DMD training. Method logic lives in ``rise_dmd.training``."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from torch.utils.data import DataLoader

from config.yaml_config import get_config
from rise_dmd.data.datasets import DATASET_REGISTRY, DistributedKRepeatSampler
from rise_dmd.pipeline.scheduler import scheduler_metadata
from rise_dmd.checkpoint import (
    capture_rng_state,
    load_runtime_state,
    restore_rng_state,
)
from rise_dmd.methods import create_method
from rise_dmd.utils.benchmark import (
    benchmark_complete, rank_measurements, summarize_benchmark,
    global_rollout_samples, benchmark_prompt_record,
    validate_benchmark_options,
)
from rise_dmd.utils.compute_cost import ComputeCost


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=0)
    parser.add_argument("--benchmark-warmup-steps", type=int, default=0)
    parser.add_argument("--benchmark-save-final-checkpoint", action="store_true")
    parser.add_argument("--benchmark-rollout-only", action="store_true")
    return parser.parse_args()


def finish_training(accelerator, *, benchmark=False, run_dir=None, record_compute=False):
    """Release unused cache only after short-run timing, before NCCL shutdown.

    NCCL finalization can initialize a CUDA context on another device. Keeping
    the training allocator's inactive reserve until then can exhaust GPU 0.
    This never runs inside a measured step, or on the default training path.
    """
    if not (benchmark or record_compute):
        return accelerator.end_training()
    record = {"phase": "distributed_teardown", "completed": False}
    started = time.perf_counter()
    rank = accelerator.process_index
    try:
        if accelerator.device.type == "cuda":
            accelerator.wait_for_everyone()
            torch.cuda.synchronize(accelerator.device)
            record["allocated_before"] = torch.cuda.memory_allocated(accelerator.device)
            record["reserved_before"] = torch.cuda.memory_reserved(accelerator.device)
            torch.cuda.empty_cache()
            record["allocated_after"] = torch.cuda.memory_allocated(accelerator.device)
            record["reserved_after"] = torch.cuda.memory_reserved(accelerator.device)
            accelerator.wait_for_everyone()
        result = accelerator.end_training()
        record["completed"] = True
        return result
    except Exception as error:
        record["error"] = str(error)
        raise
    finally:
        record["seconds"] = time.perf_counter() - started
        if run_dir is not None:
            try:
                prefix = "benchmark_teardown" if benchmark else "teardown"
                (run_dir / f"{prefix}.rank-{rank:02d}.json").write_text(
                    json.dumps(record, indent=2) + "\n"
                )
            except Exception:
                pass  # Teardown telemetry must not mask the original exception.


def to_uint8(images):
    return (images.detach().float().clamp(0, 1) * 255).round().to(torch.uint8)


def validation_seed(base_seed, global_step, rank, world_size):
    return int(base_seed) + int(global_step) * int(world_size) + int(rank)


def save_preview(path, images, prompt, seeds):
    from PIL import Image

    path.mkdir(parents=True, exist_ok=True)
    pil_images = []
    for rank, (image, seed) in enumerate(zip(to_uint8(images).cpu(), seeds)):
        pil_image = Image.fromarray(image.permute(1, 2, 0).numpy())
        pil_image.save(path / f"rank-{rank:02d}_seed-{seed}.png")
        pil_images.append(pil_image)

    columns = min(4, len(pil_images))
    rows = (len(pil_images) + columns - 1) // columns
    width, height = pil_images[0].size
    grid = Image.new("RGB", (columns * width, rows * height))
    for index, image in enumerate(pil_images):
        grid.paste(image, ((index % columns) * width, (index // columns) * height))
    grid.save(path / "grid.png")
    (path / "prompt.txt").write_text(prompt, encoding="utf-8")
    (path / "seeds.json").write_text(json.dumps(list(seeds)) + "\n", encoding="utf-8")


def jsonable(metrics):
    record = {}
    for key, value in metrics.items():
        if value is None:
            record[key] = None
        elif torch.is_tensor(value):
            record[key] = float(value.detach().float().mean().cpu())
        elif isinstance(value, (float, int)):
            record[key] = float(value)
        else:
            record[key] = value
    return record


# These are the per-step fields needed to monitor a formal RISE run. Training
# no longer executes extra-forward direction or prompt-gradient diagnostics.
RISE_COMPACT_METRIC_KEYS = frozenset({
    "text_encoder_offload_seconds", "text_encoder_restore_seconds",
    "text_encoder_allocated_before_offload", "text_encoder_allocated_after_offload",
    "text_encoder_allocated_after_restore", "text_encoder_gpu_restored",
    "reward_scorer_offload_seconds", "reward_scorer_restore_seconds",
    "reward_scorer_allocated_before_offload", "reward_scorer_allocated_after_offload",
    "reward_scorer_allocated_after_restore", "reward_scorer_gpu_restored",
    "phase",
    "sparse_completed_globals", "sparse_completed_rollouts", "rollout_rounds", "scored_rollout_samples", "reward_observed_subround",
    "alternating_completed_globals", "alternating_completed_dmd_rounds",
    "reward_rollout_samples", "dmd_training_samples",
    "buffer_groups",
    "buffer_local_samples",
    "reward",
    "reward_mean",
    "reward_global_std",
    "reward_group_std_mean",
    "reward_global_group_size",
    "reward_prompt_group_count",
    "advantage_mean",
    "advantage_std",
    "reward_advantage_normalizer_mean",
    "reward_advantage_normalization_group",
    "nft_advantage_clip_fraction",
    "nft_advantage_abs_mean",
    "nft_preference_strength",
    "prompt_reward_informative_fraction",
    "fake_score_loss",
    "reward_fake_loss",
    "policy_loss",
    "reference_loss",
    "online_reference_mse",
    "online_old_mse",
    "reward_fake_vs_v_old_mse_pre_nft",
    "reward_fake_vs_fake_score_mse_pre_nft",
    "reward_field_loss",
    "reward_weight_mode",
    "reward_weighted_fm_loss",
    "reward_weight_mean",
    "reward_weight_raw_mean",
    "reward_weight_min",
    "reward_weight_max",
    "reward_weight_effective_sample_fraction",
    "reward_weighted_prediction_error",
    "reward_delta_v_rms",
    "reward_dmd_loss",
    "reward_dmd_weight",
    "reward_dm_effect_norm",
    "reward_raw_effect_norm",
    "reward_teacher_vs_fake_mse",
    "reward_teacher_norm",
    "fake_score_norm",
    "reward_teacher_fake_cosine",
    "student_grad_norm",
    "fake_score_grad_norm",
    "reward_fake_grad_norm",
    "student_x0_mean",
    "student_x0_var",
    "generator_loss",
    "reward_optimizer_step",
    "reward_fake_ema_decay_current",
    "reward_fake_ema_decay_type",
    "nft_old_source_reward_fake_ema",
    "nft_old_source_fake_score",
    "reward_fake_learning_rate",
    "fake_score_learning_rate",
    "reward_fake_updates",
    "fake_score_updates",
    "reward_fake_backwards",
    "fake_score_backwards",
    "fit_backwards",
    "field_train_timesteps",
    "fake_field_train_timesteps",
    "reward_field_train_timesteps",
    "student_updated",
    "student_updates",
    "student_backwards",
    "student_target_timesteps",
    "dmd_train_timesteps",
})


def select_logged_metrics(metrics, *, method, profile):
    """Select the JSONL metric surface without changing training metrics."""
    if method != "rise_dmd" or str(profile) == "full":
        return dict(metrics)
    if str(profile) != "compact":
        raise ValueError("metrics profile must be compact or full")
    return {
        key: value
        for key, value in metrics.items()
        if key in RISE_COMPACT_METRIC_KEYS
        or key.startswith(("subround_", "phase_seconds_"))
        or (key.startswith("reward_component_") and key.endswith(("_mean", "_global_std")))
    }


def training_progress_line(step, record, rollout_samples):
    """Format the global raw rollout reward reported by RISE methods."""
    if "reward_mean" not in record:
        return None
    return (
        f"step={int(step)} reward_mean={float(record['reward_mean']):.6f} "
        f"rollout_samples={int(rollout_samples)}"
    )


def capture_runtime_state(prompt_sampler, accelerator):
    """Gather per-rank RNG and prompt-sampler state for a checkpoint."""
    local_state = {
        "rng": capture_rng_state(),
        "sampler": prompt_sampler.state_dict(),
    }
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        gathered = [None] * accelerator.num_processes
        torch.distributed.all_gather_object(gathered, local_state)
    else:
        gathered = [local_state]
    return {"version": 1, "per_rank": gathered}


def restore_runtime_state(runtime_state, prompt_sampler, accelerator):
    """Restore this rank's RNG and prompt-sampler stream from a checkpoint."""
    if not isinstance(runtime_state, dict) or int(runtime_state.get("version", -1)) != 1:
        raise ValueError("unsupported runtime checkpoint state")
    per_rank = runtime_state.get("per_rank")
    if not isinstance(per_rank, list) or len(per_rank) != accelerator.num_processes:
        raise ValueError("runtime checkpoint has the wrong number of ranks")
    local_state = per_rank[accelerator.process_index]
    restore_rng_state(local_state["rng"])
    prompt_sampler.load_state_dict(local_state["sampler"])

def restore_required_runtime_state(path, prompt_sampler, accelerator):
    """Restore sampler/RNG state for a strict ``initialize_from`` warm start."""
    runtime_state = load_runtime_state(path)
    if runtime_state is None:
        raise RuntimeError(
            "initialize_from checkpoint has no sampler/RNG state; "
            "a continuous warm start requires a resumable checkpoint"
        )
    restore_runtime_state(runtime_state, prompt_sampler, accelerator)


def apply_initialize_runtime_policy(
    path,
    prompt_sampler,
    accelerator,
    *,
    policy,
    seed,
):
    """Apply an explicit same- or cross-dataset warm-start runtime policy."""
    if policy == "restore":
        restore_required_runtime_state(path, prompt_sampler, accelerator)
    elif policy == "reset":
        # Model/optimizer loading may consume RNG. Reseed afterwards so a
        # cross-dataset warm start begins from a reproducible fresh stream.
        set_seed(int(seed) + int(accelerator.process_index))
    else:
        raise ValueError(
            "initialize runtime policy must be restore or reset"
        )
    return prompt_sampler.state_dict()


def apply_resume_runtime_policy(
    path,
    prompt_sampler,
    accelerator,
    *,
    policy,
    seed,
):
    """Restore a same-dataset stream or reset it for a staged dataset switch.

    This policy applies only to process-local RNG and the prompt sampler.  The
    method checkpoint has already restored model, optimizer, scheduler, EMA,
    and algorithm state before this function is called.
    """
    if policy == "restore":
        runtime_state = load_runtime_state(path)
        if runtime_state is None:
            return None
        restore_runtime_state(runtime_state, prompt_sampler, accelerator)
    elif policy == "reset":
        set_seed(int(seed) + int(accelerator.process_index))
    else:
        raise ValueError("resume runtime policy must be restore or reset")
    return prompt_sampler.state_dict()



def validate(method, groups, global_step, run_dir, accelerator, config):
    if config.sample.fixed_preview_manifest:
        from rise_dmd.utils.fixed_preview import fixed_preview
        return fixed_preview(method, accelerator, config, run_dir, global_step)
    prompts, metadata = groups[0]
    local_prompt = prompts[0]
    local_metadata = metadata[0]
    gathered_prompts = [None] * accelerator.num_processes
    if torch.distributed.is_initialized():
        torch.distributed.all_gather_object(gathered_prompts, local_prompt)
    else:
        gathered_prompts[0] = local_prompt
    if len(set(gathered_prompts)) != 1:
        raise RuntimeError("validation expects the same prompt on every rank")
    seed = validation_seed(
        config.seed, global_step, accelerator.process_index, accelerator.num_processes
    )
    seeds = [
        validation_seed(config.seed, global_step, rank, accelerator.num_processes)
        for rank in range(accelerator.num_processes)
    ]
    for nfe in config.sample.validation_nfe:
        local_images = method.sample(([local_prompt], [local_metadata]), nfe, seed=seed)
        images = accelerator.gather(local_images)
        if accelerator.is_main_process:
            save_preview(
                run_dir / "samples" / f"step-{global_step:06d}" / f"{nfe}nfe",
                images, local_prompt, seeds,
            )
    accelerator.wait_for_everyone()


def benchmark_optimizer_state(method):
    """Small per-rank actual optimizer/scheduler evidence, outside step timing."""
    optimizers = {}
    for name, optimizer in getattr(method, "optimizers", {}).items():
        optimizers[name] = sorted({int(value["step"]) for value in optimizer.state.values()
                                   if "step" in value})
    return {"algorithm_state": jsonable(getattr(method, "algorithm_state", {})),
            "optimizer_steps": optimizers,
            "scheduler_last_epoch": {name: scheduler.state_dict().get("last_epoch")
                for name, scheduler in getattr(method, "schedulers", {}).items()}}


def main():
    loading_started = time.perf_counter()
    args = parse_args()
    validate_benchmark_options(args.benchmark_warmup_steps, args.benchmark_steps)
    if getattr(args, "benchmark_save_final_checkpoint", False) and not args.benchmark_steps:
        raise ValueError("benchmark final checkpoint requires benchmark steps")
    config = get_config(args.config)
    minimal_logging = getattr(config.train, "logging_profile", "standard") == "minimal"
    record_compute = bool(getattr(config.train, "record_compute_cost", False))
    if record_compute and args.benchmark_steps:
        raise ValueError("compute-cost accounting cannot use short-run benchmark mode")
    rollout_only = bool(getattr(args, "benchmark_rollout_only", False))
    if rollout_only and (config.method != "rise_dmd" or args.benchmark_steps != 1
                         or args.benchmark_warmup_steps != 0
                         or getattr(args, "benchmark_save_final_checkpoint", False)):
        raise ValueError("rollout-only probe requires RISE, zero warmup, one probe and no save")
    if args.dry_run:
        print(yaml.safe_dump(config.to_dict(), sort_keys=False))
        return

    run_dir = Path(config.output_dir).expanduser() / config.run_name
    if config.train.refuse_nonempty_output and not config.resume_from and run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"formal run refuses non-empty output: {run_dir}")
    if args.benchmark_steps and run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"benchmark refuses non-empty output: {run_dir}")
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=1,
        project_config=ProjectConfiguration(
            project_dir=str(run_dir), logging_dir=str(run_dir / "tensorboard")
        ),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if accelerator.num_processes != int(config.expected_world_size):
        raise ValueError(
            f"world_size mismatch: expected={config.expected_world_size}, "
            f"actual={accelerator.num_processes}"
        )
    set_seed(int(config.seed) + accelerator.process_index)
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cost = None
    if record_compute:
        cost = ComputeCost(
            run_dir / f"compute.rank-{accelerator.process_index:02d}.json",
            rank=accelerator.process_index, world_size=accelerator.num_processes,
            started=loading_started,
            synchronize=lambda: torch.cuda.synchronize(accelerator.device)
            if accelerator.device.type == "cuda" else None,
        )
        cost.write()

    method = create_method(config, accelerator, run_dir)
    method.setup()
    method.benchmark_phase_timing = bool(args.benchmark_steps)
    if cost is not None:
        backbone = method._unwrapped()
        cost.metadata = {
            "attention_processors": sorted({type(v).__name__ for v in backbone.attn_processors.values()}),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "mixed_precision": config.mixed_precision,
            "rollout_samples_per_round": global_rollout_samples(config, accelerator.num_processes),
        }

    prompt_type = config.data.prompt_type
    dataset_cls = DATASET_REGISTRY[prompt_type]
    prompt_dataset = dataset_cls(
        config.data.prompt_dataset, "train", max_samples=config.data.max_samples
    )
    prompt_sampler = DistributedKRepeatSampler(
        prompt_dataset, config.sample.per_device_batch_size,
        config.sample.group_size, accelerator.num_processes,
        accelerator.process_index, config.seed,
    )
    prompt_loader = DataLoader(
        prompt_dataset, batch_sampler=prompt_sampler, num_workers=0,
        collate_fn=prompt_dataset.collate_fn,
    )
    global_step = 0
    if config.resume_from:
        global_step = method.load_checkpoint(config.resume_from)
        runtime_policy = str(config.resume_runtime_state)
        sampler_state = apply_resume_runtime_policy(
            config.resume_from,
            prompt_sampler,
            accelerator,
            policy=runtime_policy,
            seed=config.seed,
        )
        if sampler_state is None:
            if accelerator.is_main_process:
                print(
                    "warning: checkpoint has no sampler/RNG state; "
                    "resume is not bitwise-continuous",
                    flush=True,
                )
        elif accelerator.is_main_process:
            print(
                f"resume_from runtime state {runtime_policy}: "
                f"checkpoint={config.resume_from} global_step={global_step} "
                f"sampler_pointer={sampler_state['pointer']}",
                flush=True,
            )
    elif config.initialize_from:
        if not hasattr(method, "initialize_from_checkpoint"):
            raise ValueError(f"{config.method} does not support initialize_from")
        global_step = method.initialize_from_checkpoint(config.initialize_from)
        runtime_policy = str(config.initialize_runtime_state)
        sampler_state = apply_initialize_runtime_policy(
            config.initialize_from,
            prompt_sampler,
            accelerator,
            policy=runtime_policy,
            seed=config.seed,
        )
        if accelerator.is_main_process:
            print(
                f"initialize_from runtime state {runtime_policy}: "
                f"checkpoint={config.initialize_from} global_step={global_step} "
                f"sampler_pointer={sampler_state['pointer']}",
                flush=True,
            )

    if accelerator.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        resolved = config.to_dict()
        resolved["runtime_scheduler"] = scheduler_metadata(method.pipeline.scheduler)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
        )
    accelerator.wait_for_everyone()

    if (config.method == "rise_dmd" and config.data.prompt_type == "general_ocr"
            and getattr(config.rise, "mode", "") in {"alternating_reward_dmd", "joint_buffer_sparse_reward", "joint_buffer_nft_dmd"}):
        snapshot = {"policy": config.initialize_runtime_state,
                    "seed": int(config.seed) + int(accelerator.process_index),
                    "sampler_pointer": prompt_sampler.state_dict()["pointer"],
                    "dataset_size": len(prompt_dataset), "global_step": global_step}
        (run_dir / f"initial-runtime.rank-{accelerator.process_index:02d}.json").write_text(json.dumps(snapshot, indent=2))

    if config.sample.preview_initial:
        if not config.sample.fixed_preview_manifest:
            raise ValueError("initial previews require a fixed manifest")
        if cost is not None:
            cost.transition("initial_preview")
        validate(method, None, global_step, run_dir, accelerator, config)

    # DataLoader draws a CPU base seed when creating an iterator (even with
    # zero workers). The uninterrupted iterator already consumed this draw.
    if config.resume_from and config.resume_runtime_state == "restore":
        with torch.random.fork_rng(devices=[]):
            prompt_iter = iter(prompt_loader)
    else:
        prompt_iter = iter(prompt_loader)
    if cost is not None:
        cost.transition("training")

    groups_per_step = int(config.train.groups_per_step)
    alternating = (config.method == "rise_dmd" and getattr(config.rise, "mode", "joint_buffer_nft_dmd") == "alternating_reward_dmd")
    benchmark_rows = []
    benchmark_iterations = 0
    loading_seconds = time.perf_counter() - loading_started
    benchmark_backend = {}
    if args.benchmark_steps:
        backbone = getattr(method, "_unwrapped", lambda: None)()
        benchmark_backend = {
            "attention_processors": sorted({
                type(value).__name__
                for value in getattr(backbone, "attn_processors", {}).values()
            }),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "mixed_precision": config.mixed_precision,
        }
        # Keep runtime evidence even if the first probe fails before a summary.
        (run_dir / f"benchmark_metadata.rank-{accelerator.process_index:02d}.json").write_text(
            json.dumps({"loading_seconds": loading_seconds, **benchmark_backend}, indent=2) + "\n"
        )
    while global_step < int(config.train.max_steps):
        if benchmark_complete(
            benchmark_iterations, args.benchmark_warmup_steps, args.benchmark_steps
        ):
            break
        health_started = None
        if config.train.record_step_health:
            accelerator.wait_for_everyone()
            torch.cuda.synchronize(accelerator.device)
            torch.cuda.reset_peak_memory_stats(accelerator.device)
            health_started = time.perf_counter()
        if args.benchmark_steps:
            accelerator.wait_for_everyone()
            torch.cuda.synchronize(accelerator.device)
            torch.cuda.reset_peak_memory_stats(accelerator.device)
            if accelerator.is_main_process:
                print(f"benchmark_begin iteration={benchmark_iterations + 1}", flush=True)
            step_started = time.perf_counter()
        groups = []
        sparse_rounds = (int(config.rise.rollouts_per_reward_update)
                         if getattr(getattr(config, "rise", None), "mode", "") == "joint_buffer_sparse_reward" else 1)
        for group_offset in range(groups_per_step * sparse_rounds):
            if not alternating:
                prompt_sampler.set_epoch(
                    global_step * groups_per_step * sparse_rounds + group_offset
                )
            groups.append(next(prompt_iter))

        alternating = (config.method == "rise_dmd" and getattr(config.rise, "mode", "joint_buffer_nft_dmd") == "alternating_reward_dmd")
        dmd_groups = None
        if alternating:
            dmd_groups = []
            for _ in range(int(config.rise.alternating_dmd_rounds)):
                indices = prompt_sampler.draw_mixed_batch(int(config.rise.train_batch_size_per_device))
                dmd_groups.append(prompt_dataset.collate_fn([prompt_dataset[i] for i in indices]))

        try:
            metrics = (method.rollout_probe(groups, global_step) if rollout_only
                       else method.step(groups, global_step, dmd_groups=dmd_groups) if alternating
                       else method.step(groups, global_step))
            if config.train.record_step_health or minimal_logging or record_compute:
                for name, value in metrics.items():
                    if torch.is_tensor(value):
                        finite = bool(torch.isfinite(value).all())
                    elif isinstance(value, (int, float)):
                        finite = math.isfinite(value)
                    else:
                        continue
                    if not finite:
                        raise FloatingPointError(f"nonfinite training metric: {name}")
        except Exception as error:
            if cost is not None:
                try:
                    (run_dir / f"failure.rank-{accelerator.process_index:02d}.json").write_text(
                        json.dumps({"failed_round": global_step + 1, "last_complete_round": global_step,
                                    "phase": cost.phase, "error": str(error),
                                    "method_phase": getattr(method, "runtime_phase", None),
                                    "algorithm_state": method.algorithm_state,
                                    "traceback": traceback.format_exc()}, indent=2) + "\n")
                except Exception:
                    pass
                cost.abandon()
            if args.benchmark_steps:
                try:
                    phase_timer = getattr(method, "benchmark_phase_timer", None)
                    (run_dir / f"benchmark_failure.rank-{accelerator.process_index:02d}.json").write_text(
                        json.dumps({
                            "step": global_step, "phase": (
                                phase_timer.current_name if phase_timer is not None else
                                getattr(method, "runtime_phase", "method.step")),
                            "error": str(error),
                            "subphase": getattr(method, "runtime_phase", None),
                            "generated_groups": getattr(method, "generated_group_count", 0),
                            "scored_groups": getattr(method, "scored_group_count", 0),
                            "decoded_local_samples": getattr(method, "decoded_sample_count", 0),
                            "vae_decode_batches": getattr(method, "decoded_batch_count", 0),
                            "transfer": getattr(method, "text_encoder_transfer_metrics", {}),
                            "reward_transfer": getattr(method, "reward_scorer_transfer_metrics", {}),
                            "peak_allocated": max(torch.cuda.max_memory_allocated(accelerator.device),
                                getattr(phase_timer, "peak_allocated", 0)),
                            "peak_reserved": max(torch.cuda.max_memory_reserved(accelerator.device),
                                getattr(phase_timer, "peak_reserved", 0)),
                            "phases": phase_timer.failure_snapshot() if phase_timer is not None else {},
                        }, indent=2) + "\n"
                    )
                except Exception:
                    pass  # Failure telemetry must never mask the original error.
            raise
        if not rollout_only:
            global_step += 1
        runtime_metrics = {}
        if cost is not None:
            cost.update_counts(global_step, metrics)
            runtime_metrics.update(
                completed_rounds=cost.counts["completed_rounds"],
                student_updates_total=cost.counts["student_updates"],
                fake_score_updates_total=cost.counts["fake_score_updates"],
            )
            runtime_metrics.update(
                student_learning_rate=float(config.student.learning_rate),
                fake_score_learning_rate=float(config.fake_score.learning_rate),
                rollout_samples=global_rollout_samples(config, accelerator.num_processes),
            )
        if config.train.record_step_health:
            torch.cuda.synchronize(accelerator.device)
            runtime_metrics.update({
                "completed_update": global_step - int(config.train.run_step_origin),
                "rollout_policy_update": global_step - int(config.train.run_step_origin) - 1,
                "step_seconds_rank": time.perf_counter() - health_started,
                "wall_time_unix": time.time(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(accelerator.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(accelerator.device),
            })
            with (run_dir / f"health.rank-{accelerator.process_index:02d}.jsonl").open("a") as f:
                f.write(json.dumps({"step": global_step, **jsonable(metrics), **runtime_metrics}) + "\n")
        if args.benchmark_steps:
            torch.cuda.synchronize(accelerator.device)
            seconds_local = time.perf_counter() - step_started
            phase_timer = getattr(method, "benchmark_phase_timer", None)
            phases = phase_timer.rows if phase_timer is not None else {}
            phase_names = list(phases)
            values = [
                seconds_local,
                max(torch.cuda.max_memory_allocated(accelerator.device),
                    getattr(phase_timer, "peak_allocated", 0)),
                max(torch.cuda.max_memory_reserved(accelerator.device),
                    getattr(phase_timer, "peak_reserved", 0)),
                metrics.get("text_encoder_offload_seconds", 0.0),
                metrics.get("text_encoder_restore_seconds", 0.0),
                metrics.get("text_encoder_allocated_before_offload", 0.0),
                metrics.get("text_encoder_allocated_after_offload", 0.0),
                metrics.get("text_encoder_allocated_after_restore", 0.0),
            ]
            reward_transfer = bool(getattr(getattr(config, "rise", None), "reward_scorer_offload", False))
            if reward_transfer:
                values.extend(metrics.get(key, 0.0) for key in (
                    "reward_scorer_offload_seconds", "reward_scorer_restore_seconds",
                    "reward_scorer_allocated_before_offload", "reward_scorer_allocated_after_offload",
                    "reward_scorer_allocated_after_restore"))
            for phase in phases.values():
                values.extend(phase[key] for key in ("seconds", "allocated_bytes", "reserved_bytes"))
            local_measurement = torch.tensor(values, dtype=torch.float64, device=accelerator.device)
            gathered = accelerator.gather(local_measurement).reshape(-1, len(values))
            seconds, ranks = rank_measurements(gathered.cpu().tolist(), phase_names,
                                              reward_transfer=reward_transfer)
            row = {
                "step": global_step, "iteration": benchmark_iterations + 1,
                "benchmark_mode": "rollout_only" if rollout_only else "full_step",
                "warmup": benchmark_iterations < args.benchmark_warmup_steps,
                "seconds": seconds, "ranks": ranks,
                "update_counts": jsonable({key: value for key, value in metrics.items()
                    if key.endswith(("_updates", "_backwards"))}),
            }
            if rollout_only:
                # Outside the measured interval; no extra model calls or RNG.
                (run_dir / f"benchmark_probe.rank-{accelerator.process_index:02d}.json").write_text(
                    json.dumps({"step": global_step, **jsonable(metrics)}, indent=2) + "\n"
                )
            if int(config.sample.group_size) == 1:
                # CPU fingerprints are deliberately outside seconds_local.
                prompt_record = {"step": global_step, "rank": accelerator.process_index,
                                 **benchmark_prompt_record(groups)}
                with (run_dir / f"benchmark_prompts.rank-{accelerator.process_index:02d}.jsonl").open("a") as stream:
                    stream.write(json.dumps(prompt_record) + "\n")
            benchmark_rows.append(row)
            benchmark_iterations += 1
            if accelerator.is_main_process:
                with (run_dir / "benchmark.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                summary = summarize_benchmark(benchmark_rows, accelerator.num_processes)
                summary.update({
                    "loading_seconds_rank0": loading_seconds,
                    "method": config.method, "world_size": accelerator.num_processes,
                    "rollout_samples_per_step": global_rollout_samples(config, accelerator.num_processes),
                    "requested_measured_steps": args.benchmark_steps,
                    "requested_warmup_steps": args.benchmark_warmup_steps,
                    "periodic_previews_and_checkpoints": False,
                    "benchmark_mode": "rollout_only" if rollout_only else "full_step",
                    "completed_method_steps": 0 if rollout_only else benchmark_iterations,
                    **benchmark_backend,
                })
                if rollout_only:
                    summary["mean_gpu_hours_per_rollout_buffer"] = summary.pop("mean_gpu_hours_per_step")
                (run_dir / "benchmark_summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n"
                )
                print(f"benchmark_step iteration={benchmark_iterations} seconds={seconds:.3f} "
                      f"warmup={row['warmup']}", flush=True)
        if accelerator.is_main_process:
            logged_metrics = select_logged_metrics(
                metrics,
                method=config.method,
                profile=getattr(
                    getattr(config, "rise", None), "metrics_profile", "full"
                ),
            )
            if minimal_logging:
                keep = {"generator_loss", "fake_score_loss", "student_grad_norm", "fake_score_grad_norm",
                        "student_updated", "student_updates", "fake_score_updates",
                        "student_backwards", "fake_score_backwards"}
                logged_metrics = {k: v for k, v in logged_metrics.items() if k in keep}
            record = {"step": global_step, **jsonable(logged_metrics), **runtime_metrics}
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            progress = None if rollout_only else training_progress_line(
                global_step,
                record,
                global_rollout_samples(config, accelerator.num_processes),
            )
            if progress is not None:
                print(progress, flush=True)
            if minimal_logging and global_step % 100 == 0:
                print(f"step={global_step} fake_updates={runtime_metrics.get('fake_score_updates_total')} "
                      f"student_updates={runtime_metrics.get('student_updates_total')}", flush=True)

        if not args.benchmark_steps and global_step % int(config.train.validation_every) == 0:
            if cost is not None:
                cost.transition("preview")
            validate(method, groups, global_step, run_dir, accelerator, config)
            if cost is not None:
                cost.transition("training" if global_step < int(config.train.max_steps) else "completion")
        if not args.benchmark_steps and (
            global_step % int(config.train.checkpoint_every) == 0
            or global_step == int(config.train.max_steps)
        ):
            if cost is not None:
                cost.transition("checkpoint")
            accelerator.wait_for_everyone()
            runtime_state = capture_runtime_state(prompt_sampler, accelerator)
            if accelerator.is_main_process:
                method.save_checkpoint(
                    run_dir / "checkpoints" / f"checkpoint-step-{global_step:06d}",
                    global_step,
                    runtime_state=runtime_state,
                )
            accelerator.wait_for_everyone()
            if cost is not None:
                cost.transition("training" if global_step < int(config.train.max_steps) else "completion")

    if args.benchmark_steps:
        (run_dir / f"benchmark_final_state.rank-{accelerator.process_index:02d}.json").write_text(
            json.dumps(benchmark_optimizer_state(method), indent=2) + "\n")

    if args.benchmark_steps and config.sample.fixed_preview_manifest:
        validate(method, None, global_step, run_dir, accelerator, config)

    if args.benchmark_steps and getattr(args, "benchmark_save_final_checkpoint", False):
        accelerator.wait_for_everyone()
        torch.cuda.synchronize(accelerator.device)
        save_started = time.perf_counter()
        runtime_state = capture_runtime_state(prompt_sampler, accelerator)
        if accelerator.is_main_process:
            method.save_checkpoint(
                run_dir / "checkpoints" / f"checkpoint-step-{global_step:06d}",
                global_step, runtime_state=runtime_state,
            )
        accelerator.wait_for_everyone()
        torch.cuda.synchronize(accelerator.device)
        if accelerator.is_main_process:
            summary["final_checkpoint_seconds_rank0"] = time.perf_counter() - save_started
            (run_dir / "benchmark_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
    if cost is not None:
        (run_dir / f"optimizer_final_state.rank-{accelerator.process_index:02d}.json").write_text(
            json.dumps(benchmark_optimizer_state(method), indent=2) + "\n"
        )
        cost.transition("teardown")
    finish_training(accelerator, benchmark=bool(args.benchmark_steps), run_dir=run_dir,
                    record_compute=record_compute)
    if cost is not None:
        cost.finish()


if __name__ == "__main__":
    main()
