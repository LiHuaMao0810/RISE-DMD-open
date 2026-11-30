"""Strict YAML overlay for reproducible method comparisons."""

from pathlib import Path
import math
import os

import yaml

from .presets import PROJECT_ROOT, get_config as get_preset
from rise_dmd.methods import METHOD_CLASSES


def _merge(config, values, prefix=""):
    for key, value in values.items():
        if key not in config:
            raise ValueError(f"unknown config key: {prefix}{key}")
        current = config[key]
        if isinstance(value, dict):
            if not hasattr(current, "keys"):
                raise ValueError(f"{prefix}{key} is not a config section")
            if f"{prefix}{key}" in {
                "rise.reward_weights",
                "dmdr.reward_weights",
                "tdmr1.reward_weights",
            }:
                for existing_key in tuple(current.keys()):
                    del current[existing_key]
                for reward_name, reward_weight in value.items():
                    current[reward_name] = reward_weight
                continue
            _merge(current, value, f"{prefix}{key}.")
        else:
            config[key] = value


def validate_config(config):
    teacher_path = config.dmd.teacher_lora_path
    if teacher_path or config.dmd.initialize_from_teacher:
        if config.method != "dmd" or config.base_model not in {"sd3", "sd35_medium"}:
            raise ValueError("a distillation teacher LoRA requires SD3.5 clean DMD")
        if not teacher_path:
            raise ValueError("initialize_from_teacher requires teacher_lora_path")
        if config.initialize_from or config.student.lora_path:
            raise ValueError("teacher initialization cannot be combined with another initialization")
    if config.train.logging_profile not in {"standard", "minimal"}:
        raise ValueError("train.logging_profile must be standard or minimal")
    if config.train.logging_profile == "minimal":
        if config.method != "dmd" or config.mixed_precision != "bf16":
            raise ValueError("minimal logging currently requires BF16 DMD")
        if config.train.record_step_health:
            raise ValueError("minimal logging must disable per-step health timing")
    alternating = config.method == "rise_dmd" and config.rise.mode == "alternating_reward_dmd"
    joint_warm_start = (config.method == "rise_dmd" and config.rise.mode == "joint_buffer_nft_dmd"
                        and bool(config.initialize_from) and not config.resume_from)
    if config.train.record_compute_cost and (config.resume_from or config.initialize_from) and not (alternating or joint_warm_start or (config.method == "rise_dmd" and config.rise.mode == "joint_buffer_sparse_reward")):
        raise ValueError("compute-cost accounting currently requires a fresh run")
    if config.sample.preview_initial and not config.sample.fixed_preview_manifest:
        raise ValueError("sample.preview_initial requires sample.fixed_preview_manifest")
    if int(config.train.run_step_origin) < 0:
        raise ValueError("train.run_step_origin must be nonnegative")
    if config.initialize_runtime_state not in {"restore", "reset"}:
        raise ValueError(
            "initialize_runtime_state must be restore or reset"
        )
    if config.initialize_runtime_state == "reset" and not config.initialize_from:
        raise ValueError(
            "initialize_runtime_state=reset requires initialize_from"
        )
    if config.resume_runtime_state not in {"restore", "reset"}:
        raise ValueError("resume_runtime_state must be restore or reset")
    if config.resume_runtime_state == "reset" and not config.resume_from:
        raise ValueError("resume_runtime_state=reset requires resume_from")
    if config.method not in METHOD_CLASSES:
        raise ValueError(
            f"unknown method {config.method!r}; choose from {sorted(METHOD_CLASSES)}"
        )
    if config.base_model == "sana_1600m":
        if (config.prompt_encoding != "sana_complex_instruction"
                or (config.height, config.width) != (1024, 1024)):
            raise ValueError("Sana requires 1024px and sana_complex_instruction conditioning")
        if config.student.lora_include_ff or config.fake_score.lora_include_ff:
            raise ValueError("Sana supports q/k/v LoRA only")
    elif config.base_model != "sd35_medium" or config.prompt_encoding != "native":
        raise ValueError("Expected SD3.5 Medium with native conditioning or Sana 1.6B")
    if config.rise.mode != "joint_buffer_nft_dmd":
        raise ValueError("The release supports the joint RISE update")
    if config.dmd.teacher_lora_path:
        raise ValueError("A frozen base teacher is required")
    if config.scheduler != "flow_match_euler":
        raise ValueError("only flow_match_euler is supported")
    if float(config.scheduler_shift) <= 0.0:
        raise ValueError("scheduler_shift must be positive")
    if int(config.sample.num_steps) != 4:
        raise ValueError("v0.1 comparisons use a fixed four-step student grid")
    if config.sample.trajectory_sampler not in {"euler", "consistency_resample"}:
        raise ValueError(
            "sample.trajectory_sampler must be euler or consistency_resample"
        )
    if int(config.train.student_update_ratio) <= 0:
        raise ValueError("train.student_update_ratio must be positive")
    if (config.rise.reward_scorer_offload and config.rise.text_encoder_offload
            and config.rise.mode != "alternating_reward_dmd"):
        raise ValueError("reward_scorer_offload and text_encoder_offload are mutually exclusive")
    if config.rise.reward_scorer_offload and (
        config.method != "rise_dmd" or config.rise.reward != "multi"
        or set(config.rise.reward_weights) != {"pickscore", "clipscore", "hpsv2"}
    ):
        raise ValueError("reward_scorer_offload requires RISE with the three local reward scorers")
    rise_uses_gan = False
    if (config.method in {"dmd_gan", "flash_dmd"} or rise_uses_gan) and not config.data.real_dataset:
        raise ValueError(f"{config.method} requires data.real_dataset")
    expected = int(config.sample.per_device_batch_size) * int(config.expected_world_size)
    group_size = int(config.sample.group_size)
    if group_size <= 0:
        raise ValueError("sample.group_size must be positive")
    if config.method == "rise_dmd":
        if group_size != expected:
            raise ValueError(
                "RISE group_size must equal per_device_batch_size * world_size: "
                f"{group_size} != {expected}"
            )
    elif expected % group_size != 0:
        raise ValueError(
            "DMD group_size must divide per_device_batch_size * world_size: "
            f"{group_size} does not divide {expected}"
        )
    if float(config.fake_score.ema_decay) < 0.0 or float(config.fake_score.ema_decay) >= 1.0:
        raise ValueError("fake_score.ema_decay must be in [0, 1)")
    if config.method == "rise_dmd":
        if not isinstance(config.rise.text_encoder_offload, bool):
            raise ValueError("rise.text_encoder_offload must be boolean")
        if config.rise.text_encoder_offload and config.base_model != "sd35_medium":
            raise ValueError("text encoder offload is currently validated only for SD3.5 RISE")
        if config.rise.mode not in {"joint_buffer_nft_dmd", "alternating_reward_dmd", "joint_buffer_sparse_reward"}:
            raise ValueError("RISE only supports joint_buffer_nft_dmd, alternating_reward_dmd and joint_buffer_sparse_reward")
        sparse_rounds = config.rise.rollouts_per_reward_update
        if isinstance(sparse_rounds, bool) or int(sparse_rounds) != sparse_rounds or int(sparse_rounds) < 1:
            raise ValueError("rollouts_per_reward_update must be a positive integer")
        if config.rise.mode != "joint_buffer_sparse_reward" and sparse_rounds != 1:
            raise ValueError("multiple rollouts require joint_buffer_sparse_reward")
        if config.rise.mode == "joint_buffer_sparse_reward":
            if (config.base_model != "sd35_medium" or int(config.expected_world_size) != 8
                    or int(config.sample.group_size) != 24 or int(config.rise.buffer_groups) != 48
                    or int(config.rise.train_batch_size_per_device) != 12
                    or int(config.rise.nft_inner_steps) != 1 or int(config.rise.reward_inner_steps) not in {0, 1}
                    or int(config.train.student_update_ratio) != 1
                    or int(config.rise.joint_train_timesteps) != 2
                    or int(config.rise.reward_train_timesteps) not in {0, 2}
                    or config.rise.text_encoder_offload or config.rise.reward_scorer_offload
                    or config.rise.nft_old_source != "reward_fake_ema"
                    or config.rise.reward_score_loss != "diffusion_nft"
                    or config.rise.reward_field_resume_state != "restore"):
                raise ValueError("sparse reward requires SD3.5 8 ranks group24/g48 batch12, two times, one update, EMA/NFT, no offload")
        if config.rise.mode == "alternating_reward_dmd":
            if (config.base_model != "sd35_medium" or int(config.expected_world_size) != 8
                    or int(config.sample.group_size) != 24
                    or int(config.rise.buffer_groups) != 48
                    or int(config.rise.train_batch_size_per_device) not in {6, 12}
                    or int(config.rise.alternating_dmd_rounds) <= 0
                    or int(config.rise.reward_train_timesteps) not in {2, 8, 24}
                    or int(config.rise.nft_inner_steps) != 1
                    or int(config.rise.reward_inner_steps) not in {0, 1}
                    or int(config.train.student_update_ratio) <= 0
                    or int(config.rise.alternating_dmd_rounds) % int(config.train.student_update_ratio) != 0):
                raise ValueError("alternating RISE requires 8 ranks, group24/g48, batch6/12, reward2/8/24 and complete DMD/TTUR cycles")
            if (config.rise.nft_old_source != "reward_fake_ema"
                    or config.rise.reward_score_loss != "diffusion_nft"):
                raise ValueError("alternating RISE requires reward EMA old field and NFT")
        if config.rise.reference != "frozen_base":
            raise ValueError("RISE requires rise.reference=frozen_base")
        if str(config.rise.nft_old_source) not in {
            "reward_fake_ema", "fake_score"
        }:
            raise ValueError(
                "rise.nft_old_source must be reward_fake_ema or fake_score"
            )
        if str(config.rise.reward_score_loss) not in {
            "diffusion_nft", "weighted_fm"
        }:
            raise ValueError(
                "rise.reward_score_loss must be diffusion_nft or weighted_fm"
            )
        if str(config.rise.reward_score_weight_mode) not in {"exp", "r"}:
            raise ValueError(
                "rise.reward_score_weight_mode must be exp or r"
            )
        if (
            not math.isfinite(float(config.rise.reward_score_weight_temperature))
            or float(config.rise.reward_score_weight_temperature) <= 0.0
        ):
            raise ValueError(
                "rise.reward_score_weight_temperature must be finite and positive"
            )
        if (
            not math.isfinite(float(config.rise.reward_score_weight_log_clip))
            or float(config.rise.reward_score_weight_log_clip) <= 0.0
        ):
            raise ValueError(
                "rise.reward_score_weight_log_clip (log clip) must be finite and positive"
            )
        if config.rise.advantage_normalization not in {
            "global_std", "group_std"
        }:
            raise ValueError(
                "rise.advantage_normalization must be global_std or group_std"
            )
        if config.rise.reward_fake_ema_schedule not in {"dynamic", "fixed"}:
            raise ValueError(
                "rise.reward_fake_ema_schedule must be dynamic or fixed"
            )
        if str(config.rise.reward_fake_ema_decay_type) not in {
            "auto", "type1", "type2"
        }:
            raise ValueError(
                "rise.reward_fake_ema_decay_type must be auto, type1, or type2"
            )
        if not 0.0 <= float(config.rise.reward_fake_ema_fixed_decay) < 1.0:
            raise ValueError(
                "rise.reward_fake_ema_fixed_decay must be in [0, 1)"
            )
        supported_training_rewards = {
            "geneval", "ocr", "pickscore", "clipscore", "hpsv2"
        }
        reward_weights = {
            str(name): float(weight)
            for name, weight in config.rise.reward_weights.items()
        }
        if config.rise.reward == "multi":
            if not reward_weights:
                raise ValueError(
                    "rise.reward=multi requires non-empty rise.reward_weights"
                )
            unknown = set(reward_weights).difference(supported_training_rewards)
            if unknown:
                raise ValueError(
                    "unsupported multi-reward components: "
                    f"{sorted(unknown)}"
                )
            if any(
                not math.isfinite(weight) or weight <= 0.0
                for weight in reward_weights.values()
            ):
                raise ValueError("multi-reward weights must be finite and positive")
            if config.rise.reward_target != "shaped":
                raise ValueError("multi-reward training requires reward_target=shaped")
        elif reward_weights:
            raise ValueError(
                "rise.reward_weights is only valid when rise.reward=multi"
            )
        if config.data.prompt_type == "general_ocr":
            active_rewards = (
                set(reward_weights)
                if config.rise.reward == "multi"
                else {str(config.rise.reward)}
            )
            if "ocr" not in active_rewards:
                raise ValueError(
                    "general_ocr prompt data requires an OCR reward component"
                )
        # reward_fake EMA is mandatory; legacy v_old selector/decay keys are
        # intentionally absent from the schema and are rejected by _merge.
        if not alternating and int(config.train.student_update_ratio) != 1:
            raise ValueError("RISE requires train.student_update_ratio=1")
        if float(config.rise.reward_field_strength) <= 0.0:
            raise ValueError("rise.reward_field_strength must be positive")
        if int(config.rise.reward_fake_rank) != int(
            config.fake_score.lora_rank
        ) or int(config.rise.reward_fake_alpha) != int(
            config.fake_score.lora_alpha
        ):
            raise ValueError(
                "reward_fake and fake_score LoRA rank/alpha must match"
            )
        if config.rise.field_time_sampling not in {"uniform", "shifted_uniform"}:
            raise ValueError(
                "rise.field_time_sampling must be uniform or shifted_uniform"
            )
        if float(config.rise.field_time_shift) <= 0.0:
            raise ValueError("rise.field_time_shift must be positive")
        trajectory_policies = {
            "uniform",
            "uniform_per_image",
            "force_first",
            "fixed_first_two",
            "first_two_to_uniform",
        }
        if config.rise.trajectory_state_sampling not in trajectory_policies:
            raise ValueError(
                "rise.trajectory_state_sampling must be one of "
                f"{sorted(trajectory_policies)}"
            )
        if int(config.rise.trajectory_state_anneal_steps) <= 0:
            raise ValueError("rise.trajectory_state_anneal_steps must be positive")
        local_batch = int(config.sample.per_device_batch_size)
        train_batch = int(config.rise.train_batch_size_per_device)
        if train_batch < local_batch or train_batch % local_batch:
            raise ValueError("rise.train_batch_size_per_device must be a positive multiple of sample.per_device_batch_size")
        joint_train_timesteps = int(config.rise.joint_train_timesteps)
        if joint_train_timesteps <= 0:
            raise ValueError("rise.joint_train_timesteps must be positive")
        if int(config.rise.nft_inner_steps) <= 0:
            raise ValueError("rise.nft_inner_steps must be positive")
        if int(config.rise.reward_inner_steps) < 0:
            raise ValueError("rise.reward_inner_steps must be non-negative")
        if int(config.rise.reward_train_timesteps) < 0:
            raise ValueError("rise.reward_train_timesteps must be non-negative")
        if int(config.rise.direction_diagnostic_repeats) < 0:
            raise ValueError(
                "rise.direction_diagnostic_repeats must be non-negative"
            )
        if int(config.rise.direction_diagnostic_every) < 0:
            raise ValueError(
                "rise.direction_diagnostic_every must be non-negative"
            )
        if config.rise.metrics_profile not in {"compact", "full"}:
            raise ValueError(
                "rise.metrics_profile must be compact or full"
            )
        if int(config.rise.prompt_gradient_diagnostic_every) < 0:
            raise ValueError(
                "rise.prompt_gradient_diagnostic_every must be non-negative"
            )
        if int(config.rise.prompt_gradient_diagnostic_max_groups) < 0:
            raise ValueError(
                "rise.prompt_gradient_diagnostic_max_groups must be non-negative"
            )
        if float(config.rise.reward_fake_resume_lr) < 0.0:
            raise ValueError("rise.reward_fake_resume_lr must be non-negative")
        if config.rise.reward_field_resume_state not in {
            "restore",
            "reset_from_fake_score",
            "reset_from_reward_fake_ema",
        }:
            raise ValueError(
                "rise.reward_field_resume_state must be restore or "
                "reset_from_fake_score or reset_from_reward_fake_ema"
            )
        if (
            config.rise.reward_field_resume_state
            in {"reset_from_fake_score", "reset_from_reward_fake_ema"}
            and not config.resume_from
        ):
            raise ValueError(
                f"rise.reward_field_resume_state="
                f"{config.rise.reward_field_resume_state} requires resume_from"
            )
        if joint_train_timesteps > int(config.sample.num_steps):
            raise ValueError(
                "joint-trajectory rise.joint_train_timesteps must not exceed "
                "sample.num_steps"
            )
        if config.rise.trajectory_state_sampling in {
            "fixed_first_two",
            "first_two_to_uniform",
        } and joint_train_timesteps != 2:
            raise ValueError(
                "fixed-first-two trajectory sampling requires "
                "rise.joint_train_timesteps=2"
            )
        if int(config.train.groups_per_step) != int(config.rise.buffer_groups):
            raise ValueError(
                "RISE requires train.groups_per_step=rise.buffer_groups"
            )
        local_samples = int(config.rise.buffer_groups) * local_batch
        if local_samples % train_batch != 0:
            raise ValueError(
                "the local RISE buffer must divide evenly by train batch size"
            )
        rollout_groups = int(config.rise.rollout_groups_per_batch)
        if rollout_groups <= 0 or int(config.rise.buffer_groups) % rollout_groups:
            raise ValueError("rise.rollout_groups_per_batch must positively divide buffer_groups")
        score_groups = int(config.rise.score_groups_per_batch)
        if score_groups <= 0 or int(config.rise.buffer_groups) % score_groups:
            raise ValueError("rise.score_groups_per_batch must positively divide buffer_groups")
        if int(config.rise.vae_decode_batch_size_per_device) < 0:
            raise ValueError("rise.vae_decode_batch_size_per_device must be nonnegative (0 means unsplit)")
        if rollout_groups > 1 and (
            config.base_model != "sd35_medium" or config.sample.trajectory_sampler != "euler"
        ):
            raise ValueError("batched rollout groups currently require SD3.5 Euler sampling")
        if config.resume_from and config.initialize_from:
            raise ValueError("resume_from and initialize_from are mutually exclusive")
    if config.rise.reward_target not in {"shaped", "accuracy", "strict_accuracy"}:
        raise ValueError(
            "rise.reward_target must be shaped, accuracy, or strict_accuracy"
        )
    if config.rise.reward_target != "shaped" and config.rise.reward != "geneval":
        raise ValueError(
            "accuracy reward targets are only available when rise.reward=geneval"
        )
    return config


def get_config(config_path):
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as stream:
        source = yaml.safe_load(stream)
    if not isinstance(source, dict) or "preset" not in source:
        raise ValueError("experiment YAML requires a preset")
    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            return os.environ[value[2:-1]]
        return value
    source = resolve(source)
    preset = source.pop("preset")
    config = get_preset(preset)
    _merge(config, source)
    prompt_dataset = Path(config.data.prompt_dataset).expanduser()
    if not prompt_dataset.is_absolute():
        config.data.prompt_dataset = str(PROJECT_ROOT / prompt_dataset)
    config.config_source = str(path)
    return validate_config(config)
