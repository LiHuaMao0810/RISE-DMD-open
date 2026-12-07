"""Strict YAML overlay and inference config builder for RISE-DMD."""

from __future__ import annotations

import math
import os
from pathlib import Path

import yaml

from .presets import PROJECT_ROOT, get_config as get_preset
from rise_dmd.methods import METHOD_CLASSES

BASE_MODEL_TO_PRESET = {
    "sd35_medium": "sd35m_512",
    "sd3": "sd35m_512",
    "sana_1600m": "sana_1600m_1024",
}
BASE_MODEL_DEFAULT_REPOS = {
    "sd35_medium": "stabilityai/stable-diffusion-3.5-medium",
    "sana_1600m": "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
}


def _merge(config, values, prefix=""):
    for key, value in values.items():
        if key not in config:
            raise ValueError(f"unknown config key: {prefix}{key}")
        current = config[key]
        if isinstance(value, dict):
            if not hasattr(current, "keys"):
                raise ValueError(f"{prefix}{key} is not a config section")
            if f"{prefix}{key}" == "rise.reward_weights":
                for existing_key in tuple(current.keys()):
                    del current[existing_key]
                for reward_name, reward_weight in value.items():
                    current[reward_name] = reward_weight
                continue
            _merge(current, value, f"{prefix}{key}.")
        else:
            config[key] = value


def validate_config(config):
    if config.train.logging_profile not in {"standard", "minimal"}:
        raise ValueError("train.logging_profile must be standard or minimal")
    if config.train.logging_profile == "minimal":
        if config.method != "dmd" or config.mixed_precision != "bf16":
            raise ValueError("minimal logging requires BF16 DMD")
        if config.train.record_step_health:
            raise ValueError("minimal logging must disable per-step health timing")
    joint_warm_start = (
        config.method == "rise_dmd"
        and bool(config.initialize_from)
        and not config.resume_from
    )
    if config.train.record_compute_cost and (config.resume_from or config.initialize_from) and not joint_warm_start:
        raise ValueError("compute-cost accounting requires a fresh run or RISE warm start")
    if config.sample.preview_initial and not config.sample.fixed_preview_manifest:
        raise ValueError("sample.preview_initial requires sample.fixed_preview_manifest")
    if int(config.train.run_step_origin) < 0:
        raise ValueError("train.run_step_origin must be nonnegative")
    if config.initialize_runtime_state not in {"restore", "reset"}:
        raise ValueError("initialize_runtime_state must be restore or reset")
    if config.initialize_runtime_state == "reset" and not config.initialize_from:
        raise ValueError("initialize_runtime_state=reset requires initialize_from")
    if config.resume_runtime_state not in {"restore", "reset"}:
        raise ValueError("resume_runtime_state must be restore or reset")
    if config.resume_runtime_state == "reset" and not config.resume_from:
        raise ValueError("resume_runtime_state=reset requires resume_from")
    if config.method not in METHOD_CLASSES:
        raise ValueError(
            f"unknown method {config.method!r}; choose from {sorted(METHOD_CLASSES)}"
        )
    if config.base_model == "sana_1600m":
        if (
            config.prompt_encoding != "sana_complex_instruction"
            or (config.height, config.width) != (1024, 1024)
        ):
            raise ValueError("Sana requires 1024px and sana_complex_instruction conditioning")
        if config.student.lora_include_ff or config.fake_score.lora_include_ff:
            raise ValueError("Sana supports q/k/v LoRA only")
    elif config.base_model != "sd35_medium" or config.prompt_encoding != "native":
        raise ValueError("Expected SD3.5 Medium with native conditioning or Sana 1.6B")
    if config.scheduler != "flow_match_euler":
        raise ValueError("only flow_match_euler is supported")
    if float(config.scheduler_shift) <= 0.0:
        raise ValueError("scheduler_shift must be positive")
    if int(config.sample.num_steps) != 4:
        raise ValueError("RISE-DMD uses a fixed four-step student grid")
    if config.sample.trajectory_sampler != "euler":
        raise ValueError("only euler trajectory sampling is supported")
    if int(config.train.student_update_ratio) <= 0:
        raise ValueError("train.student_update_ratio must be positive")
    for beta_path in (
        "student.adam_beta1",
        "fake_score.adam_beta1",
        "rise.reward_fake_adam_beta1",
    ):
        section, key = beta_path.split(".")
        value = float(getattr(getattr(config, section), key))
        if value != -1.0 and not 0.0 <= value < 1.0:
            raise ValueError(
                f"{beta_path} must be -1.0 (inherit) or in [0.0, 1.0)"
            )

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

    if config.method == "rise_dmd":
        if config.rise.mode not in {"alternating_reward_dmd", "joint_buffer_nft_dmd"}:
            raise ValueError(
                "RISE-DMD supports only alternating_reward_dmd or joint_buffer_nft_dmd"
            )
        if config.rise.reference != "frozen_init_fake_score":
            raise ValueError(
                "RISE requires rise.reference=frozen_init_fake_score "
                "(frozen initial clean-DMD fake_score snapshot)"
            )
        if config.rise.mode == "alternating_reward_dmd":
            dmd_rounds = int(getattr(config.rise, "alternating_dmd_rounds", 0))
            if dmd_rounds <= 0 or dmd_rounds % int(config.train.student_update_ratio) != 0:
                raise ValueError(
                    "rise.alternating_dmd_rounds must be a positive multiple of "
                    "train.student_update_ratio"
                )
        alt_dmd_batch = getattr(config.rise, "alternating_dmd_batch_size_per_device", 0)
        if isinstance(alt_dmd_batch, bool) or not isinstance(alt_dmd_batch, int) or alt_dmd_batch < 0:
            raise ValueError(
                "rise.alternating_dmd_batch_size_per_device must be a non-negative integer"
            )
        if alt_dmd_batch > 0 and config.rise.mode != "alternating_reward_dmd":
            raise ValueError(
                "rise.alternating_dmd_batch_size_per_device requires "
                "rise.mode=alternating_reward_dmd"
            )
        if not isinstance(config.rise.text_encoder_offload, bool):
            raise ValueError("rise.text_encoder_offload must be boolean")
        if config.rise.text_encoder_offload and config.base_model != "sd35_medium":
            raise ValueError("text encoder offload is validated only for SD3.5 RISE")
        if config.rise.advantage_normalization not in {"global_std", "group_std"}:
            raise ValueError("rise.advantage_normalization must be global_std or group_std")
        if str(config.rise.reward_fake_ema_decay_type) not in {"auto", "type1", "type2"}:
            raise ValueError("rise.reward_fake_ema_decay_type must be auto, type1, or type2")
        supported_training_rewards = {"geneval", "ocr", "pickscore", "clipscore", "hpsv2"}
        reward_weights = {
            str(name): float(weight) for name, weight in config.rise.reward_weights.items()
        }
        if config.rise.reward == "multi":
            if not reward_weights:
                raise ValueError("rise.reward=multi requires non-empty rise.reward_weights")
            unknown = set(reward_weights).difference(supported_training_rewards)
            if unknown:
                raise ValueError(f"unsupported multi-reward components: {sorted(unknown)}")
            if any(not math.isfinite(w) or w <= 0.0 for w in reward_weights.values()):
                raise ValueError("multi-reward weights must be finite and positive")
            if config.rise.reward_target != "shaped":
                raise ValueError("multi-reward training requires reward_target=shaped")
        elif reward_weights:
            raise ValueError("rise.reward_weights is only valid when rise.reward=multi")
        if config.data.prompt_type == "general_ocr":
            active_rewards = (
                set(reward_weights)
                if config.rise.reward == "multi"
                else {str(config.rise.reward)}
            )
            if "ocr" not in active_rewards:
                raise ValueError("general_ocr prompt data requires an OCR reward component")
        if int(config.train.student_update_ratio) != 1:
            raise ValueError("RISE requires train.student_update_ratio=1")
        if float(config.rise.reward_field_strength) <= 0.0:
            raise ValueError("rise.reward_field_strength must be positive")
        if (
            int(config.rise.reward_fake_rank) != int(config.fake_score.lora_rank)
            or int(config.rise.reward_fake_alpha) != int(config.fake_score.lora_alpha)
        ):
            raise ValueError("reward_fake and fake_score LoRA rank/alpha must match")
        if config.rise.field_time_sampling not in {"uniform", "shifted_uniform"}:
            raise ValueError("rise.field_time_sampling must be uniform or shifted_uniform")
        if float(config.rise.field_time_shift) <= 0.0:
            raise ValueError("rise.field_time_shift must be positive")
        local_batch = int(config.sample.per_device_batch_size)
        train_batch = int(config.rise.train_batch_size_per_device)
        if train_batch < local_batch or train_batch % local_batch:
            raise ValueError(
                "rise.train_batch_size_per_device must be a positive multiple of "
                "sample.per_device_batch_size"
            )
        joint_train_timesteps = int(config.rise.joint_train_timesteps)
        if not 1 <= joint_train_timesteps <= int(config.sample.num_steps):
            raise ValueError(
                "rise.joint_train_timesteps must be in [1, sample.num_steps]"
            )
        if int(config.rise.nft_inner_steps) <= 0:
            raise ValueError("rise.nft_inner_steps must be positive")
        if config.rise.metrics_profile not in {"compact", "full"}:
            raise ValueError("rise.metrics_profile must be compact or full")
        if int(config.train.groups_per_step) != int(config.rise.buffer_groups):
            raise ValueError("RISE requires train.groups_per_step=rise.buffer_groups")
        local_samples = int(config.rise.buffer_groups) * local_batch
        if local_samples % train_batch != 0:
            raise ValueError("the local RISE buffer must divide evenly by train batch size")
        rollout_groups = int(config.rise.rollout_groups_per_batch)
        if rollout_groups <= 0 or int(config.rise.buffer_groups) % rollout_groups:
            raise ValueError("rise.rollout_groups_per_batch must positively divide buffer_groups")
        score_groups = int(config.rise.score_groups_per_batch)
        if score_groups <= 0 or int(config.rise.buffer_groups) % score_groups:
            raise ValueError("rise.score_groups_per_batch must positively divide buffer_groups")
        if int(config.rise.vae_decode_batch_size_per_device) < 0:
            raise ValueError("rise.vae_decode_batch_size_per_device must be nonnegative")
        if rollout_groups > 1 and config.base_model != "sd35_medium":
            raise ValueError("batched rollout groups require SD3.5")
        if config.resume_from and config.initialize_from:
            raise ValueError("resume_from and initialize_from are mutually exclusive")

    if config.rise.reward_target not in {"shaped", "accuracy", "strict_accuracy"}:
        raise ValueError("rise.reward_target must be shaped, accuracy, or strict_accuracy")
    if config.rise.reward_target != "shaped" and config.rise.reward != "geneval":
        raise ValueError("accuracy reward targets are only available when rise.reward=geneval")
    return config


def build_inference_config(state: dict, *, base_model_path: str | None = None):
    """Construct an inference-ready ConfigDict directly from checkpoint ``state.json``."""
    base_model = str(state.get("base_model") or "sd35_medium")
    if base_model not in BASE_MODEL_TO_PRESET:
        raise ValueError(f"unsupported checkpoint base_model: {base_model!r}")
    config = get_preset(BASE_MODEL_TO_PRESET[base_model])
    config.method = str(state.get("method") or "rise_dmd")
    if config.method not in METHOD_CLASSES:
        raise ValueError(f"unsupported checkpoint method: {config.method!r}")
    resolution = state.get("resolution")
    if isinstance(resolution, (list, tuple)) and len(resolution) == 2:
        config.height = int(resolution[0])
        config.width = int(resolution[1])
    scheduler = state.get("scheduler")
    if isinstance(scheduler, dict) and "shift" in scheduler:
        config.scheduler_shift = float(scheduler["shift"])
    if state.get("prompt_encoding"):
        config.prompt_encoding = str(state["prompt_encoding"])
    if state.get("max_sequence_length"):
        config.max_sequence_length = int(state["max_sequence_length"])
    lora = state.get("lora")
    if isinstance(lora, dict):
        if "rank" in lora:
            config.student.lora_rank = int(lora["rank"])
        if "alpha" in lora:
            config.student.lora_alpha = int(lora["alpha"])
        if "include_ff" in lora:
            config.student.lora_include_ff = bool(lora["include_ff"])
    if base_model_path:
        config.pretrained.model = os.path.expanduser(str(base_model_path))
    else:
        env_key = "SANA_MODEL_PATH" if config.base_model == "sana_1600m" else "SD35_MODEL_PATH"
        env_path = os.environ.get(env_key)
        if env_path:
            config.pretrained.model = os.path.expanduser(env_path)
        elif state.get("base_model_repo"):
            config.pretrained.model = str(state["base_model_repo"])
        else:
            config.pretrained.model = BASE_MODEL_DEFAULT_REPOS[config.base_model]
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
