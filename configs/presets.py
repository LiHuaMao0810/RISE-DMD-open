"""Shared experiment defaults and model-specific presets."""

import os
from pathlib import Path

import ml_collections


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_num_gpus():
    return int(os.getenv("NNODES", "1")) * int(os.getenv("NPROC_PER_NODE", "1"))


def get_config(name="sd35m_512"):
    supported_presets = {"sd35m_512", "sana_1600m_1024"}
    if name not in supported_presets:
        raise ValueError(
            f"unknown preset {name!r}; choose from {sorted(supported_presets)}"
        )
    config = ml_collections.ConfigDict()
    config.method = "rise_dmd"
    config.seed = 42
    config.deterministic = False
    config.base_model = "sd35_medium"
    config.prompt_encoding = "native"
    config.scheduler = "flow_match_euler"
    config.scheduler_shift = 3.0
    config.max_sequence_length = 128
    config.height = 512
    config.width = 512
    config.mixed_precision = "bf16"
    config.allow_tf32 = True
    config.output_dir = os.path.expanduser("~/experiments/rise_dmd")
    config.run_name = "rise_dmd_sd35m_512"
    config.resume_from = ""
    config.initialize_from = ""
    config.initialize_runtime_state = "restore"
    config.resume_runtime_state = "restore"
    config.expected_world_size = get_num_gpus()

    config.pretrained = ml_collections.ConfigDict()
    config.pretrained.model = os.path.expanduser(
        os.getenv("SD35_MODEL_PATH", "~/cache/models/stable-diffusion-3.5-medium")
    )

    config.data = ml_collections.ConfigDict()
    config.data.prompt_dataset = str(PROJECT_ROOT / "data" / "pickscore")
    config.data.prompt_type = "text"
    config.data.max_samples = 2_000_000

    config.sample = ml_collections.ConfigDict()
    config.sample.num_steps = 4
    config.sample.validation_nfe = [1, 4]
    config.sample.fixed_preview_manifest = ""
    config.sample.preview_initial = False
    config.sample.group_size = 24
    config.sample.per_device_batch_size = 3
    config.sample.trajectory_sampler = "euler"

    config.train = ml_collections.ConfigDict()
    config.train.max_steps = 5000
    config.train.groups_per_step = 48
    config.train.student_update_ratio = 1
    config.train.max_grad_norm = 1.0
    config.train.validation_every = 50
    config.train.checkpoint_every = 500
    config.train.record_step_health = False
    config.train.logging_profile = "standard"
    config.train.record_compute_cost = False
    config.train.run_step_origin = 0
    config.train.refuse_nonempty_output = False
    config.train.adam_beta1 = 0.9
    config.train.adam_beta2 = 0.999
    config.train.adam_weight_decay = 1e-4
    config.train.adam_epsilon = 1e-8

    config.student = ml_collections.ConfigDict()
    config.student.use_lora = True
    config.student.lora_rank = 32
    config.student.lora_alpha = 64
    config.student.lora_include_ff = False
    config.student.lora_path = ""
    config.student.learning_rate = 2e-5
    # Per-adapter Adam beta1 override. -1.0 inherits train.adam_beta1; 0.0 is
    # meaningful (DMD-style momentum-free fitting) so zero cannot be the sentinel.
    config.student.adam_beta1 = -1.0
    config.student.gradient_checkpointing = False
    config.student.ema = True
    config.student.ema_decay = 0.999
    config.student.warmup_steps = 0
    config.student.lr_scheduler_type = "constant"

    config.fake_score = ml_collections.ConfigDict()
    config.fake_score.use_lora = True
    config.fake_score.lora_rank = 32
    config.fake_score.lora_alpha = 64
    config.fake_score.lora_include_ff = False
    config.fake_score.learning_rate = 2e-5
    config.fake_score.adam_beta1 = -1.0
    config.fake_score.gradient_checkpointing = True
    config.fake_score.warmup_steps = 0
    config.fake_score.lr_scheduler_type = "constant"
    config.fake_score.sigma_sampling_method = "uniform"

    config.dmd = ml_collections.ConfigDict()
    config.dmd.teacher_guidance_scale = 7.0
    config.dmd.norm_clip_min = 0.1
    config.dmd.sigma_method = "uniform"
    config.dmd.sigma_min = 0.02
    config.dmd.sigma_max = 0.98

    config.rise = ml_collections.ConfigDict()
    config.rise.mode = "alternating_reward_dmd"
    config.rise.alternating_dmd_rounds = 3
    config.rise.alternating_dmd_batch_size_per_device = 16
    config.rise.reward = "multi"
    config.rise.reward_weights = ml_collections.ConfigDict({}, type_safe=False)
    config.rise.reward_target = "shaped"
    config.rise.reward_fake_lr = 5e-5
    config.rise.reward_fake_rank = 32
    config.rise.reward_fake_alpha = 64
    config.rise.reward_fake_adam_beta1 = 0.9
    config.rise.reward_fake_ema_decay_type = "type1"
    config.rise.beta = 1.0
    config.rise.advantage_clip_max = 3.0
    config.rise.advantage_normalization = "group_std"
    config.rise.reference_weight = 0.01
    config.rise.reference = "frozen_init_fake_score"
    config.rise.reward_field_strength = 1.0
    config.rise.buffer_groups = 48
    config.rise.rollout_groups_per_batch = 1
    config.rise.score_groups_per_batch = 1
    config.rise.vae_decode_batch_size_per_device = 0
    config.rise.text_encoder_offload = False
    config.rise.train_batch_size_per_device = 12
    config.rise.joint_train_timesteps = 2
    config.rise.nft_inner_steps = 1
    config.rise.field_time_sampling = "shifted_uniform"
    config.rise.field_time_shift = 3.0
    config.rise.metrics_profile = "compact"

    if name == "sana_1600m_1024":
        config.base_model = "sana_1600m"
        config.prompt_encoding = "sana_complex_instruction"
        config.max_sequence_length = 300
        config.height = config.width = 1024
        config.run_name = "rise_dmd_sana_1600m_1024"
        config.pretrained.model = os.path.expanduser(
            os.getenv("SANA_MODEL_PATH", "~/cache/models/Sana_1600M_1024px_BF16_diffusers")
        )
    return config
