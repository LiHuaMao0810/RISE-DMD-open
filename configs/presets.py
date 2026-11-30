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
    config.attn_implementation = "flash_attention_2"
    config.logger_type = "tensorboard"
    config.output_dir = os.path.expanduser("~/experiments/rise_dmd")
    config.run_name = "rise_dmd_sd35m_512"
    config.resume_from = ""
    config.initialize_from = ""
    # ``restore`` is the strict same-dataset warm start. ``reset`` is an
    # explicit cross-dataset warm start that reseeds RNG and starts the new
    # prompt sampler at its deterministic beginning.
    config.initialize_runtime_state = "restore"
    # Full RISE resumes normally restore the prompt/RNG stream.  A staged
    # cross-dataset resume can explicitly reset only that runtime stream while
    # retaining adapters, optimizers, schedulers, EMA, and algorithm counters.
    config.resume_runtime_state = "restore"
    config.expected_world_size = get_num_gpus()
    config.pretrained = ml_collections.ConfigDict()
    config.pretrained.model = os.path.expanduser(os.getenv(
        "SD35_MODEL_PATH", "~/cache/models/stable-diffusion-3.5-medium"
    ))

    config.data = ml_collections.ConfigDict()
    config.data.prompt_dataset = str(PROJECT_ROOT / "data" / "geneval")
    config.data.prompt_type = "geneval"
    config.data.real_dataset = ""
    config.data.max_samples = 2_000_000

    config.sample = ml_collections.ConfigDict()
    config.sample.num_steps = 4
    config.sample.validation_nfe = [1, 4]
    config.sample.fixed_preview_manifest = ""
    config.sample.preview_initial = False
    config.sample.group_size = 24
    config.sample.per_device_batch_size = 3
    config.sample.guidance_scale = 1.0
    config.sample.trajectory_sampler = "euler"

    config.train = ml_collections.ConfigDict()
    config.train.max_steps = 3000
    # Method YAMLs choose their actual accumulation budget.  Keeping the
    # historical clean-DMD default here avoids silently changing baselines.
    config.train.groups_per_step = 3
    config.train.student_update_ratio = 1
    config.train.max_grad_norm = 1.0
    config.train.validation_every = 50
    config.train.checkpoint_every = 500
    config.train.seed = 42
    config.train.record_step_health = False
    config.train.logging_profile = "standard"
    config.train.record_compute_cost = False
    config.train.run_step_origin = 0
    config.train.refuse_nonempty_output = False
    config.train.adam_beta1 = 0.9
    config.train.adam_beta2 = 0.999
    config.train.adam_weight_decay = 1e-4
    config.train.adam_epsilon = 1e-8
    config.train.gradient_accumulation_steps = 1
    config.train.vae_slicing = True
    config.train.enable_xformers = True

    config.student = ml_collections.ConfigDict()
    config.student.use_lora = True
    config.student.lora_rank = 32
    config.student.lora_alpha = 64
    config.student.lora_include_ff = False
    config.student.lora_path = ""
    config.student.learning_rate = 2e-5
    config.student.full_learning_rate = 5e-6
    config.student.use_8bit_adam = False
    # Shared-backbone PEFT routes are executed sequentially in one DDP step.
    # Generic block checkpointing cannot safely recompute across adapter
    # switches; SD3.5M LoRA fits on 40 GB A100s without it at 512px.
    config.student.gradient_checkpointing = False
    config.student.ema = True
    config.student.ema_decay = 0.999
    config.student.warmup_steps = 0
    config.student.warmup_ratio = 0.0
    config.student.lr_scheduler_type = "constant"

    config.fake_score = ml_collections.ConfigDict()
    config.fake_score.lora_rank = 32
    config.fake_score.lora_alpha = 64
    config.fake_score.learning_rate = 2e-5
    config.fake_score.update_ratio = 1
    config.fake_score.use_lora = True
    config.fake_score.lora_include_ff = False
    config.fake_score.gradient_checkpointing = True
    config.fake_score.use_8bit_adam = False
    config.fake_score.warmup_steps = 0
    config.fake_score.warmup_ratio = 0.0
    config.fake_score.lr_scheduler_type = "constant"
    config.fake_score.sigma_sampling_method = "uniform"
    # Optional target copy used only by RISE's reward_fake old-field branch.
    # It is intentionally disabled for ordinary DMD and starts with exact
    # fixed decay when enabled (no warmup).
    config.fake_score.ema = False
    config.fake_score.ema_decay = 0.9

    config.dmd = ml_collections.ConfigDict()
    config.dmd.weight = 1.0
    config.dmd.teacher_guidance_scale = 7.0
    config.dmd.teacher_lora_path = ""
    config.dmd.initialize_from_teacher = False
    config.dmd.norm_clip_min = 0.1
    config.dmd.sigma_method = "uniform"
    config.dmd.sigma_min = 0.02
    config.dmd.sigma_max = 0.98

    config.rise = ml_collections.ConfigDict()
    config.rise.mode = "joint_buffer_nft_dmd"
    config.rise.rollouts_per_reward_update = 1
    # Explicit alternating experiment; unused by the joint-trajectory default.
    config.rise.alternating_dmd_rounds = 4
    config.rise.reward = "geneval"
    # ``reward=multi`` activates this explicit weighted reward mixture.  Keep
    # the mapping empty for every legacy single-reward configuration.
    config.rise.reward_weights = ml_collections.ConfigDict({}, type_safe=False)
    # ``shaped`` preserves the historical dense proxy. ``accuracy`` selects
    # official per-image GenEval correctness (0/1) before group normalization.
    config.rise.reward_target = "shaped"
    config.rise.reward_fake_lr = 3e-4
    config.rise.reward_fake_rank = 32
    config.rise.reward_fake_alpha = 64
    # DiffusionNFT old-policy EMA can follow the paper's increasing schedule
    # or remain fixed for controlled ablations.  Keep the schedule explicit so
    # the constructor's default is never mistaken for the per-step override.
    config.rise.reward_fake_ema_schedule = "dynamic"
    # ``auto`` preserves DiffusionNFT's dataset mapping (OCR type 2, all other
    # prompt streams type 1).  Explicit type1/type2 values are ablations.
    config.rise.reward_fake_ema_decay_type = "auto"
    config.rise.reward_fake_ema_fixed_decay = 0.5
    # The default reward-score learner is DiffusionNFT. ``weighted_fm`` is an
    # explicit mechanism ablation that changes only the reward-field policy
    # loss while retaining the same EMA and student projection.
    config.rise.reward_score_loss = "diffusion_nft"
    config.rise.reward_score_weight_mode = "exp"
    config.rise.reward_score_weight_temperature = 1.0
    config.rise.reward_score_weight_log_clip = 4.0
    # DiffusionNFT uses the detached reward-field EMA as v_old by default.
    # ``fake_score`` is a narrow controlled ablation; it does not change the
    # student's mandatory reward_fake_ema teacher.
    config.rise.nft_old_source = "reward_fake_ema"
    config.rise.beta = 1.0
    config.rise.advantage_clip_max = 5.0
    # Center each prompt group, then normalize by either the raw global
    # reward std (official default) or the per-group std for ablations.
    config.rise.advantage_normalization = "global_std"
    # Keep the historical reference-to-policy gradient ratio after removing
    # the former advantage-clip multiplier (c=5) from the NFT loss.
    config.rise.reference_weight = 2e-5
    config.rise.reference = "frozen_base"
    # RISE always uses reward_fake EMA as NFT v_old and the sole student target.
    # The official old-policy schedule is fixed in rise_dmd.py.
    config.rise.reward_field_strength = 1.0
    config.rise.buffer_groups = 48
    config.rise.rollout_groups_per_batch = 1
    config.rise.score_groups_per_batch = 1
    # Zero keeps the original one-decode-call-per-score-batch behavior.
    config.rise.vae_decode_batch_size_per_device = 0
    # Move frozen text encoders only between rollout and latent-field training.
    config.rise.text_encoder_offload = False
    config.rise.reward_scorer_offload = False
    config.rise.train_batch_size_per_device = 9
    # Number of independent continuous-time samples used by each of
    # reward_fake, fake_score, and student DMD in joint-trajectory mode.
    config.rise.joint_train_timesteps = 1
    # Number of optimizer rounds for each score field. Every round draws fresh
    # continuous times/noise over the same rollout buffer.
    config.rise.nft_inner_steps = 1
    # Zero preserves historical behavior (reward uses nft_inner_steps). A
    # positive override isolates extra reward-field steps from fake-score K.
    config.rise.reward_inner_steps = 0
    # Zero preserves joint_train_timesteps. A positive override changes only
    # reward-field fitting, leaving fake-score fitting and student DMD intact.
    config.rise.reward_train_timesteps = 0
    # Expensive diagnostic: clone LoRA parameters around optimizer steps and
    # report the actual update norm. Enable only for short diagnosis runs.
    config.rise.log_parameter_update_norms = False
    # Compact logs contain the health/loss/optimizer/field fields needed for
    # formal runs. "full" retains every scalar field but never enables extra
    # model forwards.
    config.rise.metrics_profile = "compact"
    # Deprecated compatibility fields. Training no longer reads these
    # switches; they are retained so historical YAML overlays parse.
    config.rise.direction_diagnostic_repeats = 1
    config.rise.direction_diagnostic_every = 0
    config.rise.direction_diagnostic_sigma_bins = False
    config.rise.prompt_gradient_diagnostic_every = 0
    config.rise.prompt_gradient_diagnostic_max_groups = 0
    # Explicitly override the reward optimizer/scheduler LR after a full
    # checkpoint resume. Zero preserves the checkpointed LR.
    config.rise.reward_fake_resume_lr = 0.0
    # Ordinary resumes restore the complete reward field exactly.  A
    # deliberate stage transition can instead synchronize the online reward
    # field and its EMA with the resumed fake_score while retaining cumulative
    # global/reward step and scheduler state.
    config.rise.reward_field_resume_state = "restore"
    # Joint-trajectory RISE samples the continuous field-fitting/DMD query
    # time independently of the fixed four-step student trajectory.
    config.rise.field_time_sampling = "shifted_uniform"
    config.rise.field_time_shift = 3.0
    # Select cached inference states for the differentiable student projection.
    # This is independent of field_time_sampling and never changes the rollout.
    config.rise.trajectory_state_sampling = "uniform"
    config.rise.trajectory_state_anneal_steps = 1500
    if name == "sana_1600m_1024":
        config.base_model = "sana_1600m"
        config.prompt_encoding = "sana_complex_instruction"
        config.max_sequence_length = 300
        config.height = config.width = 1024
        config.run_name = "rise_dmd_sana_1600m_1024"
        config.pretrained.model = os.path.expanduser(os.getenv(
            "SANA_MODEL_PATH", "~/cache/models/Sana_1600M_1024px_BF16_diffusers"
        ))
    return config
