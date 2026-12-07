"""Focused tests for mandatory frozen_init_fake_score reference and 1:3 alternating RISE."""

from contextlib import nullcontext
import copy
from types import SimpleNamespace as NS

from accelerate.utils import DistributedType
from diffusers import FlowMatchEulerDiscreteScheduler
import pytest
import torch

from configs.loader import get_config, validate_config
from rise_dmd.checkpoint import (
    load_selected_training_state,
    load_training_state,
    save_checkpoint,
)
from rise_dmd.data.datasets import DistributedKRepeatSampler
from rise_dmd.models.ema import EMAModuleWrapper
from rise_dmd.rise_trainer import DiffusionNFTLossConfig, RISEDMDTrainer


@pytest.fixture(autouse=True)
def asset_paths(monkeypatch, tmp_path):
    for key in (
        "SANA_MODEL_PATH",
        "SD35_MODEL_PATH",
        "SANA_DMD4000",
        "DMD4000",
        "PICK_DATA",
        "OCR_DATA",
        "RISE_OUTPUT",
    ):
        monkeypatch.setenv(key, str(tmp_path / key))


def test_loader_rejects_frozen_base_and_requires_frozen_init_fake_score():
    cfg = get_config("configs/sd35/rise_ocr.yaml")
    assert cfg.rise.reference == "frozen_init_fake_score"

    bad = copy.deepcopy(cfg)
    bad.rise.reference = "frozen_base"
    with pytest.raises(ValueError, match="frozen_init_fake_score"):
        validate_config(bad)


def test_frozen_init_fake_score_forward_is_immutable_and_restores_online():
    trainer = object.__new__(RISEDMDTrainer)
    fake_param = torch.nn.Parameter(torch.full((2, 2), 1.5))
    trainer.fake_params = [fake_param]
    trainer.init_fake_score_ema = EMAModuleWrapper(
        trainer.fake_params, decay=1.0, update_step_interval=1, warmup=False
    )
    with torch.no_grad():
        fake_param.fill_(9.0)

    seen = []

    def fake_forward(name, hidden, timestep, model_kwargs):
        seen.append(name)
        return hidden * trainer.fake_params[0].mean()

    trainer._frozen_adapter_forward = fake_forward
    out = trainer._frozen_init_fake_score_forward(torch.ones(2, 4, 4, 4), torch.full((2,), 500.0), {})
    assert seen == ["fake_score"]
    torch.testing.assert_close(out, torch.full_like(out, 1.5))
    torch.testing.assert_close(fake_param.detach(), torch.full((2, 2), 9.0))


def test_init_fake_score_ema_checkpoint_roundtrip_and_fail_closed(tmp_path):
    class DummyModel:
        peft_config = {}

    p0 = [torch.nn.Parameter(torch.tensor([1.25, -0.5]))]
    snap = EMAModuleWrapper(p0, decay=1.0, update_step_interval=1, warmup=False)
    opt = torch.optim.AdamW(p0, lr=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)

    ckpt_ok = tmp_path / "ckpt_ok"
    save_checkpoint(
        ckpt_ok,
        model=DummyModel(),
        state={"format": 1, "global_step": 100},
        adapters=(),
        optimizers={"fake_score": opt},
        schedulers={"fake_score": sch},
        init_fake_score_ema=snap,
    )

    p1 = [torch.nn.Parameter(torch.tensor([9.0, 9.0]))]
    snap_loaded = EMAModuleWrapper(p1, decay=1.0, update_step_interval=1, warmup=False)
    opt1 = torch.optim.AdamW(p1, lr=1e-3)
    sch1 = torch.optim.lr_scheduler.LambdaLR(opt1, lambda _: 1.0)
    load_training_state(
        ckpt_ok,
        optimizers={"fake_score": opt1},
        schedulers={"fake_score": sch1},
        init_fake_score_ema=snap_loaded,
    )
    torch.testing.assert_close(snap_loaded.ema_parameters[0], torch.tensor([1.25, -0.5]))

    ckpt_missing = tmp_path / "ckpt_missing"
    save_checkpoint(
        ckpt_missing,
        model=DummyModel(),
        state={"format": 1, "global_step": 100},
        adapters=(),
        optimizers={"fake_score": opt},
        schedulers={"fake_score": sch},
        init_fake_score_ema=None,
    )
    with pytest.raises(RuntimeError, match="init_fake_score_ema"):
        load_training_state(
            ckpt_missing,
            optimizers={"fake_score": opt1},
            schedulers={"fake_score": sch1},
            init_fake_score_ema=snap_loaded,
        )
    load_selected_training_state(
        ckpt_missing,
        optimizer_names=("fake_score",),
        optimizers={"fake_score": opt1},
        schedulers={"fake_score": sch1},
    )


def test_sampler_draw_mixed_batch_returns_distinct_indices():
    dataset = list(range(200))
    sampler = DistributedKRepeatSampler(
        dataset, batch_size=3, k=24, num_replicas=8, rank=0, seed=42
    )
    batch = sampler.draw_mixed_batch(16)
    assert len(batch) == 16
    assert len(set(batch)) == 16


def test_alternating_1_to_3_step_executes_1_reward_and_3_dmd_updates():
    trainer = object.__new__(RISEDMDTrainer)
    trainer.config = get_config("configs/sd35/rise_ocr.yaml")
    trainer.config.rise.buffer_groups = 1
    trainer.config.rise.train_batch_size_per_device = 3
    trainer.config.rise.alternating_dmd_batch_size_per_device = 4
    trainer.config.rise.text_encoder_offload = False
    trainer.device, trainer.dtype = torch.device("cpu"), torch.float32
    trainer.pipeline = NS(scheduler=FlowMatchEulerDiscreteScheduler(shift=3))
    trainer.transformer = None
    trainer.ema = None
    trainer.student_params = [torch.nn.Parameter(torch.tensor(0.3))]
    trainer.fake_params = [torch.nn.Parameter(torch.tensor(0.2))]
    trainer.reward_params = [torch.nn.Parameter(torch.tensor(0.1))]
    trainer.optimizers = {
        n: torch.optim.AdamW(p, lr=1e-2)
        for n, p in [
            ("student", trainer.student_params),
            ("fake_score", trainer.fake_params),
            ("reward_fake", trainer.reward_params),
        ]
    }
    trainer.schedulers = {
        n: torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        for n, opt in trainer.optimizers.items()
    }
    trainer.reward_fake_ema = EMAModuleWrapper(trainer.reward_params, decay=0.5, warmup=False)
    trainer.init_fake_score_ema = EMAModuleWrapper(trainer.fake_params, decay=1.0, warmup=False)
    trainer.nft_config = DiffusionNFTLossConfig(beta=1.0, advantage_clip_max=3.0, reference_weight=0.01)
    trainer.algorithm_state = {
        "reward_optimizer_step": 0,
        "alternating_completed_globals": 0,
        "alternating_completed_dmd_rounds": 0,
        "alternating_cycle_complete": True,
    }
    trainer.reward_fake_ema_decay_type = 1
    trainer.reward_buffer = []
    trainer.accelerator = NS(
        num_processes=8,
        process_index=0,
        distributed_type=DistributedType.NO,
        autocast=lambda: nullcontext(),
        reduce=lambda x, reduction: x,
        backward=lambda loss: loss.backward(),
        clip_grad_norm_=lambda params, max_norm: torch.nn.utils.clip_grad_norm_(params, max_norm),
    )
    trainer._sync_context = lambda sync: nullcontext()
    trainer._collect_rollout_buffer = lambda groups: setattr(trainer, "reward_buffer", [0])
    trainer._score_rollout_buffer = lambda: [torch.tensor(0.5)]
    trainer._finalize_buffer_advantages = lambda: {"reward_global_std": 0.1}
    trainer._make_microbatches = lambda step: [[0]]
    trainer._collate_entries = lambda entries: (
        torch.ones(3, 1, 2, 2),
        None,
        None,
        {},
        torch.tensor([-1.0, 0.0, 1.0]),
    )
    trainer.encode_prompts = lambda prompts: {"n": len(prompts)}
    trainer.prepare_latents = lambda b: torch.ones(b, 1, 2, 2)
    trainer.sample_target_index = lambda n: 0
    trainer._frozen_adapter_forward = lambda name, h, t, kw: torch.zeros_like(h)
    trainer._frozen_reward_fake_ema_forward = lambda h, t, kw: torch.ones_like(h) * 0.2
    trainer._frozen_init_fake_score_forward = lambda h, t, kw: torch.ones_like(h) * 0.1
    trainer.forward = lambda name, h, t, requires_grad=True, **kw: (
        h * trainer.reward_params[0]
        if name == "reward_fake"
        else h * trainer.fake_params[0]
        if name == "fake_score"
        else h * trainer.student_params[0]
    )
    trainer.student_rollout = lambda init, times, kw, tgt: NS(x0=init.clone())
    trainer.student_x0_forward = lambda rollout, kw: rollout.x0 * trainer.student_params[0]

    dmd_groups = [([f"p{r}_{i}" for i in range(4)], [{}] * 4) for r in range(3)]
    metrics = trainer.step([(["g0"] * 3, [{}] * 3)], global_step=0, dmd_groups=dmd_groups)

    assert metrics["phase"] == "alternating_reward_dmd_outer_step"
    assert metrics["reward_fake_updates"] == pytest.approx(1.0)
    assert metrics["student_updates"] == pytest.approx(3.0)
    assert metrics["fake_score_updates"] == pytest.approx(3.0)
    assert metrics["alternating_completed_globals"] == pytest.approx(1.0)
    assert metrics["alternating_completed_dmd_rounds"] == pytest.approx(3.0)
    assert metrics["dmd_training_samples"] == pytest.approx(3 * 4 * 8)
    assert trainer.algorithm_state["reward_optimizer_step"] == 1
    assert trainer.algorithm_state["alternating_cycle_complete"] is True
