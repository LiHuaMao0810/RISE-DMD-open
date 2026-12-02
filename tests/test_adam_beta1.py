"""Tests for per-adapter Adam beta1 overrides and checkpoint-restore persistence."""

from __future__ import annotations

import pytest
import torch

from configs.loader import validate_config
from configs.presets import get_config
from rise_dmd.backbone import (
    BaseTrainer,
    override_optimizer_beta1,
    resolve_adam_beta1,
)
from rise_dmd.checkpoint import load_selected_training_state, load_training_state


def test_resolve_adam_beta1_sentinel_and_bounds():
    assert resolve_adam_beta1(0.9, -1.0) == pytest.approx(0.9)
    assert resolve_adam_beta1(0.9, 0.0) == pytest.approx(0.0)
    assert resolve_adam_beta1(0.9, 0.5) == pytest.approx(0.5)
    for invalid in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="adam_beta1"):
            resolve_adam_beta1(0.9, invalid)


def test_validate_config_checks_per_adapter_adam_beta1():
    cfg = get_config("sd35m_512")
    cfg.expected_world_size = 8
    cfg.rise.reward = "multi"
    cfg.rise.reward_weights = {"pickscore": 1.0}
    cfg.fake_score.adam_beta1 = 0.0
    validate_config(cfg)

    cfg.fake_score.adam_beta1 = 1.0
    with pytest.raises(ValueError, match="fake_score.adam_beta1"):
        validate_config(cfg)


def test_override_optimizer_beta1_preserves_beta2_and_handles_wrapper():
    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([param], lr=2e-5, betas=(0.9, 0.999))

    class Wrapper:
        def __init__(self, inner):
            self.optimizer = inner

    wrapped = Wrapper(opt)
    override_optimizer_beta1(wrapped, 0.0)
    assert opt.param_groups[0]["betas"] == (0.0, 0.999)

    with pytest.raises(ValueError, match="adam_beta1"):
        override_optimizer_beta1(opt, -0.5)


def test_reapply_beta1_survives_load_state_dict(tmp_path):
    """PyTorch load_state_dict overwrites param-group betas; reapply must restore 0.0."""
    p_student = torch.nn.Parameter(torch.ones(2))
    p_fake = torch.nn.Parameter(torch.ones(2))
    src_student = torch.optim.AdamW([p_student], lr=2e-5, betas=(0.9, 0.999))
    src_fake = torch.optim.AdamW([p_fake], lr=2e-5, betas=(0.9, 0.999))
    # Populate moments so state_dict is non-empty.
    (p_student.sum() + p_fake.sum()).backward()
    src_student.step()
    src_fake.step()
    sched_s = torch.optim.lr_scheduler.LambdaLR(src_student, lambda _: 1.0)
    sched_f = torch.optim.lr_scheduler.LambdaLR(src_fake, lambda _: 1.0)
    torch.save(
        {
            "optimizers": {"student": src_student.state_dict(), "fake_score": src_fake.state_dict()},
            "schedulers": {"student": sched_s.state_dict(), "fake_score": sched_f.state_dict()},
            "ema": None,
            "reward_fake_ema": None,
            "runtime_state": None,
        },
        tmp_path / "training.pt",
    )

    trainer = object.__new__(BaseTrainer)
    trainer.resolved_adam_beta1 = {"student": 0.9, "fake_score": 0.0}
    q_student = torch.nn.Parameter(torch.ones(2))
    q_fake = torch.nn.Parameter(torch.ones(2))
    trainer.optimizers = {
        "student": torch.optim.AdamW([q_student], lr=2e-5, betas=(0.9, 0.999)),
        "fake_score": torch.optim.AdamW([q_fake], lr=2e-5, betas=(0.0, 0.999)),
    }
    trainer.schedulers = {
        "student": torch.optim.lr_scheduler.LambdaLR(trainer.optimizers["student"], lambda _: 1.0),
        "fake_score": torch.optim.lr_scheduler.LambdaLR(trainer.optimizers["fake_score"], lambda _: 1.0),
    }

    # Full training state load reverts fake_score betas to 0.9 until reapplied.
    load_training_state(tmp_path, optimizers=trainer.optimizers, schedulers=trainer.schedulers)
    assert trainer._live_adam_beta1("fake_score") == pytest.approx(0.9)
    trainer._reapply_resolved_adam_beta1()
    assert trainer._live_adam_beta1("student") == pytest.approx(0.9)
    assert trainer._live_adam_beta1("fake_score") == pytest.approx(0.0)

    # Selected warm-start load also reverts until reapplied.
    load_selected_training_state(
        tmp_path,
        optimizer_names=("student", "fake_score"),
        optimizers=trainer.optimizers,
        schedulers=trainer.schedulers,
    )
    assert trainer._live_adam_beta1("fake_score") == pytest.approx(0.9)
    trainer._reapply_resolved_adam_beta1(names=("student", "fake_score"))
    assert trainer._live_adam_beta1("student") == pytest.approx(0.9)
    assert trainer._live_adam_beta1("fake_score") == pytest.approx(0.0)
