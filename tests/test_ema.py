import pytest
import torch
from types import SimpleNamespace

from rise_dmd.models.ema import EMAModuleWrapper
from rise_dmd.rise_trainer import (
    RISEDMDTrainer as RISEDMD,
    diffusion_nft_ema_decay_type,
    diffusion_nft_old_policy_decay,
    resolve_reward_fake_ema_decay,
)


def test_fixed_decay_uses_exact_decay_on_first_update():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    ema = EMAModuleWrapper(
        [parameter], decay=0.9, update_step_interval=1, warmup=False
    )
    with torch.no_grad():
        parameter.fill_(1.0)
    ema.step([parameter], optimization_step=0)
    assert ema.get_current_decay(0) == pytest.approx(0.9)
    assert ema.ema_parameters[0].item() == pytest.approx(0.1)


def test_fixed_decay_updates_once_per_step():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    ema = EMAModuleWrapper(
        [parameter], decay=0.9, update_step_interval=1, warmup=False
    )
    with torch.no_grad():
        parameter.fill_(1.0)
    ema.step([parameter], optimization_step=0)
    ema.step([parameter], optimization_step=0)
    assert ema.ema_parameters[0].item() == pytest.approx(0.19)


def test_default_ema_warmup_remains_compatible():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    ema = EMAModuleWrapper([parameter], decay=0.9)
    assert ema.get_current_decay(0) == pytest.approx(0.1)



def test_diffusion_nft_ema_warmup_reaches_decay_cap():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    ema = EMAModuleWrapper([parameter], decay=0.9, warmup=True)
    assert ema.get_current_decay(0) == pytest.approx(0.1)
    assert ema.get_current_decay(9) == pytest.approx(10.0 / 19.0)
    assert ema.get_current_decay(80) == pytest.approx(0.9)
    assert ema.get_current_decay(1000) == pytest.approx(0.9)


def test_diffusion_nft_ema_warmup_uses_step_specific_decay():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    ema = EMAModuleWrapper([parameter], decay=0.9, warmup=True)
    with torch.no_grad():
        parameter.fill_(1.0)
    ema.step([parameter], optimization_step=0)
    assert ema.ema_parameters[0].item() == pytest.approx(0.9)
    with torch.no_grad():
        parameter.fill_(2.0)
    ema.step([parameter], optimization_step=1)
    # At optimization step 1, decay is 2/11 and the update coefficient is 9/11.
    assert ema.ema_parameters[0].item() == pytest.approx(
        0.9 + (9.0 / 11.0) * (2.0 - 0.9)
    )


def test_reward_old_fake_score_ema_restores_online_parameters():
    method = object.__new__(RISEDMD)
    parameter = torch.nn.Parameter(torch.tensor(3.0))
    method.fake_params = [parameter]
    method.fake_score_ema = EMAModuleWrapper(
        [parameter], decay=0.9, warmup=False
    )
    with torch.no_grad():
        parameter.fill_(1.0)
    method.fake_score_ema.sync_with_model(method.fake_params)
    with torch.no_grad():
        parameter.fill_(3.0)
    method._frozen_adapter_forward = lambda _name, hidden, _timestep, _kwargs: (
        hidden.new_full(hidden.shape, float(parameter.detach()))
    )
    hidden = torch.zeros(1, 1)
    prediction = method._frozen_fake_score_forward(
        hidden, torch.ones(1), {}, use_ema=True
    )
    assert prediction.item() == pytest.approx(1.0)
    assert parameter.item() == pytest.approx(3.0)
    assert not prediction.requires_grad



def test_reward_fake_ema_is_the_only_old_field_and_restores_parameters():
    method = object.__new__(RISEDMD)
    parameter = torch.nn.Parameter(torch.tensor(3.0))
    method.reward_params = [parameter]
    method.reward_fake_ema = EMAModuleWrapper(
        [parameter], decay=0.5, warmup=False
    )
    with torch.no_grad():
        parameter.fill_(1.0)
    method.reward_fake_ema.sync_with_model(method.reward_params)
    with torch.no_grad():
        parameter.fill_(3.0)
    method._frozen_adapter_forward = lambda _name, hidden, _timestep, _kwargs: (
        hidden.new_full(hidden.shape, float(parameter.detach()))
    )
    hidden = torch.zeros(1, 1)
    prediction = method._frozen_reward_fake_ema_forward(
        hidden, torch.ones(1), {}
    )
    assert prediction.item() == pytest.approx(1.0)
    assert parameter.item() == pytest.approx(3.0)
    assert not prediction.requires_grad


@pytest.mark.parametrize(
    ("step", "expected"),
    [(0, 0.0), (1, 0.001), (499, 0.499), (500, 0.5), (5000, 0.5)],
)
def test_diffusion_nft_old_policy_decay_schedule(step, expected):
    assert diffusion_nft_old_policy_decay(step) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("step", "expected"),
    [(0, 0.0), (74, 0.0), (75, 0.0), (76, 0.0075), (209, 0.999), (5000, 0.999)],
)
def test_diffusion_nft_ocr_old_policy_decay_schedule(step, expected):
    assert diffusion_nft_old_policy_decay(step, 2) == pytest.approx(expected)


def test_diffusion_nft_decay_type_auto_uses_prompt_dataset():
    assert diffusion_nft_ema_decay_type("general_ocr") == 2
    assert diffusion_nft_ema_decay_type("geneval") == 1
    assert diffusion_nft_ema_decay_type("text") == 1


def test_diffusion_nft_decay_type_can_be_explicitly_overridden():
    assert diffusion_nft_ema_decay_type("general_ocr", "type1") == 1
    assert diffusion_nft_ema_decay_type("text", "type2") == 2


def test_diffusion_nft_decay_type_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be auto, type1, or type2"):
        diffusion_nft_ema_decay_type("general_ocr", "invalid")


@pytest.mark.parametrize("step", [0, 1, 500, 5000])
def test_reward_fake_ema_fixed_schedule_ignores_step(step):
    assert resolve_reward_fake_ema_decay(step, "fixed", 0.5) == pytest.approx(0.5)


def test_reward_fake_ema_dynamic_schedule_matches_official_schedule():
    for step in [0, 1, 499, 500, 5000]:
        assert resolve_reward_fake_ema_decay(
            step, "dynamic", 0.5
        ) == pytest.approx(diffusion_nft_old_policy_decay(step))


def test_ema_step_accepts_explicit_old_policy_decay():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    ema = EMAModuleWrapper([parameter], decay=0.5, warmup=False)
    with torch.no_grad():
        parameter.fill_(1.0)
    ema.step([parameter], optimization_step=0, decay_override=0.0)
    assert ema.ema_parameters[0].item() == pytest.approx(1.0)
    with torch.no_grad():
        parameter.fill_(3.0)
    ema.step([parameter], optimization_step=1, decay_override=0.5)
    assert ema.ema_parameters[0].item() == pytest.approx(2.0)
    with pytest.raises(ValueError, match="decay"):
        ema.step([parameter], optimization_step=2, decay_override=1.0)
