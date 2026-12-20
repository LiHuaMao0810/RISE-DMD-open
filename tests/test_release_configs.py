import json

import pytest

from configs.loader import get_config
from rise_dmd.checkpoint import CHECKPOINT_FORMAT, load_adapters
from rise_dmd.models.model_adapters import SanaModelAdapter, create_model_adapter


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


@pytest.mark.parametrize("recipe", ["rise_pickapic", "dmd_warmup_4000"])
def test_backbone_only_changes(recipe):
    sd, sana = [get_config(f"configs/{model}/{recipe}.yaml") for model in ("sd35", "sana")]
    assert isinstance(create_model_adapter(sana.base_model, sana), SanaModelAdapter)
    assert (sd.width, sana.width, sana.height, sana.max_sequence_length) == (512, 1024, 1024, 300)
    assert sd.fake_score.adam_beta1 == 0.0
    assert sana.fake_score.adam_beta1 == 0.0
    if recipe == "rise_pickapic":
        assert sd.student.adam_beta1 == 0.0
        assert sana.student.adam_beta1 == 0.0
        assert sd.rise.mode == "alternating_reward_dmd"
        assert sd.rise.alternating_dmd_rounds == 3
        assert sd.rise.alternating_dmd_batch_size_per_device == 16
        assert sd.rise.reference == "frozen_init_fake_score"
        assert sana.rise.reference == "frozen_init_fake_score"
        assert sana.initialize_from.endswith("/SANA_DMD4000")
        assert sana.rise.train_batch_size_per_device == 12
        assert sd.train.run_step_origin == 0 and sd.train.max_steps == 500
        assert sana.train.run_step_origin == 0 and sana.train.max_steps == 400
        assert sd.rise.reward_fake_adam_beta1 == 0.9
        assert sd.rise.rollout_groups_per_batch == 8
        assert sd.rise.score_groups_per_batch == 8
        assert sd.rise.vae_decode_batch_size_per_device == 6
        assert sana.rise.rollout_groups_per_batch == 1
    else:
        assert sd.student.adam_beta1 == -1.0
        assert sana.train.max_steps == 4000 and sana.train.student_update_ratio == 5
        assert sana.sample.per_device_batch_size == 16
        assert sd.sample.per_device_batch_size == 16

    def shared_settings(config):
        fields = config.to_dict()
        for key in (
            "width",
            "height",
            "base_model",
            "prompt_encoding",
            "max_sequence_length",
            "initialize_from",
            "run_name",
            "config_source",
        ):
            del fields[key]
        del fields["pretrained"]["model"]
        for key in (
            "rollout_groups_per_batch",
            "score_groups_per_batch",
            "vae_decode_batch_size_per_device",
        ):
            fields["rise"].pop(key, None)
        if recipe == "rise_pickapic":
            fields["train"].pop("max_steps", None)
        return fields

    assert shared_settings(sd) == shared_settings(sana)


def test_ocr_training_microbatch_and_fake_beta1():
    config = get_config("configs/sd35/rise_ocr.yaml")
    assert config.rise.mode == "alternating_reward_dmd"
    assert config.rise.alternating_dmd_rounds == 3
    assert config.rise.alternating_dmd_batch_size_per_device == 16
    assert config.rise.reference == "frozen_init_fake_score"
    assert config.rise.reference_weight == pytest.approx(0.01)
    assert config.rise.train_batch_size_per_device == 12
    assert config.sample.per_device_batch_size == 3
    assert config.rise.vae_decode_batch_size_per_device == 6
    assert config.fake_score.adam_beta1 == 0.0
    assert config.student.adam_beta1 == 0.0
    assert config.rise.reward_fake_adam_beta1 == 0.9
    assert config.rise.reward_fake_ema_decay_type == "type1"
    assert config.train.run_step_origin == 0
    assert config.train.max_steps == 400


def test_sana_rejects_sd35_checkpoint(tmp_path):
    (tmp_path / "state.json").write_text(
        json.dumps(dict(format=CHECKPOINT_FORMAT, base_model="sd35_medium", method="dmd"))
    )
    with pytest.raises(RuntimeError, match="base model"):
        load_adapters(tmp_path, None, adapters=["default"], expected_base_model="sana_1600m")
