"""Tests for self-describing checkpoint export, metadata validation, and inference config."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from configs.loader import build_inference_config
from rise_dmd.backbone import validate_student_lora_metadata
from rise_dmd.checkpoint import (
    CHECKPOINT_FORMAT,
    PEFT_ADAPTER_FILE,
    resolve_student_adapter_file,
)
from scripts.export_student import export
from scripts.sample import resolve_checkpoint_path


def _make_training_ckpt(root, *, method="rise_dmd", base_model="sd35_medium", step=4400):
    root.mkdir(parents=True, exist_ok=True)
    save_file({"weight": torch.zeros(2, 2)}, root / "student.safetensors")
    if method == "dmd":
        save_file({"weight": torch.zeros(2, 2)}, root / "fake_score.safetensors")
        torch.save({"optimizers": {}, "schedulers": {}, "runtime_state": {"version": 1}}, root / "training.pt")
    state = {
        "format": CHECKPOINT_FORMAT,
        "method": method,
        "base_model": base_model,
        "global_step": step,
        "scheduler": {"name": "flow_match_euler", "class": "FlowMatchEulerDiscreteScheduler", "shift": 3.0},
        "config_fingerprint": "deadbeef12345678",
    }
    (root / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return root


def test_export_inference_bundle_writes_peft_and_sanitized_state(tmp_path):
    src = _make_training_ckpt(tmp_path / "run" / "checkpoints" / "checkpoint-step-004400", method="rise_dmd", step=4400)
    dst = tmp_path / "exported" / "sd35-rise-ocr"
    meta = export(src, dst, recipe="configs/sd35/rise_ocr.yaml")

    assert (dst / PEFT_ADAPTER_FILE).is_file()
    assert not (dst / "training.pt").exists()
    assert not (dst / "fake_score.safetensors").exists()
    adapter_cfg = json.loads((dst / "adapter_config.json").read_text())
    state = json.loads((dst / "state.json").read_text())

    assert adapter_cfg["peft_type"] == "LORA"
    assert adapter_cfg["r"] == 32
    assert adapter_cfg["lora_alpha"] == 64
    assert adapter_cfg["base_model_name_or_path"] == "stabilityai/stable-diffusion-3.5-medium"
    assert state["bundle_type"] == "student_inference"
    assert state["adapter_file"] == PEFT_ADAPTER_FILE
    assert state["lora"]["rank"] == 32 and state["lora"]["alpha"] == 64
    assert state["resolution"] == [512, 512]
    assert state["recipe"] == "configs/sd35/rise_ocr.yaml"
    assert "config_fingerprint" not in state
    assert str(tmp_path) not in (dst / "state.json").read_text()
    assert resolve_student_adapter_file(dst, state) == dst / PEFT_ADAPTER_FILE
    assert meta["adapter_sha256"] == state["adapter_sha256"]


def test_export_warmup_bundle_preserves_training_state_and_peft_config(tmp_path):
    src = _make_training_ckpt(tmp_path / "dmd" / "checkpoint-step-004000", method="dmd", step=4000)
    dst = tmp_path / "exported" / "sd35-dmd-4000-warmup"
    export(src, dst, include_warmup_state=True, recipe="configs/sd35/dmd_warmup_4000.yaml")

    assert (dst / "student.safetensors").is_file()
    assert (dst / "fake_score.safetensors").is_file()
    assert (dst / "training.pt").is_file()
    assert (dst / "adapter_config.json").is_file()
    state = json.loads((dst / "state.json").read_text())
    assert state["bundle_type"] == "dmd_warmup_full"
    assert state["adapter_file"] == "student.safetensors"
    assert resolve_student_adapter_file(dst, state) == dst / "student.safetensors"


def test_build_inference_config_from_state_requires_no_training_env(monkeypatch, tmp_path):
    for var in ("PICK_DATA", "OCR_DATA", "DMD4000", "RISE_OUTPUT", "SD35_MODEL_PATH"):
        monkeypatch.delenv(var, raising=False)
    state = {
        "format": CHECKPOINT_FORMAT,
        "method": "rise_dmd",
        "base_model": "sd35_medium",
        "base_model_repo": "stabilityai/stable-diffusion-3.5-medium",
        "resolution": [512, 512],
        "scheduler": {"name": "flow_match_euler", "shift": 3.0},
        "lora": {"rank": 32, "alpha": 64, "include_ff": False},
    }
    cfg = build_inference_config(state)
    assert cfg.base_model == "sd35_medium"
    assert cfg.pretrained.model == "stabilityai/stable-diffusion-3.5-medium"
    assert (cfg.height, cfg.width) == (512, 512)
    assert cfg.student.lora_rank == 32 and cfg.student.lora_alpha == 64

    cfg_local = build_inference_config(state, base_model_path=str(tmp_path / "sd35"))
    assert cfg_local.pretrained.model == str(tmp_path / "sd35")


def test_validate_student_lora_metadata_catches_alpha_or_rank_mismatch():
    peft_cfg = SimpleNamespace(r=32, lora_alpha=64, target_modules={"to_q", "to_k", "to_v"})
    validate_student_lora_metadata(
        {"lora": {"rank": 32, "alpha": 64, "target_modules": ["to_k", "to_q", "to_v"]}},
        peft_cfg,
    )
    with pytest.raises(RuntimeError, match="LoRA alpha"):
        validate_student_lora_metadata(
            {"lora": {"rank": 32, "alpha": 32, "target_modules": ["to_q", "to_k", "to_v"]}},
            peft_cfg,
        )
    with pytest.raises(RuntimeError, match="LoRA rank"):
        validate_student_lora_metadata(
            {"lora": {"rank": 16, "alpha": 64, "target_modules": ["to_q", "to_k", "to_v"]}},
            peft_cfg,
        )


def test_resolve_checkpoint_path_supports_local_subfolder(tmp_path):
    sub = tmp_path / "repo" / "sd35-rise-pickapic"
    sub.mkdir(parents=True)
    assert resolve_checkpoint_path(str(tmp_path / "repo"), subfolder="sd35-rise-pickapic") == sub.resolve()
