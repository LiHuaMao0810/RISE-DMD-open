"""Adapter-only resumable checkpoints and exported inference bundles."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file


CHECKPOINT_FORMAT = "rise_dmd_v3"
LEGACY_CHECKPOINT_FORMAT = "rise_dmd_v2"
ADAPTER_FILE_NAMES = {
    "default": "student.safetensors",
    "fake_score": "fake_score.safetensors",
    "reward_fake": "reward_fake.safetensors",
}
LEGACY_ADAPTER_FILE_NAMES = {
    "default": "student.safetensors",
    "fake_score": "fake_teacher.safetensors",
    "reward_fake": "reward_fake.safetensors",
}
PEFT_ADAPTER_FILE = "adapter_model.safetensors"


def config_fingerprint(config) -> str:
    payload = json.dumps(config.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _adapter_path(root: Path, adapter: str) -> Path:
    try:
        filename = ADAPTER_FILE_NAMES[adapter]
    except KeyError as error:
        raise ValueError(f"unknown adapter {adapter!r}") from error
    return root / filename


def read_checkpoint_state(path: Path) -> dict:
    state_path = Path(path) / "state.json"
    if not state_path.is_file():
        raise RuntimeError(f"checkpoint is missing state.json: {path}")
    return json.loads(state_path.read_text(encoding="utf-8"))


def _require_format(state: dict) -> None:
    if state.get("format") not in {CHECKPOINT_FORMAT, LEGACY_CHECKPOINT_FORMAT}:
        raise RuntimeError(
            f"unsupported checkpoint format {state.get('format')!r}; "
            f"expected {CHECKPOINT_FORMAT!r} or {LEGACY_CHECKPOINT_FORMAT!r}"
        )


def resolve_student_adapter_file(root: Path, state: dict | None = None) -> Path:
    """Resolve the student LoRA safetensors path for training or exported bundles."""
    root = Path(root)
    if state is not None and state.get("adapter_file"):
        candidate = root / str(state["adapter_file"])
        if candidate.is_file():
            return candidate
    for name in ("student.safetensors", PEFT_ADAPTER_FILE):
        candidate = root / name
        if candidate.is_file():
            return candidate
    return root / "student.safetensors"


def _adapter_path_for_state(root: Path, adapter: str, state: dict) -> Path:
    if adapter == "default":
        return resolve_student_adapter_file(root, state)
    names = (
        LEGACY_ADAPTER_FILE_NAMES
        if state.get("format") == LEGACY_CHECKPOINT_FORMAT
        else ADAPTER_FILE_NAMES
    )
    try:
        return root / names[adapter]
    except KeyError as error:
        raise ValueError(
            f"checkpoint format {state.get('format')!r} has no adapter {adapter!r}"
        ) from error


def capture_rng_state():
    """Capture every process-local RNG used by the training runtime."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state().clone(),
        "cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def restore_rng_state(state):
    """Restore a state returned by :func:`capture_rng_state`."""
    if not isinstance(state, dict):
        raise ValueError("invalid RNG state")
    for key in ("python", "numpy", "torch", "cuda"):
        if key not in state:
            raise ValueError(f"RNG state is missing {key!r}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path,
    *,
    model,
    state,
    adapters,
    optimizers,
    schedulers,
    ema=None,
    reward_fake_ema=None,
    init_fake_score_ema=None,
    runtime_state=None,
):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    available = set(getattr(model, "peft_config", {}))
    for adapter in adapters:
        if adapter not in available:
            raise RuntimeError(f"cannot save missing adapter {adapter}")
        state_dict = get_peft_model_state_dict(model, adapter_name=adapter)
        save_file(
            {key: value.detach().cpu().contiguous() for key, value in state_dict.items()},
            _adapter_path(path, adapter),
        )
    torch.save(
        {
            "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
            "schedulers": {name: scheduler.state_dict() for name, scheduler in schedulers.items()},
            "ema": None if ema is None else ema.state_dict(),
            "reward_fake_ema": (
                None if reward_fake_ema is None else reward_fake_ema.state_dict()
            ),
            "init_fake_score_ema": (
                None if init_fake_score_ema is None else init_fake_score_ema.state_dict()
            ),
            "runtime_state": runtime_state,
        },
        path / "training.pt",
    )
    (path / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def load_runtime_state(path):
    """Load optional sampler/RNG state from a resumable checkpoint."""
    payload = torch.load(
        Path(path) / "training.pt", map_location="cpu", weights_only=False
    )
    return payload.get("runtime_state")


def load_adapters(
    path, model, *, adapters, expected_method=None, expected_base_model=None
):
    path = Path(path)
    state = read_checkpoint_state(path)
    _require_format(state)
    if expected_method is not None and state.get("method") != expected_method:
        raise RuntimeError(
            f"checkpoint method {state.get('method')!r} does not match {expected_method!r}"
        )
    recorded_base_model = state.get("base_model")
    if expected_base_model is not None:
        if recorded_base_model is None and expected_base_model not in {
            "sd3", "sd35_medium"
        }:
            raise RuntimeError(
                "legacy checkpoint without base_model metadata cannot initialize Sana"
            )
        if (
            recorded_base_model is not None
            and recorded_base_model != expected_base_model
        ):
            raise RuntimeError(
                f"checkpoint base model {recorded_base_model!r} does not match "
                f"{expected_base_model!r}"
            )
    available = set(getattr(model, "peft_config", {}))
    for adapter in adapters:
        adapter_path = _adapter_path_for_state(path, adapter, state)
        if not adapter_path.is_file():
            raise RuntimeError(f"checkpoint is missing adapter file for {adapter}")
        if adapter not in available:
            raise RuntimeError(f"model is missing adapter {adapter}")
        loaded = load_file(adapter_path)
        expected = get_peft_model_state_dict(model, adapter_name=adapter)
        if set(loaded) != set(expected):
            raise RuntimeError(
                f"adapter {adapter} key mismatch: "
                f"missing={sorted(set(expected) - set(loaded))}, "
                f"unexpected={sorted(set(loaded) - set(expected))}"
            )
        set_peft_model_state_dict(model, loaded, adapter_name=adapter)
    return state


def load_training_state(
    path, *, optimizers, schedulers, ema=None, reward_fake_ema=None,
    init_fake_score_ema=None,
):
    # Trusted training checkpoints include optimizer and RNG Python objects.
    payload = torch.load(
        Path(path) / "training.pt", map_location="cpu", weights_only=False
    )
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(payload["optimizers"][name])
    for name, scheduler in schedulers.items():
        scheduler.load_state_dict(payload["schedulers"][name])
    if ema is not None and payload.get("ema") is not None:
        ema.load_state_dict(payload["ema"])
    if reward_fake_ema is not None and payload.get("reward_fake_ema") is not None:
        reward_fake_ema.load_state_dict(payload["reward_fake_ema"])
    if init_fake_score_ema is not None:
        if payload.get("init_fake_score_ema") is None:
            raise RuntimeError("checkpoint has no init_fake_score_ema state")
        init_fake_score_ema.load_state_dict(payload["init_fake_score_ema"])


def load_selected_training_state(
    path, *, optimizer_names, optimizers, schedulers, ema=None, reward_fake_ema=None
):
    """Restore shared DMD state while leaving method-specific state fresh."""
    payload = torch.load(
        Path(path) / "training.pt", map_location="cpu", weights_only=False
    )
    for name in optimizer_names:
        if name not in optimizers or name not in schedulers:
            raise RuntimeError(f"target method is missing optimizer or scheduler {name!r}")
        if name not in payload["optimizers"] or name not in payload["schedulers"]:
            raise RuntimeError(f"initialization checkpoint is missing training state {name!r}")
        optimizers[name].load_state_dict(payload["optimizers"][name])
        schedulers[name].load_state_dict(payload["schedulers"][name])
    if ema is not None and payload.get("ema") is not None:
        ema.load_state_dict(payload["ema"])
    if reward_fake_ema is not None and payload.get("reward_fake_ema") is not None:
        reward_fake_ema.load_state_dict(payload["reward_fake_ema"])
