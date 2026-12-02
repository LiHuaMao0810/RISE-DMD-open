#!/usr/bin/env python3
"""Export a self-describing, sanitized student inference or warm-up checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.loader import BASE_MODEL_DEFAULT_REPOS, BASE_MODEL_TO_PRESET
from configs.presets import get_config as get_preset
from rise_dmd.checkpoint import (
    CHECKPOINT_FORMAT,
    PEFT_ADAPTER_FILE,
    resolve_student_adapter_file,
)
from rise_dmd.models.model_adapters import create_model_adapter


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_optional_run_config(source: Path, explicit_config: Path | None) -> dict:
    candidates = []
    if explicit_config is not None:
        candidates.append(explicit_config)
    else:
        # Standard layout: <run_dir>/checkpoints/checkpoint-step-XXXXXX/
        candidates.append(source.parent.parent / "config.yaml")
        candidates.append(source.parent / "config.yaml")
    for candidate in candidates:
        if candidate.is_file():
            payload = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
    return {}


def _resolve_release_metadata(source: Path, state: dict, run_cfg: dict) -> dict:
    base_model = str(state.get("base_model") or run_cfg.get("base_model") or "sd35_medium")
    if base_model == "sd3":
        base_model = "sd35_medium"
    if base_model not in BASE_MODEL_TO_PRESET:
        raise ValueError(f"unsupported base_model {base_model!r}")
    preset = get_preset(BASE_MODEL_TO_PRESET[base_model])
    adapter = create_model_adapter(base_model, preset)

    student_cfg = run_cfg.get("student") or {}
    recorded_lora = state.get("lora") or {}
    include_ff = bool(
        recorded_lora.get(
            "include_ff",
            student_cfg.get("lora_include_ff", preset.student.lora_include_ff),
        )
    )
    rank = int(
        recorded_lora.get(
            "rank",
            student_cfg.get("lora_rank", preset.student.lora_rank),
        )
    )
    alpha = int(
        recorded_lora.get(
            "alpha",
            student_cfg.get("lora_alpha", preset.student.lora_alpha),
        )
    )
    target_modules = sorted(
        recorded_lora.get("target_modules")
        or adapter.get_lora_target_modules(include_ff)
    )

    resolution = state.get("resolution") or [
        int(run_cfg.get("height", preset.height)),
        int(run_cfg.get("width", preset.width)),
    ]
    scheduler = state.get("scheduler") or run_cfg.get("runtime_scheduler") or {
        "name": "flow_match_euler",
        "class": "FlowMatchEulerDiscreteScheduler",
        "shift": float(run_cfg.get("scheduler_shift", preset.scheduler_shift)),
    }
    prompt_encoding = str(
        state.get("prompt_encoding")
        or run_cfg.get("prompt_encoding")
        or preset.prompt_encoding
    )
    max_seq_len = int(
        state.get("max_sequence_length")
        or run_cfg.get("max_sequence_length")
        or preset.max_sequence_length
    )
    return {
        "format": str(state.get("format") or CHECKPOINT_FORMAT),
        "method": str(state["method"]),
        "base_model": base_model,
        "base_model_repo": BASE_MODEL_DEFAULT_REPOS[base_model],
        "global_step": int(state["global_step"]),
        "resolution": [int(resolution[0]), int(resolution[1])],
        "default_nfe": 4,
        "scheduler": {
            "name": str(scheduler.get("name", "flow_match_euler")),
            "class": str(scheduler.get("class", "FlowMatchEulerDiscreteScheduler")),
            "shift": float(scheduler.get("shift", 3.0)),
        },
        "prompt_encoding": prompt_encoding,
        "max_sequence_length": max_seq_len,
        "lora": {
            "rank": rank,
            "alpha": alpha,
            "target_modules": target_modules,
            "include_ff": include_ff,
        },
        "weight_source": "online_student",
    }


def _peft_adapter_config(metadata: dict) -> dict:
    lora = metadata["lora"]
    return {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": metadata["base_model_repo"],
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": int(lora["alpha"]),
        "lora_dropout": 0.0,
        "r": int(lora["rank"]),
        "target_modules": list(lora["target_modules"]),
    }


def export(
    source: Path,
    destination: Path,
    *,
    config_path: Path | None = None,
    include_warmup_state: bool = False,
    recipe: str = "",
):
    source = Path(source)
    destination = Path(destination)
    state = json.loads((source / "state.json").read_text(encoding="utf-8"))
    if state.get("method") not in {"dmd", "rise_dmd"}:
        raise ValueError("Expected DMD or RISE-DMD weights")
    if include_warmup_state and state.get("method") != "dmd":
        raise ValueError("--include-warmup-state is supported only for clean DMD checkpoints")
    if destination.exists():
        raise FileExistsError(destination)

    student_src = resolve_student_adapter_file(source, state)
    if not student_src.is_file():
        raise FileNotFoundError(f"missing student weights: {student_src}")
    run_cfg = _load_optional_run_config(source, config_path)
    metadata = _resolve_release_metadata(source, state, run_cfg)
    if recipe:
        metadata["recipe"] = str(recipe)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        if include_warmup_state:
            for required in ("fake_score.safetensors", "training.pt"):
                if not (source / required).is_file():
                    raise FileNotFoundError(
                        f"--include-warmup-state requires {source / required}"
                    )
                shutil.copyfile(source / required, stage / required)
            adapter_filename = "student.safetensors"
            shutil.copyfile(student_src, stage / adapter_filename)
            metadata["bundle_type"] = "dmd_warmup_full"
        else:
            adapter_filename = PEFT_ADAPTER_FILE
            shutil.copyfile(student_src, stage / adapter_filename)
            metadata["bundle_type"] = "student_inference"

        metadata["adapter_file"] = adapter_filename
        metadata["adapter_sha256"] = _sha256(stage / adapter_filename)
        (stage / "adapter_config.json").write_text(
            json.dumps(_peft_adapter_config(metadata), indent=2) + "\n",
            encoding="utf-8",
        )
        (stage / "state.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        stage.rename(destination)
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Training checkpoint directory")
    parser.add_argument("destination", type=Path, help="New destination directory")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional resolved run config.yaml for metadata fallback",
    )
    parser.add_argument(
        "--include-warmup-state",
        action="store_true",
        help="Also export fake_score.safetensors and training.pt for DMD warm-up release",
    )
    parser.add_argument(
        "--recipe",
        default="",
        help="Optional recipe identifier recorded in state.json (e.g. configs/sd35/rise_pickapic.yaml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export(
        args.source,
        args.destination,
        config_path=args.config,
        include_warmup_state=args.include_warmup_state,
        recipe=args.recipe,
    )
