#!/usr/bin/env python3
"""Check that a fresh installation exposes the public RISE-DMD interfaces."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
CONFIGS = (
    "configs/sd35/dmd_warmup_4000.yaml",
    "configs/sd35/rise_pickapic.yaml",
    "configs/sd35/rise_ocr.yaml",
    "configs/sana/dmd_warmup_4000.yaml",
    "configs/sana/rise_pickapic.yaml",
)
CORE_IMPORTS = (
    "configs.loader",
    "rise_dmd.methods",
    "rise_dmd.checkpoint",
    "rise_dmd.models.model_adapters",
    "rise_dmd.generator",
    "rise_dmd.dmd_warmup",
    "rise_dmd.rise_trainer",
)
REWARD_IMPORTS = (
    "rise_dmd.rewards.pickscore_scorer",
    "rise_dmd.rewards.clip_scorer",
    "rise_dmd.rewards.hpsv2_scorer",
)
ENTRYPOINTS = (
    "scripts/train.py",
    "scripts/sample.py",
    "scripts/evaluate.py",
    "scripts/export_student.py",
    "scripts/score_pick_checkpoints.py",
)
PACKAGE_NAMES = (
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "accelerate",
    "peft",
    "huggingface-hub",
    "numpy",
    "Pillow",
    "PyYAML",
    "safetensors",
    "ml-collections",
    "ImageReward",
    "hpsv2",
    "open-clip-torch",
    "Levenshtein",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("environment_report.json"),
        help="JSON report path, default: environment_report.json",
    )
    parser.add_argument(
        "--with-rewards",
        action="store_true",
        help="Check imports required by PickScore, CLIPScore and HPSv2.",
    )
    parser.add_argument(
        "--with-ocr",
        action="store_true",
        help="Check the isolated OCR worker interpreter and its packages.",
    )
    return parser.parse_args()


def check_import(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
        return {
            "name": name,
            "ok": True,
            "file": str(getattr(module, "__file__", "")),
            "version": getattr(module, "__version__", None),
        }
    except Exception as error:  # report every failure before exiting
        return {"name": name, "ok": False, "error": repr(error)}


def package_versions() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in PACKAGE_NAMES:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def configure_placeholder_paths() -> dict[str, str]:
    root = Path(tempfile.gettempdir()) / "rise-dmd-environment-check"
    paths = {
        "SD35_MODEL_PATH": str(root / "sd35-model"),
        "SANA_MODEL_PATH": str(root / "sana-model"),
        "DMD4000": str(root / "dmd4000"),
        "SANA_DMD4000": str(root / "sana-dmd4000"),
        "PICK_DATA": str(root / "pick-data"),
        "OCR_DATA": str(root / "ocr-data"),
        "RISE_OUTPUT": str(root / "outputs"),
    }
    for key, value in paths.items():
        os.environ.setdefault(key, value)
    return {key: os.environ[key] for key in paths}


def check_configs() -> list[dict[str, Any]]:
    from configs.loader import get_config

    results = []
    for relative_path in CONFIGS:
        try:
            config = get_config(str(REPOSITORY_ROOT / relative_path))
            results.append(
                {
                    "path": relative_path,
                    "ok": True,
                    "method": config.method,
                    "base_model": config.base_model,
                    "width": int(config.width),
                    "height": int(config.height),
                    "max_steps": int(config.train.max_steps),
                    "resolved_config": config.to_dict(),
                }
            )
        except Exception as error:
            results.append({"path": relative_path, "ok": False, "error": repr(error)})
    return results


def check_entrypoints() -> list[dict[str, Any]]:
    results = []
    for relative_path in ENTRYPOINTS:
        command = [sys.executable, str(REPOSITORY_ROOT / relative_path), "--help"]
        try:
            completed = subprocess.run(
                command,
                cwd=REPOSITORY_ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            results.append(
                {
                    "path": relative_path,
                    "ok": completed.returncode == 0,
                    "returncode": completed.returncode,
                    "stderr": completed.stderr[-1000:],
                }
            )
        except Exception as error:
            results.append({"path": relative_path, "ok": False, "error": repr(error)})
    return results


def check_ocr_worker() -> dict[str, Any]:
    interpreter_value = os.environ.get("RISE_OCR_WORKER_PYTHON")
    if not interpreter_value:
        return {
            "ok": False,
            "error": "RISE_OCR_WORKER_PYTHON is not set",
            "action": "Install requirements-ocr.txt in a separate venv and set RISE_OCR_WORKER_PYTHON.",
        }
    interpreter = Path(interpreter_value).expanduser().absolute()
    if not interpreter.is_file():
        return {"ok": False, "error": f"worker interpreter not found: {interpreter}"}
    pyvenv = interpreter.parent.parent / "pyvenv.cfg"
    if not pyvenv.is_file():
        return {"ok": False, "error": f"worker is not an isolated venv: {interpreter}"}
    command = [
        str(interpreter),
        "-c",
        "import paddle, paddleocr, modelscope; "
        "import importlib.metadata as m; "
        "print({k: (m.version(k) if k != 'torch' else None) for k in "
        "('paddlepaddle-gpu', 'paddleocr', 'modelscope', 'torch')})",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PYTHONNOUSERSITE": "1"},
        )
    except Exception as error:
        return {"ok": False, "interpreter": str(interpreter), "error": repr(error)}
    result: dict[str, Any] = {
        "ok": completed.returncode == 0,
        "interpreter": str(interpreter),
        "returncode": completed.returncode,
        "stdout": completed.stdout[-2000:],
        "stderr": completed.stderr[-2000:],
    }
    if completed.returncode != 0:
        return result

    try:
        import torch

        if not torch.cuda.is_available():
            return {**result, "ok": False, "error": "OCR smoke requires CUDA in the main environment"}
        from PIL import Image, ImageDraw, ImageFont
        from rise_dmd.rewards.ocr import OcrScorer

        record_dir = Path(
            os.environ.get(
                "RISE_OCR_WORKER_RECORD_DIR",
                tempfile.mkdtemp(prefix="rise-dmd-ocr-check-"),
            )
        ).expanduser().resolve()
        record_dir.mkdir(parents=True, exist_ok=True)
        os.environ["RISE_OCR_WORKER_RECORD_DIR"] = str(record_dir)
        image = Image.new("RGB", (960, 320), "white")
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 96
            )
        except OSError:
            font = ImageFont.load_default()
        draw.text((80, 90), "HELLO 123", fill="black", font=font)
        scorer = OcrScorer(device="cuda")
        try:
            scores = scorer([image], ['A sign with "HELLO 123" written on it'])
            result["smoke"] = {
                "target": "HELLO 123",
                "scores": [float(score) for score in scores],
                "record_dir": str(record_dir),
                "gpu": torch.cuda.get_device_name(0),
            }
            result["ok"] = bool(scores) and all(
                isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0
                for score in scores
            )
        finally:
            worker = getattr(scorer, "_worker", None)
            if worker is not None:
                worker.close()
    except Exception as error:
        result["ok"] = False
        result["error"] = repr(error)
    return result


def main() -> int:
    args = parse_args()
    placeholder_paths = configure_placeholder_paths()
    report: dict[str, Any] = {
        "python": {"executable": sys.executable, "version": sys.version},
        "repository": str(REPOSITORY_ROOT),
        "revision": None,
        "placeholder_paths": placeholder_paths,
        "packages": package_versions(),
        "torch": {},
        "imports": [],
        "configs": [],
        "entrypoints": [],
        "options": {"with_rewards": args.with_rewards, "with_ocr": args.with_ocr},
    }
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        report["revision"] = revision.stdout.strip() or None
    except OSError:
        report["revision"] = None

    try:
        import torch

        report["torch"] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": torch.cuda.device_count(),
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except Exception as error:
        report["torch"] = {"ok": False, "error": repr(error)}

    imports = list(CORE_IMPORTS)
    if args.with_rewards:
        imports.extend(REWARD_IMPORTS)
    report["imports"] = [check_import(name) for name in imports]
    report["configs"] = check_configs()
    report["entrypoints"] = check_entrypoints()
    if args.with_ocr:
        report["ocr"] = check_ocr_worker()

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    checks = [*report["imports"], *report["configs"], *report["entrypoints"]]
    if args.with_ocr:
        checks.append(report["ocr"])
    failed = [item for item in checks if not item.get("ok", False)]
    report["failures"] = [
        {
            "name": item.get("name", item.get("path", "ocr")),
            "error": item.get("error", item.get("stderr", "unknown error")),
            "action": item.get(
                "action",
                "Inspect the recorded error and verify the corresponding dependency or local path.",
            ),
        }
        for item in failed
    ]
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(args.report), "failed": len(failed)}, indent=2))
    if failed:
        for item in report["failures"]:
            print(f"FAILED: {item['name']}: {item['error']}\nACTION: {item['action']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
