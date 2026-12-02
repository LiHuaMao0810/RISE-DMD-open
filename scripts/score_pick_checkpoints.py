#!/usr/bin/env python3
"""Evaluate the shared DMD initialization and saved Pick/OCR students every 100 steps."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


TASK_DEFAULTS = {
    "pick": {
        "steps": list(range(4000, 5001, 100)),
        "num_samples": 512,
        "metrics": ["pickscore", "clipscore", "hpsv2"],
        "output_name": "pick-selection.json",
    },
    "ocr": {
        "steps": list(range(4000, 4401, 100)),
        "num_samples": 0,
        "metrics": ["ocr", "pickscore", "clipscore", "hpsv2"],
        "output_name": "ocr-selection.json",
    },
}


def selection_score(task: str, values: dict) -> float:
    """Compute the training-scale composite sum used to rank checkpoints."""
    base = float(values["pickscore"]) / 26.0 + float(values["clipscore"]) + float(values["hpsv2"])
    if task == "pick":
        return base
    if task == "ocr":
        return base + float(values["ocr"])
    raise ValueError(f"unsupported task: {task!r}")


def select_best_checkpoint(rows: list[dict], *, init_step: int = 4000) -> dict | None:
    """Return the highest-scoring RISE candidate (ties prefer the earlier step)."""
    candidates = [row for row in rows if int(row["step"]) != int(init_step)]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (round(float(row["training_scale_sum"]), 6), -int(row["step"])),
    )


def build_sample_command(
    *,
    python_exe: str,
    sample_script: Path,
    checkpoint: Path,
    checkpoint_method: str,
    config: str,
    prompt_dir: Path,
    output_dir: Path,
    seed: int,
    num_samples: int,
    nfe: int,
    nproc_per_node: int,
) -> list[str]:
    if int(nproc_per_node) <= 0:
        raise ValueError("--nproc-per-node must be positive")
    prefix = (
        [
            python_exe,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={int(nproc_per_node)}",
        ]
        if int(nproc_per_node) > 1
        else [python_exe]
    )
    return [
        *prefix,
        str(sample_script),
        "--checkpoint",
        str(checkpoint),
        "--checkpoint-method",
        checkpoint_method,
        "--config",
        config,
        "--prompt-dir",
        str(prompt_dir),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(int(seed)),
        "--num-samples",
        str(int(num_samples)),
        "--nfe",
        str(int(nfe)),
    ]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("pick", "ocr"),
        default="pick",
        help="Evaluation task: 'pick' (3-reward sum) or 'ocr' (4-reward sum including OCR).",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=None,
        help="Candidate steps including initialization step (defaults: 4000..5000 for pick, 4000..4400 for ocr).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Prompt budget (0 uses all prompts; defaults: 512 for pick, 0 for ocr).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nfe", type=int, default=4)
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="Number of GPUs for sample generation (uses torch.distributed.run when > 1).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    defaults = TASK_DEFAULTS[args.task]
    steps = sorted(set(defaults["steps"] if args.steps is None else args.steps))
    num_samples = defaults["num_samples"] if args.num_samples is None else int(args.num_samples)
    metrics = defaults["metrics"]
    init_identity = json.loads((args.initialization / "state.json").read_text(encoding="utf-8"))
    init_step = int(init_identity["global_step"])

    scripts = Path(__file__).resolve().parent
    nfe_dir = f"{int(args.nfe)}nfe"
    rows = []
    for step in steps:
        checkpoint = (
            args.initialization
            if step == init_step
            else args.checkpoints / f"checkpoint-step-{step:06d}"
        )
        identity = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
        if int(identity["global_step"]) != step:
            raise ValueError(f"Expected step {step} in {checkpoint}")
        dest = args.output_dir / f"checkpoint-step-{step:06d}"
        sample_cmd = build_sample_command(
            python_exe=sys.executable,
            sample_script=scripts / "sample.py",
            checkpoint=checkpoint,
            checkpoint_method=identity["method"],
            config=args.config,
            prompt_dir=args.prompt_dir,
            output_dir=dest,
            seed=args.seed,
            num_samples=num_samples,
            nfe=args.nfe,
            nproc_per_node=args.nproc_per_node,
        )
        subprocess.run(sample_cmd, check=True)
        subprocess.run(
            [
                sys.executable,
                str(scripts / "evaluate.py"),
                "--input-dir",
                str(dest / nfe_dir),
                "--metrics",
                *metrics,
            ],
            check=True,
        )
        values = json.loads((dest / nfe_dir / "average_scores.json").read_text(encoding="utf-8"))[nfe_dir]
        if num_samples > 0 and int(values["num_samples"]) != num_samples:
            raise ValueError("The evaluation set is smaller than the requested budget")
        rows.append(
            dict(
                step=step,
                **values,
                training_scale_sum=selection_score(args.task, values),
            )
        )

    winner = select_best_checkpoint(rows, init_step=init_step)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dest = args.output_dir / defaults["output_name"]
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "task": args.task,
                "metrics": metrics,
                "nfe": int(args.nfe),
                "seed": int(args.seed),
                "num_samples": num_samples,
                "results": rows,
                "selected_step": winner and winner["step"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(dest)
    print(json.dumps({"selection_file": str(dest), "selected_step": winner and winner["step"]}, indent=2))


if __name__ == "__main__":
    main()
