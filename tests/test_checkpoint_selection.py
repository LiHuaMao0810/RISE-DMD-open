"""Tests for per-100-step Pick and OCR checkpoint selection utilities."""

from __future__ import annotations

from pathlib import Path
import pytest

from scripts.score_pick_checkpoints import (
    build_sample_command,
    select_best_checkpoint,
    selection_score,
)


def test_selection_score_pick_and_ocr():
    vals = {"pickscore": 26.0, "clipscore": 0.30, "hpsv2": 0.25, "ocr": 0.80}
    assert selection_score("pick", vals) == pytest.approx(1.55)
    assert selection_score("ocr", vals) == pytest.approx(2.35)
    with pytest.raises(ValueError, match="unsupported task"):
        selection_score("other", vals)


def test_select_best_checkpoint_excludes_init_and_prefers_earlier_tie():
    rows = [
        {"step": 4000, "training_scale_sum": 9.99},
        {"step": 4100, "training_scale_sum": 2.10},
        {"step": 4200, "training_scale_sum": 2.30},
        {"step": 4300, "training_scale_sum": 2.30},
        {"step": 4400, "training_scale_sum": 2.25},
    ]
    winner = select_best_checkpoint(rows, init_step=4000)
    assert winner["step"] == 4200


def test_build_sample_command_single_and_multi_gpu():
    single = build_sample_command(
        python_exe="/bin/py",
        sample_script=Path("/repo/scripts/sample.py"),
        checkpoint=Path("/ckpt"),
        checkpoint_method="rise_dmd",
        config="configs/sd35/rise_ocr.yaml",
        prompt_dir=Path("/data/ocr"),
        output_dir=Path("/out"),
        seed=42,
        num_samples=0,
        nfe=4,
        nproc_per_node=1,
    )
    assert single[:2] == ["/bin/py", "/repo/scripts/sample.py"]

    multi = build_sample_command(
        python_exe="/bin/py",
        sample_script=Path("/repo/scripts/sample.py"),
        checkpoint=Path("/ckpt"),
        checkpoint_method="rise_dmd",
        config="configs/sd35/rise_ocr.yaml",
        prompt_dir=Path("/data/ocr"),
        output_dir=Path("/out"),
        seed=42,
        num_samples=0,
        nfe=4,
        nproc_per_node=8,
    )
    assert multi[:5] == [
        "/bin/py",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
    ]
    assert multi[5] == "/repo/scripts/sample.py"
