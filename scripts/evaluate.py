#!/usr/bin/env python3
"""Score an existing paired-NFE image set without reloading the generator."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import os
import re
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from rise_dmd.rewards.rewards import multi_score


PRIMARY_METRICS = ("pickscore", "clipscore", "hpsv2")
LOCAL_METRICS = (
    *PRIMARY_METRICS, "aesthetic", "imagereward", "ocr",
)
ALL_METRICS = (*LOCAL_METRICS, "geneval", "unifiedreward")
GENEVAL_DETAIL_KEYS = (
    "geneval", "accuracy", "strict_accuracy",
    "single_object_accuracy", "single_object_strict_accuracy",
    "two_object_accuracy", "two_object_strict_accuracy",
    "counting_accuracy", "counting_strict_accuracy",
    "colors_accuracy", "colors_strict_accuracy",
    "position_accuracy", "position_strict_accuracy",
    "color_attr_accuracy", "color_attr_strict_accuracy",
)
GENEVAL_CATEGORIES = (
    "single_object",
    "two_object",
    "counting",
    "colors",
    "position",
    "color_attr",
)
NFE_DIRECTORY = re.compile(r"^(\d+)nfe$")
CHECKPOINT_STEP = re.compile(r"checkpoint-step-(\d+)")
REPORT_SCALES = {"pickscore": 26.0}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--metrics", nargs="+", default=list(PRIMARY_METRICS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def as_values(value):
    if torch.is_tensor(value):
        return value.detach().float().cpu().flatten().tolist()
    return np.asarray(value, dtype=np.float32).reshape(-1).tolist()


def report_values(metric, value):
    """Convert training-normalized scorer outputs to standard report units."""
    scale = REPORT_SCALES.get(metric, 1.0)
    return [scale * item for item in as_values(value)]


def load_records(root, max_samples):
    path = root / "metadata.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing metadata: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    # Scoring is intentionally resumable.  A previous invocation may have
    # completed only the local metrics before an external scorer failed.
    # Merge those scores into the canonical metadata records by filename.
    scored_path = root / "evaluation_results.jsonl"
    if scored_path.is_file():
        scored_records = [
            json.loads(line)
            for line in scored_path.read_text(encoding="utf-8").splitlines()
        ]
        prior_records = {record["file"]: record for record in scored_records}
        for record in records:
            prior = prior_records.get(record["file"], {})
            for key in ("index", "seed", "nfe", "prompt", "metadata", "image_sha256"):
                if key in record and key in prior and record[key] != prior[key]:
                    raise ValueError(f"prior scores have a different sample identity: {record['file']}")
            record.setdefault("scores", {}).update(prior.get("scores", {}))
    if max_samples > 0:
        allowed = set(sorted({int(record["seed"]) for record in records})[:max_samples])
        records = [record for record in records if int(record["seed"]) in allowed]
    for record in records:
        if not (root / record["file"]).is_file():
            raise FileNotFoundError(root / record["file"])
        record.setdefault("scores", {})
    return records


def completed_metric_keys(records):
    """Return score keys present for every record in deterministic order."""
    if not records:
        return []
    common = set(records[0].get("scores", {}))
    for record in records[1:]:
        common.intersection_update(record.get("scores", {}))
    common = {key for key in common if all(
        isinstance(record["scores"][key], (float, int)) and math.isfinite(record["scores"][key])
        for record in records
    )}
    preferred = [*LOCAL_METRICS, *GENEVAL_DETAIL_KEYS, "unifiedreward"]
    ordered = [key for key in preferred if key in common]
    return ordered + sorted(common.difference(ordered))


def score_metric(root, records, metric, batch_size, device):
    detail_keys = GENEVAL_DETAIL_KEYS if metric == "geneval" else (metric,)
    pending = [record for record in records if not all(
        key in record["scores"] and isinstance(record["scores"][key], (float, int))
        and math.isfinite(record["scores"][key]) for key in detail_keys
    )]
    reward_fn = multi_score(device, {metric: 1.0})
    try:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            images = torch.stack([
                pil_to_tensor(Image.open(root / record["file"]).convert("RGB"))
                for record in batch
            ]).float().div_(255.0)
            prompts = [record["prompt"] for record in batch]
            metadata = [record.get("metadata", {}) for record in batch]
            details, _ = reward_fn(images, prompts, metadata, only_strict=False)
            for detail_key in detail_keys:
                values = report_values(detail_key, details[detail_key])
                if len(values) != len(batch):
                    raise RuntimeError(
                        f"{detail_key} returned {len(values)} values for "
                        f"a batch of {len(batch)}"
                    )
                if not np.isfinite(values).all():
                    raise ValueError(f"{detail_key} returned nonfinite scores")
                for record, value in zip(batch, values):
                    record["scores"][detail_key] = float(value)
            write_text_atomic(root / "evaluation_results.jsonl",
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
            print(f"{metric}: {min(start + batch_size, len(pending))}/{len(pending)} pending samples completed", flush=True)
    finally:
        del reward_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return list(GENEVAL_DETAIL_KEYS if metric == "geneval" else (metric,))


def summaries(records, metrics):
    grouped = defaultdict(list)
    for record in records:
        grouped[int(record["nfe"])].append(record)
    result = {}
    for nfe, items in sorted(grouped.items()):
        metric_means = {}
        for metric in metrics:
            values = [item["scores"][metric] for item in items]
            if metric in GENEVAL_DETAIL_KEYS and metric not in {
                "geneval", "accuracy", "strict_accuracy"
            }:
                values = [value for value in values if value > -9.0]
            metric_means[metric] = float(np.mean(values))
        category_accuracy_keys = tuple(
            f"{category}_accuracy" for category in GENEVAL_CATEGORIES
        )
        if "geneval" in metric_means and all(
            key in metric_means for key in category_accuracy_keys
        ):
            # The scorer's per-image ``geneval`` value is a dense, shaped
            # training reward.  Official GenEval reports the unweighted mean
            # of the six task accuracies instead.  Preserve both quantities
            # while making the canonical ``geneval`` field protocol-correct.
            metric_means["geneval_shaped"] = metric_means["geneval"]
            if "accuracy" in metric_means:
                metric_means["accuracy_micro"] = metric_means["accuracy"]
            metric_means["geneval"] = float(
                np.mean([metric_means[key] for key in category_accuracy_keys])
            )

            category_strict_keys = tuple(
                f"{category}_strict_accuracy" for category in GENEVAL_CATEGORIES
            )
            if all(key in metric_means for key in category_strict_keys):
                metric_means["strict_accuracy_macro"] = float(
                    np.mean([metric_means[key] for key in category_strict_keys])
                )
        result[f"{nfe}nfe"] = {"num_samples": len(items), **metric_means}
    return result


def write_text_atomic(path, text):
    """Write text without exposing a partially written file to readers."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_atomic(path, payload):
    """Write JSON without exposing a partially written file to readers."""
    write_text_atomic(path, json.dumps(payload, indent=2) + "\n")


@contextmanager
def scoring_lock(root):
    """Fail fast when another scorer is already updating this NFE directory."""
    lock_path = root / ".scoring.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            lock.seek(0)
            holder = lock.read().strip() or "unknown process"
            raise RuntimeError(
                f"another scorer holds {lock_path} ({holder})"
            ) from error
        lock.seek(0)
        lock.truncate()
        lock.write(f"pid={os.getpid()}\n")
        lock.flush()
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def checkpoint_summary(evaluation_dir):
    """Collect every completed fixed-NFE result under one checkpoint directory."""
    result = {}
    step_match = CHECKPOINT_STEP.search(evaluation_dir.name)
    if step_match:
        result["checkpoint_step"] = int(step_match.group(1))

    score_files = []
    for path in evaluation_dir.glob("*nfe/average_scores.json"):
        nfe_match = NFE_DIRECTORY.match(path.parent.name)
        if nfe_match:
            score_files.append((int(nfe_match.group(1)), path))
    for _, path in sorted(score_files):
        nfe_key = path.parent.name
        payload = json.loads(path.read_text(encoding="utf-8"))
        if nfe_key not in payload:
            raise ValueError(f"{path} does not contain {nfe_key}")
        result[nfe_key] = payload[nfe_key]
    return result


def write_outer_summaries(scored_dir):
    """Refresh checkpoint- and experiment-level summaries after one NFE finishes."""
    if not NFE_DIRECTORY.match(scored_dir.name):
        return None

    evaluation_dir = scored_dir.parent
    evaluations_dir = evaluation_dir.parent
    lock_path = evaluations_dir / ".summary.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        summary = checkpoint_summary(evaluation_dir)
        if not any(NFE_DIRECTORY.match(key) for key in summary):
            return None
        checkpoint_path = evaluation_dir / "summary.json"
        write_json_atomic(checkpoint_path, summary)

        all_evaluations = {}
        for candidate in sorted(
            path for path in evaluations_dir.iterdir() if path.is_dir()
        ):
            candidate_summary = checkpoint_summary(candidate)
            if any(NFE_DIRECTORY.match(key) for key in candidate_summary):
                all_evaluations[candidate.name] = candidate_summary
        experiment_path = evaluations_dir / "summary.json"
        write_json_atomic(experiment_path, all_evaluations)
    return checkpoint_path, experiment_path


def score_directory(args, root):
    records = load_records(root, args.max_samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for metric in args.metrics:
        detail_keys = list(GENEVAL_DETAIL_KEYS if metric == "geneval" else (metric,))
        already_complete = set(detail_keys).issubset(completed_metric_keys(records))
        if already_complete:
            print(f"Skipping already-complete metric: {metric}", flush=True)
        else:
            score_metric(root, records, metric, args.batch_size, device)
        partial = summaries(records, completed_metric_keys(records))
        # Preserve each completed metric if a later scorer or service fails.
        write_text_atomic(root / "evaluation_results.jsonl",
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
        write_json_atomic(root / "scores.partial.json", partial)
    write_text_atomic(
        root / "evaluation_results.jsonl",
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
    )
    summary = summaries(records, completed_metric_keys(records))
    write_json_atomic(root / "average_scores.json", summary)
    write_outer_summaries(root)
    print(json.dumps(summary, indent=2))


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    unknown = set(args.metrics) - set(ALL_METRICS)
    if unknown:
        raise ValueError(f"unsupported metrics: {sorted(unknown)}")
    root = Path(args.input_dir)
    with scoring_lock(root):
        score_directory(args, root)


if __name__ == "__main__":
    main()
