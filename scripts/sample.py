#!/usr/bin/env python3
"""Generate fixed-NFE samples from a RISE-DMD or DMD student adapter.

Supports both zero-config prompt inference (local directory or Hugging Face
Hub repository ID) and deterministic batch generation over a prompt directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from accelerate import Accelerator
from PIL import Image

from configs.loader import build_inference_config, get_config
from rise_dmd.checkpoint import read_checkpoint_state, resolve_student_adapter_file
from rise_dmd.data.datasets import DATASET_REGISTRY
from rise_dmd.methods import create_method


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional experiment YAML. When omitted, inference settings are "
            "inferred directly from the checkpoint's state.json."
        ),
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Optional local path or Hugging Face repo ID for the frozen base model.",
    )
    parser.add_argument(
        "--prompt",
        nargs="+",
        default=None,
        help="One or more prompts to generate directly (no test.txt directory required).",
    )
    parser.add_argument(
        "--prompt-dir",
        help="Directory containing a fixed evaluation test.txt",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Local checkpoint directory or Hugging Face Hub repo ID.",
    )
    parser.add_argument(
        "--subfolder",
        default="",
        help="Optional subfolder inside a checkpoint directory or Hugging Face Hub repo.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face Hub revision (branch, tag, or commit SHA).",
    )
    parser.add_argument(
        "--checkpoint-method",
        default="",
        help=(
            "Expected method recorded in the checkpoint. Defaults to the method "
            "in --config (or state.json when --config is omitted)."
        ),
    )
    parser.add_argument("--nfe", nargs="+", type=int, default=[1, 4])
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Evaluation seed base. Defaults to config.seed; sample i uses "
            "base_seed + i."
        ),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=0,
        help="Global prompt budget. Use 0 (default) for all prompts.",
    )
    parser.add_argument(
        "--sample-indices",
        nargs="+",
        type=int,
        default=None,
        help="Explicit ordered test rows for smoke only; preserve original row seeds.",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def resolve_checkpoint_path(
    checkpoint: str, *, subfolder: str = "", revision: str | None = None
) -> Path:
    """Resolve a local directory or download a checkpoint from Hugging Face Hub."""
    local = Path(checkpoint).expanduser()
    if local.exists():
        resolved = local / subfolder if subfolder else local
        if not resolved.is_dir():
            raise FileNotFoundError(f"checkpoint directory not found: {resolved}")
        return resolved.resolve()

    from huggingface_hub import snapshot_download

    allow_patterns = [f"{subfolder.rstrip('/')}/*"] if subfolder else None
    snapshot_dir = Path(
        snapshot_download(
            repo_id=str(checkpoint),
            revision=revision,
            allow_patterns=allow_patterns,
        )
    )
    resolved = snapshot_dir / subfolder if subfolder else snapshot_dir
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"subfolder {subfolder!r} not found in Hugging Face repo {checkpoint!r}"
        )
    return resolved.resolve()


class _InlinePromptDataset:
    def __init__(self, prompts: list[str]):
        self.prompts = list(prompts)
        self.file_path = None

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}


def assigned_indices(total: int, process_index: int, num_processes: int) -> range:
    """Return this process's deterministic, non-overlapping sample indices."""
    if total < 0:
        raise ValueError("total must be non-negative")
    if num_processes <= 0:
        raise ValueError("num_processes must be positive")
    if not 0 <= process_index < num_processes:
        raise ValueError("process_index must be in [0, num_processes)")
    return range(process_index, total, num_processes)


def select_sample_indices(dataset_size, num_samples, explicit=None):
    if explicit is None:
        return list(range(dataset_size if num_samples <= 0 else min(num_samples, dataset_size)))
    indices = list(explicit)
    if (
        not indices
        or indices != sorted(set(indices))
        or indices[0] < 0
        or indices[-1] >= dataset_size
        or (num_samples > 0 and len(indices) != num_samples)
    ):
        raise ValueError("sample indices must be unique ordered valid test rows matching the budget")
    return indices


def resolve_eval_seed(config_seed: int, cli_seed: int | None) -> int:
    seed = int(config_seed if cli_seed is None else cli_seed)
    if seed < 0:
        raise ValueError("evaluation seed must be non-negative")
    return seed


def merge_metadata_parts(output: Path, num_processes: int) -> list[dict]:
    """Merge rank-local manifests after all distributed workers finish."""
    records = []
    for rank in range(num_processes):
        path = output / f"metadata.rank-{rank:05d}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing rank metadata: {path}")
        records.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        )
    records.sort(key=lambda record: (int(record["index"]), int(record["nfe"])))
    return records


def synchronize_distributed(accelerator: Accelerator) -> None:
    """Synchronize workers with an explicit NCCL device mapping."""
    if accelerator.num_processes <= 1:
        return
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        kwargs = {}
        if torch.distributed.get_backend() == "nccl":
            kwargs["device_ids"] = [accelerator.local_process_index]
        torch.distributed.barrier(**kwargs)
        return
    accelerator.wait_for_everyone()


def finalize_distributed(accelerator: Accelerator) -> None:
    """Synchronize workers and explicitly release the process group."""
    synchronize_distributed(accelerator)
    accelerator.end_training()


def main():
    args = parse_args()
    if args.prompt and args.prompt_dir:
        raise ValueError("pass either --prompt or --prompt-dir, not both")

    checkpoint = resolve_checkpoint_path(
        args.checkpoint, subfolder=args.subfolder, revision=args.revision
    )
    checkpoint_state = read_checkpoint_state(checkpoint)
    if args.config:
        config = get_config(args.config)
        if args.base_model:
            config.pretrained.model = str(Path(args.base_model).expanduser())
        expected_method = args.checkpoint_method or config.method
    else:
        config = build_inference_config(checkpoint_state, base_model_path=args.base_model)
        expected_method = args.checkpoint_method or str(checkpoint_state.get("method", config.method))

    base_seed = resolve_eval_seed(config.seed, args.seed)
    accelerator = Accelerator(mixed_precision=config.mixed_precision)
    method = create_method(config, accelerator, args.output_dir)
    method.setup_inference()
    method.load_student_adapter(checkpoint, expected_method=expected_method)

    if args.prompt:
        dataset = _InlinePromptDataset(list(args.prompt))
    else:
        prompt_dir = args.prompt_dir or config.data.prompt_dataset
        dataset = DATASET_REGISTRY[config.data.prompt_type](
            prompt_dir, "test", max_samples=0 if args.sample_indices else args.num_samples
        )
    selected = select_sample_indices(len(dataset), args.num_samples, args.sample_indices)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    adapter_file = resolve_student_adapter_file(checkpoint, checkpoint_state)
    adapter_sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    if dataset.file_path is not None:
        dataset_sha = hashlib.sha256(Path(dataset.file_path).read_bytes()).hexdigest()
    else:
        dataset_sha = hashlib.sha256(
            "\n".join(dataset.prompts).encode("utf-8")
        ).hexdigest()

    identity = {
        "checkpoint": str(checkpoint),
        "checkpoint_state": checkpoint_state,
        "adapter": "online_student",
        "adapter_sha256": adapter_sha,
        "dataset_sha256": dataset_sha,
        "config": config.to_dict(),
        "nfe": args.nfe,
        "seed": base_seed,
        "num_samples": len(dataset),
    }
    if args.sample_indices is not None:
        identity["sample_indices"] = selected
    identity = json.loads(json.dumps(identity))
    identity_path = output / "generation_identity.json"
    if accelerator.is_main_process:
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("refusing to mix different generation identities")
        elif any(output.iterdir()):
            raise ValueError("refusing non-empty generation output without provenance")
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    synchronize_distributed(accelerator)
    if json.loads(identity_path.read_text()) != identity:
        raise ValueError("generation identities differ across ranks")
    if any(nfe <= 0 for nfe in args.nfe):
        raise ValueError("all --nfe values must be positive")
    if len(set(args.nfe)) != len(args.nfe):
        raise ValueError("--nfe values must be unique")

    records_by_nfe = {nfe: [] for nfe in args.nfe}
    for nfe in args.nfe:
        (output / f"{nfe}nfe").mkdir(parents=True, exist_ok=True)
    prior = {}
    for nfe in args.nfe:
        rank_path = output / f"{nfe}nfe" / f"metadata.rank-{accelerator.process_index:05d}.jsonl"
        if rank_path.exists():
            for line in rank_path.read_text().splitlines():
                record = json.loads(line)
                prior[nfe, int(record["index"])] = record
    total = len(selected)
    for position in assigned_indices(total, accelerator.process_index, accelerator.num_processes):
        index = selected[position]
        item = dataset[index]
        prompt = item["prompt"]
        metadata = item["metadata"]
        group = ([prompt], [metadata])
        for nfe in args.nfe:
            sample_seed = base_seed + index
            previous = prior.get((nfe, index))
            if previous is not None:
                file = output / f"{nfe}nfe" / previous["file"]
                if (
                    previous["seed"] != sample_seed
                    or previous["prompt"] != prompt
                    or previous["metadata"] != metadata
                ):
                    raise ValueError("existing sample metadata does not match fixed sample identity")
                if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == previous.get("image_sha256"):
                    records_by_nfe[nfe].append(previous)
                    continue
            images = method.sample(group, nfe, seed=sample_seed)
            filename = f"{index:05d}.png"
            array = (images[0].float().clamp(0, 1) * 255).round().to(torch.uint8)
            Image.fromarray(array.permute(1, 2, 0).cpu().numpy()).save(
                output / f"{nfe}nfe" / filename
            )
            records_by_nfe[nfe].append(
                {
                    "index": index,
                    "file": filename,
                    "prompt": prompt,
                    "metadata": metadata,
                    "nfe": nfe,
                    "seed": sample_seed,
                    "image_sha256": hashlib.sha256((output / f"{nfe}nfe" / filename).read_bytes()).hexdigest(),
                }
            )
            rank_path = output / f"{nfe}nfe" / f"metadata.rank-{accelerator.process_index:05d}.jsonl"
            with rank_path.open("a") as stream:
                stream.write(json.dumps(records_by_nfe[nfe][-1], ensure_ascii=False) + "\n")

    for nfe, records in records_by_nfe.items():
        rank_metadata = output / f"{nfe}nfe" / f"metadata.rank-{accelerator.process_index:05d}.jsonl"
        rank_metadata.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
    synchronize_distributed(accelerator)
    if accelerator.is_main_process:
        for nfe in args.nfe:
            nfe_output = output / f"{nfe}nfe"
            merged = merge_metadata_parts(nfe_output, accelerator.num_processes)
            if len(merged) != total:
                raise RuntimeError(
                    f"expected {total} {nfe}NFE samples, found {len(merged)}"
                )
            (nfe_output / "metadata.jsonl").write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in merged),
                encoding="utf-8",
            )
    finalize_distributed(accelerator)


if __name__ == "__main__":
    main()
