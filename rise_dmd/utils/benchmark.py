"""Opt-in runtime measurements; never changes a method's update order."""

import math
import hashlib
import statistics
import time


class BenchmarkPhases:
    """Explicit CUDA-synchronized phase boundaries, used only by short runs.

    Preserve the union of peaks when resetting CUDA counters for each phase.
    No model computation, tensor copies, RNG draws or distributed barriers.
    """

    def __init__(self, device, *, accumulate=False):
        import torch
        self.device = torch.device(device)
        self.rows = {}
        self.current_name = None
        self.started = None
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.accumulate = accumulate

    def _close(self):
        import torch
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        allocated = torch.cuda.max_memory_allocated(self.device) if cuda else 0
        reserved = torch.cuda.max_memory_reserved(self.device) if cuda else 0
        self.peak_allocated = max(self.peak_allocated, allocated)
        self.peak_reserved = max(self.peak_reserved, reserved)
        if self.current_name is not None:
            row = {
                "seconds": now - self.started,
                "allocated_bytes": allocated, "reserved_bytes": reserved,
            }
            previous = self.rows.get(self.current_name)
            if self.accumulate and previous is not None:
                row["seconds"] += previous["seconds"]
                row["allocated_bytes"] = max(allocated, previous["allocated_bytes"])
                row["reserved_bytes"] = max(reserved, previous["reserved_bytes"])
            self.rows[self.current_name] = row

    def mark(self, name):
        import torch
        self._close()
        if name in self.rows and not self.accumulate:
            raise ValueError(f"duplicate benchmark phase: {name}")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.current_name = name
        self.started = time.perf_counter()

    def finish(self):
        self._close()
        self.current_name = None

    def failure_snapshot(self):
        # Do not synchronize or restore anything while handling a CUDA OOM.
        return {
            "completed": self.rows,
            "incomplete_phase": self.current_name,
            "incomplete_elapsed_seconds": (
                time.perf_counter() - self.started if self.started is not None else None
            ),
        }


def validate_benchmark_options(warmup, steps):
    if warmup < 0 or steps < 0 or (warmup and not steps):
        raise ValueError("benchmark requires nonnegative counts and measured steps")


def benchmark_complete(completed, warmup, steps):
    return steps > 0 and completed >= warmup + steps


def summarize_benchmark(rows, world_size):
    measured = [row for row in rows if not row["warmup"]]
    seconds = [row["seconds"] for row in measured]
    if any(not math.isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("benchmark durations must be finite and positive")
    return {
        "measured_steps": len(measured),
        "warmup_steps_completed": sum(row["warmup"] for row in rows),
        "mean_seconds": statistics.mean(seconds) if seconds else None,
        "median_seconds": statistics.median(seconds) if seconds else None,
        "min_seconds": min(seconds) if seconds else None,
        "max_seconds": max(seconds) if seconds else None,
        "mean_gpu_hours_per_step": (
            statistics.mean(seconds) * world_size / 3600 if seconds else None
        ),
        "peak_allocated_bytes_by_rank": [
            max((row["ranks"][rank]["allocated_bytes"] for row in rows), default=0)
            for rank in range(world_size)
        ],
        "peak_reserved_bytes_by_rank": [
            max((row["ranks"][rank]["reserved_bytes"] for row in rows), default=0)
            for rank in range(world_size)
        ],
        "mean_max_rank_offload_seconds": (
            statistics.mean(max(r.get("offload_seconds", 0) for r in row["ranks"])
                            for row in measured) if measured else None
        ),
        "mean_max_rank_restore_seconds": (
            statistics.mean(max(r.get("restore_seconds", 0) for r in row["ranks"])
                            for row in measured) if measured else None
        ),
        "mean_max_rank_transfer_seconds": (
            statistics.mean(max(r.get("offload_seconds", 0) + r.get("restore_seconds", 0)
                                for r in row["ranks"]) for row in measured)
            if measured else None
        ),
        "mean_max_rank_reward_scorer_offload_seconds": (
            statistics.mean(max(r.get("reward_scorer_offload_seconds", 0) for r in row["ranks"])
                            for row in measured) if measured else None
        ),
        "mean_max_rank_reward_scorer_restore_seconds": (
            statistics.mean(max(r.get("reward_scorer_restore_seconds", 0) for r in row["ranks"])
                            for row in measured) if measured else None
        ),
        "mean_max_rank_reward_scorer_transfer_seconds": (
            statistics.mean(max(r.get("reward_scorer_offload_seconds", 0) +
                                r.get("reward_scorer_restore_seconds", 0) for r in row["ranks"])
                            for row in measured) if measured else None
        ),
        "phases": {
            name: {
                "mean_max_rank_seconds": statistics.mean(
                    max(r["phases"][name]["seconds"] for r in row["ranks"])
                    for row in measured
                ) if measured else None,
                "peak_allocated_bytes_by_rank": [
                    max(row["ranks"][rank]["phases"][name]["allocated_bytes"]
                        for row in rows) for rank in range(world_size)
                ],
                "peak_reserved_bytes_by_rank": [
                    max(row["ranks"][rank]["phases"][name]["reserved_bytes"]
                        for row in rows) for rank in range(world_size)
                ],
            } for name in (rows[0]["ranks"][0].get("phases", {}) if rows else {})
        },
    }


def rank_measurements(values, phase_names=(), *, reward_transfer=False):
    """Convert gathered [seconds, allocated, reserved] rows without averaging time."""
    ranks = [
        {"seconds": float(row[0]), "allocated_bytes": int(row[1]),
         "reserved_bytes": int(row[2])}
        for row in values
    ]
    if not ranks:
        raise ValueError("benchmark requires at least one rank")
    for output, row in zip(ranks, values):
        if len(row) >= 8:
            output.update(dict(zip(
                ("offload_seconds", "restore_seconds", "allocated_before_offload",
                 "allocated_after_offload", "allocated_after_restore"),
                map(float, row[3:8]),
            )))
        offset = 8
        if reward_transfer:
            if len(row) < 13:
                raise ValueError("reward transfer measurement width mismatch")
            output.update(dict(zip(
                ("reward_scorer_offload_seconds", "reward_scorer_restore_seconds",
                 "reward_scorer_allocated_before_offload", "reward_scorer_allocated_after_offload",
                 "reward_scorer_allocated_after_restore"), map(float, row[8:13]),
            )))
            offset = 13
        if phase_names:
            if len(row) != offset + 3 * len(phase_names):
                raise ValueError("phase measurement width mismatch")
            output["phases"] = {
                name: {"seconds": float(row[offset + 3 * i]),
                       "allocated_bytes": int(row[offset + 1 + 3 * i]),
                       "reserved_bytes": int(row[offset + 2 + 3 * i])}
                for i, name in enumerate(phase_names)
            }
    return max(row["seconds"] for row in ranks), ranks


def global_rollout_samples(config, world_size):
    """Count images, independently of how many times each prompt is repeated."""
    rounds = (int(config.rise.rollouts_per_reward_update)
              if getattr(config, "method", None) == "rise_dmd"
              and getattr(config.rise, "mode", None) == "joint_buffer_sparse_reward" else 1)
    return (int(config.train.groups_per_step) * rounds
            * int(config.sample.per_device_batch_size) * int(world_size))


def benchmark_prompt_record(groups):
    """Fingerprint actual inputs outside timing; no model calls or RNG draws."""
    prompts = [prompt for batch, _metadata in groups for prompt in batch]
    hashes = [hashlib.sha256(prompt.encode("utf-8")).hexdigest() for prompt in prompts]
    return {"local_samples": len(prompts), "unique_prompt_count": len(set(hashes)),
            "prompt_sha256": hashes}
