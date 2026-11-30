"""Boundary-only wall-clock accounting, independent of training RNG."""

import atexit
import json
import time
from pathlib import Path


class ComputeCost:
    def __init__(self, path, *, rank, world_size, started=None, clock=time.perf_counter,
                 synchronize=lambda: None, register_exit=True):
        self.path = Path(path)
        self.rank, self.world_size = int(rank), int(world_size)
        self.clock, self.synchronize = clock, synchronize
        self.phase = "loading"
        self.since = self.clock() if started is None else started
        self.seconds = {}
        self.counts = {"completed_rounds": 0, "student_updates": 0, "fake_score_updates": 0}
        self.status = "running"
        self.metadata = {}
        if register_exit:
            atexit.register(self.abandon)

    def update_counts(self, step, metrics):
        self.counts["completed_rounds"] = int(step)
        for key in ("student_updates", "fake_score_updates"):
            self.counts[key] += int(metrics.get(key, 0))
        if "reward_fake_updates" in metrics:
            self.counts["reward_fake_updates"] = self.counts.get("reward_fake_updates", 0) + int(metrics["reward_fake_updates"])

    def transition(self, phase):
        self.synchronize()
        now = self.clock()
        self.seconds[self.phase] = self.seconds.get(self.phase, 0.0) + now - self.since
        self.phase, self.since = phase, now
        self.write()

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "rank": self.rank, "world_size": self.world_size, "status": self.status,
            "phase": self.phase, "phase_seconds": self.seconds, **self.counts,
            "metadata": self.metadata,
        }, indent=2) + "\n")
        temporary.replace(self.path)

    def finish(self):
        self.transition("complete")
        self.status = "completed"
        self.write()

    def abandon(self):
        if self.status != "running":
            return
        # Never synchronize a device while handling OOM/nonfinite/teardown errors.
        now = self.clock()
        self.seconds[self.phase] = self.seconds.get(self.phase, 0.0) + now - self.since
        self.status = "failed"
        try:
            self.write()
        except Exception:
            pass
