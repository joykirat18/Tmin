"""Selected metric histories, preserving each metric's own step and timestamp."""

import math
import time

REWARD = "train/agg/all/agent/reward/mean"
EFFECTIVE_REWARD = "train/agg/effective/agent/reward/mean"
FIELDS = {
    REWARD: ("Mean reward · all returned", ".3f"),
    EFFECTIVE_REWARD: ("Mean reward · training cohort", ".3f"),
    "loss/mean": ("Training loss", ".4f"),
    "optim/grad_norm": ("Gradient norm", ".3f"),
    "perf/throughput": ("Trainer tokens / second", ",.0f"),
    "time/step": ("Trainer step duration (seconds)", ".1f"),
    "time/wait_for_batch": ("Wait for batch (seconds)", ".1f"),
    "inference/agg/generation_tokens_total:rate/sum": ("Inference output tokens / second", ",.0f"),
    "inference/agg/num_requests_waiting/sum": ("Inference queued requests", ".0f"),
    "inference/agg/kv_cache_usage_perc/max": ("Peak inference KV fraction", ".3f"),
}


class Health:
    def __init__(self):
        self.latest = {}
        self.rewards = {}

    def add(self, row):
        for key in FIELDS:
            value = row.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                self.latest[key] = (value, row.get("step"), row.get("time", 0))
        if REWARD in row and row.get("step") is not None:
            value = row[REWARD]
            if isinstance(value, (int, float)) and math.isfinite(value):
                self.rewards[row["step"]] = value

    def rows(self):
        result = []
        for key, (label, fmt) in FIELDS.items():
            value = self.latest.get(key)
            cells = [label, "Not recorded", "—", "—"]
            if value:
                number, step, timestamp = value
                cells = [
                    label,
                    format(number, fmt),
                    str(step) if step is not None else "wall time",
                    f"{max(0, time.time() - timestamp):.0f}s ago",
                ]
            result.append((key, cells))
        return result

    def reward_points(self):
        return sorted(self.rewards.items())
