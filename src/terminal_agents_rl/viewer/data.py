"""Incremental readers for prime-rl's indexed, append-only artifacts."""

import json
import re
import time
from collections import defaultdict

from terminal_agents_rl.viewer.health import Health
from terminal_agents_rl.viewer.transcript import transcript as transcript

ANSI = re.compile(r"\x1b\[[0-9;]*m")
PROGRESS = re.compile(r"Train batch (\d+)/(\d+).*?; (\d+) inflight episodes")


class Tail:
    def __init__(self):
        self.offset = 0
        self.identity = None

    def read(self, path):
        try:
            stat = path.stat()
            if self.identity != stat.st_ino or stat.st_size < self.offset:
                self.offset = 0
                self.identity = stat.st_ino
            with path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read(16 * 1024 * 1024)
            end = data.rfind(b"\n") + 1
            self.offset += end
            return data[:end].decode("utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            return []


def records(lines):
    for line in lines:
        try:
            yield json.loads(line)
        except (ValueError, TypeError):
            continue


def discover(path):
    path = path.resolve()
    if path.parent.name == "experiments" and path.parent.parent.name != "workspace":
        path = path.parent.parent / "workspace/experiments" / path.name
    candidates = list(path.glob("**/monitors/file"))
    if (path / "monitors/file").is_dir():
        candidates.append(path / "monitors/file")
    return sorted({p.parent.parent for p in candidates}, reverse=True)


def episode(output, row):
    import pyzstd

    path = output / "monitors/file/traces/stream" / f"{row['chunk']:05d}.jsonl"
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        stream = pyzstd.SeekableZstdFile(str(path) + ".zst", "rb")
    with stream:
        stream.seek(row["offset"])
        return json.loads(stream.readline())


class Run:
    def __init__(self, output):
        self.output = output
        self.tails = defaultdict(Tail)
        self.rows = {}
        self.tasks = {}
        self.arrivals = {}
        self.annotations = {}
        self.metrics = {}
        self.health = Health()
        self.logs = {}
        self.progress = "Waiting for a batch-progress log entry"

    def refresh(self):
        monitor = self.output / "monitors/file"
        for row in records(self.tails["index"].read(monitor / "traces/stream.index.jsonl")):
            self.rows[row["id"]] = row
        for row in records(self.tails["metrics"].read(monitor / "metrics.jsonl")):
            self.metrics.update(row)
            self.health.add(row)
        for path in monitor.glob("traces/annotations/*.index.jsonl"):
            for row in records(self.tails[path].read(path)):
                self.annotations.setdefault(row["trace_id"], {}).update(row.get("info", {}))
        for path in sorted((self.output / "logs").glob("attempt_*/*.log")):
            lines = [ANSI.sub("", x) for x in self.tails[path].read(path)]
            self.logs[path] = (self.logs.get(path, []) + lines)[-200:]
            if path.name == "orchestrator.log":
                self.update_progress(lines)

    def update_progress(self, lines):
        for line in lines:
            if match := PROGRESS.search(line):
                filled, target, active = map(int, match.groups())
                self.progress = f"{filled}/{target} traces ({100 * filled / max(target, 1):.0f}%) | {active} active\n{line}"

    def arrival_step(self, row):
        if row["id"] not in self.arrivals:
            try:
                record = episode(self.output, row)
                traces = record.get("traces", [])
                steps = [t.get("info", {}).get("arrival", {}).get("step") for t in traces]
                self.arrivals[row["id"]] = next((s for s in steps if s is not None), None)
            except (OSError, ValueError):
                return None
        return self.arrivals[row["id"]]

    def task_name(self, row):
        group = row.get("group", "unknown")
        if group not in self.tasks:
            try:
                task = episode(self.output, row).get("task", {})
                self.tasks[group] = task.get("data", {}).get("name", "Unknown task")
            except (OSError, ValueError):
                return "Unavailable"
        return self.tasks[group]

    def freshness(self):
        paths = list((self.output / "logs").glob("attempt_*/*.log"))
        if not paths:
            return "No log timestamps available"
        age = time.time() - max(p.stat().st_mtime for p in paths)
        return f"Latest log activity {age:.0f}s ago; activity is not a liveness guarantee"

    def membership(self, row):
        infos = [self.annotations.get(t, {}) for t in row.get("trace_ids", [])]
        steps = {str(i["ship"]["step"]) for i in infos if i.get("ship")}
        return ", ".join(sorted(steps)) or "Unknown / not yet shipped"

    def groups(self):
        groups = defaultdict(list)
        for row in self.rows.values():
            groups[row.get("group", "unknown")].append(row)
        return groups
