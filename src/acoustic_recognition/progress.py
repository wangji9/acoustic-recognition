"""Durable stage, epoch and evaluation events for the dashboard."""

import json
import os
from datetime import datetime, timezone
from time import monotonic


def write_json(path, value):
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


class Progress:
    def __init__(self, run):
        self.run = run
        self.last_feature_tick = 0

    def emit(self, phase, **values):
        event = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "phase": phase, **values}
        with (self.run / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        write_json(self.run / "progress.json", event)

    def features(self, phase, scope, cached):
        def record(done, total):
            now = monotonic()
            if done in (0, total) or now - self.last_feature_tick >= 0.8:
                self.last_feature_tick = now
                self.emit(phase, **scope, current=done, total=total, unit="clip", cached=cached)
        return record
