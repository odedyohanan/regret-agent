"""Append-only JSONL event log, echoed to stderr for the person watching."""

from __future__ import annotations

import json
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path


def without_home(text: object) -> str:
    """Experiments may be published, so nothing saved should name the user's home folder."""
    return str(text).replace(str(Path.home()), "~")


class Log:
    def __init__(self, path: Path, quiet: bool = False):
        self.path, self.quiet = path, quiet
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, name: str, **fields) -> None:
        record = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "event": name, **fields}
        with self._lock:
            with self.path.open("a") as handle:
                handle.write(without_home(json.dumps(record, ensure_ascii=False, default=str)) + "\n")
            if not self.quiet:
                detail = " ".join(f"{k}={str(v)[:110]}" for k, v in fields.items())
                print(f"[{record['time'][11:19]}] {name} {detail}", file=sys.stderr, flush=True)
