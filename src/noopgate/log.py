"""An append-only log. Each line holds the hash of the line before it, so an edited or removed line
in the middle is noticed. Someone who rewrites the whole file, or cuts its end, is not caught."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


class LogError(Exception):
    pass


def _digest(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


class Log:
    def __init__(self, path):
        self.path = Path(path)

    def read(self):
        """All entries, after checking the chain."""
        entries, previous = [], ""
        if self.path.exists():
            for number, line in enumerate(self.path.read_text().splitlines(), 1):
                try:
                    entry = json.loads(line)
                    claimed = entry.pop("hash")
                except (ValueError, KeyError, AttributeError) as error:
                    raise LogError(f"{self.path}, line {number}: not a log entry") from error
                if entry.get("previous") != previous or _digest(entry) != claimed:
                    raise LogError(f"{self.path}, line {number}: the log was changed after it was written")
                entries.append(entry)
                previous = claimed
        self._last = previous
        return entries

    def add(self, event, **data):
        entries = self.read()
        time = datetime.now(timezone.utc).isoformat(timespec="seconds")
        entry = {"n": len(entries) + 1, "time": time, "event": event, **data, "previous": self._last}
        entry = json.loads(json.dumps(entry))  # hash exactly what a reader will get back (keys become text)
        with open(self.path, "a") as f:
            f.write(json.dumps({**entry, "hash": _digest(entry)}, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry
