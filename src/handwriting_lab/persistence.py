"""Persistence: atomic JSON store, dataset files, experiment registry."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from .models import Dataset, Sample
from .validation import ValidationError


def atomic_write_json(path, data) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent),
                                    prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def read_json(path):
    target = Path(path)
    if not target.exists():
        raise ValidationError(f"file not found: {target}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid JSON in {target}: {exc}") from exc


def save_dataset(dataset: Dataset, path) -> Path:
    return atomic_write_json(path, dataset.to_dict())


def load_dataset(path) -> Dataset:
    return Dataset.from_dict(read_json(path))


def save_sample(sample: Sample, path) -> Path:
    return atomic_write_json(path, sample.to_dict())


def load_sample(path) -> Sample:
    data = read_json(path)
    if isinstance(data, dict) and "samples" in data:
        ds = Dataset.from_dict(data)
        if not ds.samples:
            raise ValidationError("dataset file contains no samples")
        return ds.samples[0]
    return Sample.from_dict(data)


class JsonStore:
    """A tiny key/value store backed by one JSON file."""

    def __init__(self, path):
        self.path = Path(path)
        self._data: dict = {}
        if self.path.exists():
            loaded = read_json(self.path)
            if not isinstance(loaded, dict):
                raise ValidationError("store file must contain a JSON object")
            self._data = loaded

    def get(self, key: str, default=None):
        return self._data.get(key, default)

    def set(self, key: str, value) -> None:
        if not isinstance(key, str) or not key:
            raise ValidationError("store key must be a non-empty string")
        self._data[key] = value
        atomic_write_json(self.path, self._data)

    def delete(self, key: str) -> bool:
        if key in self._data:
            del self._data[key]
            atomic_write_json(self.path, self._data)
            return True
        return False

    def keys(self) -> list[str]:
        return sorted(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data


class ExperimentRegistry:
    """Append-only registry of experiment runs stored as JSON."""

    def __init__(self, path):
        self.store = JsonStore(path)

    def record(self, name: str, config: dict, metrics: dict,
               notes: str = "") -> dict:
        if not isinstance(name, str) or not name.strip():
            raise ValidationError("experiment name must be non-empty")
        runs = self.store.get("runs", [])
        run = {"id": len(runs) + 1, "name": name, "config": dict(config),
               "metrics": dict(metrics), "notes": notes,
               "timestamp": time.time()}
        runs.append(run)
        self.store.set("runs", runs)
        return run

    def runs(self) -> list[dict]:
        return list(self.store.get("runs", []))

    def best(self, metric: str = "accuracy") -> dict | None:
        candidates = [r for r in self.runs()
                      if isinstance(r.get("metrics", {}).get(metric), (int, float))]
        if not candidates:
            return None
        return max(candidates, key=lambda r: r["metrics"][metric])

    def summary(self) -> dict:
        runs = self.runs()
        return {"runs": len(runs),
                "names": sorted({r["name"] for r in runs}),
                "best_accuracy": (self.best("accuracy") or {}).get("metrics", {})
                .get("accuracy")}
