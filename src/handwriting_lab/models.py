"""Core data model: points, strokes, samples, predictions, datasets."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator

from .validation import ValidationError, require_finite_number, require_label


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    t: float = 0.0  # optional timestamp / sequence time
    pressure: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "x", require_finite_number(self.x, "point.x"))
        object.__setattr__(self, "y", require_finite_number(self.y, "point.y"))
        object.__setattr__(self, "t", require_finite_number(self.t, "point.t"))
        p = require_finite_number(self.pressure, "point.pressure")
        if p < 0:
            raise ValidationError("point.pressure must be >= 0")
        object.__setattr__(self, "pressure", p)

    def distance_to(self, other: "Point") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "t": self.t, "pressure": self.pressure}

    @classmethod
    def from_dict(cls, data) -> "Point":
        if isinstance(data, (list, tuple)):
            if len(data) < 2:
                raise ValidationError("point sequence needs at least [x, y]")
            return cls(float(data[0]), float(data[1]),
                       float(data[2]) if len(data) > 2 else 0.0)
        if isinstance(data, dict):
            if "x" not in data or "y" not in data:
                raise ValidationError("point dict needs x and y")
            return cls(data["x"], data["y"], data.get("t", 0.0),
                       data.get("pressure", 1.0))
        raise ValidationError(f"cannot build Point from {type(data).__name__}")


@dataclass
class Stroke:
    """One pen-down to pen-up sequence."""

    points: list[Point]

    def __post_init__(self):
        self.points = [p if isinstance(p, Point) else Point.from_dict(p)
                       for p in self.points]
        if not self.points:
            raise ValidationError("stroke must contain at least one point")

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self) -> Iterator[Point]:
        return iter(self.points)

    @property
    def length(self) -> float:
        return sum(a.distance_to(b) for a, b in zip(self.points, self.points[1:]))

    def to_dict(self) -> dict:
        return {"points": [p.to_dict() for p in self.points]}

    @classmethod
    def from_dict(cls, data) -> "Stroke":
        if isinstance(data, dict):
            raw = data.get("points")
            if raw is None:
                raise ValidationError("stroke dict needs 'points'")
        else:
            raw = data
        return cls([Point.from_dict(p) for p in raw])

    @classmethod
    def from_coords(cls, coords: Iterable[tuple[float, float]]) -> "Stroke":
        return cls([Point(float(x), float(y), float(i))
                    for i, (x, y) in enumerate(coords)])


@dataclass
class Sample:
    """A labelled (or unlabelled) handwritten character / word."""

    strokes: list[Stroke]
    label: str | None = None
    sample_id: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.strokes = [s if isinstance(s, Stroke) else Stroke.from_dict(s)
                        for s in self.strokes]
        if not self.strokes:
            raise ValidationError("sample must contain at least one stroke")
        if self.label is not None:
            require_label(self.label)
        if not isinstance(self.metadata, dict):
            raise ValidationError("metadata must be a dict")

    @property
    def points(self) -> list[Point]:
        return [p for s in self.strokes for p in s.points]

    @property
    def point_count(self) -> int:
        return sum(len(s) for s in self.strokes)

    @property
    def stroke_count(self) -> int:
        return len(self.strokes)

    def to_dict(self) -> dict:
        return {"label": self.label, "sample_id": self.sample_id,
                "metadata": dict(self.metadata),
                "strokes": [s.to_dict() for s in self.strokes]}

    @classmethod
    def from_dict(cls, data: dict) -> "Sample":
        if not isinstance(data, dict) or "strokes" not in data:
            raise ValidationError("sample dict needs 'strokes'")
        return cls([Stroke.from_dict(s) for s in data["strokes"]],
                   label=data.get("label"),
                   sample_id=str(data.get("sample_id", "")),
                   metadata=dict(data.get("metadata", {})))


@dataclass
class Prediction:
    label: str
    score: float  # distance-like: lower is better for template methods
    confidence: float = 0.0  # 0..1, higher is better
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    method: str = ""

    def __post_init__(self):
        require_label(self.label, "prediction.label")
        self.score = require_finite_number(self.score, "prediction.score")
        self.confidence = require_finite_number(self.confidence,
                                                "prediction.confidence")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValidationError("prediction.confidence must be in [0, 1]")

    def to_dict(self) -> dict:
        return {"label": self.label, "score": self.score,
                "confidence": self.confidence, "method": self.method,
                "alternatives": [{"label": l, "score": s}
                                  for l, s in self.alternatives]}


@dataclass
class Dataset:
    samples: list[Sample] = field(default_factory=list)
    name: str = "dataset"

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.samples)

    def add(self, sample: Sample) -> None:
        if not isinstance(sample, Sample):
            raise ValidationError("dataset only accepts Sample objects")
        self.samples.append(sample)

    def extend(self, samples: Iterable[Sample]) -> None:
        for s in samples:
            self.add(s)

    @property
    def labels(self) -> list[str]:
        return sorted({s.label for s in self.samples if s.label is not None})

    def by_label(self) -> dict[str, list[Sample]]:
        out: dict[str, list[Sample]] = {}
        for s in self.samples:
            if s.label is not None:
                out.setdefault(s.label, []).append(s)
        return out

    def label_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in sorted(self.by_label().items())}

    def to_dict(self) -> dict:
        return {"name": self.name,
                "samples": [s.to_dict() for s in self.samples]}

    @classmethod
    def from_dict(cls, data: dict) -> "Dataset":
        if isinstance(data, list):
            data = {"samples": data}
        if not isinstance(data, dict) or "samples" not in data:
            raise ValidationError("dataset dict needs 'samples'")
        return cls([Sample.from_dict(s) for s in data["samples"]],
                   name=str(data.get("name", "dataset")))
