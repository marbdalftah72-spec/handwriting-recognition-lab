"""Geometric augmentation of samples (seeded, reproducible)."""
from __future__ import annotations

import math
import random

from .geometry import sample_box
from .models import Point, Sample, Stroke
from .validation import ValidationError


def _map_sample(sample: Sample, fn) -> Sample:
    return Sample([Stroke([fn(p) for p in s.points]) for s in sample.strokes],
                  label=sample.label, sample_id=sample.sample_id,
                  metadata=dict(sample.metadata))


def translate(sample: Sample, dx: float, dy: float) -> Sample:
    return _map_sample(sample, lambda p: Point(p.x + dx, p.y + dy, p.t, p.pressure))


def scale(sample: Sample, sx: float, sy: float | None = None) -> Sample:
    if sx <= 0 or (sy is not None and sy <= 0):
        raise ValidationError("scale factors must be positive")
    sy = sx if sy is None else sy
    c = sample_box(sample).center
    return _map_sample(sample, lambda p: Point(
        c.x + (p.x - c.x) * sx, c.y + (p.y - c.y) * sy, p.t, p.pressure))


def rotate(sample: Sample, degrees: float) -> Sample:
    c = sample_box(sample).center
    rad = math.radians(degrees)
    cosr, sinr = math.cos(rad), math.sin(rad)

    def fn(p):
        dx, dy = p.x - c.x, p.y - c.y
        return Point(c.x + dx * cosr - dy * sinr,
                     c.y + dx * sinr + dy * cosr, p.t, p.pressure)
    return _map_sample(sample, fn)


def jitter(sample: Sample, sigma: float, rng: random.Random) -> Sample:
    if sigma < 0:
        raise ValidationError("sigma must be >= 0")
    return _map_sample(sample, lambda p: Point(
        p.x + rng.gauss(0, sigma), p.y + rng.gauss(0, sigma), p.t, p.pressure))


def dropout(sample: Sample, ratio: float, rng: random.Random) -> Sample:
    if not 0.0 <= ratio < 1.0:
        raise ValidationError("dropout ratio must be in [0, 1)")
    strokes = []
    for s in sample.strokes:
        kept = [p for p in s.points if rng.random() >= ratio]
        if len(kept) < 2:
            kept = [s.points[0], s.points[-1]] if len(s.points) > 1 else s.points
        strokes.append(Stroke(kept))
    return Sample(strokes, label=sample.label, sample_id=sample.sample_id,
                  metadata=dict(sample.metadata))


def shear(sample: Sample, amount: float) -> Sample:
    c = sample_box(sample).center
    return _map_sample(sample, lambda p: Point(
        p.x + amount * (p.y - c.y), p.y, p.t, p.pressure))


def augment(sample: Sample, rng: random.Random, *, max_rotate: float = 6.0,
            max_scale: float = 0.12, jitter_sigma: float = 1.5,
            max_translate: float = 4.0) -> Sample:
    """Apply a random but bounded combination of transforms."""
    out = rotate(sample, rng.uniform(-max_rotate, max_rotate))
    out = scale(out, 1.0 + rng.uniform(-max_scale, max_scale),
                1.0 + rng.uniform(-max_scale, max_scale))
    out = shear(out, rng.uniform(-0.06, 0.06))
    out = translate(out, rng.uniform(-max_translate, max_translate),
                    rng.uniform(-max_translate, max_translate))
    out = jitter(out, jitter_sigma, rng)
    return out


def augment_dataset(samples, copies: int, seed: int = 42) -> list[Sample]:
    if copies < 0:
        raise ValidationError("copies must be >= 0")
    rng = random.Random(seed)
    out = list(samples)
    for sample in samples:
        for i in range(copies):
            clone = augment(sample, rng)
            clone.sample_id = f"{sample.sample_id or sample.label}-aug{i}"
            clone.metadata = {**sample.metadata, "augmented": True}
            out.append(clone)
    return out
