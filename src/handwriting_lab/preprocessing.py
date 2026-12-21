"""Preprocessing: smoothing, de-noising, slant estimation, normalisation."""
from __future__ import annotations

import math

from .geometry import normalize_sample, sample_box
from .models import Point, Sample, Stroke
from .validation import ValidationError


def smooth_points(points, window: int = 3) -> list[Point]:
    pts = list(points)
    if window < 1 or window % 2 == 0:
        raise ValidationError("window must be a positive odd integer")
    if window == 1 or len(pts) < 3:
        return list(pts)
    half = window // 2
    out = []
    for i, p in enumerate(pts):
        lo, hi = max(0, i - half), min(len(pts), i + half + 1)
        chunk = pts[lo:hi]
        out.append(Point(sum(q.x for q in chunk) / len(chunk),
                         sum(q.y for q in chunk) / len(chunk), p.t, p.pressure))
    # Preserve exact endpoints: smoothing must not shrink the character.
    out[0], out[-1] = pts[0], pts[-1]
    return out


def smooth_sample(sample: Sample, window: int = 3) -> Sample:
    return Sample([Stroke(smooth_points(s.points, window)) for s in sample.strokes],
                  label=sample.label, sample_id=sample.sample_id,
                  metadata=dict(sample.metadata))


def remove_duplicates(points, min_distance: float = 1e-6) -> list[Point]:
    pts = list(points)
    if not pts:
        return []
    out = [pts[0]]
    for p in pts[1:]:
        if p.distance_to(out[-1]) >= min_distance:
            out.append(p)
    if len(out) == 1 and len(pts) > 1:
        out.append(pts[-1])
    return out


def remove_spikes(points, factor: float = 6.0) -> list[Point]:
    """Drop isolated points that jump far away and immediately return."""
    pts = list(points)
    if len(pts) < 3:
        return pts
    segs = [a.distance_to(b) for a, b in zip(pts, pts[1:])]
    median = sorted(segs)[len(segs) // 2] or 1e-9
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        jump = pts[i - 1].distance_to(pts[i])
        back = pts[i].distance_to(pts[i + 1])
        direct = pts[i - 1].distance_to(pts[i + 1])
        if jump > factor * median and back > factor * median and direct < jump:
            continue  # spike
        out.append(pts[i])
    out.append(pts[-1])
    return out


def clean_sample(sample: Sample, window: int = 3) -> Sample:
    strokes = []
    for s in sample.strokes:
        pts = remove_spikes(remove_duplicates(s.points))
        pts = smooth_points(pts, window)
        strokes.append(Stroke(pts))
    return Sample(strokes, label=sample.label, sample_id=sample.sample_id,
                  metadata=dict(sample.metadata))


def estimate_slant(sample: Sample) -> float:
    """Mean angle (radians from vertical) of near-vertical segments."""
    angles = []
    for s in sample.strokes:
        for a, b in zip(s.points, s.points[1:]):
            dx, dy = b.x - a.x, b.y - a.y
            if abs(dy) > abs(dx) and abs(dy) > 1e-9:
                angles.append(math.atan2(dx, abs(dy)))
    return sum(angles) / len(angles) if angles else 0.0


def deskew_sample(sample: Sample, angle: float | None = None) -> Sample:
    """Shear x by -tan(slant) * (y - centre_y) to upright the writing."""
    if angle is None:
        angle = estimate_slant(sample)
    box = sample_box(sample)
    cy = box.center.y
    shear = math.tan(angle)
    strokes = [Stroke([Point(p.x - shear * (p.y - cy), p.y, p.t, p.pressure)
                       for p in s.points]) for s in sample.strokes]
    return Sample(strokes, label=sample.label, sample_id=sample.sample_id,
                  metadata=dict(sample.metadata))


def preprocess(sample: Sample, window: int = 3, deskew: bool = False,
               size: float = 1.0) -> Sample:
    out = clean_sample(sample, window=window)
    if deskew:
        out = deskew_sample(out)
    return normalize_sample(out, size=size)
