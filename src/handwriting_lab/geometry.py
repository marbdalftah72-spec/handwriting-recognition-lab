"""Geometric primitives over points and strokes."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .models import Point, Sample, Stroke
from .validation import ValidationError, require_positive_int


@dataclass(frozen=True)
class BoundingBox:
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Point:
        return Point((self.min_x + self.max_x) / 2, (self.min_y + self.max_y) / 2)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height else float("inf")

    def contains(self, p: Point) -> bool:
        return self.min_x <= p.x <= self.max_x and self.min_y <= p.y <= self.max_y

    def overlaps_x(self, other: "BoundingBox") -> bool:
        return self.min_x <= other.max_x and other.min_x <= self.max_x

    def to_dict(self) -> dict:
        return {"min_x": self.min_x, "min_y": self.min_y,
                "max_x": self.max_x, "max_y": self.max_y,
                "width": self.width, "height": self.height}


def bounding_box(points) -> BoundingBox:
    pts = list(points)
    if not pts:
        raise ValidationError("bounding_box needs at least one point")
    return BoundingBox(min(p.x for p in pts), min(p.y for p in pts),
                       max(p.x for p in pts), max(p.y for p in pts))


def sample_box(sample: Sample) -> BoundingBox:
    return bounding_box(sample.points)


def stroke_box(stroke: Stroke) -> BoundingBox:
    return bounding_box(stroke.points)


def path_length(points) -> float:
    pts = list(points)
    return sum(a.distance_to(b) for a, b in zip(pts, pts[1:]))


def centroid(points) -> Point:
    pts = list(points)
    if not pts:
        raise ValidationError("centroid needs at least one point")
    return Point(sum(p.x for p in pts) / len(pts),
                 sum(p.y for p in pts) / len(pts))


def resample_points(points, n: int) -> list[Point]:
    """Resample a polyline to exactly ``n`` equidistant points."""
    require_positive_int(n, "n", 100000)
    pts = list(points)
    if not pts:
        raise ValidationError("resample needs at least one point")
    if n == 1:
        return [pts[0]]
    total = path_length(pts)
    if total == 0:
        return [pts[0]] * n
    step = total / (n - 1)
    out = [pts[0]]
    carried = 0.0
    prev = pts[0]
    for cur in pts[1:]:
        seg = prev.distance_to(cur)
        while seg > 0 and carried + seg >= step and len(out) < n - 1:
            ratio = (step - carried) / seg
            nx = prev.x + ratio * (cur.x - prev.x)
            ny = prev.y + ratio * (cur.y - prev.y)
            new = Point(nx, ny)
            out.append(new)
            seg = new.distance_to(cur)
            prev = new
            carried = 0.0
        carried += seg
        prev = cur
    while len(out) < n:
        out.append(pts[-1])
    return out[:n]


def resample_sample(sample: Sample, n: int) -> list[Point]:
    """Resample all strokes concatenated (pen-up jumps excluded per stroke).

    Points are allocated to strokes in proportion to stroke length so short
    strokes (a dot, a cross-bar) still contribute.
    """
    require_positive_int(n, "n", 100000)
    lengths = [max(s.length, 1e-9) for s in sample.strokes]
    total = sum(lengths)
    out: list[Point] = []
    for stroke, length in zip(sample.strokes, lengths):
        k = max(2, round(n * length / total))
        out.extend(resample_points(stroke.points, k))
    if len(out) >= n:
        # Thin evenly to exactly n while keeping first/last.
        idx = [round(i * (len(out) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
        return [out[i] for i in idx]
    while len(out) < n:
        out.append(out[-1])
    return out


def normalize_points(points, size: float = 1.0) -> list[Point]:
    """Translate/scale points into a ``size`` box, preserving aspect ratio."""
    pts = list(points)
    if not pts:
        raise ValidationError("normalize needs at least one point")
    box = bounding_box(pts)
    scale = size / max(box.width, box.height) if max(box.width, box.height) else 1.0
    # Centre the shorter axis.
    x_off = (size - box.width * scale) / 2
    y_off = (size - box.height * scale) / 2
    return [Point((p.x - box.min_x) * scale + x_off,
                  (p.y - box.min_y) * scale + y_off, p.t, p.pressure)
            for p in pts]


def normalize_sample(sample: Sample, size: float = 1.0) -> Sample:
    box = sample_box(sample)
    scale = size / max(box.width, box.height) if max(box.width, box.height) else 1.0
    x_off = (size - box.width * scale) / 2
    y_off = (size - box.height * scale) / 2
    strokes = [Stroke([Point((p.x - box.min_x) * scale + x_off,
                             (p.y - box.min_y) * scale + y_off, p.t, p.pressure)
                       for p in s.points]) for s in sample.strokes]
    return Sample(strokes, label=sample.label, sample_id=sample.sample_id,
                  metadata=dict(sample.metadata))


def _perp_distance(p: Point, a: Point, b: Point) -> float:
    if a == b:
        return p.distance_to(a)
    num = abs((b.y - a.y) * p.x - (b.x - a.x) * p.y + b.x * a.y - b.y * a.x)
    return num / a.distance_to(b)


def simplify_points(points, epsilon: float) -> list[Point]:
    """Ramer-Douglas-Peucker simplification."""
    pts = list(points)
    if epsilon < 0:
        raise ValidationError("epsilon must be >= 0")
    if len(pts) <= 2:
        return pts
    dmax, index = 0.0, 0
    for i in range(1, len(pts) - 1):
        d = _perp_distance(pts[i], pts[0], pts[-1])
        if d > dmax:
            dmax, index = d, i
    if dmax > epsilon:
        left = simplify_points(pts[:index + 1], epsilon)
        right = simplify_points(pts[index:], epsilon)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def direction_histogram(points, bins: int = 8) -> list[float]:
    """Normalised histogram of segment directions."""
    require_positive_int(bins, "bins", 360)
    pts = list(points)
    hist = [0.0] * bins
    total = 0.0
    for a, b in zip(pts, pts[1:]):
        seg = a.distance_to(b)
        if seg == 0:
            continue
        angle = math.atan2(b.y - a.y, b.x - a.x)  # -pi..pi
        idx = int((angle + math.pi) / (2 * math.pi) * bins) % bins
        hist[idx] += seg
        total += seg
    if total:
        hist = [h / total for h in hist]
    return hist


def mean_curvature(points) -> float:
    pts = list(points)
    if len(pts) < 3:
        return 0.0
    angles = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        v1 = (b.x - a.x, b.y - a.y)
        v2 = (c.x - b.x, c.y - b.y)
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 == 0 or n2 == 0:
            continue
        cosang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        angles.append(math.acos(cosang))
    return sum(angles) / len(angles) if angles else 0.0


def euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValidationError("euclidean vectors must have equal length")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
