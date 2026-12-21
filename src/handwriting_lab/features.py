"""Feature extraction: fixed-length numeric vectors from ink."""
from __future__ import annotations

import math

from .geometry import (bounding_box, centroid, direction_histogram,
                       mean_curvature, normalize_sample, resample_sample,
                       sample_box)
from .models import Sample
from .validation import require_positive_int

FEATURE_NAMES = (
    "aspect_ratio", "stroke_count", "point_count_norm", "ink_density",
    "centroid_x", "centroid_y", "width", "height", "mean_curvature",
    "closure", "start_x", "start_y", "end_x", "end_y",
)


def structural_features(sample: Sample) -> dict[str, float]:
    norm = normalize_sample(sample)
    box = sample_box(norm)
    pts = norm.points
    c = centroid(pts)
    total_len = sum(s.length for s in norm.strokes)
    closure = pts[0].distance_to(pts[-1]) if len(pts) > 1 else 0.0
    return {
        "aspect_ratio": min(box.aspect_ratio, 10.0) if box.height else 10.0,
        "stroke_count": float(sample.stroke_count),
        "point_count_norm": min(sample.point_count / 200.0, 2.0),
        "ink_density": total_len / max(box.area, 1e-9) if box.area else total_len,
        "centroid_x": c.x, "centroid_y": c.y,
        "width": box.width, "height": box.height,
        "mean_curvature": mean_curvature(pts),
        "closure": closure,
        "start_x": pts[0].x, "start_y": pts[0].y,
        "end_x": pts[-1].x, "end_y": pts[-1].y,
        "total_length": total_len,
    }


def grid_features(sample: Sample, rows: int = 4, cols: int = 4) -> list[float]:
    """Occupancy of a rows x cols grid over the normalised bounding box."""
    require_positive_int(rows, "rows", 64)
    require_positive_int(cols, "cols", 64)
    norm = normalize_sample(sample)
    counts = [0.0] * (rows * cols)
    for p in norm.points:
        r = min(rows - 1, max(0, int(p.y * rows)))
        c = min(cols - 1, max(0, int(p.x * cols)))
        counts[r * cols + c] += 1.0
    total = sum(counts) or 1.0
    return [v / total for v in counts]


def resampled_vector(sample: Sample, n: int = 32) -> list[float]:
    """Flattened (x, y) of n resampled, normalised points: length 2n."""
    norm = normalize_sample(sample)
    pts = resample_sample(norm, n)
    vec: list[float] = []
    for p in pts:
        vec.extend([p.x, p.y])
    return vec


def feature_vector(sample: Sample, n: int = 32, rows: int = 4,
                   cols: int = 4) -> list[float]:
    """Full vector: resampled points + grid + direction + structural."""
    norm = normalize_sample(sample)
    vec = resampled_vector(sample, n)
    vec.extend(grid_features(sample, rows, cols))
    vec.extend(direction_histogram(norm.points, bins=8))
    feats = structural_features(sample)
    vec.extend(feats[name] / 4.0 for name in FEATURE_NAMES)
    return vec


def feature_dimension(n: int = 32, rows: int = 4, cols: int = 4) -> int:
    return 2 * n + rows * cols + 8 + len(FEATURE_NAMES)


def crossing_counts(sample: Sample) -> dict[str, int]:
    """Count intersections with the horizontal / vertical midlines."""
    norm = normalize_sample(sample)
    h = v = 0
    for s in norm.strokes:
        for a, b in zip(s.points, s.points[1:]):
            if (a.y - 0.5) * (b.y - 0.5) < 0:
                h += 1
            if (a.x - 0.5) * (b.x - 0.5) < 0:
                v += 1
    return {"horizontal_midline": h, "vertical_midline": v}


def endpoints(sample: Sample) -> list[tuple[float, float]]:
    norm = normalize_sample(sample)
    out = []
    for s in norm.strokes:
        out.append((s.points[0].x, s.points[0].y))
        out.append((s.points[-1].x, s.points[-1].y))
    return out


def speed_profile(sample: Sample) -> dict[str, float]:
    speeds = []
    for s in sample.strokes:
        for a, b in zip(s.points, s.points[1:]):
            dt = b.t - a.t
            if dt > 0:
                speeds.append(a.distance_to(b) / dt)
    if not speeds:
        return {"mean": 0.0, "max": 0.0, "min": 0.0}
    return {"mean": sum(speeds) / len(speeds), "max": max(speeds),
            "min": min(speeds)}
