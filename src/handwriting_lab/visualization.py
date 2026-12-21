"""Visualisation: ASCII rendering and standalone SVG export."""
from __future__ import annotations

import html

from .geometry import normalize_sample
from .models import Sample
from .validation import require_positive_int


def ascii_render(sample: Sample, width: int = 32, height: int = 16,
                 mark: str = "#") -> str:
    require_positive_int(width, "width", 500)
    require_positive_int(height, "height", 500)
    norm = normalize_sample(sample)
    grid = [[" "] * width for _ in range(height)]
    for stroke in norm.strokes:
        pts = stroke.points
        # Densify segments so fast strokes do not leave gaps.
        dense = []
        for a, b in zip(pts, pts[1:]):
            steps = max(1, int(max(abs(b.x - a.x) * width,
                                   abs(b.y - a.y) * height) * 2))
            for i in range(steps):
                t = i / steps
                dense.append((a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t))
        if pts:
            dense.append((pts[-1].x, pts[-1].y))
        for x, y in dense:
            col = min(width - 1, max(0, int(x * width)))
            row = min(height - 1, max(0, int(y * height)))
            grid[row][col] = mark
    lines = ["".join(row).rstrip() for row in grid]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def svg_render(sample: Sample, size: int = 320, stroke_width: float = 4.0,
               title: str = "") -> str:
    require_positive_int(size, "size", 10000)
    norm = normalize_sample(sample)
    pad = size * 0.06
    span = size - 2 * pad
    paths = []
    for stroke in norm.strokes:
        coords = [(pad + p.x * span, pad + p.y * span) for p in stroke.points]
        if len(coords) == 1:
            x, y = coords[0]
            paths.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" '
                         f'r="{stroke_width:.1f}" fill="#1a1a2e"/>')
            continue
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in coords)
        paths.append(f'<path d="{d}" fill="none" stroke="#1a1a2e" '
                     f'stroke-width="{stroke_width}" stroke-linecap="round" '
                     f'stroke-linejoin="round"/>')
    label = title or (sample.label or "sample")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" '
        f'height="{size}" viewBox="0 0 {size} {size}">'
        f"<title>{html.escape(str(label))}</title>"
        f'<rect width="{size}" height="{size}" fill="#fdfdf8"/>'
        + "".join(paths) + "</svg>\n")


def confusion_ascii(confusion: dict) -> str:
    labels = confusion.get("labels", [])
    matrix = confusion.get("matrix", {})
    header = "     " + " ".join(f"{l:>3}" for l in labels)
    lines = [header]
    for t in labels:
        row = matrix.get(t, {})
        lines.append(f"{t:>4} " + " ".join(f"{row.get(p, 0):>3}" for p in labels))
    return "\n".join(lines)
