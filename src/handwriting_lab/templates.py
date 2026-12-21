"""Built-in stroke templates for digits and capital letters.

Each template is a list of strokes; each stroke is a list of ``(x, y)``
coordinates in a unit box (x right, y down, as on a tablet).  Templates are
deliberately simple single/multi-stroke idealisations: they anchor the
template recogniser, the synthetic generator, and the test-suite.
"""
from __future__ import annotations

import math

from .models import Sample, Stroke
from .validation import ValidationError


def _arc(cx, cy, rx, ry, start_deg, end_deg, steps=14):
    return [(cx + rx * math.cos(math.radians(a)),
             cy + ry * math.sin(math.radians(a)))
            for a in [start_deg + (end_deg - start_deg) * i / steps
                      for i in range(steps + 1)]]


# Coordinates are hand-authored idealisations, not traced from any dataset.
_RAW: dict[str, list[list[tuple[float, float]]]] = {
    "0": [_arc(0.5, 0.5, 0.34, 0.48, -90, 270, 20)],
    "1": [[(0.35, 0.25), (0.55, 0.05), (0.55, 0.95)],
          [(0.3, 0.95), (0.8, 0.95)]],
    "2": [_arc(0.5, 0.28, 0.32, 0.26, 180, 380, 12) +
          [(0.75, 0.55), (0.25, 0.92), (0.82, 0.92)]],
    "3": [_arc(0.48, 0.26, 0.3, 0.24, -140, 140, 12) +
          _arc(0.48, 0.72, 0.34, 0.26, -140, 200, 12)],
    "4": [[(0.65, 0.95), (0.65, 0.05), (0.15, 0.68), (0.9, 0.68)]],
    "5": [[(0.8, 0.05), (0.28, 0.05), (0.25, 0.42)] +
          _arc(0.5, 0.68, 0.32, 0.28, -120, 200, 14)],
    "6": [_arc(0.52, 0.68, 0.34, 0.3, 0, 360, 18)[:1] +
          [(0.78, 0.12), (0.42, 0.3), (0.22, 0.62)] +
          _arc(0.52, 0.68, 0.34, 0.3, 180, 540, 18)],
    "7": [[(0.15, 0.08), (0.85, 0.08), (0.42, 0.95)]],
    "8": [_arc(0.5, 0.26, 0.26, 0.24, -90, 270, 16) +
          _arc(0.5, 0.72, 0.34, 0.27, -90, 270, 16)],
    "9": [_arc(0.48, 0.32, 0.34, 0.3, 0, 360, 18) +
          [(0.82, 0.32), (0.6, 0.85), (0.3, 0.95)]],
    "A": [[(0.1, 0.95), (0.5, 0.05), (0.9, 0.95)],
          [(0.28, 0.62), (0.72, 0.62)]],
    "B": [[(0.25, 0.95), (0.25, 0.05), (0.6, 0.05)] +
          _arc(0.6, 0.27, 0.24, 0.22, -90, 90, 10) +
          [(0.25, 0.49), (0.65, 0.49)] +
          _arc(0.65, 0.72, 0.27, 0.23, -90, 90, 10) + [(0.25, 0.95)]],
    "C": [_arc(0.52, 0.5, 0.38, 0.46, -55, -305, 18)],
    "D": [[(0.25, 0.95), (0.25, 0.05), (0.5, 0.05)] +
          _arc(0.5, 0.5, 0.36, 0.45, -90, 90, 14) + [(0.25, 0.95)]],
    "E": [[(0.82, 0.05), (0.25, 0.05), (0.25, 0.95), (0.85, 0.95)],
          [(0.25, 0.5), (0.7, 0.5)]],
    "F": [[(0.82, 0.05), (0.25, 0.05), (0.25, 0.95)],
          [(0.25, 0.48), (0.68, 0.48)]],
    "G": [_arc(0.52, 0.5, 0.38, 0.46, -50, -330, 18) +
          [(0.9, 0.62), (0.58, 0.62)]],
    "H": [[(0.22, 0.05), (0.22, 0.95)], [(0.78, 0.05), (0.78, 0.95)],
          [(0.22, 0.5), (0.78, 0.5)]],
    "I": [[(0.5, 0.05), (0.5, 0.95)], [(0.25, 0.05), (0.75, 0.05)],
          [(0.25, 0.95), (0.75, 0.95)]],
    "J": [[(0.78, 0.05), (0.78, 0.72)] + _arc(0.48, 0.72, 0.3, 0.24, 0, 180, 10)],
    "K": [[(0.25, 0.05), (0.25, 0.95)],
          [(0.8, 0.05), (0.28, 0.52), (0.85, 0.95)]],
    "L": [[(0.28, 0.05), (0.28, 0.95), (0.85, 0.95)]],
    "M": [[(0.12, 0.95), (0.12, 0.05), (0.5, 0.55), (0.88, 0.05), (0.88, 0.95)]],
    "N": [[(0.18, 0.95), (0.18, 0.05), (0.82, 0.95), (0.82, 0.05)]],
    "O": [_arc(0.5, 0.5, 0.4, 0.47, -90, 270, 20)],
    "P": [[(0.28, 0.95), (0.28, 0.05), (0.58, 0.05)] +
          _arc(0.58, 0.28, 0.28, 0.23, -90, 90, 12) + [(0.28, 0.51)]],
    "Q": [_arc(0.5, 0.48, 0.4, 0.45, -90, 270, 20),
          [(0.58, 0.68), (0.92, 0.98)]],
    "R": [[(0.28, 0.95), (0.28, 0.05), (0.58, 0.05)] +
          _arc(0.58, 0.28, 0.28, 0.23, -90, 90, 12) +
          [(0.28, 0.51), (0.55, 0.55), (0.88, 0.95)]],
    "S": [_arc(0.52, 0.28, 0.3, 0.24, -60, -300, 12) +
          _arc(0.48, 0.72, 0.32, 0.25, 120, 420, 12)],
    "T": [[(0.12, 0.06), (0.88, 0.06)], [(0.5, 0.06), (0.5, 0.95)]],
    "U": [[(0.2, 0.05), (0.2, 0.62)] + _arc(0.5, 0.62, 0.3, 0.33, 180, 0, 12) +
          [(0.8, 0.05)]],
    "V": [[(0.12, 0.05), (0.5, 0.95), (0.88, 0.05)]],
    "W": [[(0.05, 0.05), (0.26, 0.95), (0.5, 0.35), (0.74, 0.95), (0.95, 0.05)]],
    "X": [[(0.15, 0.05), (0.85, 0.95)], [(0.85, 0.05), (0.15, 0.95)]],
    "Y": [[(0.12, 0.05), (0.5, 0.48), (0.88, 0.05)],
          [(0.5, 0.48), (0.5, 0.95)]],
    "Z": [[(0.15, 0.06), (0.85, 0.06), (0.15, 0.94), (0.85, 0.94)]],
}

DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def available_labels() -> list[str]:
    return sorted(_RAW)


def has_template(label: str) -> bool:
    return label in _RAW


def template_strokes(label: str) -> list[list[tuple[float, float]]]:
    if label not in _RAW:
        raise ValidationError(
            f"no template for {label!r}; available: {''.join(available_labels())}")
    return [[(float(x), float(y)) for x, y in stroke] for stroke in _RAW[label]]


def template_sample(label: str, scale: float = 100.0,
                    offset: tuple[float, float] = (0.0, 0.0)) -> Sample:
    strokes = [Stroke.from_coords([(x * scale + offset[0], y * scale + offset[1])
                                   for x, y in stroke])
               for stroke in template_strokes(label)]
    return Sample(strokes, label=label, sample_id=f"template-{label}",
                  metadata={"source": "template"})


def all_template_samples(scale: float = 100.0) -> list[Sample]:
    return [template_sample(label, scale=scale) for label in available_labels()]
