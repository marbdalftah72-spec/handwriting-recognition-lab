"""Input validation helpers shared by every subsystem.

Validation is explicit and fail-fast: malformed ink, labels, ratios, or
configuration values raise :class:`ValidationError` with a message that names
the offending field, instead of producing silent nonsense downstream.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


class ValidationError(ValueError):
    """Raised when caller-supplied data violates a documented invariant."""


def require_finite_number(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{field} must be finite, got {value!r}")
    return result


def require_label(label, field: str = "label") -> str:
    if not isinstance(label, str) or not label.strip():
        raise ValidationError(f"{field} must be a non-empty string")
    if len(label) > 64:
        raise ValidationError(f"{field} must be at most 64 characters")
    return label


def require_positive_int(value, field: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{field} must be a positive integer, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValidationError(f"{field} must be <= {maximum}, got {value}")
    return value


def require_ratio(value, field: str, *, allow_zero: bool = False,
                  allow_one: bool = True) -> float:
    result = require_finite_number(value, field)
    low_ok = result >= 0.0 if allow_zero else result > 0.0
    high_ok = result <= 1.0 if allow_one else result < 1.0
    if not (low_ok and high_ok):
        raise ValidationError(f"{field} must be a ratio in range, got {value!r}")
    return result


def require_non_empty_sequence(values: Sequence, field: str) -> Sequence:
    if values is None or len(values) == 0:
        raise ValidationError(f"{field} must not be empty")
    return values


def require_same_length(a: Sequence, b: Sequence, field: str = "sequences") -> None:
    if len(a) != len(b):
        raise ValidationError(
            f"{field} length mismatch: {len(a)} != {len(b)}")


def validate_points(points: Iterable, field: str = "points") -> list:
    pts = list(points)
    if not pts:
        raise ValidationError(f"{field} must contain at least one point")
    for i, p in enumerate(pts):
        require_finite_number(getattr(p, "x", None), f"{field}[{i}].x")
        require_finite_number(getattr(p, "y", None), f"{field}[{i}].y")
    return pts


def validate_word(word, field: str = "word") -> str:
    if not isinstance(word, str) or not word:
        raise ValidationError(f"{field} must be a non-empty string")
    if any(ch.isspace() for ch in word):
        raise ValidationError(f"{field} must not contain whitespace")
    return word
