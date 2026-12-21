"""Configuration objects for recognition pipelines."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .validation import ValidationError, require_positive_int, require_ratio


@dataclass
class LabConfig:
    """Tunable parameters shared across subsystems."""

    resample_points: int = 32
    smooth_window: int = 3
    top_k: int = 5
    knn_k: int = 3
    segment_gap_ratio: float = 0.35
    lexicon_max_distance: int = 2
    beam_width: int = 8
    seed: int = 42

    def validate(self) -> "LabConfig":
        require_positive_int(self.resample_points, "resample_points", 4096)
        if self.resample_points < 4:
            raise ValidationError("resample_points must be at least 4")
        require_positive_int(self.smooth_window, "smooth_window", 51)
        if self.smooth_window % 2 == 0:
            raise ValidationError("smooth_window must be odd")
        require_positive_int(self.top_k, "top_k", 100)
        require_positive_int(self.knn_k, "knn_k", 1000)
        require_ratio(self.segment_gap_ratio, "segment_gap_ratio", allow_zero=True)
        if not isinstance(self.lexicon_max_distance, int) or self.lexicon_max_distance < 0:
            raise ValidationError("lexicon_max_distance must be a non-negative int")
        require_positive_int(self.beam_width, "beam_width", 512)
        if not isinstance(self.seed, int):
            raise ValidationError("seed must be an int")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LabConfig":
        if not isinstance(data, dict):
            raise ValidationError("config must be a dict")
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValidationError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data).validate()
