"""Template-matching recognisers: resampled Euclidean and DTW."""
from __future__ import annotations

import math

from .features import resampled_vector
from .geometry import euclidean, normalize_sample, resample_sample
from .models import Prediction, Sample
from .templates import all_template_samples
from .validation import ValidationError, require_positive_int


def _confidence(best: float, second: float) -> float:
    """Map a distance margin to a 0..1 confidence."""
    if second <= 0:
        return 1.0 if best == 0 else 0.5
    ratio = best / second
    return max(0.0, min(1.0, 1.0 - ratio))


def rank_distances(distances: dict[str, float], top_k: int,
                   method: str) -> Prediction:
    if not distances:
        raise ValidationError("no candidate labels to rank")
    ordered = sorted(distances.items(), key=lambda kv: (kv[1], kv[0]))
    best_label, best = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else best + 1.0
    return Prediction(label=best_label, score=best,
                      confidence=_confidence(best, second),
                      alternatives=ordered[:top_k], method=method)


class TemplateRecognizer:
    """Nearest-template classifier over resampled point vectors."""

    def __init__(self, templates: list[Sample] | None = None,
                 resample_points: int = 32, top_k: int = 5):
        require_positive_int(resample_points, "resample_points", 4096)
        require_positive_int(top_k, "top_k", 100)
        self.resample_points = resample_points
        self.top_k = top_k
        self._vectors: dict[str, list[list[float]]] = {}
        for t in (templates if templates is not None else all_template_samples()):
            self.add_template(t)

    def add_template(self, sample: Sample) -> None:
        if sample.label is None:
            raise ValidationError("template sample needs a label")
        vec = resampled_vector(sample, self.resample_points)
        self._vectors.setdefault(sample.label, []).append(vec)

    @property
    def labels(self) -> list[str]:
        return sorted(self._vectors)

    def distances(self, sample: Sample) -> dict[str, float]:
        vec = resampled_vector(sample, self.resample_points)
        return {label: min(euclidean(vec, v) for v in vecs)
                for label, vecs in self._vectors.items()}

    def predict(self, sample: Sample) -> Prediction:
        return rank_distances(self.distances(sample), self.top_k, "template")

    def predict_many(self, samples) -> list[Prediction]:
        return [self.predict(s) for s in samples]


def dtw_distance(a, b) -> float:
    """Classic Dynamic Time Warping distance between point sequences."""
    seq_a, seq_b = list(a), list(b)
    if not seq_a or not seq_b:
        raise ValidationError("dtw needs non-empty sequences")
    inf = float("inf")
    prev = [inf] * (len(seq_b) + 1)
    prev[0] = 0.0
    for i, pa in enumerate(seq_a, 1):
        cur = [inf] * (len(seq_b) + 1)
        for j, pb in enumerate(seq_b, 1):
            cost = pa.distance_to(pb)
            cur[j] = cost + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[len(seq_b)] / max(len(seq_a), len(seq_b))


class DTWRecognizer:
    """Template matching with DTW over normalised resampled points."""

    def __init__(self, templates: list[Sample] | None = None,
                 resample_points: int = 24, top_k: int = 5):
        require_positive_int(resample_points, "resample_points", 512)
        self.resample_points = resample_points
        self.top_k = top_k
        self._seqs: dict[str, list[list]] = {}
        for t in (templates if templates is not None else all_template_samples()):
            if t.label is None:
                raise ValidationError("template sample needs a label")
            pts = resample_sample(normalize_sample(t), resample_points)
            self._seqs.setdefault(t.label, []).append(pts)

    @property
    def labels(self) -> list[str]:
        return sorted(self._seqs)

    def distances(self, sample: Sample) -> dict[str, float]:
        pts = resample_sample(normalize_sample(sample), self.resample_points)
        return {label: min(dtw_distance(pts, seq) for seq in seqs)
                for label, seqs in self._seqs.items()}

    def predict(self, sample: Sample) -> Prediction:
        return rank_distances(self.distances(sample), self.top_k, "dtw")
