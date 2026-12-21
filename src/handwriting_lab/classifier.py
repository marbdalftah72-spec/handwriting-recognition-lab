"""Trainable classifiers over feature vectors: centroid, k-NN, ensemble."""
from __future__ import annotations

from collections import Counter, defaultdict

from .features import feature_vector
from .geometry import euclidean
from .models import Prediction, Sample
from .recognizer import rank_distances
from .validation import ValidationError, require_positive_int


def _check_training(samples) -> list[Sample]:
    data = list(samples)
    if not data:
        raise ValidationError("training data must not be empty")
    if any(s.label is None for s in data):
        raise ValidationError("every training sample needs a label")
    return data


class CentroidClassifier:
    """Nearest class-mean classifier."""

    def __init__(self, resample_points: int = 32, top_k: int = 5):
        self.resample_points = resample_points
        self.top_k = top_k
        self._centroids: dict[str, list[float]] = {}

    def fit(self, samples) -> "CentroidClassifier":
        data = _check_training(samples)
        groups: dict[str, list[list[float]]] = defaultdict(list)
        for s in data:
            groups[s.label].append(feature_vector(s, self.resample_points))
        self._centroids = {}
        for label, vecs in groups.items():
            dim = len(vecs[0])
            self._centroids[label] = [
                sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
        return self

    @property
    def labels(self) -> list[str]:
        return sorted(self._centroids)

    def predict(self, sample: Sample) -> Prediction:
        if not self._centroids:
            raise ValidationError("classifier is not fitted")
        vec = feature_vector(sample, self.resample_points)
        distances = {label: euclidean(vec, c)
                     for label, c in self._centroids.items()}
        return rank_distances(distances, self.top_k, "centroid")


class KNNClassifier:
    """k-nearest-neighbour classifier with distance-weighted voting."""

    def __init__(self, k: int = 3, resample_points: int = 32, top_k: int = 5):
        require_positive_int(k, "k", 1000)
        self.k = k
        self.resample_points = resample_points
        self.top_k = top_k
        self._train: list[tuple[str, list[float]]] = []

    def fit(self, samples) -> "KNNClassifier":
        data = _check_training(samples)
        self._train = [(s.label, feature_vector(s, self.resample_points))
                       for s in data]
        return self

    @property
    def labels(self) -> list[str]:
        return sorted({label for label, _ in self._train})

    def neighbours(self, sample: Sample) -> list[tuple[str, float]]:
        if not self._train:
            raise ValidationError("classifier is not fitted")
        vec = feature_vector(sample, self.resample_points)
        scored = sorted(((label, euclidean(vec, v)) for label, v in self._train),
                        key=lambda kv: kv[1])
        return scored[:max(self.k, self.top_k)]

    def predict(self, sample: Sample) -> Prediction:
        neigh = self.neighbours(sample)[:self.k]
        votes: Counter = Counter()
        dist_sum: dict[str, float] = defaultdict(float)
        for label, dist in neigh:
            votes[label] += 1.0 / (dist + 1e-9)
            dist_sum[label] += dist
        best = max(votes, key=lambda l: (votes[l], -dist_sum[l]))
        total = sum(votes.values()) or 1.0
        alternatives = sorted(
            ((label, dist_sum[label] / max(1, sum(1 for l, _ in neigh if l == label)))
             for label in votes), key=lambda kv: kv[1])[:self.top_k]
        return Prediction(label=best,
                          score=dist_sum[best] / max(1, sum(1 for l, _ in neigh if l == best)),
                          confidence=votes[best] / total,
                          alternatives=alternatives, method="knn")


class EnsembleClassifier:
    """Majority / confidence-weighted vote over several predictors."""

    def __init__(self, members):
        self.members = list(members)
        if not self.members:
            raise ValidationError("ensemble needs at least one member")

    def predict(self, sample: Sample) -> Prediction:
        votes: Counter = Counter()
        scores: dict[str, list[float]] = defaultdict(list)
        for member in self.members:
            pred = member.predict(sample)
            votes[pred.label] += 0.5 + pred.confidence
            scores[pred.label].append(pred.score)
        best = max(votes, key=lambda l: votes[l])
        total = sum(votes.values()) or 1.0
        alternatives = sorted(
            ((label, sum(v) / len(v)) for label, v in scores.items()),
            key=lambda kv: -votes[kv[0]])
        return Prediction(label=best, score=sum(scores[best]) / len(scores[best]),
                          confidence=votes[best] / total,
                          alternatives=alternatives, method="ensemble")
