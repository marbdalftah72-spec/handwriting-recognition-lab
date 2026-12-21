"""Dataset splitting, shuffling, balancing, and statistics."""
from __future__ import annotations

import random
import statistics
from collections import Counter

from .models import Dataset, Sample
from .validation import ValidationError, require_positive_int, require_ratio


def shuffled(dataset: Dataset, seed: int = 42) -> Dataset:
    samples = list(dataset.samples)
    random.Random(seed).shuffle(samples)
    return Dataset(samples, name=dataset.name)


def train_test_split(dataset: Dataset, test_ratio: float = 0.25,
                     seed: int = 42, stratify: bool = True) -> tuple[Dataset, Dataset]:
    require_ratio(test_ratio, "test_ratio", allow_one=False)
    if len(dataset) < 2:
        raise ValidationError("need at least 2 samples to split")
    rng = random.Random(seed)
    train, test = [], []
    if stratify:
        for label, group in sorted(dataset.by_label().items()):
            items = list(group)
            rng.shuffle(items)
            n_test = max(1, round(len(items) * test_ratio)) if len(items) > 1 else 0
            test.extend(items[:n_test])
            train.extend(items[n_test:])
        unlabelled = [s for s in dataset.samples if s.label is None]
        train.extend(unlabelled)
    else:
        items = list(dataset.samples)
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_ratio))
        test, train = items[:n_test], items[n_test:]
    if not train or not test:
        raise ValidationError("split produced an empty partition")
    return (Dataset(train, name=f"{dataset.name}-train"),
            Dataset(test, name=f"{dataset.name}-test"))


def kfold(dataset: Dataset, folds: int = 5, seed: int = 42) -> list[tuple[Dataset, Dataset]]:
    require_positive_int(folds, "folds", 1000)
    if folds < 2:
        raise ValidationError("folds must be at least 2")
    if len(dataset) < folds:
        raise ValidationError("dataset smaller than number of folds")
    items = list(dataset.samples)
    random.Random(seed).shuffle(items)
    chunks = [items[i::folds] for i in range(folds)]
    out = []
    for i in range(folds):
        test = chunks[i]
        train = [s for j, chunk in enumerate(chunks) if j != i for s in chunk]
        out.append((Dataset(train, name="fold-train"),
                    Dataset(test, name=f"fold-{i}-test")))
    return out


def balance(dataset: Dataset, seed: int = 42) -> Dataset:
    """Down-sample every class to the smallest class size."""
    groups = dataset.by_label()
    if not groups:
        raise ValidationError("no labelled samples to balance")
    target = min(len(v) for v in groups.values())
    rng = random.Random(seed)
    out = []
    for label in sorted(groups):
        items = list(groups[label])
        rng.shuffle(items)
        out.extend(items[:target])
    return Dataset(out, name=f"{dataset.name}-balanced")


def filter_labels(dataset: Dataset, labels) -> Dataset:
    keep = set(labels)
    return Dataset([s for s in dataset.samples if s.label in keep],
                   name=dataset.name)


def dataset_stats(dataset: Dataset) -> dict:
    counts = dataset.label_counts()
    points = [s.point_count for s in dataset.samples]
    strokes = [s.stroke_count for s in dataset.samples]
    return {
        "name": dataset.name,
        "samples": len(dataset),
        "classes": len(counts),
        "label_counts": counts,
        "points_mean": statistics.fmean(points) if points else 0.0,
        "points_min": min(points) if points else 0,
        "points_max": max(points) if points else 0,
        "strokes_mean": statistics.fmean(strokes) if strokes else 0.0,
        "unlabelled": sum(1 for s in dataset.samples if s.label is None),
    }
