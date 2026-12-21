"""Evaluation: accuracy, confusion, per-class metrics, CER/WER, CV."""
from __future__ import annotations

from collections import Counter, defaultdict

from .dataset import kfold
from .language import levenshtein
from .models import Dataset
from .validation import ValidationError, require_same_length


def accuracy(y_true, y_pred) -> float:
    require_same_length(list(y_true), list(y_pred), "y_true/y_pred")
    true, pred = list(y_true), list(y_pred)
    if not true:
        raise ValidationError("accuracy needs at least one item")
    return sum(1 for a, b in zip(true, pred) if a == b) / len(true)


def confusion_matrix(y_true, y_pred, labels=None) -> dict:
    true, pred = list(y_true), list(y_pred)
    require_same_length(true, pred, "y_true/y_pred")
    labs = list(labels) if labels else sorted(set(true) | set(pred))
    matrix = {t: {p: 0 for p in labs} for t in labs}
    for t, p in zip(true, pred):
        matrix.setdefault(t, {l: 0 for l in labs})
        matrix[t][p] = matrix[t].get(p, 0) + 1
    return {"labels": labs, "matrix": matrix}


def per_class_metrics(y_true, y_pred) -> dict[str, dict]:
    true, pred = list(y_true), list(y_pred)
    require_same_length(true, pred, "y_true/y_pred")
    out = {}
    for label in sorted(set(true) | set(pred)):
        tp = sum(1 for t, p in zip(true, pred) if t == p == label)
        fp = sum(1 for t, p in zip(true, pred) if p == label and t != label)
        fn = sum(1 for t, p in zip(true, pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        out[label] = {"precision": precision, "recall": recall, "f1": f1,
                      "support": tp + fn, "tp": tp, "fp": fp, "fn": fn}
    return out


def macro_f1(y_true, y_pred) -> float:
    metrics = per_class_metrics(y_true, y_pred)
    return sum(m["f1"] for m in metrics.values()) / len(metrics) if metrics else 0.0


def character_error_rate(reference: str, hypothesis: str) -> float:
    if not reference:
        raise ValidationError("reference must not be empty")
    return levenshtein(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        raise ValidationError("reference must not be empty")
    # Levenshtein over word units via the string routine on joined ids.
    # Implement word-level DP directly to avoid separator collisions.
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i]
        for j, hw in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if rw == hw else 1)))
        prev = cur
    return prev[len(hyp)] / len(ref)


def evaluate_predictor(predictor, dataset: Dataset) -> dict:
    labelled = [s for s in dataset.samples if s.label is not None]
    if not labelled:
        raise ValidationError("evaluation needs labelled samples")
    y_true, y_pred, confidences, errors = [], [], [], []
    for sample in labelled:
        pred = predictor.predict(sample)
        y_true.append(sample.label)
        y_pred.append(pred.label)
        confidences.append(pred.confidence)
        if pred.label != sample.label:
            errors.append({"sample_id": sample.sample_id, "true": sample.label,
                           "predicted": pred.label,
                           "confidence": pred.confidence})
    return {
        "samples": len(labelled),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "mean_confidence": sum(confidences) / len(confidences),
        "per_class": per_class_metrics(y_true, y_pred),
        "confusion": confusion_matrix(y_true, y_pred),
        "errors": errors,
        "y_true": y_true, "y_pred": y_pred,
    }


def cross_validate(make_predictor, dataset: Dataset, folds: int = 5,
                   seed: int = 42) -> dict:
    """make_predictor(train_dataset) -> predictor with .predict(sample)."""
    scores = []
    for train, test in kfold(dataset, folds=folds, seed=seed):
        predictor = make_predictor(train)
        scores.append(evaluate_predictor(predictor, test)["accuracy"])
    return {"folds": folds, "fold_accuracies": scores,
            "mean_accuracy": sum(scores) / len(scores),
            "min_accuracy": min(scores), "max_accuracy": max(scores)}


def top_k_accuracy(predictor, dataset: Dataset, k: int = 3) -> float:
    labelled = [s for s in dataset.samples if s.label is not None]
    if not labelled:
        raise ValidationError("top-k needs labelled samples")
    hits = 0
    for sample in labelled:
        pred = predictor.predict(sample)
        labels = [label for label, _ in pred.alternatives[:k]] or [pred.label]
        if sample.label in labels:
            hits += 1
    return hits / len(labelled)
