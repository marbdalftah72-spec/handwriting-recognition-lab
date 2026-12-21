"""Experiment pipelines: compare recognisers end to end."""
from __future__ import annotations

import time

from .classifier import CentroidClassifier, EnsembleClassifier, KNNClassifier
from .config import LabConfig
from .dataset import dataset_stats, train_test_split
from .evaluation import cross_validate, evaluate_predictor, top_k_accuracy
from .models import Dataset
from .recognizer import DTWRecognizer, TemplateRecognizer
from .synthetic import generate_dataset
from .templates import DIGITS
from .validation import ValidationError


def build_predictor(method: str, train: Dataset, config: LabConfig):
    method = method.lower()
    if method == "template":
        return TemplateRecognizer(resample_points=config.resample_points,
                                  top_k=config.top_k)
    if method == "dtw":
        return DTWRecognizer(top_k=config.top_k)
    if method == "centroid":
        return CentroidClassifier(config.resample_points, config.top_k).fit(train.samples)
    if method == "knn":
        return KNNClassifier(config.knn_k, config.resample_points,
                             config.top_k).fit(train.samples)
    if method == "ensemble":
        return EnsembleClassifier([
            TemplateRecognizer(resample_points=config.resample_points,
                               top_k=config.top_k),
            CentroidClassifier(config.resample_points, config.top_k).fit(train.samples),
            KNNClassifier(config.knn_k, config.resample_points,
                          config.top_k).fit(train.samples),
        ])
    raise ValidationError(
        f"unknown method {method!r}; use template, dtw, centroid, knn, ensemble")


METHODS = ("template", "dtw", "centroid", "knn", "ensemble")


def run_experiment(dataset: Dataset, method: str = "template",
                   config: LabConfig | None = None,
                   test_ratio: float = 0.25) -> dict:
    config = (config or LabConfig()).validate()
    started = time.perf_counter()
    train, test = train_test_split(dataset, test_ratio=test_ratio,
                                   seed=config.seed)
    predictor = build_predictor(method, train, config)
    report = evaluate_predictor(predictor, test)
    return {
        "method": method,
        "config": config.to_dict(),
        "dataset": dataset_stats(dataset),
        "train_samples": len(train),
        "test_samples": len(test),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "mean_confidence": report["mean_confidence"],
        "top3_accuracy": top_k_accuracy(predictor, test, k=3),
        "errors": report["errors"],
        "per_class": report["per_class"],
        "confusion": report["confusion"],
        "elapsed_seconds": time.perf_counter() - started,
    }


def compare_methods(dataset: Dataset, methods=METHODS,
                    config: LabConfig | None = None) -> dict:
    results = {}
    for method in methods:
        result = run_experiment(dataset, method=method, config=config)
        results[method] = {"accuracy": result["accuracy"],
                           "macro_f1": result["macro_f1"],
                           "top3_accuracy": result["top3_accuracy"],
                           "elapsed_seconds": result["elapsed_seconds"]}
    best = max(results, key=lambda m: results[m]["accuracy"]) if results else None
    return {"results": results, "best_method": best}


def run_cross_validation(dataset: Dataset, method: str = "centroid",
                         folds: int = 5, config: LabConfig | None = None) -> dict:
    config = (config or LabConfig()).validate()
    return cross_validate(
        lambda train: build_predictor(method, train, config),
        dataset, folds=folds, seed=config.seed)


def demo_experiment(per_class: int = 6, seed: int = 7) -> dict:
    """Self-contained demo: synthetic digits, all methods compared."""
    dataset = generate_dataset(labels=list(DIGITS), per_class=per_class,
                               seed=seed, name="demo-digits")
    comparison = compare_methods(dataset, config=LabConfig(seed=seed))
    return {"dataset": dataset_stats(dataset), **comparison}
