"""API-like facade: one object exposing the whole laboratory.

The facade mirrors a REST-style resource surface (recognize, generate,
evaluate, correct, report) while staying an in-process Python API, so the
same operations are available to scripts, tests, and the CLI.
"""
from __future__ import annotations

from .classifier import CentroidClassifier, KNNClassifier
from .config import LabConfig
from .dataset import dataset_stats
from .evaluation import evaluate_predictor
from .experiments import compare_methods, run_experiment
from .features import feature_vector, structural_features
from .language import Lexicon, decode_word
from .models import Dataset, Prediction, Sample
from .persistence import load_dataset, load_sample, save_dataset
from .preprocessing import preprocess
from .recognizer import DTWRecognizer, TemplateRecognizer
from .reporting import evaluation_html, evaluation_json, evaluation_markdown
from .segmentation import segment_strokes
from .synthetic import generate_dataset, generate_word
from .templates import DIGITS, available_labels, template_sample
from .visualization import ascii_render, svg_render


class HandwritingLab:
    """Facade over recognition, data, language, evaluation, reporting."""

    def __init__(self, config: LabConfig | None = None,
                 lexicon_words=None):
        self.config = (config or LabConfig()).validate()
        self.lexicon = Lexicon(lexicon_words)
        self._template = TemplateRecognizer(
            resample_points=self.config.resample_points,
            top_k=self.config.top_k)
        self._dtw = None  # built lazily; DTW templates cost more
        self._trained = None

    # -- catalogue ------------------------------------------------------
    def labels(self) -> list[str]:
        return available_labels()

    def template_sample(self, label: str) -> Sample:
        return template_sample(label)

    # -- recognition ----------------------------------------------------
    def recognize(self, sample: Sample, method: str = "template") -> Prediction:
        if method == "template":
            return self._template.predict(sample)
        if method == "dtw":
            if self._dtw is None:
                self._dtw = DTWRecognizer(top_k=self.config.top_k)
            return self._dtw.predict(sample)
        if method in ("centroid", "knn"):
            if self._trained is None:
                raise ValueError("call train() before using a trained method")
            return self._trained.predict(sample)
        raise ValueError(f"unknown method {method!r}")

    def recognize_word(self, sample: Sample) -> dict:
        """Segment word ink, recognise each character, decode with lexicon."""
        segments = segment_strokes(sample, self.config.segment_gap_ratio)
        candidates, chars = [], []
        for segment in segments:
            pred = self._template.predict(segment)
            chars.append(pred.label)
            candidates.append([(label, score)
                               for label, score in pred.alternatives[:4]])
        decoded = decode_word(candidates, lexicon=self.lexicon,
                              beam_width=self.config.beam_width) if candidates else \
            {"word": "", "score": 0.0, "alternatives": []}
        return {"characters": chars, "raw": "".join(chars),
                "decoded": decoded["word"], "segments": len(segments),
                "alternatives": decoded["alternatives"]}

    def train(self, dataset: Dataset, method: str = "centroid"):
        if method == "centroid":
            self._trained = CentroidClassifier(
                self.config.resample_points, self.config.top_k).fit(dataset.samples)
        elif method == "knn":
            self._trained = KNNClassifier(
                self.config.knn_k, self.config.resample_points,
                self.config.top_k).fit(dataset.samples)
        else:
            raise ValueError("train() supports 'centroid' and 'knn'")
        return self

    # -- data -----------------------------------------------------------
    def generate_dataset(self, labels=None, per_class: int = 5,
                         seed: int | None = None) -> Dataset:
        return generate_dataset(labels=labels or list(DIGITS),
                                per_class=per_class,
                                seed=self.config.seed if seed is None else seed)

    def generate_word(self, word: str, seed: int | None = None) -> Sample:
        return generate_word(word, seed=self.config.seed if seed is None else seed)

    def preprocess(self, sample: Sample) -> Sample:
        return preprocess(sample, window=self.config.smooth_window)

    def features(self, sample: Sample) -> dict:
        return {"vector": feature_vector(sample, self.config.resample_points),
                "structural": structural_features(sample)}

    def dataset_stats(self, dataset: Dataset) -> dict:
        return dataset_stats(dataset)

    def save_dataset(self, dataset: Dataset, path):
        return save_dataset(dataset, path)

    def load_dataset(self, path) -> Dataset:
        return load_dataset(path)

    def load_sample(self, path) -> Sample:
        return load_sample(path)

    # -- language -------------------------------------------------------
    def correct_word(self, word: str) -> str:
        return self.lexicon.correct(
            word, max_distance=self.config.lexicon_max_distance)

    def suggest(self, word: str) -> list[tuple[str, int]]:
        return self.lexicon.suggest(
            word, max_distance=self.config.lexicon_max_distance)

    def correct_sentence(self, text: str) -> str:
        return self.lexicon.correct_sentence(
            text, max_distance=self.config.lexicon_max_distance)

    # -- evaluation / experiments / reporting ---------------------------
    def evaluate(self, dataset: Dataset, method: str = "template") -> dict:
        if method == "template":
            predictor = self._template
        elif method == "dtw":
            predictor = DTWRecognizer(top_k=self.config.top_k)
        else:
            raise ValueError("evaluate() supports 'template' and 'dtw'; "
                             "use experiment() for trained methods")
        return evaluate_predictor(predictor, dataset)

    def experiment(self, dataset: Dataset, method: str = "template") -> dict:
        return run_experiment(dataset, method=method, config=self.config)

    def compare(self, dataset: Dataset) -> dict:
        return compare_methods(dataset, config=self.config)

    def report(self, evaluation: dict, fmt: str = "markdown") -> str:
        if fmt == "markdown":
            return evaluation_markdown(evaluation)
        if fmt == "html":
            return evaluation_html(evaluation)
        if fmt == "json":
            return evaluation_json(evaluation)
        raise ValueError(f"unknown report format {fmt!r}")

    # -- visualisation --------------------------------------------------
    def ascii(self, sample: Sample, width: int = 32, height: int = 16) -> str:
        return ascii_render(sample, width=width, height=height)

    def svg(self, sample: Sample, size: int = 320) -> str:
        return svg_render(sample, size=size)

    # -- health ---------------------------------------------------------
    def health(self) -> dict:
        return {"status": "ok", "labels": len(self.labels()),
                "config": self.config.to_dict(),
                "lexicon_size": len(self.lexicon),
                "trained": self._trained is not None}
