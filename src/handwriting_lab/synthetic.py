"""Seeded synthetic dataset generation from templates."""
from __future__ import annotations

import random

from .augmentation import augment
from .models import Dataset, Sample
from .templates import DIGITS, LETTERS, available_labels, template_sample
from .validation import ValidationError, require_positive_int


def generate_sample(label: str, rng: random.Random,
                    jitter_sigma: float = 1.6) -> Sample:
    base = template_sample(label, scale=100.0)
    out = augment(base, rng, jitter_sigma=jitter_sigma)
    out.label = label
    out.metadata = {"source": "synthetic"}
    return out


def generate_dataset(labels=None, per_class: int = 5, seed: int = 42,
                     jitter_sigma: float = 1.6, name: str = "synthetic") -> Dataset:
    require_positive_int(per_class, "per_class", 100000)
    chosen = list(labels) if labels is not None else list(DIGITS)
    if not chosen:
        raise ValidationError("labels must not be empty")
    unknown = [l for l in chosen if l not in available_labels()]
    if unknown:
        raise ValidationError(f"no templates for labels: {unknown}")
    rng = random.Random(seed)
    dataset = Dataset(name=name)
    for label in chosen:
        for i in range(per_class):
            sample = generate_sample(label, rng, jitter_sigma)
            sample.sample_id = f"{label}-{i}"
            dataset.add(sample)
    return dataset


def generate_word(word: str, seed: int = 42, spacing: float = 28.0) -> Sample:
    """Synthetic word ink: template letters laid out left to right."""
    from .segmentation import word_sample
    if not word or not word.isalpha():
        raise ValidationError("word must contain letters only")
    rng = random.Random(seed)
    chars = [generate_sample(ch.upper(), rng, jitter_sigma=1.2) for ch in word]
    out = word_sample(chars, spacing=spacing, label=word.upper())
    out.metadata = {"source": "synthetic-word"}
    return out


def label_sets() -> dict[str, str]:
    return {"digits": DIGITS, "letters": LETTERS,
            "all": "".join(available_labels())}
