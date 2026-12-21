"""Segment multi-character ink into per-character stroke groups."""
from __future__ import annotations

from .geometry import sample_box, stroke_box
from .models import Sample, Stroke
from .validation import ValidationError


def sort_strokes_reading_order(sample: Sample) -> list[Stroke]:
    return sorted(sample.strokes, key=lambda s: stroke_box(s).min_x)


def segment_strokes(sample: Sample, gap_ratio: float = 0.35) -> list[Sample]:
    """Group strokes into characters.

    Strokes whose x-intervals overlap (or nearly touch relative to the
    median character width estimate) belong to the same character; a clear
    horizontal gap starts a new character.  This keeps dotted / crossed
    characters together while separating spaced letters.
    """
    if gap_ratio < 0:
        raise ValidationError("gap_ratio must be >= 0")
    # Group in reading order, but keep the original pen order inside each
    # character: recognisers are stroke-order sensitive (e.g. H, I, T).
    indexed = sorted(enumerate(sample.strokes),
                     key=lambda pair: stroke_box(pair[1]).min_x)
    if not indexed:
        return []
    widths = sorted(stroke_box(s).width for _, s in indexed)
    median_width = widths[len(widths) // 2] or 1.0
    threshold = max(median_width * gap_ratio, 1e-9)
    groups: list[list[tuple[int, Stroke]]] = [[indexed[0]]]
    group_max_x = stroke_box(indexed[0][1]).max_x
    for pair in indexed[1:]:
        box = stroke_box(pair[1])
        gap = box.min_x - group_max_x
        if gap > threshold:
            groups.append([pair])
            group_max_x = box.max_x
        else:
            groups[-1].append(pair)
            group_max_x = max(group_max_x, box.max_x)
    ordered = [[s for _, s in sorted(group)] for group in groups]
    return [Sample(group, sample_id=f"{sample.sample_id or 'seg'}-{i}",
                   metadata={"segment_index": i})
            for i, group in enumerate(ordered)]


def segment_by_projection(sample: Sample, min_gap: float | None = None) -> list[Sample]:
    """Alternative segmentation using vertical projection valleys."""
    box = sample_box(sample)
    if min_gap is None:
        min_gap = max(box.width * 0.04, 1e-9)
    strokes = sort_strokes_reading_order(sample)
    groups: list[list[Stroke]] = []
    current: list[Stroke] = []
    current_max = None
    for stroke in strokes:
        sbox = stroke_box(stroke)
        if current and current_max is not None and sbox.min_x - current_max > min_gap:
            groups.append(current)
            current, current_max = [], None
        current.append(stroke)
        current_max = sbox.max_x if current_max is None else max(current_max, sbox.max_x)
    if current:
        groups.append(current)
    return [Sample(g, metadata={"segment_index": i}) for i, g in enumerate(groups)]


def merge_samples(samples, label: str | None = None) -> Sample:
    items = list(samples)
    if not items:
        raise ValidationError("merge_samples needs at least one sample")
    strokes = [s for item in items for s in item.strokes]
    return Sample(strokes, label=label)


def word_sample(samples, spacing: float = 20.0, label: str | None = None) -> Sample:
    """Lay character samples side by side into one word sample."""
    from .augmentation import translate
    items = list(samples)
    if not items:
        raise ValidationError("word_sample needs at least one character")
    out_strokes = []
    cursor = 0.0
    for item in items:
        box = sample_box(item)
        shifted = translate(item, cursor - box.min_x, -box.min_y)
        out_strokes.extend(shifted.strokes)
        cursor += box.width + spacing
    return Sample(out_strokes, label=label)
