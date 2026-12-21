# Architecture

The lab is layered so each subsystem can be used (and tested) on its own.
Dependencies point downward only; the API facade and CLI sit on top.

```
cli.py ──► api.py (HandwritingLab facade)
              │
   experiments.py ──► evaluation.py ──► dataset.py
              │              │
   classifier.py   recognizer.py   language.py   segmentation.py
              │              │           │
   features.py ──► preprocessing.py   synthetic.py ──► augmentation.py
              │              │           │
   templates.py ──► geometry.py ──► models.py ──► validation.py
   reporting.py   visualization.py   persistence.py   config.py
```

## Layers

1. **Foundation** — `validation` (fail-fast input checks), `config`
   (`LabConfig`), `models` (`Point`, `Stroke`, `Sample`, `Prediction`,
   `Dataset`), `geometry` (boxes, resampling, normalisation, simplification).
2. **Ink processing** — `preprocessing` (smoothing, spike removal, deskew),
   `features` (structural, grid, direction, resampled vectors),
   `augmentation` (seeded geometric transforms), `segmentation`
   (stroke grouping into characters, preserving pen order inside a group).
3. **Recognition** — `templates` (digits + capital letters as polylines),
   `recognizer` (resampled-Euclidean and DTW template matching),
   `classifier` (centroid, k-NN, ensemble), `language` (lexicon,
   Levenshtein, beam decoding).
4. **Data & measurement** — `synthetic` (seeded generation from templates),
   `dataset` (split / k-fold / balance / stats), `evaluation` (accuracy,
   confusion, per-class P/R/F1, CER/WER, cross-validation),
   `experiments` (method comparison pipelines).
5. **Output** — `persistence` (atomic JSON, dataset files, experiment
   registry), `reporting` (Markdown/HTML/JSON), `visualization`
   (ASCII + SVG).
6. **Interfaces** — `api.HandwritingLab` facade and `cli` (argparse).

## Design decisions

- **Online ink, not images.** Strokes are sequences of points, so every
  stage is inspectable and deterministic without image libraries.
- **Standard library only.** No installation step; the whole system runs
  with `PYTHONPATH=src python3 -m handwriting_lab ...`.
- **Normalisation before comparison.** Samples are scaled into a unit box
  preserving aspect ratio, so recognition is translation/scale invariant.
- **Stroke order matters.** Resampling concatenates strokes in pen order;
  segmentation therefore restores original stroke order inside each
  character group (critical for multi-stroke letters such as H, I, T).
- **Seeded randomness everywhere.** Synthetic data, augmentation, splits,
  and cross-validation all take explicit seeds for reproducibility.
- **Atomic persistence.** JSON writes go through a temp file + rename, so a
  crash never leaves a half-written dataset or registry.
