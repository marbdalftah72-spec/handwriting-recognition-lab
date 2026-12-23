# Handwriting Recognition Lab

A runnable dependency-free Python laboratory for online handwriting
recognition: stroke capture models, geometry, preprocessing, feature
extraction, template matching (including Dynamic Time Warping), centroid and
k-nearest-neighbour classification, character segmentation, lexicon-based
word correction, synthetic data generation, augmentation, evaluation,
experiment tracking, reporting, persistence, a command-line interface, and an
API-like facade — all using only the Python standard library.

This is a research / teaching platform, not a production OCR engine. It works
on *online* handwriting (sequences of pen points grouped into strokes), which
makes every subsystem inspectable, deterministic, and testable without image
files or machine-learning frameworks.

## Features

- **Data model** — `Point`, `Stroke`, `Sample`, `Prediction`, `Dataset` with
  JSON round-tripping and strict validation.
- **Geometry** — bounding boxes, arc length, resampling, normalisation,
  Ramer–Douglas–Peucker simplification, centroid, curvature, direction
  histograms.
- **Preprocessing** — moving-average smoothing, duplicate / spike removal,
  aspect-preserving normalisation, slant estimation.
- **Templates** — built-in stroke templates for digits `0-9` and letters
  `A-Z` defined as normalised polylines.
- **Recognition** — template matching by resampled Euclidean distance and by
  DTW, plus trainable centroid and k-NN classifiers and an ensemble voter.
- **Segmentation** — split multi-stroke ink into character groups by
  horizontal gaps and overlap.
- **Language layer** — Levenshtein distance, lexicon correction, word
  decoding from per-character candidate lists (beam search).
- **Synthetic data & augmentation** — seeded generation from templates with
  jitter, scaling, rotation, translation, and point dropout.
- **Evaluation** — accuracy, per-class precision/recall/F1, confusion
  matrix, character/word error rate, k-fold cross-validation.
- **Experiments & persistence** — atomic JSON store, experiment registry
  with run records, dataset save/load.
- **Reporting** — Markdown, HTML, and JSON reports for evaluations and
  experiments.
- **Visualisation** — ASCII rendering and standalone SVG export of strokes.
- **Interfaces** — `HandwritingLab` API facade and a full CLI.

## Quick start

No installation or dependencies are required (Python 3.10+).

```bash
cd project44-handwriting-recognition-lab
export PYTHONPATH=src

# List built-in templates
python3 -m handwriting_lab templates

# Run the end-to-end demo (generate, recognise, evaluate, report)
python3 -m handwriting_lab demo

# Generate a synthetic dataset and evaluate the template recogniser
python3 -m handwriting_lab generate --per-class 5 --seed 7 --out /tmp/data.json
python3 -m handwriting_lab evaluate --data /tmp/data.json

# Recognise a sample stored as JSON
python3 -m handwriting_lab recognize --data examples/sample_seven.json

# Correct a word against the built-in lexicon
python3 -m handwriting_lab correct helo

# Run the test suite
python3 -m unittest discover -s tests -v
```

## Python API

```python
from handwriting_lab import HandwritingLab

lab = HandwritingLab()
sample = lab.template_sample("7")          # a Sample built from a template
result = lab.recognize(sample)             # Prediction(label, score, ...)
print(result.label, result.confidence)

dataset = lab.generate_dataset(per_class=4, seed=1)
report = lab.evaluate(dataset)
print(report["accuracy"])
print(lab.correct_word("helo"))
```

## Project layout

```
src/handwriting_lab/   21 modules: models, geometry, preprocessing,
                       features, templates, recognizer, classifier,
                       segmentation, language, synthetic, augmentation,
                       dataset, evaluation, experiments, persistence,
                       reporting, visualization, validation, config,
                       api, cli
tests/                 unittest suite (50+ tests)
docs/                  architecture, user guide, API reference,
                       algorithms, data format
examples/              example sample JSON
```

## Documentation

- [Architecture](docs/architecture.md)
- [User guide](docs/user_guide.md)
- [API reference](docs/api_reference.md)
- [Algorithms](docs/algorithms.md)
- [Data format](docs/data_format.md)

## Author

Ammar Abdel Fattah (عمار عبد الفتاح) — AI Engineer

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

![Handwriting Recognition Lab cover](https://capsule-render.vercel.app/api?type=waving&color=0:355c7d,50:6c5b7b,100:c06c84&height=160&section=header&text=Handwriting%20Recognition%20Lab&fontSize=36&fontColor=ffffff&animation=fadeIn)

![Handwriting Recognition Lab repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=handwriting-recognition-lab&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)

---

## Logo, pipeline and validation

<p align="center">
  <img src="assets/logo.svg" alt="Handwriting Recognition Lab logo" width="180">
</p>

<p align="center">
  <img src="https://cdn.simpleicons.org/python/3776AB" alt="Python logo" width="28">
  &nbsp;&nbsp;
  <img src="https://cdn.simpleicons.org/github/181717" alt="GitHub logo" width="28">
</p>

![Online handwriting pipeline: pen strokes, preprocessing, features, DTW/centroid/k-NN recognition, lexicon correction and evaluation](assets/architecture-flow.svg)

- **Logo** — [`assets/logo.svg`](assets/logo.svg): the pen-stroke "H" mark,
  drawn as sampled stroke points over ruled lines, mirroring how this lab
  represents online handwriting.
- **Pipeline diagram** — [`assets/architecture-flow.svg`](assets/architecture-flow.svg)
- **Validation guide** — [docs/validation-guide.md](docs/validation-guide.md):
  how to run the checks, how to read accuracy / precision / recall / F1 /
  confusion matrix / CER / WER, the scope limits of synthetic-data scores,
  and how to reproduce a run from its seed.
