# User guide

## Running

Python 3.10+, no dependencies.

```bash
export PYTHONPATH=src
python3 -m handwriting_lab --help
```

## CLI commands

| Command | Purpose |
|---|---|
| `templates` | list the 36 built-in template labels |
| `health` | facade health + active config as JSON |
| `demo [--per-class N]` | generate synthetic digits, compare all 5 methods |
| `generate --labels 0123 --per-class 5 --out data.json` | synthetic dataset to JSON |
| `recognize --data sample.json [--method template\|dtw]` | recognise one sample |
| `show 7 [--svg out.svg]` / `show --data sample.json` | ASCII or SVG rendering |
| `evaluate --data data.json [--method M] [--report report.md]` | metrics + report |
| `stats --data data.json` | dataset statistics |
| `correct helo` | lexicon correction + suggestions |
| `word HELLO` | generate a synthetic word, segment and recognise it |
| `experiment --labels 0123456789 --per-class 6` | compare methods as JSON |

`--seed` (before the subcommand) controls all seeded generation/splitting.

## Typical workflow

```bash
python3 -m handwriting_lab generate --per-class 8 --out /tmp/digits.json
python3 -m handwriting_lab evaluate --data /tmp/digits.json --report /tmp/report.md
python3 -m handwriting_lab evaluate --data /tmp/digits.json --method centroid
python3 -m handwriting_lab word WORLD
python3 -m handwriting_lab correct recogniton
```

## Python usage

```python
from handwriting_lab import HandwritingLab

lab = HandwritingLab()
dataset = lab.generate_dataset(per_class=6, seed=7)
print(lab.evaluate(dataset)["accuracy"])       # template recogniser
print(lab.compare(dataset)["best_method"])     # all five methods
lab.train(dataset, method="knn")
print(lab.recognize(lab.template_sample("4"), method="knn").label)
print(lab.recognize_word(lab.generate_word("DATA", seed=1)))
print(lab.ascii(lab.template_sample("R")))
```

## Bringing your own ink

Any source that produces pen points works: build `Sample` objects from
`Stroke.from_coords([(x, y), ...])`, or write JSON in the format described
in [data_format.md](data_format.md) and load it with `lab.load_dataset` /
`lab.load_sample`. Coordinates may use any scale and origin — recognition
normalises them — but keep the y-axis direction consistent with the
templates (y increasing downwards, as on a tablet/screen).
