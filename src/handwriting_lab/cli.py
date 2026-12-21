"""Command-line interface for the Handwriting Recognition Lab."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import HandwritingLab
from .config import LabConfig
from .dataset import dataset_stats
from .experiments import METHODS, demo_experiment
from .persistence import load_dataset, load_sample, save_dataset
from .reporting import dataset_markdown, evaluation_markdown
from .synthetic import generate_dataset
from .templates import DIGITS, LETTERS, available_labels, template_sample
from .validation import ValidationError
from .visualization import ascii_render, svg_render


def _print_json(data) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="handwriting-lab",
        description="Online handwriting recognition laboratory (stdlib only)")
    parser.add_argument("--seed", type=int, default=42)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("templates", help="list built-in template labels")
    sub.add_parser("health", help="print laboratory health as JSON")

    demo = sub.add_parser("demo", help="run the end-to-end demo experiment")
    demo.add_argument("--per-class", type=int, default=6)

    gen = sub.add_parser("generate", help="generate a synthetic dataset")
    gen.add_argument("--labels", default=DIGITS,
                     help="characters to generate, e.g. 0123456789 or ABC")
    gen.add_argument("--per-class", type=int, default=5)
    gen.add_argument("--out", required=True)

    rec = sub.add_parser("recognize", help="recognise one sample JSON file")
    rec.add_argument("--data", required=True)
    rec.add_argument("--method", default="template",
                     choices=["template", "dtw"])

    tmpl = sub.add_parser("show", help="ASCII-render a template or sample")
    tmpl.add_argument("label", nargs="?", default="7")
    tmpl.add_argument("--data", help="sample JSON instead of a template label")
    tmpl.add_argument("--svg", help="write SVG to this path instead")

    ev = sub.add_parser("evaluate", help="evaluate on a dataset JSON file")
    ev.add_argument("--data", required=True)
    ev.add_argument("--method", default="template", choices=list(METHODS))
    ev.add_argument("--report", help="write a Markdown report to this path")

    stats = sub.add_parser("stats", help="dataset statistics")
    stats.add_argument("--data", required=True)

    corr = sub.add_parser("correct", help="correct a word via the lexicon")
    corr.add_argument("word")

    word = sub.add_parser("word", help="generate + recognise a synthetic word")
    word.add_argument("text")

    exp = sub.add_parser("experiment", help="compare methods on synthetic data")
    exp.add_argument("--labels", default=DIGITS)
    exp.add_argument("--per-class", type=int, default=6)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    lab = HandwritingLab(LabConfig(seed=args.seed))
    try:
        if args.command == "templates":
            print(" ".join(available_labels()))
            print(f"digits: {DIGITS}")
            print(f"letters: {LETTERS}")
        elif args.command == "health":
            _print_json(lab.health())
        elif args.command == "demo":
            result = demo_experiment(per_class=args.per_class, seed=args.seed)
            _print_json(result)
            print(f"Best method: {result['best_method']}")
        elif args.command == "generate":
            dataset = generate_dataset(labels=list(args.labels),
                                       per_class=args.per_class,
                                       seed=args.seed)
            save_dataset(dataset, args.out)
            print(f"Wrote {len(dataset)} samples to {args.out}")
            print(dataset_markdown(dataset_stats(dataset)))
        elif args.command == "recognize":
            sample = load_sample(args.data)
            pred = lab.recognize(sample, method=args.method)
            _print_json(pred.to_dict())
            print(ascii_render(sample))
        elif args.command == "show":
            sample = load_sample(args.data) if args.data else template_sample(args.label)
            if args.svg:
                Path(args.svg).write_text(svg_render(sample), encoding="utf-8")
                print(f"Wrote SVG to {args.svg}")
            else:
                print(ascii_render(sample))
        elif args.command == "evaluate":
            dataset = load_dataset(args.data)
            if args.method in ("template", "dtw"):
                report = lab.evaluate(dataset, method=args.method)
                summary = {k: report[k] for k in
                           ("samples", "accuracy", "macro_f1", "mean_confidence")}
                _print_json(summary)
                markdown = evaluation_markdown(report)
            else:
                result = lab.experiment(dataset, method=args.method)
                _print_json({k: result[k] for k in
                             ("method", "accuracy", "macro_f1",
                              "top3_accuracy", "test_samples")})
                markdown = evaluation_markdown(
                    {"samples": result["test_samples"],
                     "accuracy": result["accuracy"],
                     "macro_f1": result["macro_f1"],
                     "mean_confidence": result["mean_confidence"],
                     "per_class": result["per_class"],
                     "confusion": result["confusion"],
                     "errors": result["errors"]},
                    title=f"Experiment: {args.method}")
            if args.report:
                Path(args.report).write_text(markdown, encoding="utf-8")
                print(f"Wrote report to {args.report}")
            else:
                print(markdown)
        elif args.command == "stats":
            print(dataset_markdown(dataset_stats(load_dataset(args.data))))
        elif args.command == "correct":
            _print_json({"input": args.word,
                         "corrected": lab.correct_word(args.word),
                         "suggestions": lab.suggest(args.word)})
        elif args.command == "word":
            sample = lab.generate_word(args.text)
            _print_json(lab.recognize_word(sample))
            print(ascii_render(sample, width=64, height=14))
        elif args.command == "experiment":
            dataset = generate_dataset(labels=list(args.labels),
                                       per_class=args.per_class,
                                       seed=args.seed)
            _print_json(lab.compare(dataset))
        else:  # pragma: no cover - argparse enforces the choices
            return 2
    except (ValidationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
