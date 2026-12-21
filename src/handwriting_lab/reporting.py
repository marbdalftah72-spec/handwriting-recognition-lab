"""Reporting: Markdown / HTML / JSON rendering of results."""
from __future__ import annotations

import html
import json


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def evaluation_markdown(report: dict, title: str = "Evaluation report") -> str:
    lines = [f"# {title}", "",
             f"- Samples: {report.get('samples', 0)}",
             f"- Accuracy: {_pct(report.get('accuracy', 0.0))}",
             f"- Macro F1: {report.get('macro_f1', 0.0):.3f}",
             f"- Mean confidence: {report.get('mean_confidence', 0.0):.3f}",
             "", "## Per-class metrics", "",
             "| Label | Precision | Recall | F1 | Support |",
             "|---|---|---|---|---|"]
    for label, m in sorted(report.get("per_class", {}).items()):
        lines.append(f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} "
                     f"| {m['f1']:.3f} | {m['support']} |")
    confusion = report.get("confusion", {})
    labels = confusion.get("labels", [])
    if labels:
        lines += ["", "## Confusion matrix", "",
                  "| true \\ pred | " + " | ".join(labels) + " |",
                  "|" + "---|" * (len(labels) + 1)]
        for t in labels:
            row = confusion["matrix"].get(t, {})
            lines.append(f"| {t} | " + " | ".join(str(row.get(p, 0)) for p in labels) + " |")
    errors = report.get("errors", [])
    lines += ["", f"## Errors ({len(errors)})", ""]
    if errors:
        for e in errors[:50]:
            lines.append(f"- `{e.get('sample_id', '')}`: true `{e['true']}` "
                         f"predicted `{e['predicted']}` "
                         f"(confidence {e.get('confidence', 0):.2f})")
    else:
        lines.append("No errors.")
    return "\n".join(lines) + "\n"


def evaluation_html(report: dict, title: str = "Evaluation report") -> str:
    rows = "".join(
        f"<tr><td>{html.escape(str(label))}</td><td>{m['precision']:.3f}</td>"
        f"<td>{m['recall']:.3f}</td><td>{m['f1']:.3f}</td>"
        f"<td>{m['support']}</td></tr>"
        for label, m in sorted(report.get("per_class", {}).items()))
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;"
        "padding:.3rem .6rem}</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p>Samples: {report.get('samples', 0)} &middot; "
        f"Accuracy: {_pct(report.get('accuracy', 0.0))} &middot; "
        f"Macro F1: {report.get('macro_f1', 0.0):.3f}</p>"
        "<table><tr><th>Label</th><th>Precision</th><th>Recall</th>"
        f"<th>F1</th><th>Support</th></tr>{rows}</table>"
        "</body></html>\n")


def evaluation_json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def dataset_markdown(stats: dict) -> str:
    lines = [f"# Dataset: {stats.get('name', 'dataset')}", "",
             f"- Samples: {stats.get('samples', 0)}",
             f"- Classes: {stats.get('classes', 0)}",
             f"- Mean points per sample: {stats.get('points_mean', 0):.1f}",
             f"- Mean strokes per sample: {stats.get('strokes_mean', 0):.2f}",
             "", "| Label | Count |", "|---|---|"]
    for label, count in sorted(stats.get("label_counts", {}).items()):
        lines.append(f"| {label} | {count} |")
    return "\n".join(lines) + "\n"


def experiment_markdown(run: dict) -> str:
    lines = [f"# Experiment: {run.get('name', '')} (run {run.get('id', '?')})",
             "", "## Config", ""]
    for k, v in sorted(run.get("config", {}).items()):
        lines.append(f"- {k}: {v}")
    lines += ["", "## Metrics", ""]
    for k, v in sorted(run.get("metrics", {}).items()):
        lines.append(f"- {k}: {v}")
    if run.get("notes"):
        lines += ["", "## Notes", "", str(run["notes"])]
    return "\n".join(lines) + "\n"
