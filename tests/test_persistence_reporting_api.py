import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting_lab import HandwritingLab, LabConfig
from handwriting_lab.cli import main as cli_main
from handwriting_lab.config import LabConfig as Config
from handwriting_lab.persistence import (ExperimentRegistry, JsonStore,
    load_dataset, load_sample, read_json, save_dataset, save_sample)
from handwriting_lab.reporting import (dataset_markdown, evaluation_html,
    evaluation_json, evaluation_markdown, experiment_markdown)
from handwriting_lab.synthetic import generate_dataset
from handwriting_lab.templates import template_sample
from handwriting_lab.validation import ValidationError
from handwriting_lab.visualization import ascii_render, confusion_ascii, svg_render


class TestPersistence(unittest.TestCase):
    def test_dataset_and_sample_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = generate_dataset(per_class=2, seed=1)
            path = Path(tmp) / "data.json"
            save_dataset(ds, path)
            self.assertEqual(len(load_dataset(path)), len(ds))
            spath = Path(tmp) / "sample.json"
            save_sample(template_sample("7"), spath)
            self.assertEqual(load_sample(spath).label, "7")

    def test_missing_and_invalid_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValidationError):
                read_json(Path(tmp) / "nope.json")
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValidationError):
                read_json(bad)

    def test_json_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonStore(Path(tmp) / "store.json")
            store.set("alpha", 1)
            self.assertIn("alpha", store)
            self.assertEqual(JsonStore(Path(tmp) / "store.json").get("alpha"), 1)
            self.assertTrue(store.delete("alpha"))
            self.assertFalse(store.delete("alpha"))

    def test_experiment_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = ExperimentRegistry(Path(tmp) / "runs.json")
            reg.record("exp", {"seed": 1}, {"accuracy": 0.8})
            reg.record("exp", {"seed": 2}, {"accuracy": 0.95})
            self.assertEqual(reg.best()["metrics"]["accuracy"], 0.95)
            self.assertEqual(reg.summary()["runs"], 2)


class TestReportingVisualization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lab = HandwritingLab()
        cls.report = lab.evaluate(generate_dataset(per_class=2, seed=2))

    def test_markdown_report(self):
        text = evaluation_markdown(self.report)
        self.assertIn("# Evaluation report", text)
        self.assertIn("Accuracy", text)
        self.assertIn("Confusion matrix", text)

    def test_html_report_escapes(self):
        text = evaluation_html(self.report, title="<b>x</b>")
        self.assertIn("&lt;b&gt;", text)
        self.assertTrue(text.startswith("<!DOCTYPE html>"))

    def test_json_report_parses(self):
        data = json.loads(evaluation_json(self.report))
        self.assertEqual(data["samples"], 20)

    def test_dataset_and_experiment_markdown(self):
        self.assertIn("Samples", dataset_markdown(
            {"name": "d", "samples": 3, "classes": 1, "label_counts": {"1": 3}}))
        self.assertIn("accuracy", experiment_markdown(
            {"name": "e", "id": 1, "config": {}, "metrics": {"accuracy": 1}}))

    def test_ascii_and_svg(self):
        art = ascii_render(template_sample("7"), width=20, height=10)
        self.assertIn("#", art)
        self.assertEqual(len(art.splitlines()), 10)
        svg = svg_render(template_sample("A"))
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("<path", svg)

    def test_confusion_ascii(self):
        text = confusion_ascii(self.report["confusion"])
        self.assertIn("0", text)


class TestConfigApiCli(unittest.TestCase):
    def test_config_validation(self):
        self.assertEqual(Config.from_dict({"seed": 3}).seed, 3)
        with self.assertRaises(ValidationError):
            Config.from_dict({"unknown": 1})
        with self.assertRaises(ValidationError):
            Config(smooth_window=2).validate()

    def test_api_end_to_end(self):
        lab = HandwritingLab()
        self.assertEqual(lab.recognize(lab.template_sample("9")).label, "9")
        self.assertEqual(lab.correct_word("wrld"), "world")
        self.assertEqual(lab.health()["status"], "ok")
        ds = lab.generate_dataset(per_class=3, seed=5)
        lab.train(ds, method="centroid")
        self.assertEqual(lab.recognize(lab.template_sample("2"),
                                       method="centroid").label, "2")
        self.assertIn("Accuracy", lab.report(lab.evaluate(ds)))

    def test_api_word_recognition(self):
        lab = HandwritingLab()
        result = lab.recognize_word(lab.generate_word("LAB", seed=2))
        self.assertEqual(result["raw"], "LAB")
        self.assertEqual(result["segments"], 3)

    def test_api_experiment(self):
        lab = HandwritingLab()
        result = lab.experiment(lab.generate_dataset(per_class=4, seed=5),
                                method="template")
        self.assertGreaterEqual(result["accuracy"], 0.8)

    def test_cli_commands(self):
        self.assertEqual(cli_main(["templates"]), 0)
        self.assertEqual(cli_main(["correct", "helo"]), 0)
        self.assertEqual(cli_main(["show", "7"]), 0)
        self.assertEqual(cli_main(["health"]), 0)

    def test_cli_generate_and_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = str(Path(tmp) / "data.json")
            report = str(Path(tmp) / "report.md")
            self.assertEqual(cli_main(["generate", "--per-class", "2",
                                       "--out", data]), 0)
            self.assertEqual(cli_main(["evaluate", "--data", data,
                                       "--report", report]), 0)
            self.assertIn("Accuracy", Path(report).read_text(encoding="utf-8"))
            self.assertEqual(cli_main(["stats", "--data", data]), 0)


if __name__ == "__main__":
    unittest.main()
