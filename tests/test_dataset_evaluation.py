import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting_lab.classifier import CentroidClassifier
from handwriting_lab.dataset import (balance, dataset_stats, filter_labels,
    kfold, shuffled, train_test_split)
from handwriting_lab.evaluation import (accuracy, character_error_rate,
    confusion_matrix, cross_validate, evaluate_predictor, macro_f1,
    per_class_metrics, top_k_accuracy, word_error_rate)
from handwriting_lab.recognizer import TemplateRecognizer
from handwriting_lab.synthetic import generate_dataset, generate_sample, label_sets
import random
from handwriting_lab.validation import ValidationError


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate_dataset(per_class=6, seed=4)

    def test_generate_counts_and_determinism(self):
        again = generate_dataset(per_class=6, seed=4)
        self.assertEqual(len(self.ds), 60)
        self.assertEqual(self.ds.samples[0].points[0].x,
                         again.samples[0].points[0].x)

    def test_generate_rejects_unknown_label(self):
        with self.assertRaises(ValidationError):
            generate_dataset(labels=["!"], per_class=1)

    def test_train_test_split_stratified(self):
        train, test = train_test_split(self.ds, test_ratio=0.25, seed=1)
        self.assertEqual(len(train) + len(test), 60)
        self.assertEqual(set(test.labels), set(self.ds.labels))

    def test_kfold_partitions(self):
        folds = kfold(self.ds, folds=5, seed=1)
        self.assertEqual(len(folds), 5)
        for train, test in folds:
            self.assertEqual(len(train) + len(test), 60)

    def test_balance_and_filter_and_shuffle(self):
        subset = filter_labels(self.ds, ["1", "2"])
        self.assertEqual(len(subset), 12)
        self.assertEqual(len(balance(subset)), 12)
        self.assertEqual(len(shuffled(self.ds, seed=2)), 60)

    def test_stats(self):
        stats = dataset_stats(self.ds)
        self.assertEqual(stats["samples"], 60)
        self.assertEqual(stats["classes"], 10)
        self.assertGreater(stats["points_mean"], 0)

    def test_label_sets(self):
        self.assertEqual(label_sets()["digits"], "0123456789")
        sample = generate_sample("3", random.Random(0))
        self.assertEqual(sample.label, "3")


class TestEvaluation(unittest.TestCase):
    def test_accuracy(self):
        self.assertAlmostEqual(accuracy(["a", "b", "c"], ["a", "x", "c"]), 2 / 3)
        with self.assertRaises(ValidationError):
            accuracy([], [])

    def test_confusion_and_per_class(self):
        y_true, y_pred = ["a", "a", "b"], ["a", "b", "b"]
        conf = confusion_matrix(y_true, y_pred)
        self.assertEqual(conf["matrix"]["a"]["b"], 1)
        metrics = per_class_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics["b"]["recall"], 1.0)
        self.assertAlmostEqual(metrics["a"]["precision"], 1.0)
        self.assertGreater(macro_f1(y_true, y_pred), 0.5)

    def test_error_rates(self):
        self.assertAlmostEqual(character_error_rate("hello", "hallo"), 0.2)
        self.assertAlmostEqual(word_error_rate("a b c", "a x c"), 1 / 3)
        self.assertAlmostEqual(word_error_rate("a b", "a b"), 0.0)

    def test_evaluate_predictor(self):
        ds = generate_dataset(per_class=3, seed=8)
        report = evaluate_predictor(TemplateRecognizer(), ds)
        self.assertEqual(report["samples"], 30)
        self.assertGreaterEqual(report["accuracy"], 0.9)
        self.assertIn("confusion", report)

    def test_top_k_accuracy(self):
        ds = generate_dataset(per_class=2, seed=8)
        self.assertGreaterEqual(
            top_k_accuracy(TemplateRecognizer(), ds, k=3), 0.95)

    def test_cross_validate(self):
        ds = generate_dataset(labels=list("123"), per_class=6, seed=6)
        result = cross_validate(
            lambda train: CentroidClassifier().fit(train.samples),
            ds, folds=3, seed=1)
        self.assertEqual(len(result["fold_accuracies"]), 3)
        self.assertGreaterEqual(result["mean_accuracy"], 0.8)


if __name__ == "__main__":
    unittest.main()
