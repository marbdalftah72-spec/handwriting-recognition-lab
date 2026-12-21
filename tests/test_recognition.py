import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting_lab.classifier import (CentroidClassifier,
    EnsembleClassifier, KNNClassifier)
from handwriting_lab.recognizer import (DTWRecognizer, TemplateRecognizer,
    dtw_distance)
from handwriting_lab.models import Point
from handwriting_lab.synthetic import generate_dataset
from handwriting_lab.templates import (DIGITS, LETTERS, available_labels,
    has_template, template_sample)
from handwriting_lab.validation import ValidationError


class TestTemplates(unittest.TestCase):
    def test_all_labels_available(self):
        self.assertEqual(len(available_labels()), 36)
        self.assertTrue(has_template("Q"))
        self.assertFalse(has_template("!"))

    def test_unknown_template_raises(self):
        with self.assertRaises(ValidationError):
            template_sample("!")


class TestTemplateRecognizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = TemplateRecognizer()

    def test_recognizes_every_template(self):
        for label in DIGITS + LETTERS:
            pred = self.rec.predict(template_sample(label))
            self.assertEqual(pred.label, label, label)

    def test_alternatives_sorted(self):
        pred = self.rec.predict(template_sample("3"))
        scores = [s for _, s in pred.alternatives]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual(len(scores), 5)

    def test_synthetic_digits_accuracy_high(self):
        ds = generate_dataset(per_class=4, seed=3)
        correct = sum(self.rec.predict(s).label == s.label for s in ds)
        self.assertGreaterEqual(correct / len(ds), 0.9)

    def test_confidence_range(self):
        pred = self.rec.predict(template_sample("8"))
        self.assertTrue(0.0 <= pred.confidence <= 1.0)


class TestDTW(unittest.TestCase):
    def test_identical_sequences_zero(self):
        pts = [Point(i, i) for i in range(5)]
        self.assertAlmostEqual(dtw_distance(pts, pts), 0.0)

    def test_dtw_recognizes_templates(self):
        rec = DTWRecognizer(templates=[template_sample(c) for c in "17LTV"])
        for label in "17LTV":
            self.assertEqual(rec.predict(template_sample(label)).label, label)


class TestClassifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = generate_dataset(per_class=5, seed=5)
        cls.test = generate_dataset(per_class=2, seed=99)

    def _accuracy(self, clf):
        return sum(clf.predict(s).label == s.label for s in self.test) / len(self.test)

    def test_centroid(self):
        clf = CentroidClassifier().fit(self.train.samples)
        self.assertGreaterEqual(self._accuracy(clf), 0.85)
        self.assertEqual(clf.labels, list(DIGITS))

    def test_knn(self):
        clf = KNNClassifier(k=3).fit(self.train.samples)
        self.assertGreaterEqual(self._accuracy(clf), 0.85)

    def test_knn_neighbours_count(self):
        clf = KNNClassifier(k=3).fit(self.train.samples)
        self.assertGreaterEqual(len(clf.neighbours(self.test.samples[0])), 3)

    def test_ensemble(self):
        ens = EnsembleClassifier([
            TemplateRecognizer(),
            CentroidClassifier().fit(self.train.samples)])
        self.assertEqual(ens.predict(template_sample("4")).label, "4")

    def test_unfitted_raises(self):
        with self.assertRaises(ValidationError):
            CentroidClassifier().predict(template_sample("1"))
        with self.assertRaises(ValidationError):
            KNNClassifier().predict(template_sample("1"))

    def test_fit_rejects_unlabelled(self):
        sample = template_sample("1")
        sample.label = None
        with self.assertRaises(ValidationError):
            CentroidClassifier().fit([sample])


if __name__ == "__main__":
    unittest.main()
