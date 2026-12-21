import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting_lab.geometry import (bounding_box, centroid,
    direction_histogram, euclidean, mean_curvature, normalize_points,
    normalize_sample, path_length, resample_points, resample_sample,
    simplify_points)
from handwriting_lab.models import Dataset, Point, Prediction, Sample, Stroke
from handwriting_lab.templates import template_sample
from handwriting_lab.validation import ValidationError


class TestModels(unittest.TestCase):
    def test_point_distance(self):
        self.assertAlmostEqual(Point(0, 0).distance_to(Point(3, 4)), 5.0)

    def test_point_rejects_nan(self):
        with self.assertRaises(ValidationError):
            Point(float("nan"), 0)

    def test_point_from_list_and_dict(self):
        self.assertEqual(Point.from_dict([1, 2]).x, 1.0)
        self.assertEqual(Point.from_dict({"x": 3, "y": 4}).y, 4.0)

    def test_stroke_length_and_empty(self):
        s = Stroke.from_coords([(0, 0), (3, 4), (3, 4)])
        self.assertAlmostEqual(s.length, 5.0)
        with self.assertRaises(ValidationError):
            Stroke([])

    def test_sample_roundtrip(self):
        sample = template_sample("A")
        clone = Sample.from_dict(sample.to_dict())
        self.assertEqual(clone.label, "A")
        self.assertEqual(clone.point_count, sample.point_count)
        self.assertEqual(clone.stroke_count, 2)

    def test_sample_requires_strokes(self):
        with self.assertRaises(ValidationError):
            Sample([])

    def test_dataset_labels_counts(self):
        ds = Dataset([template_sample("1"), template_sample("1"),
                      template_sample("2")])
        self.assertEqual(ds.label_counts(), {"1": 2, "2": 1})
        self.assertEqual(ds.labels, ["1", "2"])
        self.assertEqual(len(Dataset.from_dict(ds.to_dict())), 3)

    def test_prediction_validation(self):
        p = Prediction("7", 0.1, 0.9)
        self.assertEqual(p.to_dict()["label"], "7")
        with self.assertRaises(ValidationError):
            Prediction("7", 0.1, 1.5)


class TestGeometry(unittest.TestCase):
    def test_bounding_box(self):
        box = bounding_box([Point(1, 2), Point(5, 9), Point(3, 4)])
        self.assertEqual((box.width, box.height, box.area), (4, 7, 28))
        self.assertTrue(box.contains(Point(3, 4)))
        self.assertFalse(box.contains(Point(9, 4)))

    def test_centroid_and_length(self):
        pts = [Point(0, 0), Point(2, 0), Point(2, 2)]
        self.assertAlmostEqual(path_length(pts), 4.0)
        c = centroid(pts)
        self.assertAlmostEqual(c.x, 4 / 3)

    def test_resample_exact_count_and_endpoints(self):
        pts = [Point(0, 0), Point(10, 0)]
        out = resample_points(pts, 6)
        self.assertEqual(len(out), 6)
        self.assertEqual(out[0].x, 0)
        self.assertAlmostEqual(out[-1].x, 10)
        self.assertAlmostEqual(out[1].x, 2)

    def test_resample_sample_count(self):
        self.assertEqual(len(resample_sample(template_sample("H"), 32)), 32)
        self.assertEqual(len(resample_sample(template_sample("7"), 17)), 17)

    def test_normalize_preserves_aspect(self):
        pts = normalize_points([Point(0, 0), Point(10, 5)])
        box = bounding_box(pts)
        self.assertAlmostEqual(box.width, 1.0)
        self.assertAlmostEqual(box.height, 0.5)
        self.assertAlmostEqual(box.min_y, 0.25)

    def test_normalize_sample_unit_box(self):
        norm = normalize_sample(template_sample("W"))
        box = bounding_box(norm.points)
        self.assertLessEqual(box.max_x, 1.0 + 1e-9)
        self.assertLessEqual(box.max_y, 1.0 + 1e-9)

    def test_simplify_collinear(self):
        pts = [Point(i, i) for i in range(10)]
        self.assertEqual(len(simplify_points(pts, 0.01)), 2)

    def test_simplify_keeps_corner(self):
        pts = [Point(0, 0), Point(5, 0), Point(5, 5)]
        self.assertEqual(len(simplify_points(pts, 0.01)), 3)

    def test_direction_histogram_sums_to_one(self):
        hist = direction_histogram([Point(0, 0), Point(1, 0), Point(1, 1)])
        self.assertAlmostEqual(sum(hist), 1.0)

    def test_mean_curvature_straight_vs_corner(self):
        straight = mean_curvature([Point(i, 0) for i in range(5)])
        corner = mean_curvature([Point(0, 0), Point(1, 0), Point(1, 1)])
        self.assertAlmostEqual(straight, 0.0)
        self.assertGreater(corner, 1.0)

    def test_euclidean_and_mismatch(self):
        self.assertAlmostEqual(euclidean([0, 0], [3, 4]), 5.0)
        with self.assertRaises(ValidationError):
            euclidean([1], [1, 2])


if __name__ == "__main__":
    unittest.main()
