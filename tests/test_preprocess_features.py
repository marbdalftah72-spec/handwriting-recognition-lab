import random, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting_lab.augmentation import (augment, augment_dataset, dropout,
    jitter, rotate, scale, shear, translate)
from handwriting_lab.features import (crossing_counts, endpoints,
    feature_dimension, feature_vector, grid_features, resampled_vector,
    speed_profile, structural_features)
from handwriting_lab.geometry import bounding_box
from handwriting_lab.models import Point, Sample, Stroke
from handwriting_lab.preprocessing import (clean_sample, deskew_sample,
    estimate_slant, preprocess, remove_duplicates, remove_spikes,
    smooth_points)
from handwriting_lab.templates import template_sample
from handwriting_lab.validation import ValidationError


class TestPreprocessing(unittest.TestCase):
    def test_smooth_preserves_endpoints(self):
        pts = [Point(i, (i % 2) * 10) for i in range(9)]
        out = smooth_points(pts, 3)
        self.assertEqual((out[0].x, out[0].y), (pts[0].x, pts[0].y))
        self.assertEqual((out[-1].x, out[-1].y), (pts[-1].x, pts[-1].y))

    def test_smooth_rejects_even_window(self):
        with self.assertRaises(ValidationError):
            smooth_points([Point(0, 0)], 2)

    def test_remove_duplicates(self):
        pts = [Point(0, 0), Point(0, 0), Point(1, 1), Point(1, 1)]
        self.assertEqual(len(remove_duplicates(pts)), 2)

    def test_remove_spikes(self):
        pts = [Point(i, 0) for i in range(6)]
        pts.insert(3, Point(3, 500))
        out = remove_spikes(pts)
        self.assertTrue(all(p.y == 0 for p in out))

    def test_clean_and_preprocess(self):
        sample = template_sample("S")
        self.assertEqual(clean_sample(sample).label, "S")
        norm = preprocess(sample)
        box = bounding_box(norm.points)
        self.assertLessEqual(max(box.width, box.height), 1.0 + 1e-9)

    def test_slant_and_deskew(self):
        vertical = Sample([Stroke.from_coords([(50, i * 10) for i in range(10)])])
        self.assertAlmostEqual(estimate_slant(vertical), 0.0, places=6)
        sheared = shear(vertical, 0.3)
        self.assertGreater(abs(estimate_slant(sheared)), 0.1)
        fixed = deskew_sample(sheared)
        self.assertLess(abs(estimate_slant(fixed)), abs(estimate_slant(sheared)))


class TestFeatures(unittest.TestCase):
    def test_structural_features(self):
        feats = structural_features(template_sample("H"))
        self.assertEqual(feats["stroke_count"], 3.0)
        self.assertTrue(0 <= feats["centroid_x"] <= 1)

    def test_grid_features_sum(self):
        grid = grid_features(template_sample("O"), 4, 4)
        self.assertEqual(len(grid), 16)
        self.assertAlmostEqual(sum(grid), 1.0)

    def test_resampled_vector_length(self):
        self.assertEqual(len(resampled_vector(template_sample("2"), 20)), 40)

    def test_feature_vector_dimension(self):
        vec = feature_vector(template_sample("9"))
        self.assertEqual(len(vec), feature_dimension())
        self.assertTrue(all(isinstance(v, float) for v in vec))

    def test_crossings_and_endpoints(self):
        counts = crossing_counts(template_sample("X"))
        self.assertGreaterEqual(counts["horizontal_midline"], 1)
        self.assertEqual(len(endpoints(template_sample("T"))), 4)

    def test_speed_profile(self):
        sample = Sample([Stroke([Point(0, 0, 0), Point(3, 4, 1),
                                 Point(3, 4, 2)])])
        profile = speed_profile(sample)
        self.assertAlmostEqual(profile["max"], 5.0)


class TestAugmentation(unittest.TestCase):
    def test_translate_scale_rotate(self):
        sample = template_sample("L")
        moved = translate(sample, 10, -5)
        self.assertAlmostEqual(moved.points[0].x, sample.points[0].x + 10)
        big = scale(sample, 2.0)
        self.assertAlmostEqual(bounding_box(big.points).height,
                               2 * bounding_box(sample.points).height, places=5)
        turned = rotate(sample, 360)
        self.assertAlmostEqual(turned.points[0].x, sample.points[0].x, places=5)

    def test_scale_rejects_nonpositive(self):
        with self.assertRaises(ValidationError):
            scale(template_sample("L"), 0)

    def test_jitter_and_dropout_seeded(self):
        rng = random.Random(1)
        out = jitter(template_sample("7"), 1.0, rng)
        self.assertEqual(out.label, "7")
        dropped = dropout(template_sample("M"), 0.5, random.Random(2))
        self.assertGreaterEqual(dropped.point_count, 2)

    def test_augment_preserves_label_and_dataset_grows(self):
        sample = template_sample("5")
        self.assertEqual(augment(sample, random.Random(0)).label, "5")
        grown = augment_dataset([sample], copies=3, seed=0)
        self.assertEqual(len(grown), 4)


if __name__ == "__main__":
    unittest.main()
