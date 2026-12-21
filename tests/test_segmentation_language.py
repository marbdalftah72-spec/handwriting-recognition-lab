import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting_lab.language import (Lexicon, decode_word, edit_operations,
    levenshtein)
from handwriting_lab.segmentation import (merge_samples, segment_by_projection,
    segment_strokes, word_sample)
from handwriting_lab.synthetic import generate_word
from handwriting_lab.templates import template_sample
from handwriting_lab.validation import ValidationError


class TestSegmentation(unittest.TestCase):
    def test_word_segments_into_characters(self):
        word = word_sample([template_sample(c) for c in "LAB"], spacing=30)
        segments = segment_strokes(word)
        self.assertEqual(len(segments), 3)

    def test_multistroke_character_stays_together(self):
        word = word_sample([template_sample("H"), template_sample("I")],
                           spacing=40)
        segments = segment_strokes(word)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].stroke_count, 3)

    def test_projection_segmentation(self):
        word = generate_word("DATA", seed=1)
        self.assertEqual(len(segment_by_projection(word, min_gap=10)), 4)

    def test_merge_samples(self):
        merged = merge_samples([template_sample("A"), template_sample("B")],
                               label="AB")
        self.assertEqual(merged.label, "AB")
        with self.assertRaises(ValidationError):
            merge_samples([])

    def test_single_character_one_segment(self):
        self.assertEqual(len(segment_strokes(template_sample("T"))), 1)


class TestLanguage(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("same", "same"), 0)

    def test_edit_operations(self):
        ops = edit_operations("cat", "cut")
        self.assertIn("substitute a->u", ops)
        self.assertEqual(edit_operations("ab", "ab"), ["match", "match"])

    def test_lexicon_correct(self):
        lex = Lexicon()
        self.assertEqual(lex.correct("helo"), "hello")
        self.assertEqual(lex.correct("hello"), "hello")
        self.assertIn("hello", lex)
        self.assertGreater(len(lex), 20)

    def test_lexicon_suggest_sorted_by_distance(self):
        suggestions = Lexicon().suggest("wrld")
        self.assertEqual(suggestions[0][0], "world")
        self.assertEqual(suggestions[0][1], 1)

    def test_correct_sentence(self):
        self.assertEqual(Lexicon().correct_sentence("helo wrld"),
                         "hello world")

    def test_decode_word_beam(self):
        candidates = [[("H", 0.1), ("Y", 0.4)], [("I", 0.1), ("1", 0.2)]]
        result = decode_word(candidates)
        self.assertEqual(result["word"], "HI")
        self.assertEqual(len(result["alternatives"]), 4)

    def test_decode_word_lexicon_bonus(self):
        candidates = [[("H", 0.3)], [("E", 0.1)], [("L", 0.1)],
                      [("L", 0.1)], [("O", 0.3), ("0", 0.1)]]
        result = decode_word(candidates, lexicon=Lexicon())
        self.assertEqual(result["word"], "HELLO")

    def test_decode_rejects_empty(self):
        with self.assertRaises(ValidationError):
            decode_word([])


if __name__ == "__main__":
    unittest.main()
