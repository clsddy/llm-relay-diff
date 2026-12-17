import unittest

from relaydiff.haystack import (
    DEFAULT_NEEDLES,
    build_haystack,
    estimate_tokens,
    evaluate_recall,
)


class HaystackTests(unittest.TestCase):
    def test_build_contains_needles_and_question(self):
        doc, question = build_haystack(1000)
        self.assertIn("Reference document:", doc)
        self.assertIn("apple", doc)
        for needle in DEFAULT_NEEDLES:
            self.assertEqual(doc.count(needle), 1)
        self.assertIn("secret code is", doc)
        self.assertIn("secret codes", question)
        self.assertIn("commas", question)

    def test_recall_is_case_insensitive(self):
        found = evaluate_recall("qk7m2, vx9p4, rt3w8")
        self.assertEqual(found, DEFAULT_NEEDLES)
        self.assertEqual(evaluate_recall("QK7M2 only"), ["QK7M2"])
        self.assertEqual(evaluate_recall(None), [])

    def test_minimum_size(self):
        doc, _ = build_haystack(10)
        self.assertIn("Reference document:", doc)
        self.assertEqual(estimate_tokens(10), 200)


if __name__ == "__main__":
    unittest.main()
