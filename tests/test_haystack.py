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

    def test_minimum_size_and_estimate(self):
        doc, question = build_haystack(10)
        self.assertIn("Reference document:", doc)
        estimated = estimate_tokens(doc + " " + question)
        # Filler is clamped to 120 words plus needle sentences and the question.
        self.assertGreater(estimated, 120)
        self.assertLess(estimated, 400)
        doc2, question2 = build_haystack(2000)
        self.assertGreater(estimate_tokens(doc2 + " " + question2), 1500)


if __name__ == "__main__":
    unittest.main()
