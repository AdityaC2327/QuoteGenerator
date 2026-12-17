import unittest

from quote_utils import clean_text, transform_mood


class CleanTextTests(unittest.TestCase):
    def test_lowercases_replaces_newlines_and_trims(self):
        self.assertEqual(clean_text("  HELLO\nWORLD  "), "hello world")


class TransformMoodTests(unittest.TestCase):
    def test_maps_known_mood_case_insensitively(self):
        self.assertEqual(transform_mood("HAPPY"), "joyful")

    def test_preserves_unmapped_mood(self):
        self.assertEqual(transform_mood("curious"), "curious")


if __name__ == "__main__":
    unittest.main()
