"""Tests for Normalizer behavior."""

from __future__ import annotations

import unittest

from src.data_prep.normalizer import Normalizer


class TestDataPrep(unittest.TestCase):
    """Test cases for Normalizer."""

    def setUp(self) -> None:
        self.normalizer = Normalizer()

    def test_lowercase_independent(self) -> None:
        self.assertEqual(self.normalizer.lowercase("HeLLo"), "hello")

    def test_remove_punctuation_independent(self) -> None:
        self.assertEqual(self.normalizer.remove_punctuation("hello, world!"), "hello  world\n")

    def test_remove_numbers_independent(self) -> None:
        self.assertEqual(self.normalizer.remove_numbers("chapter 3"), "chapter  ")

    def test_remove_whitespace_independent(self) -> None:
        self.assertEqual(self.normalizer.remove_whitespace(" hello   world \n\n next   line "), "hello world\nnext line")

    def test_normalize_sequence(self) -> None:
        self.assertEqual(self.normalizer.normalize("  HELLO,  World! 42  "), "hello world")

    def test_strip_gutenberg_removes_header_and_footer(self) -> None:
        raw = (
            "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
            "Body text here.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***"
        )
        self.assertEqual(self.normalizer.strip_gutenberg(raw), "Body text here.")

    def test_sentence_tokenize_returns_non_empty_list(self) -> None:
        sentences = self.normalizer.sentence_tokenize("hello world\nnext line")
        self.assertGreaterEqual(len(sentences), 1)

    def test_word_tokenize_returns_only_non_empty_strings(self) -> None:
        tokens = self.normalizer.word_tokenize("hello   world   again")
        self.assertEqual(tokens, ["hello", "world", "again"])


if __name__ == "__main__":
    unittest.main()
