"""Tests for NGramModel behavior."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from src.model.ngram_model import NGramModel


class TestNGramModel(unittest.TestCase):
    """Test cases for NGramModel."""

    def setUp(self) -> None:
        """Create a small deterministic token corpus for model tests."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.token_file = Path(self.temp_dir.name) / "tokens.txt"
        self.token_file.write_text(
            "i like tea\n"
            "i like coffee\n"
            "you like tea\n"
            "rareword appears once\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        """Clean up temporary files after each test."""
        self.temp_dir.cleanup()

    def _build_model(self) -> NGramModel:
        with patch.dict(
            "os.environ",
            {
                "NGRAM_ORDER": "2",
                "UNK_THRESHOLD": "2",
                "SMOOTHING_ENABLED": "false",
            },
            clear=False,
        ):
            model = NGramModel()
            model.build_vocab(str(self.token_file))
            model.build_counts_and_probabilities(str(self.token_file))
        return model

    def test_build_vocab_includes_unk_and_excludes_low_frequency_words(self) -> None:
        model = self._build_model()
        self.assertIn("<UNK>", model.vocab)
        self.assertNotIn("rareword", model.vocab)

    def test_lookup_returns_non_empty_dict_for_seen_context(self) -> None:
        model = self._build_model()
        self.assertTrue(model.lookup(["like"]))

    def test_lookup_falls_back_to_unigram_for_unseen_context(self) -> None:
        model = self._build_model()
        self.assertTrue(model.lookup(["missingcontext"]))

    def test_lookup_returns_empty_dict_when_all_orders_fail(self) -> None:
        model = self._build_model()
        model.model = {"1gram": {}, "2gram": {}}
        self.assertEqual(model.lookup(["like"]), {})

    def test_probabilities_for_context_sum_to_one(self) -> None:
        model = self._build_model()
        predictions = model.lookup(["like"])
        self.assertAlmostEqual(sum(predictions.values()), 1.0, places=6)

    def test_jelinek_mercer_adds_lower_order_mass(self):
        """When smoothing is enabled, lower-order words receive probability mass."""
        with patch.dict(
            "os.environ",
            {
                "NGRAM_ORDER": "2",
                "UNK_THRESHOLD": "1",
                "SMOOTHING_ENABLED": "true",
                "SMOOTHING_METHOD": "jelinek_mercer",
                "JM_LAMBDA": "0.7",
            },
            clear=False,
        ):
            model = NGramModel()
            model.build_vocab(str(self.token_file))
            model.build_counts_and_probabilities(str(self.token_file))

            predictions = model.lookup(["i"])
            self.assertIn("like", predictions)
            self.assertIn("tea", predictions)
            self.assertAlmostEqual(sum(predictions.values()), 1.0, places=6)
            self.assertGreater(predictions["like"], predictions["tea"])


if __name__ == "__main__":
    unittest.main()
