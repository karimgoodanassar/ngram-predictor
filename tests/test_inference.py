"""Tests for Predictor behavior."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from src.data_prep.normalizer import Normalizer
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel


class TestPredictor(unittest.TestCase):
    """Test cases for Predictor."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.token_file = Path(self.temp_dir.name) / "tokens.txt"
        self.token_file.write_text(
            "i like tea\n"
            "i like tea\n"
            "i like coffee\n"
            "you like tea\n",
            encoding="utf-8",
        )

        with patch.dict(
            "os.environ",
            {
                "NGRAM_ORDER": "2",
                "UNK_THRESHOLD": "1",
                "TOP_K": "2",
                "SMOOTHING_ENABLED": "false",
            },
            clear=False,
        ):
            model = NGramModel()
            model.build_vocab(str(self.token_file))
            model.build_counts_and_probabilities(str(self.token_file))

        self.predictor = Predictor(model, Normalizer())

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_predict_next_returns_exactly_k_predictions_for_seen_context(self) -> None:
        predictions = self.predictor.predict_next("i like", k=2)
        self.assertEqual(len(predictions), 2)

    def test_predict_next_returns_results_sorted_by_probability(self) -> None:
        predictions = self.predictor.predict_next("i like", k=2)
        self.assertEqual(predictions, ["tea", "coffee"])

    def test_predict_next_handles_all_oov_context_without_crashing(self) -> None:
        predictions = self.predictor.predict_next("zzz yyy", k=2)
        self.assertIsInstance(predictions, list)

    def test_map_oov_replaces_unknown_words_and_preserves_known_words(self) -> None:
        mapped = self.predictor.map_oov(["i", "unknownword"])
        self.assertEqual(mapped, ["i", "<UNK>"])


if __name__ == "__main__":
    unittest.main()
