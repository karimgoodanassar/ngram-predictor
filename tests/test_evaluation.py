"""Tests for evaluation module."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from src.data_prep.normalizer import Normalizer
from src.evaluation.evaluator import Evaluator
from src.model.ngram_model import NGramModel


class TestEvaluator(unittest.TestCase):
    """Test cases for Evaluator."""

    def setUp(self) -> None:
        """Create temporary train/eval corpora for perplexity testing."""
        self.temp_dir = tempfile.TemporaryDirectory()
        temp_path = Path(self.temp_dir.name)
        self.train_tokens = temp_path / "train_tokens.txt"
        self.eval_text = temp_path / "eval.txt"

        self.train_tokens.write_text(
            "i like tea\n"
            "i like coffee\n"
            "you like tea\n",
            encoding="utf-8",
        )
        self.eval_text.write_text("I like tea.", encoding="utf-8")

    def tearDown(self) -> None:
        """Clean up temporary files."""
        self.temp_dir.cleanup()

    def _build_model(self) -> NGramModel:
        with patch.dict(
            "os.environ",
            {
                "NGRAM_ORDER": "2",
                "UNK_THRESHOLD": "1",
                "SMOOTHING_ENABLED": "false",
            },
            clear=False,
        ):
            model = NGramModel()
            model.build_vocab(str(self.train_tokens))
            model.build_counts_and_probabilities(str(self.train_tokens))
        return model

    def test_score_word_returns_negative_float_for_seen_word(self) -> None:
        evaluator = Evaluator(self._build_model(), Normalizer())
        score = evaluator.score_word("tea", ["like"])
        self.assertIsInstance(score, float)
        self.assertLess(score, 0.0)

    def test_score_word_returns_none_for_zero_probability_word(self) -> None:
        class ZeroProbabilityModel:
            vocab_set = {"seen"}

            def lookup(self, context):
                return {}

        evaluator = Evaluator(ZeroProbabilityModel(), Normalizer())
        self.assertIsNone(evaluator.score_word("missing", ["context"]))

    def test_compute_perplexity_returns_positive_float_greater_than_one(self) -> None:
        evaluator = Evaluator(self._build_model(), Normalizer())
        perplexity = evaluator.compute_perplexity(str(self.eval_text))
        self.assertGreater(perplexity, 1.0)


if __name__ == "__main__":
    unittest.main()
