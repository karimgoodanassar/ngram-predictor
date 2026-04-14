"""Tests for PredictorUI behavior."""

from __future__ import annotations

import unittest

from src.ui.app import PredictorUI


class DummyPredictor:
    """Simple predictor stub for UI unit tests."""

    def predict_next(self, text: str, k: int | None = None):
        if not text.strip():
            return []
        predictions = ["alpha", "beta", "gamma"]
        return predictions if k is None else predictions[:k]


class TestPredictorUI(unittest.TestCase):
    """Test cases for PredictorUI."""

    def setUp(self) -> None:
        self.ui = PredictorUI(DummyPredictor())

    def test_get_predictions_returns_list_of_strings(self) -> None:
        predictions = self.ui.get_predictions("hello", k=2)
        self.assertEqual(predictions, ["alpha", "beta"])

    def test_get_predictions_handles_empty_input_without_crashing(self) -> None:
        predictions = self.ui.get_predictions("   ")
        self.assertEqual(predictions, [])


if __name__ == "__main__":
    unittest.main()
