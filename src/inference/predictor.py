"""Run next-word inference using a pre-loaded model and shared normalizer.

This module accepts an initialized NGramModel and Normalizer, normalizes user
input text, delegates backoff lookup to NGramModel.lookup, and returns top-k
predicted next words sorted by probability.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence
import os


logger = logging.getLogger(__name__)


class Predictor:
    """Predict next words by orchestrating normalization and model lookup."""

    def __init__(self, model, normalizer) -> None:
        """Store pre-loaded dependencies and runtime inference settings.

        Parameters:
            model: A pre-loaded NGramModel instance. Files are not loaded here.
            normalizer: A Normalizer instance shared with data-prep behavior.

        Returns:
            None.
        """
        self.model = model
        self.normalizer = normalizer

        env_values = self._read_env_file(Path(__file__).resolve().parents[2] / "config" / ".env")
        env_top_k = env_values.get("TOP_K") or os.getenv("TOP_K", "3")
        env_order = env_values.get("NGRAM_ORDER") or os.getenv("NGRAM_ORDER", "4")

        self.top_k = int(env_top_k)
        self.ngram_order = int(getattr(self.model, "ngram_order", env_order))

    def normalize(self, text: str) -> List[str]:
        """Normalize input text and extract the inference context window.

        Parameters:
            text: Raw user input string.

        Returns:
            A token list containing the last NGRAM_ORDER - 1 words after
            normalization. Returns an empty list for empty input.
        """
        normalized = self.normalizer.normalize(text)
        words = [word for word in normalized.split() if word]
        context_window = max(self.ngram_order - 1, 0)

        if context_window == 0:
            return []
        return words[-context_window:]

    def map_oov(self, context: Sequence[str]) -> List[str]:
        """Map context words not in vocabulary to <UNK>.

        Parameters:
            context: Sequence of context tokens used for model lookup.

        Returns:
            A list where out-of-vocabulary words are replaced by <UNK>.
        """
        vocab_set = getattr(self.model, "vocab_set", set())
        if not vocab_set:
            return list(context)

        mapped_tokens: List[str] = []
        for token in context:
            if token in vocab_set:
                mapped_tokens.append(token)
                continue
            logger.warning("OOV word encountered at inference time: %s", token)
            mapped_tokens.append("<UNK>")
        return mapped_tokens

    def predict_next(self, text: str, k: int | None = None) -> List[str]:
        """Return top-k next-word predictions sorted by descending probability.

        Parameters:
            text: Raw input text from the user.
            k: Optional number of predictions to return. If omitted, TOP_K from
                config/.env is used.

        Returns:
            A list of predicted next-word strings sorted by probability from high
            to low. Returns an empty list when no candidates are found.
        """
        try:
            if not text or not text.strip():
                raise ValueError("Input text is empty. Please type at least one word.")

            logger.info("Running inference for input with %s characters", len(text.strip()))
            context_tokens = self.normalize(text)
            mapped_context = self.map_oov(context_tokens)

            probabilities = self.model.lookup(mapped_context)
            if not probabilities:
                logger.info("No predictions found for context")
                return []

            top_k = self.top_k if k is None else max(int(k), 0)
            ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
            logger.info("Returning %s predictions", min(top_k, len(ranked)))
            return [word for word, _prob in ranked[:top_k]]
        except ValueError as exc:
            if str(exc) == "Input text is empty. Please type at least one word.":
                logger.error(str(exc))
                return []
            raise

    def _read_env_file(self, env_path: Path) -> dict[str, str]:
        """Read key-value pairs from a .env file.

        Parameters:
            env_path: Path to config/.env.

        Returns:
            Dictionary of parsed environment variable values.
        """
        if not env_path.exists():
            return {}

        values: dict[str, str] = {}
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.split("#", 1)[0].strip()
            if key:
                values[key] = value
        return values
