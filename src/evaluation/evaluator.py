"""Evaluation module for model assessment via perplexity."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Sequence


logger = logging.getLogger(__name__)


class Evaluator:
    """Compute held-out corpus perplexity for a pre-loaded n-gram model."""

    def __init__(self, model, normalizer) -> None:
        """Initialize the evaluator with shared model and normalizer instances.

        Parameters:
            model: Pre-loaded NGramModel instance.
            normalizer: Normalizer instance used for eval text preprocessing.

        Returns:
            None.
        """
        self.model = model
        self.normalizer = normalizer
        self.last_evaluated_words = 0
        self.last_skipped_words = 0

    def score_word(self, word: str, context: Sequence[str]) -> float | None:
        """Return log2 probability for a target word given its context.

        Parameters:
            word: Target token to score.
            context: Prior context tokens.

        Returns:
            log2 probability for the target word, or None when the model assigns
            zero probability at all orders.
        """
        mapped_word = self._map_target_word(word)
        probabilities = self.model.lookup(context)
        probability = float(probabilities.get(mapped_word, 0.0))
        if probability <= 0.0:
            return None
        return math.log2(probability)

    def compute_perplexity(self, eval_file: str) -> float:
        """Compute perplexity over a held-out evaluation corpus.

        Parameters:
            eval_file: Path to a raw .txt file or a folder containing eval files.

        Returns:
            Perplexity as a positive float.
        """
        logger.info("Evaluation started for %s", eval_file)
        text = self._load_eval_text(eval_file)
        normalized = self.normalizer.normalize(text)
        sentences = self.normalizer.sentence_tokenize(normalized)

        log_probability_sum = 0.0
        evaluated_words = 0
        skipped_words = 0

        for sentence in sentences:
            tokens = self.normalizer.word_tokenize(sentence)
            for index, word in enumerate(tokens):
                context_window = max(getattr(self.model, "ngram_order", 1) - 1, 0)
                context = tokens[max(0, index - context_window) : index]
                log_probability = self.score_word(word, context)
                if log_probability is None:
                    skipped_words += 1
                    continue

                log_probability_sum += log_probability
                evaluated_words += 1

        if evaluated_words == 0:
            raise ValueError("No evaluable words found in the evaluation corpus.")

        self.last_evaluated_words = evaluated_words
        self.last_skipped_words = skipped_words

        skipped_ratio = skipped_words / (evaluated_words + skipped_words)
        if skipped_ratio > 0.2:
            logger.warning(
                "More than 20%% of evaluation words were skipped due to zero probability: %.2f%%",
                skipped_ratio * 100.0,
            )

        cross_entropy = -(log_probability_sum / evaluated_words)
        perplexity = 2 ** cross_entropy
        logger.info(
            "Evaluation finished with perplexity %.2f over %s words (%s skipped)",
            perplexity,
            evaluated_words,
            skipped_words,
        )
        return perplexity

    def run(self, eval_file: str) -> None:
        """Compute perplexity and print the formatted evaluation summary.

        Parameters:
            eval_file: Path to a raw .txt file or folder containing eval files.

        Returns:
            None.
        """
        perplexity = self.compute_perplexity(eval_file)
        print(f"Perplexity: {perplexity:.2f}")
        print(f"Words evaluated: {self.last_evaluated_words:,}")
        print(f"Words skipped (zero probability): {self.last_skipped_words:,}")

    def _load_eval_text(self, eval_file: str) -> str:
        """Load raw evaluation text from a file or directory path.

        Parameters:
            eval_file: Path to evaluation file or directory.

        Returns:
            Combined raw text after Gutenberg marker removal.
        """
        path = Path(eval_file)
        if path.is_dir():
            raw_text = self.normalizer.load(str(path))
            return self.normalizer.strip_gutenberg(raw_text)

        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        return self.normalizer.strip_gutenberg(raw_text)

    def _map_target_word(self, word: str) -> str:
        """Map a target evaluation token into model vocabulary space.

        Parameters:
            word: Evaluation token.

        Returns:
            Original token if known; otherwise <UNK> when available.
        """
        vocab_set = getattr(self.model, "vocab_set", set())
        if not vocab_set:
            return word
        return word if word in vocab_set else "<UNK>"
