"""Build, store, and query n-gram probability tables with backoff.

This module creates vocabulary and MLE probability tables for every n-gram
order from 1 through NGRAM_ORDER, and exposes a single backoff lookup method
that falls back from higher-order to lower-order contexts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import importlib
import json
import os


logger = logging.getLogger(__name__)

load_dotenv = None
try:
    dotenv_module = importlib.import_module("dotenv")
    load_dotenv = getattr(dotenv_module, "load_dotenv", None)
except Exception:  # pragma: no cover - exercised only when dependency missing
    load_dotenv = None


class NGramModel:
    """N-gram model that supports MLE probabilities and simplified backoff."""

    def __init__(self) -> None:
        """Initialize model settings, tables, and vocabulary state.

        Parameters:
            None.

        Returns:
            None.
        """
        project_root = Path(__file__).resolve().parents[2]
        env_path = project_root / "config" / ".env"
        self._load_environment(env_path)

        self.ngram_order = int(os.getenv("NGRAM_ORDER", "4"))
        self.unk_threshold = int(os.getenv("UNK_THRESHOLD", "3"))
        smoothing_enabled_raw = os.getenv("SMOOTHING_ENABLED", "false")
        smoothing_method_raw = os.getenv("SMOOTHING_METHOD", "jelinek_mercer")
        jm_lambda_raw = os.getenv("JM_LAMBDA", "0.7")

        self.smoothing_enabled = self._to_bool(smoothing_enabled_raw or "false")
        self.smoothing_method = (smoothing_method_raw or "jelinek_mercer").strip().lower()
        self.jm_lambda = self._clamp_probability(jm_lambda_raw or "0.7")

        self.vocab: List[str] = []
        self.vocab_set: set[str] = set()

        self.counts: Dict[int, Counter[Tuple[str, ...]]] = {
            order: Counter() for order in range(1, self.ngram_order + 1)
        }
        self.model: Dict[str, Dict] = {
            f"{order}gram": {} for order in range(1, self.ngram_order + 1)
        }

    def _load_environment(self, env_path: Path) -> None:
        """Load environment variables from .env using available mechanism.

        Parameters:
            env_path: Path to the .env file.

        Returns:
            None.
        """
        if load_dotenv is not None:
            load_dotenv(dotenv_path=env_path)
            return

        if not env_path.exists():
            return

        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if key:
                os.environ.setdefault(key, value)

    def build_vocab(self, token_file: str) -> List[str]:
        """Build vocabulary from tokenized corpus and apply UNK threshold.

        Parameters:
            token_file: Path to the tokenized corpus file (one sentence per line,
                tokens separated by spaces).

        Returns:
            A sorted vocabulary list that always includes <UNK>.
        """
        logger.info("Building vocabulary from %s", token_file)
        sentences = self._read_token_file(token_file)
        word_counts: Counter[str] = Counter()
        for sentence in sentences:
            word_counts.update(sentence)

        kept_words = [
            word
            for word, count in word_counts.items()
            if count >= self.unk_threshold and word != "<UNK>"
        ]

        self.vocab = sorted(kept_words)
        if "<UNK>" not in self.vocab:
            self.vocab.append("<UNK>")

        self.vocab_set = set(self.vocab)
        logger.info("Vocabulary built with %s entries", len(self.vocab))
        return self.vocab

    def build_counts_and_probabilities(self, token_file: str) -> Dict[str, Dict]:
        """Count all n-grams and compute MLE probabilities for every order.

        Parameters:
            token_file: Path to the tokenized corpus file (one sentence per line,
                tokens separated by spaces).

        Returns:
            A dictionary containing probability tables from 1gram up to
            NGRAM_ORDER-gram.
        """
        logger.info("Building n-gram counts and probabilities from %s", token_file)
        if not self.vocab:
            self.build_vocab(token_file)

        sentences = self._read_token_file(token_file)
        mapped_sentences = [self._map_oov(sentence) for sentence in sentences]

        self.counts = {
            order: Counter() for order in range(1, self.ngram_order + 1)
        }
        self.model = {
            f"{order}gram": {} for order in range(1, self.ngram_order + 1)
        }

        for sentence in mapped_sentences:
            for order in range(1, self.ngram_order + 1):
                if len(sentence) < order:
                    continue
                for idx in range(len(sentence) - order + 1):
                    ngram = tuple(sentence[idx : idx + order])
                    self.counts[order][ngram] += 1
                    logger.debug("Counted %s-gram %s -> %s", order, ngram, self.counts[order][ngram])

        unigram_total = sum(self.counts[1].values())
        logger.info("Counted %s total tokens", unigram_total)
        if unigram_total > 0:
            unigram_probs = {
                ngram[0]: count / unigram_total
                for ngram, count in self.counts[1].items()
            }
            self.model["1gram"] = dict(sorted(unigram_probs.items()))

        for order in range(2, self.ngram_order + 1):
            context_to_next: Dict[str, Dict[str, float]] = defaultdict(dict)

            for ngram, count in self.counts[order].items():
                prefix = ngram[:-1]
                next_word = ngram[-1]
                prefix_count = self.counts[order - 1][prefix]
                if prefix_count == 0:
                    continue

                context_key = " ".join(prefix)
                context_to_next[context_key][next_word] = count / prefix_count

            ordered_contexts = {
                context: dict(sorted(next_words.items()))
                for context, next_words in sorted(context_to_next.items())
            }
            self.model[f"{order}gram"] = ordered_contexts

        logger.info("Built probability tables through %s-gram order", self.ngram_order)
        return self.model

    def lookup(self, context: str | Sequence[str]) -> Dict[str, float]:
        """Return next-word probabilities using highest-available backoff match.

        Parameters:
            context: Input context as either a whitespace string or token list.

        Returns:
            A dictionary of {word: probability} from the highest order that
            matches. Returns an empty dictionary when no table is available.
        """
        words = context.split() if isinstance(context, str) else list(context)
        words = self._map_oov(words)

        if self.smoothing_enabled and self.smoothing_method == "jelinek_mercer":
            return self._lookup_jelinek_mercer(words)

        return self._lookup_mle(words)

    def _lookup_mle(self, words: Sequence[str]) -> Dict[str, float]:
        """Lookup using unsmoothed MLE with simple context backoff.

        Parameters:
            words: Context tokens already mapped for OOV handling.

        Returns:
            Highest-order available conditional distribution.
        """

        highest_try = min(self.ngram_order, len(words) + 1)
        for order in range(highest_try, 0, -1):
            key = f"{order}gram"
            table = self.model.get(key, {})

            if order == 1:
                logger.debug("Backoff reached unigram distribution")
                return table if isinstance(table, dict) else {}

            context_size = order - 1
            context_tokens = words[-context_size:]
            context_key = " ".join(context_tokens)
            logger.debug("Backoff lookup at %s-gram with context '%s'", order, context_key)
            predictions = table.get(context_key)
            if predictions:
                return predictions

        return {}

    def _lookup_jelinek_mercer(self, words: Sequence[str]) -> Dict[str, float]:
        """Lookup using Jelinek-Mercer interpolation over backoff contexts.

        Parameters:
            words: Context tokens already mapped for OOV handling.

        Returns:
            Interpolated next-word probability distribution.
        """
        if not isinstance(self.model.get("1gram"), dict):
            return {}

        max_context = max(self.ngram_order - 1, 0)
        context_tokens = list(words[-max_context:]) if max_context > 0 else []
        logger.debug("Running Jelinek-Mercer lookup for context %s", context_tokens)
        return self._jm_distribution(tuple(context_tokens))

    def _jm_distribution(self, context_tokens: Tuple[str, ...]) -> Dict[str, float]:
        """Compute recursively interpolated distribution for one context.

        Parameters:
            context_tokens: Context tokens for current interpolation level.

        Returns:
            Probability distribution for next token.
        """
        if not context_tokens:
            unigram = self.model.get("1gram", {})
            return dict(unigram) if isinstance(unigram, dict) else {}

        lower_dist = self._jm_distribution(context_tokens[1:])
        order = len(context_tokens) + 1
        table = self.model.get(f"{order}gram", {})
        if not isinstance(table, dict):
            return lower_dist

        context_key = " ".join(context_tokens)
        logger.debug("Interpolating %s-gram distribution for context '%s'", order, context_key)
        higher_dist = table.get(context_key, {})
        if not isinstance(higher_dist, dict) or not higher_dist:
            return lower_dist

        interpolated: Dict[str, float] = {}
        vocabulary = set(lower_dist.keys()) | set(higher_dist.keys())

        for word in vocabulary:
            p_higher = float(higher_dist.get(word, 0.0))
            p_lower = float(lower_dist.get(word, 0.0))
            interpolated[word] = self.jm_lambda * p_higher + (1.0 - self.jm_lambda) * p_lower

        total = sum(interpolated.values())
        if total > 0:
            return {word: prob / total for word, prob in interpolated.items()}
        return lower_dist

    def save_model(self, model_path: str) -> None:
        """Save probability tables to a JSON model file.

        Parameters:
            model_path: Destination file path for model.json.

        Returns:
            None.
        """
        destination = Path(model_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.model, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        logger.info("Saved model to %s", model_path)

    def save_vocab(self, vocab_path: str) -> None:
        """Save vocabulary to a JSON list file.

        Parameters:
            vocab_path: Destination file path for vocab.json.

        Returns:
            None.
        """
        destination = Path(vocab_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.vocab, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        logger.info("Saved vocabulary to %s", vocab_path)

    def load(self, model_path: str, vocab_path: str) -> None:
        """Load model and vocabulary from JSON files into the instance.

        Parameters:
            model_path: Path to model.json containing probability tables.
            vocab_path: Path to vocab.json containing vocabulary words.

        Returns:
            None.
        """
        try:
            self.model = json.loads(Path(model_path).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            logger.error("model.json not found. Run the Model module first.")
            raise FileNotFoundError(
                "model.json not found. Run the Model module first."
            ) from exc
        except json.JSONDecodeError as exc:
            logger.error("model.json is malformed. Re-run the Model module.")
            raise json.JSONDecodeError(
                "model.json is malformed. Re-run the Model module.",
                exc.doc,
                exc.pos,
            ) from exc

        self.vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.vocab_set = set(self.vocab)
        logger.info("Loaded model and vocabulary from disk")

    def _read_token_file(self, token_file: str) -> List[List[str]]:
        """Read tokenized corpus file into sentence token lists.

        Parameters:
            token_file: Path to file with one tokenized sentence per line.

        Returns:
            A list of token lists, excluding empty lines.
        """
        path = Path(token_file)
        if not path.exists():
            raise FileNotFoundError(f"Token file not found: {token_file}")

        sentences: List[List[str]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            words = [word for word in line.strip().split() if word]
            if words:
                sentences.append(words)
        return sentences

    def _map_oov(self, tokens: Sequence[str]) -> List[str]:
        """Map out-of-vocabulary words to <UNK>.

        Parameters:
            tokens: Sequence of input tokens.

        Returns:
            Tokens where any word not in vocabulary becomes <UNK>.
        """
        if not self.vocab_set:
            return list(tokens)
        return [token if token in self.vocab_set else "<UNK>" for token in tokens]

    def _to_bool(self, value: str) -> bool:
        """Parse common truthy string values.

        Parameters:
            value: String value from environment.

        Returns:
            True if value matches a truthy token; otherwise False.
        """
        return value.strip().lower() in {"1", "true", "yes", "on"}

    def _clamp_probability(self, value: str) -> float:
        """Parse and clamp a float into the [0, 1] range.

        Parameters:
            value: String numeric value from environment.

        Returns:
            Float constrained to valid probability bounds.
        """
        try:
            parsed = float(value)
        except ValueError:
            parsed = 0.7
        return max(0.0, min(1.0, parsed))
