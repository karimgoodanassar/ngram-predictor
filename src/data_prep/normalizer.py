"""Load, clean, tokenize, and save corpus text for training and inference.

This module handles end-to-end preprocessing for raw text files in the data prep
pipeline and also exposes `normalize(text)` for inference-time input cleaning.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Iterable, List, Sequence


logger = logging.getLogger(__name__)


class Normalizer:
    """Apply deterministic text preprocessing for corpus and user input text."""

    _START_PATTERN = re.compile(
        r"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*",
        flags=re.IGNORECASE | re.DOTALL,
    )
    _END_PATTERN = re.compile(
        r"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*",
        flags=re.IGNORECASE | re.DOTALL,
    )

    def load(self, folder_path: str) -> str:
        """Load and concatenate all .txt files from a folder.

        Parameters:
            folder_path: Path to a directory containing raw .txt corpus files.

        Returns:
            A single string containing all loaded files joined by blank lines.
            Returns an empty string when no .txt files are found.
        """
        logger.info("Loading raw text files from %s", folder_path)
        try:
            folder = Path(folder_path)
            if not folder.exists() or not folder.is_dir():
                raise FileNotFoundError(folder_path)

            texts: List[str] = []
            for file_path in sorted(folder.glob("*.txt")):
                texts.append(file_path.read_text(encoding="utf-8", errors="ignore"))

            logger.info("Loaded %s text files from %s", len(texts), folder_path)
            return "\n\n".join(texts)
        except FileNotFoundError as exc:
            logger.error("Folder not found: %s. Check TRAIN_RAW_DIR in config/.env.", folder_path)
            raise FileNotFoundError(
                f"Folder not found: {folder_path}. Check TRAIN_RAW_DIR in config/.env."
            ) from exc

    def strip_gutenberg(self, text: str) -> str:
        """Remove Project Gutenberg header and footer from a text block.

        Parameters:
            text: Raw file content that may include Gutenberg boundary markers.

        Returns:
            The text content between START and END Gutenberg markers when found;
            otherwise the original text with surrounding whitespace trimmed.
        """
        start_match = self._START_PATTERN.search(text)
        end_match = self._END_PATTERN.search(text)

        start_idx = start_match.end() if start_match else 0
        end_idx = end_match.start() if end_match else len(text)

        if start_idx > end_idx:
            return text.strip()

        return text[start_idx:end_idx].strip()

    def lowercase(self, text: str) -> str:
        """Convert all alphabetic characters to lowercase.

        Parameters:
            text: Input text.

        Returns:
            Lowercased text.
        """
        return text.lower()

    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation characters from text.

        Parameters:
            text: Input text.

        Returns:
            Text without punctuation. Sentence-ending punctuation (. ! ?) is first
            converted to newlines to preserve sentence boundaries for later
            sentence tokenization. Underscores are also removed.
        """
        text = re.sub(r"[.!?]+", "\n", text)
        return re.sub(r"[^\w\s\n]|_", " ", text)

    def remove_numbers(self, text: str) -> str:
        """Remove numeric characters from text.

        Parameters:
            text: Input text.

        Returns:
            Text with numbers removed.
        """
        return re.sub(r"\d+", " ", text)

    def remove_whitespace(self, text: str) -> str:
        """Collapse extra spaces and remove blank lines.

        Parameters:
            text: Input text.

        Returns:
            Clean text where each line has single-spaced tokens and blank lines are
            removed.
        """
        lines = text.splitlines()
        cleaned_lines: List[str] = []
        for line in lines:
            compact = re.sub(r"\s+", " ", line).strip()
            if compact:
                cleaned_lines.append(compact)
        return "\n".join(cleaned_lines)

    def normalize(self, text: str) -> str:
        """Apply the full normalization pipeline in a fixed order.

        Parameters:
            text: Input text to normalize.

        Returns:
            Normalized text after applying steps in this order: lowercase,
            remove punctuation, remove numbers, and remove extra whitespace.
        """
        text = self.lowercase(text)
        text = self.remove_punctuation(text)
        text = self.remove_numbers(text)
        text = self.remove_whitespace(text)
        return text

    def sentence_tokenize(self, text: str) -> List[str]:
        """Split text into a list of sentence strings.

        Parameters:
            text: Input text, typically normalized output from `normalize`.

        Returns:
            A list of non-empty sentences. Newline-delimited sentences are
            supported directly.
        """
        if "\n" in text:
            return [line.strip() for line in text.splitlines() if line.strip()]

        raw_sentences = re.split(r"(?<=[.!?])\s+", text)
        return [sentence.strip() for sentence in raw_sentences if sentence.strip()]

    def word_tokenize(self, sentence: str) -> List[str]:
        """Split a sentence string into whitespace-delimited tokens.

        Parameters:
            sentence: A single sentence string.

        Returns:
            A list of tokens in left-to-right order.
        """
        return [token for token in sentence.split() if token]

    def save(self, sentences: Iterable[Sequence[str] | str], filepath: str) -> None:
        """Write tokenized sentences to disk as one sentence per line.

        Parameters:
            sentences: Iterable of tokenized sentences. Each item may be either a
                sequence of tokens (e.g., list[str]) or a pre-joined sentence str.
            filepath: Output file path to write.

        Returns:
            None. Writes UTF-8 text where each line is a sentence and tokens are
            separated by a single space.
        """
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lines: List[str] = []
        for sentence in sentences:
            if isinstance(sentence, str):
                line = sentence.strip()
            else:
                line = " ".join(token for token in sentence if token).strip()
            if line:
                lines.append(line)

        text = "\n".join(lines)
        if lines:
            text += "\n"
        output_path.write_text(text, encoding="utf-8")
