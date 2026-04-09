"""CLI entry point for data prep, model training, and interactive inference."""

from __future__ import annotations
import argparse
import importlib
import os
from pathlib import Path
from typing import Dict, Iterable, List
from src.data_prep.normalizer import Normalizer
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel


def _load_environment(env_path: Path) -> None:
    """Load config/.env into process environment before running any step.

    Parameters:
        env_path: Path to the .env file.

    Returns:
        None.
    """
    dotenv_loader = None
    try:
        dotenv_module = importlib.import_module("dotenv")
        dotenv_loader = getattr(dotenv_module, "load_dotenv", None)
    except Exception:
        dotenv_loader = None

    if dotenv_loader is not None:
        dotenv_loader(dotenv_path=env_path)
        return

    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.split("#", 1)[0].strip()
        if key:
            os.environ.setdefault(key, value)


def _read_config() -> Dict[str, str]:
    """Read runtime configuration values from environment.

    Parameters:
        None.

    Returns:
        Dictionary of resolved path and inference settings.
    """
    return {
        "TRAIN_RAW_DIR": os.getenv("TRAIN_RAW_DIR", "data/raw/train/"),
        "EVAL_RAW_DIR": os.getenv("EVAL_RAW_DIR", "data/raw/eval/"),
        "TRAIN_TOKENS": os.getenv("TRAIN_TOKENS", "data/processed/train_tokens.txt"),
        "EVAL_TOKENS": os.getenv("EVAL_TOKENS", "data/processed/eval_tokens.txt"),
        "MODEL": os.getenv("MODEL", "data/model/model.json"),
        "VOCAB": os.getenv("VOCAB", "data/model/vocab.json"),
        "TOP_K": os.getenv("TOP_K", "3"),
    }


def _tokenize_books(normalizer: Normalizer, folder_path: str) -> List[List[str]]:
    """Run full text-prep pipeline on every .txt file in a folder.

    Parameters:
        normalizer: Normalizer instance providing prep methods.
        folder_path: Directory that contains raw .txt files.

    Returns:
        A list of tokenized sentences, where each sentence is a list of tokens.
    """
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Raw folder not found: {folder_path}")

    tokenized_sentences: List[List[str]] = []
    text_files = sorted(folder.glob("*.txt"))

    for file_path in text_files:
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        stripped = normalizer.strip_gutenberg(raw_text)
        normalized = normalizer.normalize(stripped)
        sentences = normalizer.sentence_tokenize(normalized)

        for sentence in sentences:
            tokens = normalizer.word_tokenize(sentence)
            if tokens:
                tokenized_sentences.append(tokens)

    return tokenized_sentences


def _run_dataprep(normalizer: Normalizer, config: Dict[str, str]) -> None:
    """Generate tokenized corpus files from raw text directories.

    Parameters:
        normalizer: Normalizer instance.
        config: Runtime configuration mapping.

    Returns:
        None.
    """
    train_sentences = _tokenize_books(normalizer, config["TRAIN_RAW_DIR"])
    normalizer.save(train_sentences, config["TRAIN_TOKENS"])

    eval_dir = Path(config["EVAL_RAW_DIR"])
    if eval_dir.exists() and any(eval_dir.glob("*.txt")):
        eval_sentences = _tokenize_books(normalizer, config["EVAL_RAW_DIR"])
        normalizer.save(eval_sentences, config["EVAL_TOKENS"])


def _run_model(model: NGramModel, config: Dict[str, str]) -> None:
    """Build vocabulary/model tables and save them as JSON artifacts.

    Parameters:
        model: NGramModel instance.
        config: Runtime configuration mapping.

    Returns:
        None.
    """
    token_file = config["TRAIN_TOKENS"]
    model.build_vocab(token_file)
    model.build_counts_and_probabilities(token_file)
    model.save_model(config["MODEL"])
    model.save_vocab(config["VOCAB"])


def _print_predictions(predictions: Iterable[str]) -> None:
    """Print prediction results in the expected CLI format.

    Parameters:
        predictions: Sequence of predicted words.

    Returns:
        None.
    """
    print(f"Predictions: {list(predictions)}")


def _run_inference_loop(predictor: Predictor, top_k: int) -> None:
    """Run interactive prompt loop for next-word prediction.

    Parameters:
        predictor: Predictor instance with loaded model and normalizer.
        top_k: Number of predictions to display for each input.

    Returns:
        None.
    """
    while True:
        try:
            user_input = input("> ").strip()
        except EOFError:
            print("Goodbye.")
            break

        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break

        predictions = predictor.predict_next(user_input, k=top_k)
        _print_predictions(predictions)


def main() -> None:
    """Parse --step and run requested pipeline module(s).

    Parameters:
        None.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="N-gram predictor pipeline CLI")
    parser.add_argument(
        "--step",
        required=True,
        choices=["dataprep", "model", "inference", "all"],
        help="Pipeline step to run: dataprep, model, inference, or all",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    env_path = project_root / "config" / ".env"
    _load_environment(env_path)
    config = _read_config()

    normalizer = Normalizer()
    model = NGramModel()

    if args.step in {"dataprep", "all"}:
        _run_dataprep(normalizer, config)

    if args.step in {"model", "all"}:
        _run_model(model, config)

    if args.step in {"inference", "all"}:
        model_path = Path(config["MODEL"])
        vocab_path = Path(config["VOCAB"])

        if not (model_path.exists() and vocab_path.exists()):
            raise FileNotFoundError(
                "Model files not found. Run '--step model' (or '--step all') first."
            )

        model.load(str(model_path), str(vocab_path))
        predictor = Predictor(model, normalizer)
        _run_inference_loop(predictor, int(config["TOP_K"]))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGoodbye.")
