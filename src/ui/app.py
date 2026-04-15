"""Streamlit UI for interactive next-word prediction (Extra credit)."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep.normalizer import Normalizer
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel


def _load_environment(env_path: Path) -> None:
    """Load config/.env into process environment.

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
    """Read model/vocab/UI configuration from environment.

    Parameters:
        None.

    Returns:
        A dictionary of config values used by the Streamlit app.
    """
    return {
        "MODEL": os.getenv("MODEL", "data/model/model.json"),
        "VOCAB": os.getenv("VOCAB", "data/model/vocab.json"),
        "TOP_K": os.getenv("TOP_K", "3"),
    }


class PredictorUI:
    """Interactive Streamlit interface for next-word prediction."""

    def __init__(self, predictor: Predictor) -> None:
        """Initialize the UI with a pre-loaded predictor dependency.

        Parameters:
            predictor: Predictor instance with loaded model/vocabulary.

        Returns:
            None.
        """
        self.predictor = predictor

    def get_predictions(self, prompt: str, k: int | None = None) -> List[str]:
        """Return predictions for a prompt without rendering UI concerns.

        Parameters:
            prompt: User input text.
            k: Optional number of predictions.

        Returns:
            A list of predicted words, or an empty list for empty input.
        """
        if not prompt or not prompt.strip():
            return []
        return self.predictor.predict_next(prompt.strip(), k=k)

    def run(self) -> None:
        """Render and run the Streamlit interface.

        Parameters:
            None.

        Returns:
            None.
        """
        try:
            import streamlit as st
        except Exception as exc:  # pragma: no cover - runtime dependency path
            raise RuntimeError(
                "Streamlit is not installed. Install it with: pip install streamlit"
            ) from exc

        st.set_page_config(page_title="N-Gram Predictor", page_icon="📚", layout="centered")
        st.title("N-Gram Next-Word Predictor")
        st.caption("Predictions refresh automatically as your prompt changes.")

        if "latest_predictions" not in st.session_state:
            st.session_state["latest_predictions"] = []
        if "last_prompt" not in st.session_state:
            st.session_state["last_prompt"] = ""
        if "last_top_k" not in st.session_state:
            st.session_state["last_top_k"] = None

        default_k = int(getattr(self.predictor, "top_k", 3))
        top_k = st.slider("Number of predictions", min_value=1, max_value=10, value=default_k)

        prompt = st.text_input("Prompt", placeholder="e.g., sherlock holmes")

        if not prompt.strip():
            st.info("Type at least one word to see predictions.")
            st.session_state["latest_predictions"] = []
            st.session_state["last_prompt"] = ""
            st.session_state["last_top_k"] = top_k
            return

        if prompt != st.session_state["last_prompt"] or top_k != st.session_state["last_top_k"]:
            st.session_state["latest_predictions"] = self.get_predictions(prompt, k=top_k)
            st.session_state["last_prompt"] = prompt
            st.session_state["last_top_k"] = top_k

        predictions = st.session_state["latest_predictions"]
        if not predictions:
            st.info("No predictions found for that context.")
            return

        st.subheader("Predictions")
        for rank, word in enumerate(predictions, start=1):
            st.write(f"{rank}. {word}")

    @classmethod
    def from_env(cls) -> "PredictorUI":
        """Build a PredictorUI by loading model paths from config/.env.

        Parameters:
            None.

        Returns:
            Configured PredictorUI instance.
        """
        project_root = Path(__file__).resolve().parents[2]
        env_path = project_root / "config" / ".env"
        _load_environment(env_path)
        config = _read_config()

        model_path = project_root / config["MODEL"]
        vocab_path = project_root / config["VOCAB"]
        if not (model_path.exists() and vocab_path.exists()):
            raise FileNotFoundError(
                "Model files not found. Run 'python main.py --step model' first."
            )

        model = NGramModel()
        model.load(str(model_path), str(vocab_path))
        predictor = Predictor(model, Normalizer())
        return cls(predictor)


def main() -> None:
    """Entry point for `streamlit run src/ui/app.py`.

    Parameters:
        None.

    Returns:
        None.
    """
    try:
        ui = PredictorUI.from_env()
        ui.run()
    except Exception as exc:
        try:
            import streamlit as st

            st.error(str(exc))
        except Exception:
            raise


if __name__ == "__main__":
    main()
