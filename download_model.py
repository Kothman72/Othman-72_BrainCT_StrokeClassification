"""Download brain_stroke_cnn.keras from the Kaggle notebook output.

The Kaggle API token is read from the `.env` file (KAGGLE_API_TOKEN).
Usage:  python download_model.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
MODEL_FILE = "brain_stroke_cnn.keras"
MODEL_PATH = MODEL_DIR / MODEL_FILE
KERNEL = "kothman72yahoocom/othman-72-brainct-strokeclassification"


def download_model(force: bool = False) -> Path:
    """Fetch the trained model from the notebook's Kaggle output and return its path."""
    if MODEL_PATH.exists() and not force:
        return MODEL_PATH

    load_dotenv(ROOT / ".env")
    token = os.getenv("KAGGLE_API_TOKEN")
    if not token:
        raise RuntimeError(
            "KAGGLE_API_TOKEN is missing. Create a token at "
            "https://www.kaggle.com/settings/api and add it to the .env file:\n"
            "KAGGLE_API_TOKEN=your_token_here"
        )
    os.environ["KAGGLE_API_TOKEN"] = token.strip()

    # Imported late: the kaggle package authenticates on import.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    MODEL_DIR.mkdir(exist_ok=True)
    api.kernels_output(KERNEL, path=str(MODEL_DIR), file_pattern=MODEL_FILE, force=True)

    if not MODEL_PATH.exists():
        found = list(MODEL_DIR.rglob(MODEL_FILE))
        if not found:
            raise FileNotFoundError(
                f"{MODEL_FILE} was not found in the output of {KERNEL}. "
                "Run the notebook on Kaggle with 'Save & Run All (Commit)' first."
            )
        found[0].replace(MODEL_PATH)
    return MODEL_PATH


if __name__ == "__main__":
    try:
        print("Model ready:", download_model(force="--force" in sys.argv))
    except Exception as exc:
        sys.exit(f"ERROR: {exc}")
