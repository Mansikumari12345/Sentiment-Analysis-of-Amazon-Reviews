"""Download and prepare the Amazon Reviews Multi (English) dataset.

Source: https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en

Each row is one product review with a 1-5 star rating. This project predicts
two classes: 1-2 stars are negative and 4-5 stars are positive. Three-star
reviews are left out on purpose - they are mixed reviews, and forcing them
into "positive" or "negative" would teach the model to guess.
"""

import json
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en/resolve/main"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 3 stars is missing on purpose: mixed reviews are dropped, not guessed.
STAR_TO_SENTIMENT = {1: "negative", 2: "negative", 4: "positive", 5: "positive"}
LABELS = ["negative", "positive"]


def download_split(split: str, data_dir: Path = DATA_DIR) -> Path:
    """Fetch one split (train / validation / test) once and cache it on disk."""
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / f"{split}.jsonl"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = f"{BASE_URL}/{split}.jsonl"
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)
    return dest


def load_split(split: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load a split as a DataFrame with columns: text, stars, sentiment.

    Rows with 3 stars are dropped here, so everything downstream only ever
    sees the two classes the model is trained on.
    """
    path = download_split(split, data_dir)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            stars = int(record["label"]) + 1  # the files store 0-4
            if stars not in STAR_TO_SENTIMENT:
                continue
            rows.append(
                {
                    "text": record["text"],
                    "stars": stars,
                    "sentiment": STAR_TO_SENTIMENT[stars],
                }
            )
    return pd.DataFrame(rows)


def sample_balanced(train: pd.DataFrame, n_per_star: int, seed: int = 42) -> pd.DataFrame:
    """Take an equal number of reviews per star rating.

    The raw files are grouped by star rating, so a plain head() would give only
    one class. Sampling per star keeps the four remaining ratings - and
    therefore the two classes - evenly weighted.
    """
    parts = [
        group.sample(n=min(n_per_star, len(group)), random_state=seed)
        for _, group in train.groupby("stars")
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def prepare(n_per_star: int = 10000, seed: int = 42):
    """Return (train_df, test_df) ready for training and evaluation."""
    train = sample_balanced(load_split("train"), n_per_star=n_per_star, seed=seed)
    test = load_split("test").reset_index(drop=True)
    return train, test
