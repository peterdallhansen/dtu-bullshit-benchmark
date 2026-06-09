from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
PROMPTS_PATH = DATASET_DIR / "prompts.csv"


def ensure_directory(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def read_csv_if_exists(path):
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()

    return pd.read_csv(csv_path).dropna(how="all")


def write_dataframe(dataframe, path):
    csv_path = Path(path)
    ensure_directory(csv_path.parent)
    dataframe.to_csv(csv_path, index=False)
