"""Downloads MRPC (GLUE) and PAWS-Wiki from the Hugging Face Hub and saves each as one table with a `part` column
(the official train / validation / test part). The parts are not used for splitting; the splits are made by notebooks.

    python scripts/download_other_datasets.py
"""
import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def one_table(path, name):
    """All parts of one dataset in one table."""
    parts = load_dataset(path, name)
    return pd.concat([parts[p].to_pandas().assign(part=p) for p in parts])


def main():
    """Saves mrpc_full.parquet and paws_full.parquet in the folder given by --out (default data/raw)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    one_table("nyu-mll/glue", "mrpc").to_parquet(out / "mrpc_full.parquet")
    one_table("google-research-datasets/paws", "labeled_final").to_parquet(out / "paws_full.parquet")


if __name__ == "__main__":
    main()
