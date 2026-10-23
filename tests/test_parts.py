"""Checks on the saved data parts. They are skipped if the data files are not on this machine."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MAIN = ["qqp_eval_30k", "mrpc_all", "paws_20k"]
# the only notebooks and scripts allowed to open a main part
MAY_OPEN_MAIN = {"look_at_the_data", "other_datasets_sampling", "other_datasets_exploration", "other_datasets_text_forms", "other_datasets_vectors", "other_datasets_splits", "other_datasets_results", "datasets_compared", "paws_why_large_gain", "sbert_quora_overlap", "text_forms", "encoders",
                 "splits", "stage1_results", "timing", "run_stage1"}
# notebooks that look at the pairs without ever loading the label column
LABEL_FREE = {"other_datasets_exploration", "other_datasets_text_forms", "other_datasets_vectors", "sbert_quora_overlap"}


def test_quora_parts_share_nothing():
    """The Quora main and tuning parts have no group and no sentence in common."""
    if not (PROC / "qqp_eval_30k.parquet").exists():
        pytest.skip("data not here")
    a, b = pd.read_parquet(PROC / "qqp_eval_30k.parquet"), pd.read_parquet(PROC / "qqp_tune_6k.parquet")
    texts = lambda d: set(d.question1.str.strip()) | set(d.question2.str.strip())
    assert not set(a.group) & set(b.group)
    assert not texts(a) & texts(b)


def test_only_listed_files_open_a_main_part():
    """A notebook or script that is not on the list may not mention a main-part file."""
    bad = []
    for path in list((ROOT / "notebooks").glob("*.ipynb")) + list((ROOT / "scripts").glob("*.py")):
        if path.stem in MAY_OPEN_MAIN:
            continue
        if any(name in path.read_text(encoding="utf-8") for name in MAIN):
            bad.append(path.name)
    assert not bad, bad


def test_label_free_notebooks_never_name_the_label():
    """The label column's name does not appear anywhere in a label-free notebook (code, notes or output)."""
    for name in LABEL_FREE:
        path = ROOT / "notebooks" / f"{name}.ipynb"
        if path.exists():
            assert "is_duplicate" not in path.read_text(encoding="utf-8"), name
