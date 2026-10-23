"""Checks on the saved data parts. They are skipped if the data files are not on this machine."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MAIN = ["qqp_eval_30k", "mrpc_all", "paws_20k"]
# the only notebooks and scripts allowed to open a main part
MAY_OPEN_MAIN = {"look_at_the_data", "mrpc_paws_sampling", "mrpc_paws_exploration", "mrpc_paws_text_forms", "mrpc_paws_vectors", "mrpc_paws_splits", "mrpc_paws_results", "word_overlap", "paws_alone", "sbert_overlap", "text_forms", "encoders",
                 "splits", "stage1_results", "timing", "run_stage1"}
# notebooks that look at the pairs without ever loading the label column
LABEL_FREE = {"mrpc_paws_exploration", "mrpc_paws_text_forms", "mrpc_paws_vectors", "sbert_overlap"}


def test_parts_disjoint():
    """The Quora main and tuning parts have no group and no sentence in common."""
    if not (PROC / "qqp_eval_30k.parquet").exists():
        pytest.skip("data not here")
    a, b = pd.read_parquet(PROC / "qqp_eval_30k.parquet"), pd.read_parquet(PROC / "qqp_tune_6k.parquet")
    texts = lambda d: set(d.question1.str.strip()) | set(d.question2.str.strip())
    assert not set(a.group) & set(b.group)
    assert not texts(a) & texts(b)


def test_main_part_files():
    """A notebook or script that is not on the list may not mention a main-part file."""
    bad = []
    for path in list((ROOT / "notebooks").glob("*.ipynb")) + list((ROOT / "scripts").glob("*.py")):
        if path.stem in MAY_OPEN_MAIN:
            continue
        if any(name in path.read_text(encoding="utf-8") for name in MAIN):
            bad.append(path.name)
    assert not bad, bad


def test_label_free():
    """The label column's name does not appear anywhere in a label-free notebook (code, notes or output)."""
    for name in LABEL_FREE:
        path = ROOT / "notebooks" / f"{name}.ipynb"
        if path.exists():
            assert "is_duplicate" not in path.read_text(encoding="utf-8"), name
