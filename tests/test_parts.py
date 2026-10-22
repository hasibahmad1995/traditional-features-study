"""Checks on the saved data parts. They are skipped if the data files are not on this machine."""
from pathlib import Path

import nbformat
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
PAIRS = [("qqp_eval_30k", "qqp_tune_6k"), ("mrpc_main", "mrpc_tune"), ("paws_main_20k", "paws_tune_4k")]
MAIN = ["qqp_eval_30k", "mrpc_main", "paws_main_20k"]
# the only notebooks and scripts allowed to open a main part
MAY_OPEN_MAIN = {"look_at_the_data", "other_datasets_sampling", "text_forms", "encoders", "splits", "stage1_results", "timing", "run_stage1"}


def texts(d):
    return set(d.question1.str.strip()) | set(d.question2.str.strip())


@pytest.mark.parametrize("main, tune", PAIRS)
def test_parts_share_nothing(main, tune):
    """The main and tuning parts have no group, no sentence and no row in common."""
    if not (PROC / f"{main}.parquet").exists():
        pytest.skip("data not here")
    a, b = pd.read_parquet(PROC / f"{main}.parquet"), pd.read_parquet(PROC / f"{tune}.parquet")
    assert not set(a.group) & set(b.group)
    assert not texts(a) & texts(b)


def test_only_listed_files_open_a_main_part():
    """A notebook or script that is not on the list may not mention a main-part file."""
    bad = []
    for path in list((ROOT / "notebooks").glob("*.ipynb")) + list((ROOT / "scripts").glob("*.py")):
        if path.stem in MAY_OPEN_MAIN:
            continue
        text = path.read_text(encoding="utf-8")
        if any(name in text for name in MAIN):
            bad.append(path.name)
    assert not bad, bad
