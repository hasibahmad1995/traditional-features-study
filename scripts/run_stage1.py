"""Runs Stage 1 as set out in notes/stage1_plan.md, several splits at a time.

    python scripts/run_stage1.py --which qqp_eval_30k --splits 0-9 --workers 4 > results/stage1/run.log
    python scripts/run_stage1.py --which qqp_tune_6k --practice --trials 3 --folds 3 --workers 1 --threads 8 --out results/practice
"""
import argparse
import ctypes
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tfstudy.experiment import run_split
from tfstudy.splits import make_splits

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ENCODERS = ["sbert", "raw_minilm", "glove-100", "glove-300"]


def load(which):
    """The pairs, the text forms and the four encoder vectors of one dataset (file stem `which`)."""
    pairs = pd.read_parquet(PROC / f"{which}.parquet")
    forms = pd.read_parquet(PROC / f"{which}_text_forms.parquet")
    vectors = {e: np.load(PROC / f"{which}_vectors_{e}.npy") for e in ENCODERS}
    return pairs, forms, vectors


def get_split(which, pairs, split, practice):
    """Train and test row numbers of one split, read from the saved splits file."""
    if practice:                                    # a single split made on the fly, only to see that the code runs
        return make_splits(pairs.is_duplicate.values, pairs.group.values, n_splits=1)[0]
    saved = np.load(PROC / f"{which}_splits.npz")
    return saved[f"train_{split}"], saved[f"test_{split}"]


def work(job):
    """One split from start to end. Each worker process loads its own copy of the data."""
    which, split, practice, out, trials, folds, threads = job
    pairs, forms, vectors = load(which)
    train_rows, test_rows = get_split(which, pairs, split, practice)
    stamp = lambda msg: print(time.strftime("%H:%M:%S"), msg, flush=True)
    stamp(f"split {split} starts: {len(train_rows)} train pairs, {len(test_rows)} test pairs")
    run_split(split, pairs, forms, vectors, train_rows, test_rows, out, trials, folds, threads, log=stamp)
    stamp(f"split {split} done")
    return split


def main():
    """Reads the options and runs the splits, several at a time."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="qqp_eval_30k")   # also mrpc_all, paws_20k
    ap.add_argument("--splits", default="0-9")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "stage1"))
    ap.add_argument("--practice", action="store_true")
    a = ap.parse_args()
    first, last = (int(x) for x in a.splits.split("-")) if "-" in a.splits else (int(a.splits), int(a.splits))
    if a.practice:
        first = last = 0                                              # the practice run uses one split only
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)        # ask Windows not to sleep while this runs
    jobs = [(a.which, s, a.practice, a.out, a.trials, a.folds, a.threads) for s in range(first, last + 1)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for s in pool.map(work, jobs):
            print(f"finished split {s}, {(time.time() - t0) / 60:.0f} min since the start", flush=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
