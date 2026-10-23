"""Repeated train/test splits of the question pairs."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def make_splits(labels, groups, n_splits=10, test_share=0.2, seed=0, share_tol=0.005, size_tol=0.04):
    """List of (train_rows, test_rows). Each split is a random draw of whole groups of linked pairs for the test part, so
    linked pairs are never on both sides. A draw is kept only if the test part is close to test_share of the rows
    (within size_tol of it) and its duplicate share is within share_tol of the whole set; other draws are thrown away."""
    labels = np.asarray(labels)
    n, overall = len(labels), labels.mean()
    target = test_share * n
    out, draw = [], seed                                  # the draw number is the random seed of one attempt
    while len(out) < n_splits:
        if draw - seed > 10_000:
            raise RuntimeError("no split found within the tolerance")
        train, test = next(GroupShuffleSplit(1, test_size=test_share, random_state=draw).split(np.zeros(n), labels, groups))
        draw += 1
        if abs(len(test) - target) <= size_tol * target and abs(labels[test].mean() - overall) <= share_tol:
            out.append((train, test))
    return out
