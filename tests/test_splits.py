import numpy as np

from tfstudy.splits import make_splits

rng = np.random.default_rng(0)
GROUPS = np.repeat(np.arange(400), rng.integers(1, 6, 400))
LABELS = (rng.random(len(GROUPS)) < 0.34).astype(int)


def test_partition():
    """Train and test are disjoint and together cover every row."""
    for train, test in make_splits(LABELS, GROUPS):
        assert not set(train) & set(test)
        assert len(train) + len(test) == len(LABELS)


def test_no_group_on_both_sides():
    """Linked pairs never end up in train and test at once."""
    for train, test in make_splits(LABELS, GROUPS):
        assert not set(GROUPS[train]) & set(GROUPS[test])


def test_sizes_and_label_share():
    """About 20% of the rows are test, and the test part keeps the duplicate share of the whole set."""
    for train, test in make_splits(LABELS, GROUPS):
        assert abs(len(test) / len(LABELS) - 0.2) < 0.01
        assert abs(LABELS[test].mean() - LABELS.mean()) <= 0.005


def test_splits_differ_and_repeat():
    """Different splits are different; the same seed gives the same splits."""
    a, b = make_splits(LABELS, GROUPS), make_splits(LABELS, GROUPS)
    assert not np.array_equal(a[0][1], a[1][1])
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
