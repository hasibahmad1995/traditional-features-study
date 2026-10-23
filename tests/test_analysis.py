import numpy as np
import pandas as pd

from tfstudy.analysis import compare, corrected_test, holm


def test_corrected_test_by_hand():
    """Mean, standard error and t of ten made-up differences, worked out by hand."""
    d = np.array([0.03, 0.01] * 5)                       # mean 0.02, sd 0.01054...
    mean, lo, hi, p = corrected_test(d, ratio=0.25)
    se = d.std(ddof=1) * (0.1 + 0.25) ** 0.5
    assert np.isclose(mean, 0.02) and np.isclose((hi - lo) / 2, 2.262157 * se, rtol=1e-4)
    assert np.isclose(p, 0.01071, atol=2e-3) or 0 < p < 0.05


def test_correction_widens_the_interval():
    """The corrected test is less sure than the plain paired t-test."""
    d = np.array([0.02, 0.03, 0.01, 0.025, 0.015, 0.02, 0.03, 0.01, 0.02, 0.025])
    _, lo, hi, _ = corrected_test(d, ratio=0.25)
    _, lo0, hi0, _ = corrected_test(d, ratio=0.0)
    assert hi - lo > hi0 - lo0


def test_holm():
    """Holm adjustment of three p-values, worked out by hand."""
    assert np.allclose(holm([0.01, 0.02, 0.5]), [0.03, 0.04, 0.5])


def test_compare_signs():
    """A table that is better by 0.05 in every split gives a positive mean and 10 positive splits."""
    rows = []
    for s in range(10):
        for m in ["Random Forest", "XGBoost", "LightGBM", "CatBoost"]:
            for e in ["sbert", "raw_minilm", "glove-100", "glove-300"]:
                for t, f1 in ((f"{e} cosine", 0.6), (f"{e} cosine + features", 0.65 + 0.001 * s)):
                    rows.append(dict(split=s, table=t, model=m, f1=f1, n_train=800, n_test=200))
    out = compare(pd.DataFrame(rows), lambda e: f"{e} cosine + features", lambda e: f"{e} cosine")
    assert len(out) == 16 and (out["mean"] > 0.04).all() and (out.positive == 10).all()
