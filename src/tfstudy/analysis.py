"""Comparing tables over the 10 splits. The rules are in notes/stage1_plan.md."""
import glob

import numpy as np
import pandas as pd
from scipy import stats

ENCODERS = ["sbert", "raw_minilm", "glove-100", "glove-300"]
MODELS = ["Random Forest", "XGBoost", "LightGBM", "CatBoost"]


def load_results(folder):
    """All split files of one dataset in one table."""
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/split_*.csv"))], ignore_index=True)


def size_ratio(res):
    """Average test size / train size over the splits."""
    return (res.n_test / res.n_train).groupby(res.split).first().mean()


def corrected_test(d, ratio):
    """d: one difference per split. Returns mean, 95% interval and p-value of the corrected resampled t-test
    (Nadeau and Bengio): the variance is multiplied by 1/k + n_test/n_train instead of 1/k."""
    d = np.asarray(d, float)
    k = len(d)
    se = np.sqrt(d.var(ddof=1) * (1 / k + ratio))
    t = d.mean() / se
    half = stats.t.ppf(0.975, k - 1) * se
    return d.mean(), d.mean() - half, d.mean() + half, 2 * stats.t.sf(abs(t), k - 1)


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p)
    out = np.empty(len(p))
    top = 0
    for rank, i in enumerate(np.argsort(p)):
        top = max(top, (len(p) - rank) * p[i])
        out[i] = min(top, 1)
    return out


def compare(res, table_a, table_b, metric="f1"):
    """Table a minus table b for every encoder and model, over the splits. `table_a` and `table_b` turn an
    encoder name into a table name."""
    ratio = size_ratio(res)
    rows = []
    for e in ENCODERS:
        for m in MODELS:
            x = res[(res.table == table_a(e)) & (res.model == m)].set_index("split")[metric]
            y = res[(res.table == table_b(e)) & (res.model == m)].set_index("split")[metric]
            d = (x - y).sort_index().values
            mean, lo, hi, p = corrected_test(d, ratio)
            rows.append(dict(encoder=e, model=m, mean=mean, lo=lo, hi=hi, p=p, positive=int((d > 0).sum()), diffs=d))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.values)
    return out
