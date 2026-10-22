import numpy as np
import pandas as pd
import pytest

from tfstudy.experiment import QUESTIONS, make_tables, run_split
from tfstudy.preprocess import tokens

WORDS = [a + b for a in "abcdefg" for b in "hijklmn"]
rng = np.random.default_rng(1)


def toy(n=400):
    """Random pairs; duplicates share most words. Every pair is its own group."""
    rows, texts = [], []
    for i in range(n):
        base = list(rng.choice(WORDS, 6, replace=False))
        dup = rng.random() < 0.4
        other = base[:5] + [rng.choice(WORDS)] if dup else list(rng.choice(WORDS, 6, replace=False))
        rows.append({"question1": " ".join(base) + " ?", "question2": " ".join(other) + " ?", "is_duplicate": int(dup), "group": i})
    pairs = pd.DataFrame(rows)
    texts = pd.unique(pd.concat([pairs.question1, pairs.question2]))
    forms = pd.DataFrame({"raw": texts})
    forms["tokens"] = [tokens(t) for t in texts]
    forms["lemmas"] = forms.tokens
    forms["tokens_nostop"] = forms.tokens
    forms["lemmas_nostop"] = forms.tokens
    forms["joined"] = forms.tokens.map(" ".join)
    vectors = {}
    for e in ["sbert", "raw_minilm", "glove-100", "glove-300"]:
        V = rng.normal(size=(len(texts), 8)).astype(np.float32)
        vectors[e] = V / np.linalg.norm(V, axis=1, keepdims=True)
    return pairs, forms, vectors


def test_training_tables_ignore_the_test_pairs():
    """The training tables are the same whatever the test pairs are, and no labels are passed in."""
    pairs, forms, vectors = toy()
    train, test = pairs.iloc[:300][QUESTIONS], pairs.iloc[300:][QUESTIONS]
    a = make_tables(train, test, forms, vectors)
    b = make_tables(train, test.iloc[:10], forms, vectors)
    c = make_tables(train, pairs.iloc[100:200][QUESTIONS], forms, vectors)
    assert set(a) == set(b) == set(c) and len(a) == 9
    for name in a:
        pd.testing.assert_frame_equal(a[name][0], b[name][0])
        pd.testing.assert_frame_equal(a[name][0], c[name][0])


def test_nine_tables_with_the_right_columns():
    """Features alone (28), cosine alone (1) and cosine + features (29), for each encoder."""
    pairs, forms, vectors = toy()
    tables = make_tables(pairs.iloc[:300][QUESTIONS], pairs.iloc[300:][QUESTIONS], forms, vectors)
    assert tables["features"][0].shape[1] == 28
    assert tables["sbert cosine"][0].shape[1] == 1 and tables["sbert cosine + features"][0].shape[1] == 29


def test_run_split_saves_and_resumes(tmp_path):
    """One row per run is saved; running again skips what is done."""
    pairs, forms, vectors = toy()
    args = dict(split=0, pairs=pairs, forms=forms, vectors=vectors, train_rows=np.arange(300), test_rows=np.arange(300, 400),
                out_dir=tmp_path, trials=2, folds=3, threads=1, models=["LightGBM"], log=lambda *_: None)
    run_split(**args)
    first = pd.read_csv(tmp_path / "split_0.csv")
    assert len(first) == 9 and (first.f1 > 0).all()
    run_split(**args)
    assert len(pd.read_csv(tmp_path / "split_0.csv")) == 9


def test_linked_pairs_on_both_sides_stop_the_run(tmp_path):
    """A group on both sides is an error."""
    pairs, forms, vectors = toy()
    pairs.loc[350, "group"] = 5
    with pytest.raises(AssertionError):
        run_split(0, pairs, forms, vectors, np.arange(300), np.arange(300, 400), tmp_path, trials=1, folds=3, threads=1,
                  models=["LightGBM"], log=lambda *_: None)
