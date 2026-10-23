"""Stage 1 for one split: make the tables from the training pairs, tune each model inside the training pairs only, and
score it once on the test pairs. The plan is notes/stage1_plan.md."""
import csv
import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from tfstudy.features import WordStats, lookup, make_features
from tfstudy.models import MODELS, build, suggest

QUESTIONS = ["question1", "question2"]
COLUMNS = ["split", "table", "model", "inner_f1", "f1", "accuracy", "precision", "recall", "auc", "logloss",
           "n_train", "n_test", "seconds", "params"]


def make_tables(train, test, forms, vectors):
    """The nine tables as {name: (train_table, test_table)}. `train` and `test` hold the question texts only, no labels.
    The word counts come from the training questions only; the test pairs just go through them."""
    train_q = pd.unique(pd.concat([train.question1, train.question2]).str.strip())
    stats = WordStats(forms.set_index("raw").loc[train_q].lemmas)
    row = {q: i for i, q in enumerate(forms.raw)}
    feats, cosines = {}, {}
    for part, pairs in (("train", train), ("test", test)):
        feats[part] = make_features(lookup(forms, pairs.question1), lookup(forms, pairs.question2), stats)
        i1, i2 = pairs.question1.str.strip().map(row).values, pairs.question2.str.strip().map(row).values
        cosines[part] = {e: (V[i1] * V[i2]).sum(axis=1) for e, V in vectors.items()}
    tables = {"features": (feats["train"], feats["test"])}
    for e in vectors:
        tables[f"{e} cosine"] = tuple(pd.DataFrame({"cosine": cosines[p][e]}) for p in ("train", "test"))
        tables[f"{e} cosine + features"] = tuple(feats[p].assign(cosine=cosines[p][e]) for p in ("train", "test"))
    return tables


def tune(model, X, y, groups, trials=20, folds=5, seed=0, threads=4):
    """Optuna inside the training pairs: each set of settings is scored by grouped k-fold F1. Returns (settings, F1)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X = np.asarray(X, dtype=float)
    # the folds are made once, so every set of settings is scored on the same folds; linked pairs stay in one fold
    parts = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups))

    def objective(trial):
        """Mean F1 over the folds for the settings of this trial."""
        params = suggest(model, trial, X.shape[1])
        f1s = []
        for a, b in parts:
            m = build(model, params, threads, seed).fit(X[a], y[a])
            f1s.append(f1_score(y[b], m.predict(X[b])))
        return float(np.mean(f1s))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    # subsample_freq is fixed in suggest() and not searched, so it is not in best_params and is added back
    return {**study.best_params, **({"subsample_freq": 1} if model == "LightGBM" else {})}, study.best_value


def score(model, params, X_train, y_train, X_test, y_test, threads=4, seed=0):
    """Fit on all training pairs and score once on the test pairs (threshold 0.5)."""
    m = build(model, params, threads, seed).fit(np.asarray(X_train, dtype=float), y_train)
    p = m.predict_proba(np.asarray(X_test, dtype=float))[:, 1]
    pred = (p >= 0.5).astype(int)
    return {"f1": f1_score(y_test, pred), "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred), "auc": roc_auc_score(y_test, p), "logloss": log_loss(y_test, p)}


def run_split(split, pairs, forms, vectors, train_rows, test_rows, out_dir, trials=20, folds=5, threads=4, models=MODELS, log=print):
    """All tables and models for one split. One row per run is appended to out_dir/split_<n>.csv; finished runs are skipped."""
    train, test = pairs.iloc[train_rows].reset_index(drop=True), pairs.iloc[test_rows].reset_index(drop=True)
    assert not set(train.group) & set(test.group), "linked pairs on both sides"
    tables = make_tables(train[QUESTIONS], test[QUESTIONS], forms, vectors)
    y_train, y_test = train.is_duplicate.values, test.is_duplicate.values
    path = Path(out_dir) / f"split_{split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        old = pd.read_csv(path)
        done = set(zip(old.table, old.model))
    else:
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
    for table, (X_train, X_test) in tables.items():
        for model in models:
            if (table, model) in done:
                continue
            t0 = time.time()
            params, inner = tune(model, X_train, y_train, train.group.values, trials, folds, seed=split, threads=threads)
            result = score(model, params, X_train, y_train, X_test, y_test, threads, seed=split)
            row = {"split": split, "table": table, "model": model, "inner_f1": inner, **result, "n_train": len(train),
                   "n_test": len(test), "seconds": time.time() - t0, "params": json.dumps(params)}
            with open(path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
            log(f"split {split}: {table} / {model}: inner F1 {inner:.4f}, {time.time() - t0:.0f}s")
