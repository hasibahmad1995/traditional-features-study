"""The four tree models: their Optuna search spaces and how to build them."""
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

MODELS = ["Random Forest", "XGBoost", "LightGBM", "CatBoost"]


def suggest(model, trial, n_columns):
    """One set of settings for `model` from an Optuna trial. The keys are the model's own argument names.
    The column-sampling settings are left out when the table has one column (the cosine alone), where they mean nothing."""
    if model == "Random Forest":
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 500),
             "max_depth": trial.suggest_int("max_depth", 3, 30),
             "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10)}
        if n_columns > 1:
            p["max_features"] = trial.suggest_float("max_features", 0.2, 1.0)
    elif model == "XGBoost":
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 600),
             "max_depth": trial.suggest_int("max_depth", 3, 10),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "min_child_weight": trial.suggest_int("min_child_weight", 1, 10)}
        if n_columns > 1:
            p["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.5, 1.0)
    elif model == "LightGBM":
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 600),
             "num_leaves": trial.suggest_int("num_leaves", 15, 127),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
             "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "subsample_freq": 1}          # LightGBM ignores subsample unless this is above 0
        if n_columns > 1:
            p["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.5, 1.0)
    elif model == "CatBoost":
        p = {"iterations": trial.suggest_int("iterations", 100, 600),
             "depth": trial.suggest_int("depth", 3, 8),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
             "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0)}
    else:
        raise ValueError(model)
    return p


def build(model, params, threads=4, seed=0):
    """An untrained model with these settings."""
    if model == "Random Forest":
        return RandomForestClassifier(**params, n_jobs=threads, random_state=seed)
    if model == "XGBoost":
        return XGBClassifier(**params, tree_method="hist", n_jobs=threads, random_state=seed, verbosity=0)
    if model == "LightGBM":
        return LGBMClassifier(**params, n_jobs=threads, random_state=seed, verbose=-1)
    if model == "CatBoost":
        # allow_writing_files=False: no catboost_info folder is written
        return CatBoostClassifier(**params, thread_count=threads, random_seed=seed, verbose=0, allow_writing_files=False)
    raise ValueError(model)
