"""Measure what the technical figures show, and write group results to docs/results/figures.json.

    python scripts/figure_data.py         # about a minute, needs data/raw/risk_factors_cervical_cancer.csv

Same patients, cleaning and folds as scripts/evaluate.py. Every model is tested on patients it has not seen.
Trains only in memory. The settings of the two simpler models were fixed beforehand, not tuned.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import COLUMN_RENAME, RAW_CSV_PATH, REFERENCE_SIZE  # noqa: E402
from src.features.feature_engineer import engineer_features, get_feature_columns  # noqa: E402
from src.preprocessing.preprocessor import preprocess  # noqa: E402
from src.training.trainer import _scale_pos_weight  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "docs" / "results" / "figures.json"
GRID = np.linspace(0, 1, 41)
# the invented patient of the README
PATIENT = {"age": 50, "num_sexual_partners": 2, "first_sexual_intercourse": 17, "num_of_pregnancies": 3, "smokes": 1, "smokes_years": 13, "smokes_packs_year": 6.5,
           "hormonal_contraceptives": 1, "hormonal_contraceptives_years": 11, "stds_time_first_diagnosis": 4, "stds_time_last_diagnosis": 3}


def load():
    return pd.read_csv(RAW_CSV_PATH).rename(columns=COLUMN_RENAME)


def table(train, test):
    a, stats = preprocess(train, fit=True)
    a, b = engineer_features(a), engineer_features(preprocess(test, fit=False, stats=stats)[0])
    cols = get_feature_columns(a)
    return a[cols].astype(float), a.biopsy.astype(int), b[cols].astype(float)


def booster(X, y):
    return xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, gamma=1, reg_alpha=0.1,
                             reg_lambda=1.0, scale_pos_weight=_scale_pos_weight(y), eval_metric="auc", random_state=42, n_jobs=1).fit(X, y)    # as in src/training/trainer.py


def contributions(model, X):
    return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)      # exact Tree SHAP; the last column is the starting value


def one_repeat(seed):
    raw = load()
    y = raw.biopsy.astype(int).values
    p, importance = {k: np.zeros(len(raw)) for k in ("xgboost", "forest", "logistic")}, []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(raw, y):
        X, yt, Z = table(raw.iloc[tr], raw.iloc[te])
        m = booster(X, yt)
        p["xgboost"][te] = m.predict_proba(Z)[:, 1]
        importance.append(np.abs(contributions(m, Z)[:, :-1]).mean(0))
        p["forest"][te] = RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=1).fit(X, yt).predict_proba(Z)[:, 1]
        p["logistic"][te] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)).fit(X, yt).predict_proba(Z)[:, 1]
    return p, importance, list(X.columns)


def roc(y, p):
    f, t, _ = roc_curve(y, p)
    return np.interp(GRID, f, t)


def precision(y, p):
    pr, re, _ = precision_recall_curve(y, p)
    return np.interp(GRID, re[::-1], np.maximum.accumulate(pr)[::-1])


def resampled(y, repeats, measures, times=1000):
    """95% range of each measure, averaged over the repeats, when the patients are drawn again."""
    rng, found = np.random.default_rng(0), [[] for _ in measures]
    for _ in range(times):
        i = rng.integers(0, len(y), len(y))
        for m, f in zip(measures, found):
            f.append(np.mean([m(y[i], {k: v[i] for k, v in r.items()}) for r in repeats], axis=0))
    return [np.percentile(f, [2.5, 97.5], axis=0) for f in found]


def wilson(k, n, z=1.96):
    c, h = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [c - h, c + h]


def tidy(v):
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x) for x in v]
    return round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v


def main():
    raw = load()
    y = raw.biopsy.astype(int).values
    with ProcessPoolExecutor(5) as pool:
        done = list(pool.map(one_repeat, range(10)))
    repeats, names = [d[0] for d in done], done[0][2]
    auc = lambda k: lambda y, p: roc_auc_score(y, p[k])
    kinds = list(repeats[0])
    ranges = resampled(y, repeats, [auc(k) for k in kinds] + [lambda y, p: roc_auc_score(y, p["xgboost"]) - roc_auc_score(y, p["logistic"]),
                                                             lambda y, p: roc(y, p["xgboost"]), lambda y, p: precision(y, p["xgboost"]), lambda y, p: average_precision_score(y, p["xgboost"])])
    mean = lambda f: np.mean([f(y, r) for r in repeats], axis=0)
    out = {"patients": len(y), "positive": y.sum(), "grid": GRID,
           "models": {k: {"auc": mean(auc(k)), "interval": ranges[i]} for i, k in enumerate(kinds)},
           "xgboost_minus_logistic": {"auc": mean(auc("xgboost")) - mean(auc("logistic")), "interval": ranges[3]},
           "roc": {"mean": mean(lambda y, p: roc(y, p["xgboost"])), "range": ranges[4]},
           "precision_recall": {"mean": mean(lambda y, p: precision(y, p["xgboost"])), "range": ranges[5], "average_precision": mean(lambda y, p: average_precision_score(y, p["xgboost"])), "interval": ranges[6]}}

    score = np.mean([r["xgboost"] for r in repeats], axis=0)            # one score per patient: the mean of its ten unseen predictions
    bins = np.array_split(np.argsort(score), 5)
    out["calibration"] = [{"patients": len(b), "mean_score": score[b].mean(), "positive": y[b].sum(), "rate": y[b].mean(), "interval": wilson(y[b].sum(), len(b))} for b in bins]
    out["advice"] = [{"tier": t, "patients": (m := (score >= lo) & (score < hi)).sum(), "positive": y[m].sum(), "interval": wilson(y[m].sum(), m.sum())}
                     for t, lo, hi in (("low", 0, .3), ("moderate", .3, .6), ("high", .6, 1.01))]

    imp = np.array([v for d in done for v in d[1]])
    out["importance"] = [{"feature": names[i], "mean": imp[:, i].mean(), "range": np.percentile(imp[:, i], [2.5, 97.5])} for i in np.argsort(-imp.mean(0))[:10]]

    X, _, _ = table(raw, raw)
    Z = StandardScaler().fit_transform(X)
    fits = {k: KMeans(k, random_state=42, n_init=10).fit(Z) for k in range(2, 6)}
    group = fits[2].labels_ == np.argmax([y[fits[2].labels_ == g].mean() for g in (0, 1)])
    apart = Z[group].mean(0) - Z[~group].mean(0)
    out["groups"] = {"silhouette": {str(k): silhouette_score(Z, m.labels_) for k, m in fits.items()},
                     "sizes": {n: {"patients": g.sum(), "positive": y[g].sum(), "interval": wilson(y[g].sum(), g.sum())} for n, g in (("low", ~group), ("high", group))},
                     "profile": [{"feature": X.columns[i], "low": X.values[~group, i].mean(), "high": X.values[group, i].mean(), "difference_in_sd": apart[i]} for i in np.argsort(-np.abs(apart))[:8]]}

    first = raw[:REFERENCE_SIZE]
    X, yt, _ = table(first, first)
    m = booster(X, yt)
    who = engineer_features(pd.DataFrame([{c: float(PATIENT.get(c, 0)) for c in raw.columns[:32]}]))[X.columns]
    c = contributions(m, who)[0]
    order = np.argsort(-np.abs(c[:-1]))[:7]
    out["worked_example"] = {"start": c[-1], "steps": [{"feature": X.columns[i], "value": who.iloc[0, i], "shap": c[i]} for i in order],
                             "others": c[:-1].sum() - c[order].sum(), "log_odds": c.sum(), "score": m.predict_proba(who)[0, 1]}
    OUT.write_text(json.dumps(tidy(out), indent=1) + "\n")


if __name__ == "__main__":
    main()
