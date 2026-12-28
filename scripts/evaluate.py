"""Check the two numbers the service reported about itself before its faults were fixed: its score (AUC) and its drift alarms.

    python scripts/evaluate.py            # about a minute, needs data/raw/risk_factors_cervical_cancer.csv

Uses the pipeline's own cleaning, features and model settings. Writes group results to docs/results/evaluation.json.
Trains only in memory: the saved models of the service are not touched.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import COLUMN_RENAME, DRIFT_THRESHOLD, RAW_CSV_PATH, REFERENCE_SIZE  # noqa: E402
from src.features.feature_engineer import engineer_features, get_feature_columns  # noqa: E402
from src.preprocessing.preprocessor import preprocess  # noqa: E402
from src.training.trainer import _scale_pos_weight  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "docs" / "results" / "evaluation.json"
SERVICE_ROWS = 1221     # rows held by the service on 28 December 2026, after 43 daily batches


def fit_predict(train, test):
    """Cleaning and model are fitted on `train` only."""
    a, stats = preprocess(train, fit=True)
    a = engineer_features(a)
    b = engineer_features(preprocess(test, fit=False, stats=stats)[0])
    cols, y = get_feature_columns(a), a.biopsy.astype(int)
    model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=5, gamma=1, reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=_scale_pos_weight(y),
                              eval_metric="auc", random_state=42, n_jobs=4)      # same settings as src/training/trainer.py
    return model.fit(a[cols].astype(float), y).predict_proba(b[cols].astype(float))[:, 1]


def out_of_fold(df, splits):
    p = np.zeros(len(df))
    for tr, te in splits:
        p[te] = fit_predict(df.iloc[tr], df.iloc[te])
    return p


def interval(y, predictions, times=2000):
    """95% interval of the mean AUC over the repeats, resampling patients."""
    rng, found = np.random.default_rng(0), []
    while len(found) < times:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            found.append(np.mean([roc_auc_score(y[i], p[i]) for p in predictions]))
    return [round(float(v), 3) for v in np.percentile(found, [2.5, 97.5])]


def false_alarms(reference, batches=40, size=15):
    """How often 15 patients drawn from the reference itself are called 'drifted'. The right answer is almost never."""
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report
    share = []
    for k in range(batches):
        r = Report(metrics=[DataDriftPreset()])
        r.run(reference_data=reference, current_data=reference.sample(size, random_state=k))
        share.append(r.as_dict()["metrics"][0]["result"]["share_of_drifted_columns"])
    return {"reference_rows": len(reference), "batches": batches, "alarms": int(sum(s > DRIFT_THRESHOLD for s in share)),
            "mean_share_drifted": round(float(np.mean(share)), 3)}


def main():
    raw = pd.read_csv(RAW_CSV_PATH).rename(columns=COLUMN_RENAME)
    y, missing = raw.biopsy.astype(int).values, (raw == "?").mean()
    result = {"data": {"patients": len(raw), "positive": int(y.sum()), "repeated_rows_in_source": int(raw.duplicated().sum()),
                       "columns_with_gaps": int((missing > 0).sum()), "most_missing": round(float(missing.max()), 3)}}

    once = [out_of_fold(raw, StratifiedKFold(5, shuffle=True, random_state=s).split(raw, y)) for s in range(10)]
    result["each_patient_once"] = {"auc": round(float(np.mean([roc_auc_score(y, p) for p in once])), 3), "interval": interval(y, once),
                                   "average_precision": round(float(np.mean([average_precision_score(y, p) for p in once])), 3), "repeats": 10}
    p = fit_predict(raw[:REFERENCE_SIZE], raw[REFERENCE_SIZE:])
    later = y[REFERENCE_SIZE:]
    result["first_600_then_later_patients"] = {"auc": round(float(roc_auc_score(later, p)), 3), "interval": interval(later, [p]),
                                               "patients": len(later), "positive": int(later.sum())}

    # the rows the service holds: 600 at the start, then the stream, which begins again after the last patient
    stream = len(raw) - REFERENCE_SIZE
    who = np.array(list(range(REFERENCE_SIZE)) + [REFERENCE_SIZE + i % stream for i in range(SERVICE_ROWS - REFERENCE_SIZE)])
    held = raw.iloc[who].reset_index(drop=True)
    yh = held.biopsy.astype(int).values
    mixed = out_of_fold(held, StratifiedKFold(5, shuffle=True, random_state=42).split(held, yh))
    apart = out_of_fold(held, StratifiedGroupKFold(5, shuffle=True, random_state=42).split(held, yh, who))
    result["service_rows"] = {"rows": len(held), "patients": len(set(who)), "auc_as_the_service_tests": round(float(roc_auc_score(yh, mixed)), 3),
                              "auc_same_patient_kept_together": round(float(roc_auc_score(yh, apart)), 3)}

    cleaned = engineer_features(preprocess(held, fit=True)[0])
    features = cleaned[get_feature_columns(cleaned)].astype(float)
    result["drift_check_on_unchanged_patients"] = [false_alarms(features[:n]) for n in (1000, 1001)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
