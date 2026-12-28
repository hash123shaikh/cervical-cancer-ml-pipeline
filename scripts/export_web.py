"""Write what the website needs: the trained models and the daily history. No patient rows.

    python scripts/export_web.py        (after scripts/initial_train.py)
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def export_models():
    """XGBoost trees and K-means centres as plain numbers, for web/model.js."""
    from src.clustering.risk_stratifier import _load_artefact
    from src.preprocessing.preprocessor import load_stats
    from src.training.trainer import load_feature_names, load_model

    learner = json.loads(load_model().get_booster().save_raw("json"))["learner"]
    base = float(str(learner["learner_model_param"]["base_score"]).strip("[]"))
    trees = [{
        "feature": t["split_indices"], "value": t["split_conditions"],   # the limit of a question, or the score of a leaf
        "left": t["left_children"], "right": t["right_children"], "cover": t["sum_hessian"],
    } for t in learner["gradient_booster"]["model"]["trees"]]
    groups, stats = _load_artefact(), load_stats()
    names = load_feature_names()
    assert groups["feature_cols"] == names
    typical = {k.rsplit("_", 1)[0]: v for k, v in stats.items() if not k.endswith("_cap")}
    return {
        "features": names, "base": base, "trees": trees, "typical": typical,
        "groups": {
            "mean": groups["scaler"].mean_.tolist(), "scale": groups["scaler"].scale_.tolist(),
            "centres": groups["kmeans"].cluster_centers_.tolist(),
            "names": [groups["cluster_to_stratum"][i] for i in range(groups["kmeans"].n_clusters)],
        },
    }


def export_history():
    def rows(name):
        with open(ROOT / "docs/results" / name) as f:
            return list(csv.DictReader(f))
    number = lambda v: float(v) if v else None
    checks = json.loads((ROOT / "docs/results/evaluation.json").read_text())
    return {
        "before": [{"date": r["date"], "rows": int(r["rows_held"]), "reference": int(r["reference_rows"]),
                    "drift": number(r["share_drifted"]), "alarm": r["drift_alarm"] == "1",
                    "auc": number(r["reported_cv_auc"])} for r in rows("service_history.csv")],
        "after": [{"rows": int(r["rows_held"]), "new": int(r["new_rows"]), "drift": number(r["share_drifted"]),
                   "alarm": r["drift_alarm"] == "1"} for r in rows("replay_after_fixes.csv")],
        "honest": {k: checks["each_patient_once"][k] for k in ("auc", "interval")},
    }


if __name__ == "__main__":
    out = ROOT / "web/data"
    out.mkdir(parents=True, exist_ok=True)
    for name, content in (("model", export_models()), ("history", export_history())):
        (out / f"{name}.json").write_text(json.dumps(content, separators=(",", ":")))
        print(name, (out / f"{name}.json").stat().st_size // 1024, "KB")
