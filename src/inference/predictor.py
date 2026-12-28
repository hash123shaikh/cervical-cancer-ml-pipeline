import logging
import threading
from pathlib import Path
import pandas as pd
import shap
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logger = logging.getLogger(__name__)
_loaded = None          # (version of the file, model, explainer, feature names)
_lock = threading.Lock()

def _load_artifacts():
    """The saved model, read again whenever a retraining has replaced the file."""
    global _loaded
    from src.training import trainer
    with _lock:
        version = trainer.MODEL_PATH.stat().st_mtime_ns if trainer.MODEL_PATH.exists() else None
        if _loaded is None or _loaded[0] != version:
            model = trainer.load_model()
            _loaded = (version, model, shap.TreeExplainer(model), trainer.load_feature_names())
            logger.info("Model and SHAP explainer loaded.")
        return _loaded[1:]

def predict(df):
    _model, _explainer, _feature_names = _load_artifacts()
    missing = set(_feature_names) - set(df.columns)
    if missing:
        for col in missing: df[col] = 0.0
    X = df[_feature_names].astype(float)
    predictions  = _model.predict(X)
    probabilities = _model.predict_proba(X)[:,1]
    shap_values  = _explainer.shap_values(X)
    results = []
    for i in range(len(X)):
        prob = float(probabilities[i])
        risk_level = "high" if prob >= 0.6 else "moderate" if prob >= 0.3 else "low"
        top_features = sorted(
            [{"feature":k,"shap_value":round(float(v),5)} for k,v in zip(_feature_names,shap_values[i])],
            key=lambda x: abs(x["shap_value"]), reverse=True)[:5]
        results.append({"prediction":int(predictions[i]),"probability":round(prob,4),
                        "risk_level":risk_level,"top_features":top_features})
    return results

def predict_single(features):
    return predict(pd.DataFrame([features]))[0]
