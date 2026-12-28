"""One test for each fault found by running the service for 43 days. Uses made-up patients and temporary files only."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest


def _patients(n, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({f"yes_no_{i}": rng.integers(0, 2, n).astype(float) for i in range(4)})
    for i in range(6):
        d[f"number_{i}"] = rng.normal(30, 8, n)
    d["biopsy"] = (rng.random(n) < .2).astype(int)
    return d


@pytest.fixture
def files(tmp_path, monkeypatch):
    from src.drift import drift_detector
    from src.inference import predictor
    from src.training import trainer
    monkeypatch.setattr(trainer, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(trainer, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(trainer, "FEATURE_NAMES_PATH", tmp_path / "names.json")
    monkeypatch.setattr(trainer, "MODEL_METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(drift_detector, "REFERENCE_STATS_PATH", tmp_path / "reference.parquet")
    monkeypatch.setattr(drift_detector, "DRIFT_REPORT_PATH", tmp_path / "report.html")
    monkeypatch.setattr(drift_detector, "DRIFT_STATUS_PATH", tmp_path / "status.json")
    monkeypatch.setattr(predictor, "_loaded", None)
    return tmp_path


def test_stream_stops_after_the_last_patient(tmp_path, monkeypatch):
    from src.ingestion import data_generator as g
    pd.DataFrame({"Age": range(25)}).to_csv(tmp_path / "raw.csv", index=False)
    monkeypatch.setattr(g, "RAW_CSV_PATH", tmp_path / "raw.csv")
    monkeypatch.setattr(g, "STREAM_STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(g, "REFERENCE_SIZE", 10)
    seen = [age for _ in range(3) if (b := g.get_next_batch(10)) is not None for age in b.age]
    assert seen == list(range(10, 25))
    assert g.get_next_batch(10) is None


def test_repeated_patients_do_not_raise_the_score(files):
    """The outcome here is pure chance, so an honest score stays near 0.5 however often patients are repeated."""
    from src.training.trainer import train
    d = _patients(300)
    assert abs(train(pd.concat([d] * 3, ignore_index=True))["cv_auc_mean"] - .5) < .12


@pytest.mark.parametrize("rows", [1000, 1001])
def test_no_drift_alarm_when_nothing_changed(files, rows):
    from src.drift.drift_detector import check_drift, save_reference
    d = _patients(rows)
    save_reference(d)
    assert not any(check_drift(d.sample(105, random_state=k))["drift_detected"] for k in range(5))


def test_drift_alarm_names_the_changed_columns(files):
    from src.drift.drift_detector import check_drift, save_reference
    d = _patients(1200)
    save_reference(d)
    new = d.sample(105, random_state=0).copy()
    new[["number_0", "number_1", "number_2"]] += 12
    status = check_drift(new)
    assert status["drift_detected"] and set(status["drifted_columns"]) == {"number_0", "number_1", "number_2"}


def test_a_retrained_model_is_used_at_once(files):
    from src.inference.predictor import predict
    from src.training.trainer import train
    d = _patients(300)
    train(d)
    before = [r["probability"] for r in predict(d.head(20).copy())]
    train(d.assign(biopsy=1 - d.biopsy))
    assert [r["probability"] for r in predict(d.head(20).copy())] != before
