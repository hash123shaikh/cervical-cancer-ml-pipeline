"""The website must show the dataset as published and give the same answers as the pipeline. Needs a trained model and Node.js."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from config import MODEL_PATH, RAW_CSV_PATH

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not (MODEL_PATH.exists() and shutil.which("node")), reason="needs a trained model and Node.js")


def _invented(n, stats, facts):
    rng = np.random.default_rng(7)
    return pd.DataFrame({f: rng.uniform(0, stats[f + "_cap"], n).round(1) if f + "_cap" in stats
                         else (rng.random(n) < .25).astype(float) for f in facts})


def test_website_shows_the_dataset_and_cleans_it_like_the_pipeline(tmp_path):
    if not RAW_CSV_PATH.exists():
        pytest.skip("needs the dataset")
    from scripts.export_web import export_models, export_patients
    from src.ingestion.data_generator import _load_dataset
    from src.preprocessing.preprocessor import load_stats, preprocess

    data, raw = json.loads((ROOT / "web/data/patients.json").read_text()), _load_dataset()
    assert data == export_patients() and len(data["rows"]) == 858
    assert data["biopsy"] == raw["biopsy"].astype(int).tolist()
    python = preprocess(raw, fit=False, stats=load_stats())[0][data["facts"]].astype(float)
    (tmp_path / "model.mjs").write_text((ROOT / "web/model.js").read_text())
    (tmp_path / "in.json").write_text(json.dumps({"model": export_models(), "data": data}))
    (tmp_path / "run.mjs").write_text(
        'import fs from "fs"; import { clean, prepare, recommend } from "./model.mjs";'
        'const { model, data } = JSON.parse(fs.readFileSync(new URL("in.json", import.meta.url))), m = prepare(model);'
        'console.log(JSON.stringify(data.rows.map(r => { const f = clean(m, Object.fromEntries(data.facts.map((n, i) => [n, r[i]])));'
        'const a = recommend(m, f), b = recommend(m, f, false);'
        'return { facts: data.facts.map(n => f[n]), same: a.probability === b.probability && a.final === b.final }; })));')
    web = json.loads(subprocess.run(["node", tmp_path / "run.mjs"], capture_output=True, text=True, check=True, timeout=60).stdout)
    assert np.abs(np.array([w["facts"] for w in web], float) - python.values).max() < 1e-3
    assert all(w["same"] for w in web)


@pytest.mark.parametrize("who", ["invented", "dataset"])
def test_website_gives_the_same_answers(who, tmp_path):
    from fastapi.testclient import TestClient
    from scripts.export_web import export_models
    from src.features.feature_engineer import engineer_features
    from src.inference.predictor import _load_artifacts, predict
    from src.preprocessing.preprocessor import load_stats, preprocess
    from src.clustering.risk_stratifier import assign_stratum
    from src.serving.api import app

    model, stats = export_models(), load_stats()
    facts = model["features"][:32]
    if who == "dataset":
        if not RAW_CSV_PATH.exists():
            pytest.skip("needs the dataset")
        from src.ingestion.data_generator import _load_dataset
        people = preprocess(_load_dataset(), fit=False, stats=stats)[0][facts]
        assert len(people) == 858
    else:
        people = _invented(1000, stats, facts)

    (tmp_path / "model.mjs").write_text((ROOT / "web/model.js").read_text())
    (tmp_path / "in.json").write_text(json.dumps({"model": model, "people": people.to_dict("records")}))
    (tmp_path / "run.mjs").write_text(
        'import fs from "fs"; import { prepare, recommend } from "./model.mjs";'
        'const d = JSON.parse(fs.readFileSync(new URL("in.json", import.meta.url))), m = prepare(d.model);'
        'console.log(JSON.stringify(d.people.map(p => recommend(m, p))));')
    web = json.loads(subprocess.run(["node", tmp_path / "run.mjs"], capture_output=True, text=True, check=True, timeout=60).stdout)

    data = engineer_features(people)
    python, groups = predict(data.copy()), assign_stratum(data.copy())
    _, explainer, names = _load_artifacts()
    shap = pd.DataFrame(explainer.shap_values(data[names].astype(float)), columns=names)
    mine = pd.DataFrame([{r["feature"]: r["value"] for r in w["reasons"]} for w in web])[names]
    assert np.abs(mine.values - shap.values).max() < 1e-4
    assert max(abs(w["probability"] - p["probability"]) for w, p in zip(web, python)) < 1e-4
    assert [w["risk"] for w in web] == [p["risk_level"] for p in python]
    assert [w["group"] for w in web] == [g["stratum"] for g in groups]
    client = TestClient(app)
    for i in range(0, len(people), 20):
        r = client.post("/screening-recommendation", json=people.iloc[i].to_dict()).json()["recommendation"]
        assert (web[i]["final"], web[i]["advice"]) == (r["final_stratum"], r["label"])
