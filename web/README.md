# The website

An interactive page at <https://hash123shaikh.github.io/cervical-cancer-ml-pipeline/>. The models run in the visitor's browser: there is no server, nothing that is entered leaves the page, and no patient records are stored here.

| File | What it holds |
|---|---|
| `index.html`, `style.css`, `theme.js` | the page, its look, light and dark |
| `app.js` | sliders, charts and texts |
| `model.js` | the pipeline's decision: features, XGBoost score, SHAP reasons, K-means group, recommendation |
| `data/model.json` | trees, group centres and typical values, from the first 600 patients |
| `data/history.json` | daily totals of the running service, before and after the fixes |
| `visit.png`, `fonts/` | drawing (DBCLS, CC BY 4.0) and font (Schibsted Grotesk, OFL) |

**Look at it:** `python -m http.server 8080 --directory web`, then open <http://localhost:8080>.

**After training a new model:** `python scripts/export_web.py`. The percentages of the two groups and the text about the alarms are written in `app.js`; check them too.

**Same answers as Python:** `pytest tests/test_web.py` compares both (needs a trained model and Node.js).

A push to `main` that changes this folder publishes it through `.github/workflows/pages.yml`. Back to the [project](../README.md).
