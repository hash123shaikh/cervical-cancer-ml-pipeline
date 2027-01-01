# The website

An interactive page at <https://hash123shaikh.github.io/cervical-cancer-ml-pipeline/>. The models run in the visitor's browser: there is no server, nothing that is changed leaves the page. The patients are the 858 anonymous people of the public [UCI dataset](https://doi.org/10.24432/C5Z310) (Fernandes et al., 2017, CC BY 4.0), as published.

| File | What it holds |
|---|---|
| `index.html`, `style.css`, `theme.js` | the page, its look, light and dark |
| `steps.js`, `steps.css` | one numbered step at a time, with Back and Next; fonts and colors of the portfolio. Without JavaScript all steps are on one page |
| `app.js` | patient list, sliders, charts and texts |
| `model.js` | the pipeline's decision: cleaning, features, XGBoost score, SHAP reasons, K-means group, recommendation |
| `data/model.json` | trees, group centres and typical values, from the first 600 patients |
| `data/patients.json` | the 32 facts of each patient (`null`: no answer) and the biopsy result; the first 600 trained the model |
| `data/history.json` | daily totals of the running service, before and after the fixes |
| `visit.png`, `fonts/` | drawing (DBCLS, CC BY 4.0) and fonts (Source Serif 4, Source Sans 3, Schibsted Grotesk, OFL) |

**Look at it:** `python -m http.server 8080 --directory web`, then open <http://localhost:8080>.

**Link to one patient:** add `?patient=37` to the address. The number is the row in the dataset.

**After training a new model:** `python scripts/export_web.py`. The percentages of the two groups and the text about the alarms are written in `app.js`; check them too.

**Same answers as Python:** `pytest tests/test_web.py` compares both (needs a trained model and Node.js).

A push to `main` that changes this folder publishes it through `.github/workflows/pages.yml`. Back to the [project](../README.md).
