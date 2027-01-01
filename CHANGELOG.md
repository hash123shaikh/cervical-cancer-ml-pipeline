# Changelog

## Website, 1 January 2027

**Changed**
- The website shows one numbered step at a time, with Back and Next buttons, and has the look of the portfolio. Nothing was removed: the filters open with one click, and old links still work.
- Every step of the website explains what you see, how to read it, what was found and what to keep in mind, with the technical words in plain language.

Data, models and results are unchanged.

## 1.1.0, 29 December 2026

**Added**
- The website shows the 858 real patients of the public dataset instead of three invented ones: a list with search, groups and order by score, buttons for previous, next and random, and a link for each patient
- Each patient's real biopsy result next to the recommendation, and whether the model learned from this patient
- Unanswered questions and limited extreme values are named, and handled as in the daily pipeline
- A test that the website shows the dataset as published and cleans it like the pipeline

The model and all results are the same as in 1.0.0.

## 1.0.0, 29 December 2026

The first official version.

**The pipeline**
- Daily intake of new patients, SQLite storage, cleaning and 37 features
- XGBoost with exact Tree SHAP for the person, K-means for the group, and one recommendation: 3 years, 12 months or colposcopy
- FastAPI service with 10 endpoints, daily scheduler, drift check and Docker setup
- [Interactive website](https://hash123shaikh.github.io/cervical-cancer-ml-pipeline/) that runs both models in the browser

**Fixed, after 43 days of running**
- The stream no longer starts again after the last patient, and identical rows stay in the same fold. Repeated patients had raised the reported AUC to 0.85; with each patient counted once it is 0.60 (95% interval 0.52 to 0.67)
- The drift check uses one fixed test on the newest 105 patients, so it no longer raises false alarms above 1,000 reference rows
- The web service uses a retrained model at once, without a restart
- The names of the changed features are listed in `/drift/status`
- Tests no longer share a temporary folder

**Known limits**
- The model is only a little better than chance: by its score alone, 33 of the 55 patients with a positive biopsy would be told to come back in three years
- Facts left out of an API request are counted as 0, not as unknown
- The service has no login
