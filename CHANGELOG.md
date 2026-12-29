# Changelog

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
