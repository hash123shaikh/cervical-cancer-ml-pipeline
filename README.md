# Cervical Cancer Risk-Based Screening — End-to-End ML Pipeline

[![Live demo](https://img.shields.io/badge/live_demo-open-0b7285)](https://hash123shaikh.github.io/cervical-cancer-ml-pipeline/)
[![Version 1.1.0](https://img.shields.io/badge/version-1.1.0-7a4fb5)](CHANGELOG.md)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-2f8f4e)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-57606a)](requirements.txt)
[![Dataset UCI 383](https://img.shields.io/badge/dataset-UCI_383-b07a00)](https://doi.org/10.24432/C5Z310)

**[Try it in your browser](https://hash123shaikh.github.io/cervical-cancer-ml-pipeline/)**: choose any of the 858 real patients, see how the two models decide, compare it with the biopsy, and change the facts to ask "what if?".

## Problem Statement

Cervical cancer is one of the most preventable cancers, yet it remains a leading
cause of cancer death in women globally. The key challenge is not detection — it
is **risk-based triage at population scale**: identifying which patients need
immediate colposcopy referral, which need early recall in 12 months, and which
can safely return to routine 3-year screening.

This system addresses that challenge by building a production-oriented ML pipeline
that combines two complementary approaches:

- **Supervised learning (XGBoost)** — predicts each patient's chance of a
  positive biopsy from clinical risk factors, with SHAP attributions explaining which
  features drive the prediction
- **Unsupervised learning (K-means)** — stratifies the full patient population
  into risk groups, mirroring how national screening programmes define recall
  policies across cohorts rather than individuals

The two outputs are fused to generate an actionable **screening interval
recommendation** per patient: routine recall (3 years), early recall (12 months),
or immediate colposcopy referral.

The pipeline is designed to be data-source-agnostic — the ingestion layer is the
only component that changes when moving from the UCI demo dataset to a national
registry such as Sweden's NKCK (NKCx), with HPV genotyping, longitudinal
screening history, and population-scale registry linkage.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/opening-dark.svg">
  <img src="assets/opening-light.svg" width="100%" alt="Six steps. 1, women attend screening: 858 patients, 55 positive biopsies. 2, answers become 32 numbers, and 26 of them have gaps. 3, XGBoost estimates the chance of a positive biopsy and K-means finds the closest group. 4, the more urgent view sets the recall: 3 years, 12 months or referral now. 5, the service runs every day: 43 daily runs, none failed. 6, it reported an AUC of 0.85, but 0.60 when each patient is counted once.">
</picture>

<sub>Drawings: DBCLS (CC BY 4.0), Simon Dürr and OpenClipart (CC0), via [Bioicons](https://bioicons.com). [Credits](assets/drawings/README.md).</sub>

> [!IMPORTANT]
> **What we learned by running it.** The service did its job: 43 daily runs, none failed. The model is a different story.
> The service reported an AUC of 0.85, but only because its demo data had started to repeat. **With each patient counted
> once, the AUC is 0.60** (95% interval 0.52 to 0.67), a little better than a coin toss. [The full story](#what-43-days-of-running-showed) is
> the most useful result of this project. The faults it revealed are now [fixed and tested](#acknowledged-limitations).

---

## Run in one command

```bash
git clone https://github.com/hash123shaikh/cervical-cancer-ml-pipeline.git
cd cervical-cancer-ml-pipeline
cp .env.example .env
docker compose up
```

That is all (the `cp` line is needed only once). Docker will:
1. Install all dependencies automatically
2. Download the UCI dataset
3. Train the model and risk stratifier
4. Start the API server

**API available at: http://localhost:8000**
**Interactive docs at: http://localhost:8000/docs**

> First run takes 5–8 minutes (compiling dependencies). Every subsequent run
> takes ~20 seconds because the trained model persists via Docker volume.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Design Decisions](#3-design-decisions)
4. [Quick Start](#4-quick-start)
5. [API Reference](#5-api-reference)
6. [Data Drift Handling](#6-data-drift-handling)
7. [Running Tests](#7-running-tests)
8. [Code Structure](#8-code-structure)
9. [Project Structure](#9-project-structure)
10. [Extension: National Registry Scale](#10-extension-national-registry-scale)

---

## 1. Overview

### Dataset

The **UCI Cervical Cancer (Risk Factors) dataset** (Fernandes et al., 2017), collected at the
Hospital Universitario de Caracas, Venezuela, was chosen because it directly reflects
a real clinical screening context: mixed kinds of data, many missing answers,
few positive cases, and several screening tests — characteristics shared with national
registry-scale screening data.

| | |
|---|---|
| **Patients** | 858 (23 rows are exact copies of another row in the source file) |
| **Columns** | 36: 32 facts used by the models and 4 test results |
| **Facts** | age, pregnancies, smoking, contraception, sexually transmitted diseases, earlier diagnoses |
| **Target** | `Biopsy`: 55 positive (6.4%) |
| **Other tests** | `Hinselmann`, `Schiller`, `Citology`: kept out of the model, because they are results of the same visit |
| **Missing answers** | written as `"?"`; 26 of the 32 facts have gaps, many of about 12%, and 92% for the time since a first or last STD diagnosis |
| **Licence** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

### Two-branch ML design

This system deliberately implements **both** supervised and unsupervised ML,
mirroring the design of a real risk-based screening programme:

| Branch | Method | Question answered |
|---|---|---|
| **Supervised** | XGBoost | What is THIS patient's chance of a positive biopsy? |
| **Unsupervised** | K-means | Which risk stratum does this patient belong to in the POPULATION? |
| **Combined** | Integration logic | What is the recommended screening interval? |

The two outputs are fused in the `/screening-recommendation` endpoint to produce
a policy-level output: routine recall (3 years), early recall (12 months), or
immediate colposcopy referral.

### What 43 days of running showed

The first version of the service ran in Docker on one server. Each morning it took in 15 more rows of the dataset, as if a
clinic had sent them. (The corrected version replaced it on 28 December 2026 and started again from day 1.) We read the old log from 16 November to 28 December 2026.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/service-dark.svg">
  <img src="assets/service-light.svg" width="100%" alt="Two charts over 43 days. a, the reported AUC rises from 0.51 to 0.85 after patients begin to repeat on day 19; with each patient counted once it is 0.60, interval 0.52 to 0.67. b, drift alarms on 4 of 34 days before the reference passes 1,000 rows, and on 9 of 9 days after.">
</picture>

**The score that was too good.** The dataset has 858 patients. On day 19 the stream ran out and started again, so the same
patients came back. From then on, one patient could be in the training part and in the test part at the same time. The
model recognised them, and the reported score climbed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/leakage-dark.svg">
  <img src="assets/leakage-light.svg" width="100%" alt="Two ways to split the same 1,221 rows into five folds. a, rows dealt one by one: copies of a patient are in the training part and the test part, AUC 0.85. b, all copies of a patient kept together: every tested patient is new, AUC 0.64.">
</picture>

| How the model is tested | AUC | 95% interval |
|---|---|---|
| As the old service did it, on 1,221 rows with repeats | 0.85 | |
| The same rows, but each patient's copies kept together | 0.64 | |
| **Each of the 858 patients once** (5-fold, 10 repeats) | **0.60** | 0.52 to 0.67 |
| Trained on the first 600, tested on the 258 who came later | 0.63 | 0.49 to 0.76 |

**What the honest score means.** We looked closer, always at patients the model had not seen:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/evaluation-dark.svg">
  <img src="assets/evaluation-light.svg" width="100%" alt="Four charts. a, ROC curve, AUC 0.60, interval 0.52 to 0.67. b, precision-recall curve, average precision 0.13 against 0.064 by chance. c, calibration: in the highest fifth the mean score is 0.50 but 11 percent had a positive biopsy. d, AUC of random forest 0.65, XGBoost 0.60, logistic regression 0.59, and XGBoost on the 258 later patients 0.63.">
</picture>

What the XGBoost score alone would have advised:

| Advice | Patients | Positive biopsies among them |
|---|---|---|
| Routine, 3 years | 637 | 33 (5.2%) |
| Early, 12 months | 183 | 15 (8.2%) |
| Refer now | 38 | 7 (18.4%) |

The order is right: the more urgent the advice, the more positive biopsies. But the separation is far too weak.

> [!CAUTION]
> **33 of the 55 patients with a positive biopsy would have been told to come back in three years.** That is why this is a
> working pipeline, not a working screening test.

**The alarm that never stopped.** Up to 1,000 reference rows, Evidently uses one kind of statistical test; above that,
another. The second kind is not suited to batches of 15. We gave it patients who had not changed at all: 0 false alarms in 40
with 1,000 reference rows, 40 in 40 with 1,001. So the daily retraining from 20 December on was a reaction to the tool, not to the patients.

**The groups say something, but little.** With all 858 patients in, K-means formed two groups. A positive biopsy was found in 14.1% of the
smaller group (78 patients) and in 5.6% of the larger one (780).

**After the fixes.** We replayed the whole stream with the corrected code. It stopped after the last patient, on day 18, and raised
no alarm. One consequence is worth knowing: without an alarm XGBoost is not retrained, so on this demo data the service keeps the model from the first
600 patients. A better model needs better data, above all a current HPV test result, which this dataset does not hold.

> [!TIP]
> Check it yourself: `python scripts/evaluate.py` takes about a minute. Numbers: [`evaluation.json`](docs/results/evaluation.json)
> (curves and model comparison: `python scripts/figure_data.py`, [`figures.json`](docs/results/figures.json))
> and, day by day, [`service_history.csv`](docs/results/service_history.csv) (before) and
> [`replay_after_fixes.csv`](docs/results/replay_after_fixes.csv) (after).

### What this system demonstrates

| Concern | Implementation |
|---|---|
| Supervised individual risk | XGBoost + SHAP attributions |
| Unsupervised population stratification | K-means with silhouette-optimised k |
| Screening interval recommendation | Integration of both ML branches |
| Realistic data simulation | Daily batch release from a held-out stream set |
| Auditability | SQLite raw-data store with ingestion provenance |
| Reproducibility | Pinned requirements, Docker, versioned CSVs |
| Monitoring | Evidently AI drift reports per batch |
| Explainability | SHAP feature attributions on every prediction |
| Operability | Health check, metrics endpoint, manual pipeline trigger |

---

## 2. Architecture

**The parts**, with the file that does each job:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/system-dark.svg">
  <img src="assets/system-light.svg" width="100%" alt="One Docker container with four layers. Data: receive, store, clean, build features. Monitoring: compare the newest 105 patients with the reference, and decide. Learning: K-means is fitted every day; XGBoost is trained and tested only after an alarm; both are saved. Serving: load, explain with SHAP, combine, answer through FastAPI. Data, models, logs and reports are kept on the host.">
</picture>

**The two journeys** through these parts, one every day and one for each patient:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workflow-dark.svg">
  <img src="assets/workflow-light.svg" width="100%" alt="Two workflows. a, every day at 06:00 UTC: new rows, store, clean, features, compare the newest 105 patients with the reference. If more than 15% of the features changed, XGBoost is retrained; K-means is refitted every day; models and reports are saved. b, for one patient: XGBoost gives a chance and its reasons, K-means gives the group, and the more urgent of the two sets the recall.">
</picture>

---

## 3. Design Decisions

### 3.1 Daily batch cadence (not real-time)

In a cervical cancer screening programme, data does not arrive as a continuous
stream. Biopsy results require 2–5 days of lab processing before entry into a
clinical information system. Screening programmes process patients in cohort
batches (by clinic, by region, by referral date). A daily aggregation cadence
accurately reflects this data latency.

Real-time streaming would be appropriate for an on-device triage tool operating
during a colposcopy appointment. For a population-level risk model that learns
from completed screening episodes, daily batch is the right fit.

### 3.2 Two storage layers (SQLite + CSV)

| Layer | Store | Why |
|---|---|---|
| Raw ingested data | **SQLite** | Schema enforcement, atomic writes, queryable audit log, concurrent reads (WAL mode), zero extra infrastructure |
| Processed features | **CSV flat files** | Bulk sequential reads are faster than SQL; trivially versioned (one timestamped file per run); directly inspectable in pandas/Excel |

SQLite is used where we need auditability and structured queries.
CSV is used where we need bulk read throughput and human-inspectable artefacts.

### 3.3 Why XGBoost

- **Small dataset performance**: with ~600 training rows, gradient-boosted trees
  are usually a safer choice than neural networks. Deep models require far more data to
  avoid overfitting; XGBoost regularisation (L1/L2) handles it natively.
- **Class imbalance**: `scale_pos_weight` (ratio of negatives to positives)
  corrects the ~6% positive rate without oversampling or SMOTE, which can
  introduce artefacts on a small dataset.
- **Explainability**: Tree SHAP produces fast, exact feature attributions — a
  non-negotiable property for any tool that influences clinical decision-making.
- **Auditability**: the serialised model (`joblib`) is a single file that can
  be versioned, diffed, and loaded without a training framework.

> [!NOTE]
> **We tested this choice.** On the same folds, a random forest with fixed settings reached an AUC of 0.65 (0.57 to 0.73), XGBoost 0.60
> (0.52 to 0.67) and logistic regression 0.59 (0.50 to 0.67). The intervals overlap, so none is clearly best, and XGBoost has no
> advantage on this dataset. It stays because of its exact explanations; the limit is the data, not the algorithm.

### 3.4 Why both supervised AND unsupervised learning

A supervised model alone answers the wrong question for a screening programme.

Giving a clinician a probability score of 0.43 is not actionable. What a screening programme needs is a **policy decision**: recall this patient in 12 months, or 3 years, or refer immediately. That requires mapping individuals onto a discrete set of strata — which is precisely what unsupervised clustering produces.

The supervised and unsupervised branches answer fundamentally different questions:

| Branch | Question | Output |
|---|---|---|
| XGBoost (supervised) | What is this individual's chance of a positive biopsy? | 0.0 – 1.0 continuous score |
| K-means (unsupervised) | Which population risk group does this patient belong to? | low / moderate / high stratum |
| Combined | What should we do? | Screening interval + action |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decision-dark.svg">
  <img src="assets/decision-light.svg" width="100%" alt="a, a table of the rule: the more urgent of the K-means group and the XGBoost score sets the recall. b, a waterfall for one invented patient: eleven years of hormonal contraception adds 1.02, 6.5 pack-years 0.46, first intercourse at 17 0.40, and so on, up to a score of 0.93: refer now.">
</picture>

The two are deliberately kept separate in the codebase (`src/training/` vs `src/clustering/`) because they are fitted differently — the supervised model retrains only on drift, while the stratifier retrains on every cycle because the population distribution shifts as new patients accumulate, even when the latest batch does not show significant drift.

### 3.5 Why K-means for stratification

- **Scalability**: K-means runs in linear time with respect to dataset size. At national registry scale (millions of patients), hierarchical and density-based methods are computationally infeasible.
- **Interpretability**: Each cluster is defined by a centroid in feature space, which can be inspected by clinicians and epidemiologists. The mean feature values per stratum translate directly into clinical profile descriptions.
- **Assignability**: New patients are assigned to a stratum with a single distance computation. No retraining is needed.
- **Precedent**: K-means-based risk stratification is established in population health literature (e.g., ACG patient risk groups, Johns Hopkins ACG system).

k is selected automatically using silhouette score across k=2..5.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/explain-dark.svg">
  <img src="assets/explain-light.svg" width="100%" alt="a, the ten facts that move the XGBoost score most: age, years of hormonal contraception, age at first intercourse, pregnancies, sexual partners, pack-years, any earlier diagnosis, any STD, years of smoking, years with an IUD. b, silhouette 0.57 for two groups and about 0.34 for three to five. c, all 78 patients in the high-risk group had an STD, against 0.1 percent of the other 780; positive biopsies 14.1 against 5.6 percent.">
</picture>

**What K-means really found.** Nobody told it what to look for, and it split the patients by one thing: whether they had ever had a sexually
transmitted disease. All 78 patients in the high-risk group had, and only 1 of the other 780. So a single question would give almost the same groups.

> [!NOTE]
> On all 43 days the data chose **two** groups, low and high. So a 12-month recall comes only from the XGBoost score, not from K-means.

### 3.6 In-process scheduler (APScheduler)

APScheduler runs inside the same Python process as the FastAPI server —
no separate worker, no message broker. This is the correct choice for a
single-node system. If the pipeline were to grow (multi-step DAGs, SLAs,
distributed execution), the natural replacement is Apache Airflow or Prefect,
with the same `run_pipeline_cycle()` function becoming an Airflow task.

---

## 4. Quick Start

### Option A — Docker (recommended, zero setup)

```bash
# 1. Clone the repository
git clone https://github.com/hash123shaikh/cervical-cancer-ml-pipeline.git
cd cervical-cancer-ml-pipeline

# 2. Create the settings file (first time only)
cp .env.example .env

# 3. Start everything
docker compose up
```

> **Linux users**: if you get a Docker socket error, use `sudo docker compose up`
> on first run. To avoid sudo permanently: `sudo usermod -aG docker $USER`
> then log out and back in.

**What happens automatically on first run:**
- Docker builds the image and installs all 16 pinned dependencies
- Downloads the UCI Cervical Cancer dataset (~100 KB)
- Trains XGBoost model with 5-fold cross-validation
- Fits K-means risk stratifier with silhouette-optimised k
- Starts FastAPI server with background daily scheduler

**Ready when you see:**
```
Uvicorn running on http://0.0.0.0:8000
Scheduler running — pipeline fires daily at 06:00 UTC
```

**Test it immediately (open a second terminal):**
```bash
# Individual prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 29, "smokes": 1, "stds_hpv": 1}'

# Full screening recommendation (both ML branches)
curl -X POST http://localhost:8000/screening-recommendation \
  -H "Content-Type: application/json" \
  -d '{"age": 29, "smokes": 1, "stds_hpv": 1}'

# Trigger a pipeline cycle manually
curl -X POST http://localhost:8000/pipeline/trigger

# Check drift status
curl http://localhost:8000/drift/status
```

**Stop:**
```bash
docker compose down
```

---

### Where it runs

| | |
|---|---|
| **Now** | one Docker container on one Linux server, inside a local network |
| **Address** | `http://localhost:8000` on that machine; not reachable from the internet |
| **Website** | [an interactive version](https://hash123shaikh.github.io/cervical-cancer-ml-pipeline/) on GitHub Pages; the same models run in the visitor's browser, without this server |
| **Restarts** | by itself after a crash or reboot (`restart: unless-stopped`) |
| **Health** | Docker calls `/health` every 30 seconds |
| **Kept between restarts** | `data/`, `models/`, `logs/` and `reports/`, in the project folder |

> [!WARNING]
> The service has no login, and port 8000 is open to the whole local network. To keep it to your own computer, write
> `"127.0.0.1:8000:8000"` under `ports` in `docker-compose.yml`. Do not put real patient data into it.

### Option B — Local Python (for development)

```bash
pip install -r requirements.txt
python scripts/initial_train.py
python src/serving/api.py
```

### Trigger a pipeline cycle manually

```bash
# Via script (no API needed)
make pipeline

# Via API (runs in background)
curl -X POST http://localhost:8000/pipeline/trigger
```

---

## 5. API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check — returns `{"status": "ok"}` |
| `GET` | `/metrics` | Current supervised model metrics (CV AUC, Train F1, etc.) |
| `GET` | `/stream/status` | Simulated stream progress |
| `GET` | `/drift/status` | Latest drift detection result |
| `GET` | `/drift/report` | Interactive Evidently HTML report |
| `GET` | `/strata/summary` | Population risk stratum distribution + policy per stratum |
| `POST` | `/predict` | Individual cancer risk prediction (supervised branch only) |
| `POST` | `/predict/batch` | Multi-patient batch prediction |
| `POST` | `/screening-recommendation` | **Full recommendation: both branches fused** |
| `POST` | `/pipeline/trigger` | Manually run one pipeline cycle |

Full interactive docs: **http://localhost:8000/docs** (Swagger UI)

### Prediction request / response

An invented patient, answered by a fresh installation (trained on the first 600 patients):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 50,
    "num_sexual_partners": 2,
    "first_sexual_intercourse": 17,
    "num_of_pregnancies": 3,
    "smokes": 1,
    "smokes_years": 13,
    "smokes_packs_year": 6.5,
    "hormonal_contraceptives": 1,
    "hormonal_contraceptives_years": 11,
    "stds_time_first_diagnosis": 4,
    "stds_time_last_diagnosis": 3
  }'
```

```json
{
  "prediction":  1,
  "probability": 0.9289,
  "risk_level":  "high",
  "top_features": [
    {"feature": "hormonal_contraceptives_years", "shap_value": 1.01541},
    {"feature": "smokes_packs_year",             "shap_value": 0.46439},
    {"feature": "first_sexual_intercourse",      "shap_value": 0.3959},
    {"feature": "num_of_pregnancies",            "shap_value": 0.30258},
    {"feature": "smokes_years",                  "shap_value": 0.28445}
  ]
}
```

> [!CAUTION]
> `probability` is a ranking score, not a true chance: the model gives extra weight to the rare positive cases, which pushes
> all values up. Send every fact you know: a fact left out is counted as 0, not as "unknown".

Risk tiers: `low` (< 30%) · `moderate` (30% to under 60%) · `high` (60% or more)

---

## 6. Data Drift Handling

### Detection

Each day the newest patients are compared against the reference distribution (the first 600 rows; after a
retraining, all rows held at that time) using **Evidently AI's DataDriftPreset**:

| | |
|---|---|
| **Who is compared** | the newest 105 patients, about a week (`DRIFT_WINDOW`); fewer in the first week |
| **Test** | Kolmogorov-Smirnov for every feature, whatever the size of the reference |
| **Strength** | no normality assumption, and few false alarms |
| **Weakness** | cautious for yes/no features: a small change in one of them can be missed |

### Decision rule

If **> 15% of feature columns** show drift → flag retraining.

15% is intentionally conservative. Cervical cancer screening data shifts slowly
(population demographics and screening guidelines evolve over years). With only
about 100 patients per check, a more aggressive threshold would generate noisy false alarms
from sampling variance rather than real distribution change.

### Response to detected drift

1. Full HTML report saved to `reports/drift_report.html`
2. Model retrained on all accumulated data in the same pipeline cycle
3. New reference statistics updated with the current distribution

### Acknowledged limitations

Found by running the service, now fixed, each with its own test in `tests/test_faults.py`:

| What went wrong | Effect | The fix |
|---|---|---|
| The demo stream started again after the last patient | the reported AUC was too high | the stream stops; identical rows always stay in the same fold |
| The drift test changed above 1,000 reference rows | an alarm and a retraining every day | one fixed test, on a week of patients instead of a day |
| The web service loaded XGBoost once and kept it | a retrained model was used only after a restart | the model is read again when its file changes |
| `drifted_columns` in `/drift/status` was always empty | no names of the changed features | the names are now listed |

Still true, by design:

- We monitor **covariate shift** (feature distributions), not **concept drift**
  (label distribution). A complete production system would additionally track:
  - Prediction calibration over time (reliability diagrams)
  - Positive-rate trends in confirmed labels once ground-truth is available
  - Rolling-window estimates (7-day / 150-row) for more stable drift signals

---

## 7. Running Tests

```bash
# All tests
make test

# Verbose
pytest tests/ -v

# Specific module
pytest tests/test_preprocessing.py -v
```

Tests cover:
- `test_ingestion.py` — DB init idempotency, ingest/retrieve, empty batch, history
- `test_preprocessing.py` — `"?"` replacement, NaN-free output, stats reuse, age_group validity
- `test_clustering.py` — group summary, valid strata, recall months per stratum
- `test_faults.py` — one test for each fault found by running the service
- `test_web.py` — the website gives the same scores, reasons and advice as Python, for all 858 patients and 1,000 invented ones, and shows the dataset as published
- `test_api.py` — health check, validation errors, batch predict count; model-dependent tests auto-skip if no model

> [!NOTE]
> Without a trained model, 33 tests pass and 4 are skipped; with one, and Node.js for the website test, all 37 run. Tests of the database and the models write only to temporary folders.

---

## 8. Code Structure

### Organising principle: one concern, one module

Each directory under `src/` maps to exactly one pipeline concern. No module reaches into another module's responsibility. This makes the system easy to reason about, test in isolation, and replace incrementally — for example, swapping the SQLite ingestor for a PostgreSQL one requires changing only `src/ingestion/ingestor.py`, not touching preprocessing or training.

```
src/
├── ingestion/    ← How data enters the system (source-agnostic interface)
├── preprocessing/← How raw data is cleaned (stateful: saves imputation stats)
├── features/     ← How domain knowledge is encoded (pure transformation)
├── training/     ← How models are fitted and saved (input: DataFrame, output: artefacts)
├── clustering/   ← How patients are grouped into risk strata (K-means)
├── inference/    ← How predictions are generated (lazy loads model, stateless per call)
├── drift/        ← How distribution shift is detected (reads reference, writes reports)
├── serving/      ← How predictions are exposed (HTTP layer only, no business logic)
└── pipeline/     ← How stages are orchestrated (calls the above in sequence)
```

### Why `scripts/` is separate from `src/`

`src/` contains importable library code — functions and classes with no side effects at import time. `scripts/` contains executable entry points that *do* things when run: download files, run training, trigger pipelines. This separation means the full library is safely importable in tests without triggering any I/O.

### Why `config.py` is at the root

All paths, constants, and environment variable overrides live in one file at the root. Any module that needs a path imports it from `config` — nothing hard-codes paths inline. This means the entire system can be relocated or containerised by changing one file.

### Logging strategy

Every module uses Python's standard `logging` library (not `print`). The scheduler writes structured JSONL to `logs/pipeline_runs.jsonl` — one JSON object per run — which means run history is machine-queryable, not just human-readable. Operational messages use clear visual markers (`✓`, `⚠`, `✗`) so log tailing during a live run is immediately scannable.

---

## 9. Project Structure

```
cervical-cancer-ml/
├── config.py                      # All paths, constants, env overrides
├── requirements.txt               # Pinned dependencies
├── Dockerfile
├── docker-compose.yml
├── entrypoint.sh                  # Bootstrap on first run, then start API
├── Makefile
├── LICENSE, CITATION.cff         # MIT licence; how to cite
├── CHANGELOG.md                  # What changed in each version
│
├── src/
│   ├── ingestion/
│   │   ├── data_generator.py      # Simulates daily batch stream
│   │   └── ingestor.py            # SQLite write/read layer
│   ├── preprocessing/
│   │   └── preprocessor.py        # NaN impute, outlier clip, CSV save
│   ├── features/
│   │   └── feature_engineer.py    # Derived features (stds_total, age_group, …)
│   ├── training/
│   │   └── trainer.py             # XGBoost, 5-fold CV, SHAP, artefact save
│   ├── clustering/
│   │   └── risk_stratifier.py     # K-means groups and their recall policy
│   ├── inference/
│   │   └── predictor.py           # Lazy model load, SHAP top-5 per prediction
│   ├── drift/
│   │   └── drift_detector.py      # Evidently AI drift reports
│   ├── serving/
│   │   └── api.py                 # FastAPI — prediction + monitoring endpoints
│   └── pipeline/
│       └── scheduler.py           # APScheduler daily cycle + manual trigger
│
├── scripts/
│   ├── download_data.py           # One-time UCI dataset download
│   ├── initial_train.py           # Bootstrap: ingest reference → train → save
│   ├── run_pipeline.py            # Manual pipeline trigger
│   ├── evaluate.py                # Checks the reported score and the drift alarm
│   ├── figure_data.py             # Curves, model comparison and group profiles
│   ├── draw_figures.py            # Draws the pictures of this page
│   └── export_web.py              # Writes the models and the history for the website
│
├── tests/
│   ├── test_ingestion.py
│   ├── test_preprocessing.py
│   ├── test_clustering.py
│   ├── test_faults.py
│   ├── test_web.py
│   └── test_api.py
│
├── web/                           # The website: page, model in JavaScript, exported numbers
├── docs/results/                  # evaluation.json, figures.json, service_history.csv, replay_after_fixes.csv
├── assets/                        # Pictures, and the credits of the drawings
│
├── data/
│   ├── raw/                       # SQLite DB + raw CSV + stream state JSON
│   └── processed/                 # Timestamped feature CSVs + latest pointers
│
├── models/                        # xgboost_model.joblib, feature_names.json,
│                                  # metrics.json, preprocessing_stats.json,
│                                  # reference_stats.parquet
├── reports/                       # drift_report.html, drift_status.json
└── logs/                          # pipeline.log, pipeline_runs.jsonl
```

### Screening recommendation request / response

The same invented patient, now with both models:

```bash
curl -X POST http://localhost:8000/screening-recommendation \
  -H "Content-Type: application/json" \
  -d '{"age": 50, "num_sexual_partners": 2, "first_sexual_intercourse": 17, "num_of_pregnancies": 3,
       "smokes": 1, "smokes_years": 13, "smokes_packs_year": 6.5,
       "hormonal_contraceptives": 1, "hormonal_contraceptives_years": 11,
       "stds_time_first_diagnosis": 4, "stds_time_last_diagnosis": 3}'
```

```json
{
  "individual_risk": {
    "prediction":   1,
    "probability":  0.9289,
    "risk_level":   "high",
    "top_features": [
      {"feature": "hormonal_contraceptives_years", "shap_value": 1.01541},
      {"feature": "smokes_packs_year",             "shap_value": 0.46439},
      {"feature": "first_sexual_intercourse",      "shap_value": 0.3959},
      {"feature": "num_of_pregnancies",            "shap_value": 0.30258},
      {"feature": "smokes_years",                  "shap_value": 0.28445}
    ]
  },
  "population_stratum": {
    "stratum":       "low",
    "recall_months": 36,
    "action":        "routine_recall",
    "label":         "Routine 3-year recall"
  },
  "recommendation": {
    "recall_months":   0,
    "action":          "colposcopy_referral",
    "label":           "Immediate colposcopy referral",
    "final_stratum":   "high",
    "escalated":       true
  },
  "disclaimer": "Research prototype. All clinical decisions must be made by a qualified clinician."
}
```

The `escalated: true` flag shows the integration logic at work: the group of this patient has a low risk, but the individual score is high, so the recommendation moves to the more urgent tier.

---

## 10. Extension: National Registry Scale

This section documents how the pipeline could grow to a national screening registry, for example Sweden's national quality registry for cervical cancer prevention, with HPV genotyping, longitudinal screening history, and population-scale data. None of it is built yet.

A first step on open data could be **TCGA-CESC**. It asks another question (survival after a diagnosis, not screening), but it would test how much of the pipeline can be reused:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/extension-dark.svg">
  <img src="assets/extension-light.svg" width="100%" alt="Ten planned steps. New: get records, clinical table, define the outcome, choose features. Needs changes: features. As it is today: store, clean, model, drift check, web service.">
</picture>

### Data layer changes

| Current (demo) | National registry |
|---|---|
| UCI CSV, 858 patients | Sweden NKCK registry, millions of patients |
| Single snapshot per patient | Longitudinal records — multiple screening episodes per patient |
| Biopsy as target | HPV genotype progression, CIN grade, cancer incidence |
| Daily batch of 15 rows | Real-time feeds from regional laboratories |

The `src/ingestion/` module is the only layer that changes. All downstream modules (preprocessing, feature engineering, training, clustering, serving) operate on DataFrames and are completely data-source-agnostic.

### Feature layer changes

The feature engineering module would gain:

- **Longitudinal features**: time since last screening, number of previous HPV-positive results, HPV genotype sequence (HPV16/18 vs other high-risk vs low-risk)
- **Screening history features**: previous abnormal cytology, previous colposcopy, previous treatment (LEEP/cone biopsy)
- **Registry linkage features**: age at first sexual intercourse (from social registry), parity, socioeconomic indicators

### Imaging fusion extension

With access to Cervix-RT (TCIA) or similar datasets containing CT scans and expert GTV contours, the pipeline would add a third branch:

```
CT + RTSTRUCT (DICOM)
      │
  pydicom / SimpleITK
      │
  Mask extraction from RTSTRUCT
      │
  PyRadiomics feature extraction
  (shape, first-order, texture)
      │
  Feature selection (GA / filter)
      │
  Fusion with clinical tabular features
      ↓
  XGBoost (multimodal input)
```

This extension is not implemented here because the freely accessible TCGA-CESC imaging dataset (54 MRI scans) lacks GTV contour annotations, which are a prerequisite for scientifically valid radiomic feature extraction. PyRadiomics on whole-volume MRI without a tumour mask produces features that describe the entire pelvic anatomy rather than the tumour — an approach that would be scientifically indefensible in a clinical context.

### Scale infrastructure changes

At national registry scale, two components would be replaced:

| Current | Production |
|---|---|
| APScheduler (in-process) | Apache Airflow or Prefect (DAG-based, distributed) |
| SQLite (single-node) | PostgreSQL or BigQuery (concurrent writes, query scale) |
| Single Docker container | Kubernetes cluster with auto-scaling |

The `run_pipeline_cycle()` function in `src/pipeline/scheduler.py` is already structured as a self-contained unit that maps cleanly to an Airflow DAG task — this was a deliberate design choice.

---

## References

Fernandes, K., Cardoso, J. S., & Fernandes, J. (2017). *Transfer learning with
partial observability applied to cervical cancer screening.* In Iberian Conference
on Pattern Recognition and Image Analysis. Springer, Cham.

Fernandes, K., Cardoso, J., & Fernandes, J. (2017). *Cervical Cancer (Risk Factors)* [Dataset]. UCI Machine
Learning Repository. <https://doi.org/10.24432/C5Z310>. Licence: CC BY 4.0.

**Cite this project**: use "Cite this repository" on the GitHub page, or [`CITATION.cff`](CITATION.cff). What changed in each version: [`CHANGELOG.md`](CHANGELOG.md).

**Licence**: the code is free to use under the [MIT licence](LICENSE); please keep the author's name. The dataset and the visit drawing are
CC BY 4.0, the website's font is under the SIL Open Font License ([credits](assets/drawings/README.md)).

---

**Clinical disclaimer**: This system is a research prototype for risk stratification.
It is not a validated medical device. All clinical decisions must be made by a
qualified healthcare professional.
