# Customer Churn — Champion vs Challenger

A FastAPI service that predicts customer churn and, at the same time,
runs a live A/B test between two models: a **champion** (the model
currently in production) and a **challenger** (a candidate that
might replace it). Every prediction request is randomly routed to
one of the two models, the result is logged to MySQL, and later the
real outcome ("did the customer actually churn?") is attached to
that same request. Once enough traffic has gone through both
models, you can compare their real-world accuracy and promote the
challenger if it wins.

This mirrors how champion/challenger testing is done in production
ML systems: instead of retraining a model and swapping it in blind,
you run the new model alongside the old one on live traffic and only
promote it once it's proven itself.

---

## Table of contents

- [How it works, end to end](#how-it-works-end-to-end)
- [Project structure](#project-structure)
- [Dataset](#dataset)
- [Setup](#setup)
- [Training the models](#training-the-models)
- [Running the API](#running-the-api)
- [API reference](#api-reference)
- [Traffic split](#traffic-split)
- [Running a full experiment](#running-a-full-experiment)
- [Comparing champion vs challenger](#comparing-champion-vs-challenger)
- [Promoting the challenger](#promoting-the-challenger)
- [Database](#database)
- [Module-by-module notes](#module-by-module-notes)
- [Known rough edges](#known-rough-edges)
- [Extending the project](#extending-the-project)

---

## How it works, end to end

1. A client sends customer data to `POST /predict`.
2. `app/core/router.py` flips a weighted coin (`choose_model()`) and
   decides whether this request goes to the **champion** or the
   **challenger**.
3. `app/services/predictor.py` loads both models once at startup,
   renames the incoming fields to match the training data's column
   names, and runs `.predict()` / `.predict_proba()` on whichever
   model was chosen.
4. `app/main.py` generates a `request_id` (a UUID) and a timestamp,
   then calls `app/services/logger.py` to write a row into the
   MySQL `predictions` table: which model was used, what it
   predicted, and the predicted probability. `actual` and `correct`
   are left `NULL` for now, because we don't know the real outcome
   yet.
5. The API responds with the prediction, probability, which model
   was used, and the `request_id`.
6. Later — once the real outcome is known — the client calls
   `POST /feedback` with that `request_id` and the actual label
   (0 or 1). `add_feedback()` looks up the original prediction,
   works out whether it was correct, and updates the row.
7. `test_experiment.py` automates steps 1–6 over 1000 sampled rows
   from the dataset (it already knows the "actual" answer, so it can
   call `/predict` then immediately call `/feedback`), and saves
   everything to `experiment_results.csv`.
8. `analyze_results.py` reads that CSV, splits it into champion rows
   and challenger rows, computes accuracy/precision/recall/F1 for
   each, and prints a verdict.
9. If the challenger won, `promote_model.py` backs up the current
   champion and copies the challenger's `.pkl` file over it. The
   next time the app starts, the (former) challenger is served as
   the champion.

```
client
  │
  ▼
POST /predict  ──►  choose_model()  ──►  predict()  ──►  log_prediction()
  │                    (router.py)      (predictor.py)     (logger.py → MySQL)
  ▼
response { request_id, prediction, probability, model_used, ... }

... later, once the real outcome is known ...

POST /feedback { request_id, actual } ──► add_feedback() ──► MySQL updated

... after enough traffic ...

analyze_results.py  ──►  reads MySQL-derived CSV  ──►  champion vs challenger report
promote_model.py    ──►  copies challenger.pkl over champion.pkl
```

---

## Project structure

```
champion_challenger_churn/
├── app/
│   ├── main.py                  # FastAPI app — defines /, /health, /predict, /feedback
│   ├── core/
│   │   ├── config.py            # currently empty — placeholder for shared settings
│   │   ├── router.py            # choose_model(): the champion/challenger coin flip
│   │   └── schema.py            # pydantic request/response models
│   ├── services/
│   │   ├── predictor.py         # loads both .pkl models, runs inference
│   │   ├── logger.py            # MySQL connection, table creation, logging, feedback
│   │   └── evaluator.py         # currently empty — placeholder for in-app evaluation
│   ├── models/
│   │   ├── champion_model.pkl   # current production model bundle
│   │   ├── challenger_model.pkl # candidate model bundle being tested
│   │   └── champion_backup.pkl  # backup created automatically by promote_model.py
│   └── logs/
│       └── predictions.db       # legacy SQLite log from before the MySQL migration
├── backup/
│   └── predictions_old.db       # older SQLite backup
├── training/
│   ├── train_champion.py        # trains a Logistic Regression model
│   └── train_challenger.py      # trains a Random Forest model
├── data/
│   └── customer_churn_dataset-training-master.csv
├── promote_model.py              # copies challenger_model.pkl → champion_model.pkl
├── analyze_results.py            # compares champion vs challenger on logged results
├── migrate_sqlite_to_mysql.py    # one-off: copies rows from predictions.db into MySQL
├── test_traffic.py               # fires 100 requests, checks the traffic split
├── test_experiment.py            # runs ~1000 dataset rows through /predict + /feedback
├── experiment_results.csv        # output of test_experiment.py
├── model_comparison.csv          # output of analyze_results.py
└── requirements.txt
```

---

## Dataset

`data/customer_churn_dataset-training-master.csv` has one row per
customer:

| Column | Type | Notes |
|---|---|---|
| `CustomerID` | int | dropped before training — it's just an identifier |
| `Age` | numeric | |
| `Gender` | categorical | e.g. `Male` / `Female` |
| `Tenure` | numeric | months as a customer |
| `Usage Frequency` | numeric | |
| `Support Calls` | numeric | |
| `Payment Delay` | numeric | |
| `Subscription Type` | categorical | e.g. `Basic` / `Standard` / `Premium` |
| `Contract Length` | categorical | e.g. `Monthly` / `Annual` |
| `Total Spend` | numeric | |
| `Last Interaction` | numeric | days since last interaction |
| `Churn` | 0 / 1 | **target** — 1 means the customer churned |

Note the space-separated column names in the CSV (`Usage Frequency`,
`Support Calls`, etc.) versus the underscore-separated field names
the API expects (`Usage_Frequency`, `Support_Calls`, etc.) — see
[Module-by-module notes → predictor.py](#apppservicespredictorpy)
for how that mapping happens.

---

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` pulls in: `pandas`, `numpy`, `scikit-learn`,
`fastapi`, `uvicorn`, `joblib`, `requests`, `openpyxl`,
`mysql-connector-python`.

You also need a running **MySQL server** with:

- a database named `champion_challenger_churn`
- a user that can create tables and read/write in that database

The credentials are hardcoded in `app/services/logger.py`:

```python
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "csv_data",
    "password": "data@123",
    "database": "champion_challenger_churn"
}
```

Change these to match your own MySQL setup before running the app.
The `predictions` table is created automatically the first time the
app starts (`init_db()` runs on import of `app/main.py`), so you
don't need to create it by hand.

---

## Training the models

Both training scripts are interactive: they ask for the dataset
path and the target column, then train, evaluate, and save a model
bundle to `app/models/`.

```bash
python training/train_champion.py
# Enter dataset path: data/customer_churn_dataset-training-master.csv
# Enter target column: Churn
```

```bash
python training/train_challenger.py
# same two inputs as above
```

**What each script does under the hood:**

1. Loads the CSV, drops exact duplicate rows, and drops the target
   column's missing rows (`dropna(subset=[target])`).
2. Drops any column whose name is `customerid` or ends in `id`
   (case-insensitive) — so `CustomerID` is removed automatically.
3. Splits remaining columns into numeric (`num_cols`) and
   categorical (`cat_cols`) automatically by dtype.
4. Builds a `ColumnTransformer`:
   - numeric columns → median imputation (+ `StandardScaler`, champion only)
   - categorical columns → most-frequent imputation + one-hot encoding
5. 80/20 train/test split, stratified on the target.
6. Runs `GridSearchCV` (5-fold, scored on accuracy) to tune
   hyperparameters.
7. Evaluates on the held-out 20% (accuracy, precision, recall).
8. Saves a dictionary ("bundle") with `joblib.dump()`, containing:
   `model` (the full fitted pipeline), `feature_columns`,
   `target_column`, `problem_type`, `model_name`,
   `best_parameters`, `cv_score`, `test_accuracy`,
   `test_precision`, `test_recall`, `dataset_name`.

| | Champion | Challenger |
|---|---|---|
| Algorithm | Logistic Regression | Random Forest |
| Numeric preprocessing | median impute + scale | median impute only |
| Categorical preprocessing | most-frequent impute + one-hot | most-frequent impute + one-hot |
| Tuned params | `C`, `solver` | `n_estimators`, `max_depth`, `min_samples_split` |
| Saved as | `app/models/champion_model.pkl` | `app/models/challenger_model.pkl` |

Because both scripts save to a fixed filename, re-running either one
overwrites the existing `.pkl` for that role. There's no versioning
built in — if you want to keep old models around, copy the `.pkl`
file elsewhere before retraining.

---

## Running the API

```bash
uvicorn app.main:app --reload --port 8001
```

`8001` is used throughout the helper scripts (`test_traffic.py`,
`test_experiment.py`), so it's worth sticking with that port unless
you update those scripts too.

On startup you'll see something like:

```
Loading models...
Champion: Logistic Regression
Challenger: Random Forest
```

That output comes from `app/services/predictor.py`, which loads
both `.pkl` bundles at **import time** — meaning both models are
loaded into memory once, when the app starts, not on every request.

---

## API reference

### `GET /`

Basic liveness message.

```json
{ "message": "Customer Churn API is running" }
```

### `GET /health`

```json
{ "status": "healthy" }
```

### `POST /predict`

**Request body** (`PredictionRequest`, all fields required):

```json
{
  "Age": 30,
  "Gender": "Male",
  "Tenure": 10,
  "Usage_Frequency": 20,
  "Support_Calls": 2,
  "Payment_Delay": 5,
  "Subscription_Type": "Basic",
  "Contract_Length": "Monthly",
  "Total_Spend": 1000,
  "Last_Interaction": 10
}
```

| Field | Type |
|---|---|
| `Age` | float |
| `Gender` | str |
| `Tenure` | float |
| `Usage_Frequency` | float |
| `Support_Calls` | float |
| `Payment_Delay` | float |
| `Subscription_Type` | str |
| `Contract_Length` | str |
| `Total_Spend` | float |
| `Last_Interaction` | float |

**Response** (`PredictionResponse`):

```json
{
  "request_id": "b3f1c2d4-...",
  "prediction": 0,
  "probability": 0.23,
  "model_used": "champion",
  "model_name": "Logistic Regression",
  "timestamp": "2026-08-30T12:00:00+00:00"
}
```

- `prediction` — `0` or `1` (`model.predict()`)
- `probability` — probability of class `1` (churn), from
  `model.predict_proba()[0][1]`
- `model_used` — `"champion"` or `"challenger"` (which one actually
  served this request)
- `model_name` — human-readable name from the model bundle
  (`"Logistic Regression"` or `"Random Forest"`)

What happens internally: `main.py` calls `choose_model()`, passes
the request body and the chosen model name into `predict()`, then
logs the result before responding. See
[predictor.py](#apppservicespredictorpy) for the field-name mapping.

### `POST /feedback`

**Request body** (`FeedbackRequest`):

```json
{ "request_id": "b3f1c2d4-...", "actual": 1 }
```

- `actual` must be `0` or `1` — anything else returns
  `400 Bad Request`.
- If `request_id` doesn't match a logged prediction, returns
  `404 Not Found`.

**Response:**

```json
{
  "message": "Feedback recorded",
  "request_id": "b3f1c2d4-...",
  "actual": 1
}
```

Internally, `add_feedback()` looks up the stored `prediction` for
that `request_id`, compares it to `actual`, and writes both `actual`
and a computed `correct` (0 or 1) back to the row.

---

## Traffic split

`app/core/router.py` controls what fraction of traffic goes to each
model:

```python
CHAMPION_TRAFFIC = 0.90

def choose_model():
    if random.random() < CHAMPION_TRAFFIC:
        return "champion"
    return "challenger"
```

With the default `0.90`, about 90% of requests go to the champion
and 10% to the challenger — a typical "small canary" split. Lower
`CHAMPION_TRAFFIC` to send more traffic to the challenger while
you're testing it.

`test_traffic.py` sends 100 identical requests to `/predict` and
prints how many landed on each model, as a quick sanity check that
the split roughly matches what you'd expect:

```bash
python test_traffic.py
```

Because the split is random per-request, exact 90/10 isn't
guaranteed on small sample sizes — this script is just a spot check,
not a precise measurement.

---

## Running a full experiment

`test_experiment.py` drives the whole champion/challenger loop using
real data:

1. Loads the dataset, drops duplicates and `CustomerID`.
2. Samples 1000 rows (`random_state=42`, so it's reproducible).
3. For each row: builds the API payload (renaming dataset columns to
   the API's underscore-separated field names, and filling missing
   values — `"Unknown"` for categorical fields, `0` for numeric
   ones), calls `POST /predict`, then immediately calls
   `POST /feedback` with the real `Churn` value.
4. Tracks successes/failures and how many requests each model
   received.
5. Saves every row's result to `experiment_results.csv`
   (`row, request_id, model_used, model_name, prediction, actual,
   correct`).

```bash
python test_experiment.py
```

Make sure the API is already running (`uvicorn app.main:app --port
8001`) before starting this — it's an HTTP client, not something
that starts the server itself.

---

## Comparing champion vs challenger

```bash
python analyze_results.py
```

This reads `experiment_results.csv`, splits it by `model_used`, and
for each model prints:

- request count, correct/incorrect counts
- accuracy, precision, recall, F1
- confusion matrix

Then it prints a final verdict — `CHAMPION WINS`, `CHALLENGER WINS`,
or `TIE` — based on which has the higher accuracy, and saves a
two-row summary to `model_comparison.csv`.

---

## Promoting the challenger

If the challenger performed better in `analyze_results.py`'s
verdict, promote it:

```bash
python promote_model.py
```

This:

1. Confirms `challenger_model.pkl` exists (raises if not).
2. If a champion already exists, copies it to
   `app/models/champion_backup.pkl` (so you can roll back).
3. Copies `challenger_model.pkl` over `champion_model.pkl`.

The challenger's file is **not removed** — after promotion,
`champion_model.pkl` and `challenger_model.pkl` are identical until
you train a new challenger. Restart the API afterward so
`predictor.py` reloads the new champion into memory.

---

## Database

The `predictions` table (created by `init_db()` in
`app/services/logger.py`):

| Column | Type | Notes |
|---|---|---|
| `request_id` | VARCHAR(100), PK | UUID generated per prediction |
| `model_used` | VARCHAR(20) | `"champion"` or `"challenger"` |
| `model_name` | VARCHAR(100) | e.g. `"Logistic Regression"` |
| `prediction` | INT | 0 or 1 |
| `probability` | DOUBLE | predicted probability of churn |
| `actual` | INT, nullable | filled in by `/feedback` |
| `correct` | INT, nullable | filled in by `/feedback` |
| `timestamp` | DATETIME | UTC, set when the prediction was logged |

`migrate_sqlite_to_mysql.py` is a one-off utility for projects that
started with the old SQLite log (`app/logs/predictions.db`) and want
to move that history into MySQL. It reads every row from SQLite and
does an `INSERT IGNORE` into MySQL (so re-running it is safe — it
won't duplicate rows already migrated). It's not part of the normal
request/response flow and doesn't need to be run unless you have
old SQLite data to bring over.

---

## Module-by-module notes

#### `app/main.py`
Defines the FastAPI app and all four routes. Calls `init_db()` once
at import time, so the `predictions` table exists before the first
request. Generates `request_id` and `timestamp` here (not inside
`predictor.py` or `logger.py`).

#### `app/core/router.py`
Single function, `choose_model()`. All routing logic lives here —
if you want a different strategy (e.g. sticky routing per customer,
epsilon-greedy, etc.), this is the only file you need to change.

#### `app/core/schema.py`
Three pydantic models: `PredictionRequest`, `PredictionResponse`,
`FeedbackRequest`. FastAPI uses these for request validation and
response serialization/docs (visible at `/docs`).

#### `app/core/config.py`
Currently empty. Reserved for shared configuration (e.g. moving the
hardcoded MySQL credentials and `CHAMPION_TRAFFIC` here) if the
project grows.

#### `app/services/predictor.py`
Loads both `.pkl` bundles at import time via `joblib.load()`. The
`predict()` function renames incoming field names (underscore style,
matching the API schema) to the original dataset column names (space
style, matching what the trained pipeline expects), e.g.
`Usage_Frequency` → `"Usage Frequency"`. This mapping is hardcoded —
if you retrain on a dataset with different column names, update this
function too.

#### `app/services/logger.py`
Owns the MySQL connection (`DB_CONFIG`, `get_connection()`),
`init_db()` (creates the table if missing), `log_prediction()`
(insert), and `add_feedback()` (lookup + update). Opens and closes a
new connection per call rather than using a connection pool — fine
for low traffic, but worth revisiting if this needs to scale.

#### `app/services/evaluator.py`
Currently empty. Reserved for in-app evaluation logic (currently
that work happens externally in `analyze_results.py` instead).

#### `training/train_champion.py` / `training/train_challenger.py`
See [Training the models](#training-the-models). Both are
standalone scripts (`input()` prompts), not importable modules —
run them directly.

#### `promote_model.py`, `analyze_results.py`, `test_traffic.py`, `test_experiment.py`, `migrate_sqlite_to_mysql.py`
Standalone operational scripts, run from the project root. None of
these are imported by the FastAPI app itself.

---

## Known rough edges

- **Hardcoded credentials.** MySQL host/user/password are hardcoded
  in `app/services/logger.py` and `migrate_sqlite_to_mysql.py`.
  Don't commit real credentials — move these to environment
  variables or `app/core/config.py` before deploying anywhere.
- **No model versioning.** Retraining overwrites `champion_model.pkl`
  / `challenger_model.pkl` directly. Only one backup
  (`champion_backup.pkl`) is kept, and only after running
  `promote_model.py`.
- **Field-name mapping is hardcoded.** `predictor.py` manually maps
  each underscore-style API field to its space-style dataset column
  name. If the training data's columns change, this mapping needs a
  matching update.
- **No authentication.** `/predict` and `/feedback` are open
  endpoints with no auth — fine for local experimentation, not for
  a public deployment.
- **`analyze_results.py` decides on accuracy alone.** The verdict
  (`CHAMPION WINS` / `CHALLENGER WINS`) only compares accuracy, even
  though precision/recall/F1 are also printed. For an imbalanced
  churn dataset, you may want to promote based on a different metric.
- **`app/core/config.py` and `app/services/evaluator.py` are empty**
  — placeholders for future work, not currently used anywhere.

---

## Extending the project

Some natural next steps if you want to build on this:

- Move `DB_CONFIG` and `CHAMPION_TRAFFIC` into environment variables
  or `app/core/config.py`, loaded via `pydantic-settings` or
  `python-dotenv`.
- Add authentication to `/predict` and `/feedback`.
- Use a connection pool in `logger.py` instead of opening/closing a
  new MySQL connection per request.
- Track more than two models at once (e.g. multiple challengers), or
  make the traffic split configurable per model instead of a single
  champion/challenger toggle.
- Automate promotion: have `analyze_results.py` call
  `promote_model.py` automatically once a statistical significance
  threshold is met, instead of promoting manually.