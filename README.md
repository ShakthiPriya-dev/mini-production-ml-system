# Mini Production ML System: Telecom Customer Churn

BITS Pilani WILP – ML Model Engineering assignment. This repository implements a reproducible churn-classification workflow, a REST inference API, batch scoring, empirical latency profiling and feature-drift checks.

## 1. Problem formulation
Predict whether a customer of a fictional telecom provider will churn (`Churn=Yes`). The model consumes the 19 customer attributes in the IBM Telco Customer Churn sample and returns a churn probability plus a threshold-based decision. Intended use: retention-team prioritisation, not automatic customer treatment. Serving supports online REST requests and offline CSV batch scoring.

**Dataset:** IBM Telco Customer Churn sample, 7,043 records. The loader downloads it automatically from IBM's public GitHub mirror. Source: https://github.com/IBM/telco-customer-churn-on-icp4d (CSV under `data/`). The dataset is a cross-sectional snapshot, not a sequence of dated snapshots; therefore a stratified random split is appropriate and no temporal generalisation claim is made.

## 2. Setup and training
Use Python 3.10–3.12.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
```

The first training run downloads the CSV to `data/raw/`. Training creates `artifacts/churn_pipeline.joblib`, `baseline.joblib`, `metadata.json`, `evaluation.json`, and `drift_reference.json`. Do not edit the split or tune the threshold against the test set.

## 3. Run online API
```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs. Health check:
```bash
curl http://127.0.0.1:8000/health
```
Prediction example (Windows PowerShell can use `curl.exe` or the Swagger UI):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":85.5,"TotalCharges":1026.0}'
```
Pydantic rejects missing required fields, invalid numeric ranges and unknown fields with HTTP 422. If scoring itself fails, the service returns the training churn prior as a clearly flagged fallback (`fallback_used=true`); this is a reliability fallback, not a substitute for investigation.

## 4. Batch scoring
Input CSV must contain the 19 model features; `customerID` is optional and preserved as the output record ID. Example:
```bash
python -m serving.predict_batch --input data/sample_customers.csv --output outputs/predictions.csv
```

## 5. Benchmark and drift monitoring
Start the API, then in another terminal:
```bash
python -m serving.benchmark --requests 300
```
The script performs 10 warm-up calls and reports empirical p50/p95/p99 HTTP request latency. Results depend on hardware, OS, network stack and load; record the actual output in the report rather than inventing values.

For batch feature drift:
```bash
python -m serving.monitor_drift --input data/new_customers.csv
```
PSI is reported per feature. Operational starting points: PSI > 0.20 triggers investigation; PSI > 0.25 triggers a material-drift alert and review. These are proposed thresholds, not universal laws. Review data quality and label performance before retraining.

## 6. Tests
After training artifacts exist:
```bash
pytest -q
```
Tests cover health, valid inference and malformed-payload rejection.

## 7. Engineering choices and limitations
- 70/15/15 stratified train/validation/test split. Validation is used for threshold selection; test is held out for final evaluation.
- Numeric median imputation and standardisation; categorical most-frequent imputation and one-hot encoding with `handle_unknown='ignore'`. The complete preprocessing pipeline is fitted only on training data and serialized with the estimator.
- Baseline is a prior-probability `DummyClassifier`; production estimator is a class-weighted Random Forest. Class weighting avoids naive synthetic oversampling.
- Report PR-AUC as the primary ranking metric because the positive class is the minority; also report ROC-AUC, macro-F1, churn precision/recall and confusion matrix.
- PSI is a univariate monitoring signal; add label-based performance monitoring when delayed outcomes become available. Log latency, status/error rate, prediction volume and fallback rate. Alert on repeated errors, p95 latency SLO breach, PSI threshold breach, or sustained deterioration in PR-AUC/recall after labels arrive.
- The provided dataset is educational/sample data. Results do not establish causal retention effects or production readiness on a live telecom population.

## Repository structure
```text
mini-production-ml-system/
├── README.md
├── requirements.txt
├── data/raw/                  # downloaded data (not committed)
├── artifacts/                 # serialized model and monitoring references
├── src/data_pipeline.py
├── src/train.py
├── serving/app.py
├── serving/schemas.py
├── serving/predict_batch.py
├── serving/benchmark.py
├── serving/monitor_drift.py
└── tests/test_api.py
```
