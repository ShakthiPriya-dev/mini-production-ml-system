"""Train baseline and production model; tune threshold on validation only."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.data_pipeline import load_data, split_data

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


def make_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)])
    model = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1)
    return Pipeline([("preprocessor", prep), ("model", model)])


def choose_threshold(y_true, probabilities):
    # Optimize macro-F1 on validation set; test set remains untouched.
    candidates = np.linspace(0.10, 0.90, 81)
    scores = [f1_score(y_true, probabilities >= t, average="macro", zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def metrics(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "precision_churn": float(precision_score(y_true, pred, zero_division=0)),
        "recall_churn": float(recall_score(y_true, pred, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y_true, pred, target_names=["No churn", "Churn"], output_dict=True, zero_division=0),
    }


def main():
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test, *_ = split_data(df)

    baseline = DummyClassifier(strategy="prior")
    baseline.fit(X_train, y_train)
    baseline_probs = baseline.predict_proba(X_val)[:, 1]

    pipeline = make_pipeline(X_train)
    pipeline.fit(X_train, y_train)  # All learned preprocessing is fit on training data only.
    val_probs = pipeline.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_probs)
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    results = {
        "dataset": "IBM Telco Customer Churn",
        "rows_after_cleaning": int(len(df)),
        "target_prevalence": float(df["Churn"].mean()),
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "baseline_validation_pr_auc": float(average_precision_score(y_val, baseline_probs)),
        "selected_threshold_from_validation": threshold,
        "test_metrics": metrics(y_test, test_probs, threshold),
        "test_default_threshold_0_5": metrics(y_test, test_probs, 0.5),
    }
    joblib.dump(pipeline, ARTIFACT_DIR / "churn_pipeline.joblib")
    joblib.dump(baseline, ARTIFACT_DIR / "baseline.joblib")
    with open(ARTIFACT_DIR / "metadata.json", "w") as f:
        json.dump({"threshold": threshold, "feature_columns": X_train.columns.tolist(),
                   "target": "Churn", "fallback_probability": float(y_train.mean()),
                   "model": "RandomForestClassifier(class_weight='balanced')"}, f, indent=2)
    # Store training feature distributions for subsequent PSI monitoring.
    reference = {}
    for col in X_train.columns:
        s = X_train[col]
        if pd.api.types.is_numeric_dtype(s):
            vals = pd.to_numeric(s, errors="coerce").dropna()
            edges = np.unique(vals.quantile(np.linspace(0, 1, 11)).to_numpy(dtype=float))
            if len(edges) >= 2:
                edges[0] -= 1e-9
                edges[-1] += 1e-9
                counts, _ = np.histogram(vals, bins=edges)
                reference[col] = {"type": "numeric", "bin_edges": edges.tolist(), "counts": counts.tolist()}
            else:
                reference[col] = {"type": "numeric", "bin_edges": [], "counts": []}
        else:
            reference[col] = {"type": "categorical", "counts": s.fillna("__MISSING__").astype(str).value_counts(normalize=True).to_dict()}
    with open(ARTIFACT_DIR / "drift_reference.json", "w") as f:
        json.dump(reference, f, indent=2)
    with open(ARTIFACT_DIR / "evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print("\nSaved model and monitoring artifacts in ./artifacts")

if __name__ == "__main__":
    main()
