"""Batch scoring CLI: python -m serving.predict_batch --input data/sample_customers.csv --output predictions.csv"""
import argparse
import json
import logging
import time
from pathlib import Path
import joblib
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model = joblib.load("artifacts/churn_pipeline.joblib")
    metadata = json.loads(Path("artifacts/metadata.json").read_text())
    df = pd.read_csv(args.input)
    ids = df["customerID"].astype(str) if "customerID" in df else pd.Series([f"record_{i}" for i in range(len(df))])
    X = df.drop(columns=[c for c in ["customerID", "Churn"] if c in df])
    start = time.perf_counter()
    probs = model.predict_proba(X)[:, 1]
    elapsed = time.perf_counter() - start
    out = pd.DataFrame({"record_id": ids, "churn_probability": probs,
                        "predicted_churn": probs >= metadata["threshold"]})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    logging.info("Scored %d records in %.4fs (%.2f records/sec); output=%s",
                 len(df), elapsed, len(df) / elapsed if elapsed else float("inf"), args.output)

if __name__ == "__main__":
    main()
