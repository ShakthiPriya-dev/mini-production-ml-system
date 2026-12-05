"""Data ingestion and leakage-safe splitting for the Telco churn project."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
TARGET = "Churn"
ID_COLUMN = "customerID"


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset from {DATA_URL}")
        df = pd.read_csv(DATA_URL)
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)
    required = {TARGET, ID_COLUMN, "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    # TotalCharges is delivered as text; blank strings become NaN and are imputed
    # inside the training-only preprocessing pipeline (not before the split).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    if df[TARGET].isna().any():
        raise ValueError("Unexpected target labels. Expected 'Yes' and 'No'.")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customerID values detected.")
    return df


def split_data(df: pd.DataFrame, random_state: int = 42):
    X = df.drop(columns=[TARGET, ID_COLUMN])
    y = df[TARGET].astype(int)
    ids = df[ID_COLUMN].astype(str)
    # 70% train, 15% validation, 15% test; stratification preserves class ratios.
    X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
        X, y, ids, test_size=0.30, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
        X_temp, y_temp, id_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, id_train, id_val, id_test
