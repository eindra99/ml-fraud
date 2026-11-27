"""Feature engineering + preprocessing, shared by training and serving."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ["log_amount", "hour", "distance_from_home_km", "txn_count_24h",
           "customer_age", "account_age_days"]
BINARY = ["is_foreign", "card_present", "is_night"]
CATEGORICAL = ["merchant_category"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering shared by training and serving."""
    df = df.copy()
    df["log_amount"] = np.log1p(df["amount"])
    df["is_night"] = df["hour"].between(0, 5).astype(int)
    return df


def build_preprocessor() -> Pipeline:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", categorical_pipe, CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("columns", columns),
    ])
