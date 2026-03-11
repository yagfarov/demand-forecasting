import pandas as pd
from .config import LAGS, ROLL_WINDOWS, FEATURES

def generate_features(df):

    df = df.sort_values(["id","date"]).copy()

    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    for lag in LAGS:
        df[f"lag_{lag}"] = df.groupby("id")["sales"].shift(lag)

    for w in ROLL_WINDOWS:

        df[f"rolling_mean_{w}"] = (
            df.groupby("id")["sales"]
            .shift(1)
            .rolling(w)
            .mean()
        )

        df[f"rolling_std_{w}"] = (
            df.groupby("id")["sales"]
            .shift(1)
            .rolling(w)
            .std()
        )

    df = df.dropna(subset=FEATURES)

    return df, FEATURES