"""
Feature Engineering
--------------------
Transforms raw transaction data into model-ready features:
  - Time-based features (hour, day-of-week, is_night)
  - User behavioral baselines (avg amount, std amount, z-score of amount)
  - Velocity features (transactions in last 1h / 24h per user)
  - Encoded categorical features (merchant category, country risk)
"""

import pandas as pd
import numpy as np

HIGH_RISK_CATEGORIES = {"electronics", "jewelry", "cash_advance", "online_retail"}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    # --- Time features ---
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"] = df["hour"].apply(lambda h: 1 if (h < 6 or h >= 23) else 0)

    # --- User behavioral baseline (computed on a per-user rolling basis,
    #     using only PRIOR transactions to avoid leakage) ---
    df["user_avg_amount"] = (
        df.groupby("user_id")["amount"]
        .apply(lambda s: s.shift(1).expanding().mean())
        .reset_index(level=0, drop=True)
    )
    df["user_std_amount"] = (
        df.groupby("user_id")["amount"]
        .apply(lambda s: s.shift(1).expanding().std())
        .reset_index(level=0, drop=True)
    )
    df["user_avg_amount"] = df["user_avg_amount"].fillna(df["amount"].median())
    df["user_std_amount"] = df["user_std_amount"].fillna(df["amount"].std())
    df["user_std_amount"] = df["user_std_amount"].replace(0, 1.0)

    df["amount_zscore"] = (df["amount"] - df["user_avg_amount"]) / df["user_std_amount"]
    df["amount_zscore"] = df["amount_zscore"].clip(-10, 10)

    # --- Velocity features: # transactions by same user in prior windows ---
    df = df.set_index("timestamp")
    velocity_1h, velocity_24h = [], []
    for uid, group in df.groupby("user_id"):
        times = group.index
        counts_1h = []
        counts_24h = []
        for t in times:
            window_1h = ((times < t) & (times >= t - pd.Timedelta(hours=1))).sum()
            window_24h = ((times < t) & (times >= t - pd.Timedelta(hours=24))).sum()
            counts_1h.append(window_1h)
            counts_24h.append(window_24h)
        velocity_1h.extend(counts_1h)
        velocity_24h.extend(counts_24h)
    df = df.reset_index()
    df["velocity_1h"] = velocity_1h
    df["velocity_24h"] = velocity_24h

    # --- Categorical / risk encodings ---
    df["is_high_risk_category"] = df["merchant_category"].apply(
        lambda c: 1 if c in HIGH_RISK_CATEGORIES else 0)

    category_dummies = pd.get_dummies(df["merchant_category"], prefix="cat")
    df = pd.concat([df, category_dummies], axis=1)

    return df


FEATURE_COLUMNS = [
    "amount", "hour", "day_of_week", "is_night",
    "amount_zscore", "velocity_1h", "velocity_24h",
    "is_foreign", "device_known", "distance_from_home_km",
    "is_high_risk_category",
] + [f"cat_{c}" for c in [
    "grocery", "electronics", "travel", "restaurant", "fuel",
    "online_retail", "utilities", "entertainment", "jewelry", "cash_advance"
]]


def get_feature_matrix(df_featured: pd.DataFrame):
    for col in FEATURE_COLUMNS:
        if col not in df_featured.columns:
            df_featured[col] = 0
    X = df_featured[FEATURE_COLUMNS].fillna(0)
    return X
