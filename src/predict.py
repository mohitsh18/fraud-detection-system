"""
Fraud Prediction Module
-------------------------
Loads the trained ensemble and scores new transactions in real time.
Designed to be called per-transaction (e.g., at checkout / payment auth time).
"""

import os
import joblib
import numpy as np
import pandas as pd

from src.features import build_features, get_feature_matrix

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


class FraudDetector:
    def __init__(self, model_dir=MODEL_DIR):
        self.rf = joblib.load(os.path.join(model_dir, "rf_model.joblib"))
        self.iso = joblib.load(os.path.join(model_dir, "iso_model.joblib"))
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
        meta = joblib.load(os.path.join(model_dir, "metadata.joblib"))
        self.feature_columns = meta["feature_columns"]
        self.threshold = meta["threshold"]
        self.iso_min = meta["iso_score_min"]
        self.iso_max = meta["iso_score_max"]

    def _risk_reasons(self, row: pd.Series, rf_proba: float) -> list:
        reasons = []
        if row.get("amount_zscore", 0) > 3:
            reasons.append("Amount far above user's typical spending")
        if row.get("is_foreign", 0) == 1:
            reasons.append("Foreign / unusual country transaction")
        if row.get("device_known", 1) == 0:
            reasons.append("Unrecognized device")
        if row.get("is_night", 0) == 1:
            reasons.append("Transaction at unusual hour")
        if row.get("distance_from_home_km", 0) > 500:
            reasons.append("Transaction far from home location")
        if row.get("velocity_1h", 0) >= 3:
            reasons.append("High transaction velocity (multiple charges within 1h)")
        if row.get("is_high_risk_category", 0) == 1:
            reasons.append("High-risk merchant category")
        if not reasons and rf_proba > 0.3:
            reasons.append("Pattern deviates from learned normal behavior")
        return reasons

    def score_transaction(self, transaction: dict, user_history: pd.DataFrame = None) -> dict:
        """
        transaction: dict with keys matching raw schema:
            user_id, timestamp, amount, merchant_category, country,
            is_foreign, device_known, distance_from_home_km
        user_history: optional DataFrame of the user's past transactions,
            used to compute accurate behavioral baselines & velocity.
            If omitted, defaults are used (colder start = more conservative scoring).
        """
        tx_df = pd.DataFrame([transaction])
        if user_history is not None and len(user_history) > 0:
            combined = pd.concat([user_history, tx_df], ignore_index=True)
        else:
            combined = tx_df

        featured = build_features(combined)
        X = get_feature_matrix(featured)
        X_last = X.iloc[[-1]]
        row_last = featured.iloc[-1]

        rf_proba = float(self.rf.predict_proba(X_last)[:, 1][0])

        X_scaled = self.scaler.transform(X_last)
        iso_raw = float(self.iso.decision_function(X_scaled)[0])
        iso_score = 1 - (iso_raw - self.iso_min) / (self.iso_max - self.iso_min + 1e-9)
        iso_score = float(np.clip(iso_score, 0, 1))

        blended = 0.7 * rf_proba + 0.3 * iso_score

        if blended >= self.threshold:
            decision = "BLOCK / REVIEW"
        elif blended >= self.threshold * 0.5:
            decision = "STEP-UP AUTHENTICATION"
        else:
            decision = "APPROVE"

        return {
            "fraud_score": round(blended, 4),
            "rf_probability": round(rf_proba, 4),
            "anomaly_score": round(iso_score, 4),
            "decision": decision,
            "threshold_used": round(self.threshold, 4),
            "risk_reasons": self._risk_reasons(row_last, rf_proba),
        }


if __name__ == "__main__":
    detector = FraudDetector()

    # Example: a suspicious transaction with no history (cold start)
    example_tx = {
        "user_id": 99999,
        "timestamp": "2026-03-15 03:12:00",
        "amount": 2450.00,
        "merchant_category": "electronics",
        "country": "RU",
        "is_foreign": 1,
        "device_known": 0,
        "distance_from_home_km": 6200.0,
    }
    result = detector.score_transaction(example_tx)
    print("Example suspicious transaction:")
    print(result)

    normal_tx = {
        "user_id": 99999,
        "timestamp": "2026-03-15 13:00:00",
        "amount": 42.50,
        "merchant_category": "grocery",
        "country": "US",
        "is_foreign": 0,
        "device_known": 1,
        "distance_from_home_km": 3.2,
    }
    result2 = detector.score_transaction(normal_tx)
    print("\nExample normal transaction:")
    print(result2)
