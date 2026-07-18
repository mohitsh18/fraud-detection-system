"""
Train Fraud Detection Models
------------------------------
Trains two complementary models:
  1. RandomForestClassifier (supervised) - learns known fraud patterns
  2. IsolationForest (unsupervised) - flags novel/unseen anomalies

Final fraud score = weighted blend of both model outputs.
Handles severe class imbalance via class_weight + stratified split.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    confusion_matrix, average_precision_score
)

from src.features import build_features, get_feature_matrix, FEATURE_COLUMNS

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def train(data_path, model_dir=MODEL_DIR):
    print("Loading data...")
    df = pd.read_csv(data_path)
    print(f"  {len(df)} transactions loaded")

    print("Building features...")
    df_feat = build_features(df)
    X = get_feature_matrix(df_feat)
    y = df_feat["is_fraud"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}  "
          f"Fraud in train: {y_train.sum()}  Fraud in test: {y_test.sum()}")

    # Scale features (used by IsolationForest; RF is scale-invariant but we
    # keep a single consistent pipeline)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Supervised model ---
    print("\nTraining RandomForestClassifier...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    # --- Unsupervised anomaly model (trained mostly on non-fraud to learn "normal") ---
    print("Training IsolationForest...")
    iso = IsolationForest(
        n_estimators=300,
        contamination=max(y_train.mean(), 0.01),
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train_scaled[y_train == 0])

    # --- Evaluate ---
    rf_proba = rf.predict_proba(X_test)[:, 1]
    iso_raw = iso.decision_function(X_test_scaled)  # higher = more normal
    iso_score = 1 - (iso_raw - iso_raw.min()) / (iso_raw.max() - iso_raw.min())  # normalize to 0-1, higher = more anomalous

    blended_score = 0.7 * rf_proba + 0.3 * iso_score

    print("\n=== RandomForest alone ===")
    print(classification_report(y_test, (rf_proba >= 0.5).astype(int), digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_test, rf_proba):.4f}")
    print(f"PR-AUC:  {average_precision_score(y_test, rf_proba):.4f}")

    print("\n=== Blended ensemble (RF 70% + IsolationForest 30%) ===")
    print(classification_report(y_test, (blended_score >= 0.5).astype(int), digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_test, blended_score):.4f}")
    print(f"PR-AUC:  {average_precision_score(y_test, blended_score):.4f}")

    cm = confusion_matrix(y_test, (blended_score >= 0.5).astype(int))
    print(f"\nConfusion Matrix (blended, threshold=0.5):\n{cm}")

    # Find a better operating threshold that balances precision/recall for fraud use-case
    precisions, recalls, thresholds = precision_recall_curve(y_test, blended_score)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1s[:-1])
    best_threshold = thresholds[best_idx]
    print(f"\nSuggested operating threshold (max F1): {best_threshold:.3f} "
          f"(precision={precisions[best_idx]:.3f}, recall={recalls[best_idx]:.3f})")

    # Feature importance
    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\nTop 10 feature importances (RandomForest):")
    print(importances.head(10))

    # --- Save artifacts ---
    joblib.dump(rf, os.path.join(model_dir, "rf_model.joblib"))
    joblib.dump(iso, os.path.join(model_dir, "iso_model.joblib"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.joblib"))
    joblib.dump({
        "feature_columns": FEATURE_COLUMNS,
        "threshold": float(best_threshold),
        "iso_score_min": float(iso_raw.min()),
        "iso_score_max": float(iso_raw.max()),
    }, os.path.join(model_dir, "metadata.joblib"))

    print(f"\nModels saved to {model_dir}/")
    return rf, iso, scaler


if __name__ == "__main__":
    train(os.path.join(os.path.dirname(MODEL_DIR), "data", "transactions.csv"))
