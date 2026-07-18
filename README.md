# AI-Powered Financial Fraud Detection System

A complete, working fraud detection pipeline: synthetic transaction data generation, feature engineering, an ensemble ML model (supervised + unsupervised), and a real-time REST API for scoring transactions.

## How it works

**Ensemble approach** — combines two complementary models:

1. **RandomForestClassifier (supervised, 70% weight)** — learns known fraud patterns from labeled historical data (account takeover, card testing, high-velocity spending, geo-anomalies).
2. **IsolationForest (unsupervised, 30% weight)** — flags transactions that look "weird" even if they don't match a known fraud pattern, catching novel fraud types.

**Features used:**
- Transaction amount, hour, day of week, night flag
- User's personal spending baseline (z-score of amount vs. their own history — avoids flagging a big spender's normal $2,000 purchase)
- Velocity (# transactions in the last 1h / 24h — catches card testing / burst fraud)
- Geography (foreign country, distance from home)
- Device recognition
- Merchant category risk

Each score comes with **human-readable risk reasons** (e.g. "Unrecognized device", "High transaction velocity") so a fraud analyst can see *why* a transaction was flagged, not just a number.

## Results on synthetic test set

| Metric | RandomForest alone | Blended Ensemble |
|---|---|---|
| ROC-AUC | 0.999 | 0.999 |
| PR-AUC | 0.982 | 0.983 |
| Fraud Precision | 0.834 | 0.840 |
| Fraud Recall | 0.980 | 0.982 |

At the auto-tuned operating threshold (max-F1), precision and recall both land around **93–95%**.

## Project structure

```
fraud_detection/
├── data/
│   ├── generate_data.py     # synthetic transaction + fraud data generator
│   └── transactions.csv     # generated dataset (85k transactions, 2.4% fraud)
├── src/
│   ├── features.py          # feature engineering
│   ├── train.py              # trains RandomForest + IsolationForest ensemble
│   └── predict.py            # FraudDetector class for real-time scoring
├── models/                   # saved trained models (.joblib)
├── app.py                    # Flask REST API
├── streamlit_app.py          # Streamlit interactive web app
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate data (optional — a dataset is already included)
```bash
python3 data/generate_data.py
```

### 2. Train the models
```bash
python3 -m src.train
```
This prints evaluation metrics and saves model artifacts to `models/`.

### 3. Score a transaction directly in Python
```python
from src.predict import FraudDetector

detector = FraudDetector()
result = detector.score_transaction({
    "user_id": 12345,
    "timestamp": "2026-03-20 02:45:00",
    "amount": 1875.50,
    "merchant_category": "jewelry",
    "country": "VN",
    "is_foreign": 1,
    "device_known": 0,
    "distance_from_home_km": 7500.0,
})
print(result)
# {'fraud_score': 0.939, 'decision': 'BLOCK / REVIEW',
#  'risk_reasons': ['Foreign / unusual country transaction', ...]}
```

For best accuracy, pass `user_history` (a DataFrame of the user's past transactions) so the model can compute accurate personal spending baselines and velocity — otherwise it scores conservatively as a "cold start" transaction.

### 4. Run the Streamlit web app (interactive UI)
```bash
streamlit run streamlit_app.py
```
Opens a browser UI with three pages:
- **Single Transaction** — a form to score one transaction, with a live gauge chart, decision badge (Approve / Step-Up Auth / Block), and listed risk factors.
- **Batch Scoring** — upload a CSV of transactions (or load the bundled sample data), score them all, view a fraud-score distribution chart, and download results as CSV.
- **Dashboard** — dataset-level insights: fraud rate by merchant category, by hour of day, amount distributions, and fraud rate by country.

### 5. Run the REST API
```bash
python3 app.py
```

**Score a single transaction:**
```bash
curl -X POST http://localhost:5000/score \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 12345,
    "timestamp": "2026-03-20 02:45:00",
    "amount": 1875.50,
    "merchant_category": "jewelry",
    "country": "VN",
    "is_foreign": 1,
    "device_known": 0,
    "distance_from_home_km": 7500.0
  }'
```

**Score a batch:**
```bash
curl -X POST http://localhost:5000/score/batch \
  -H "Content-Type: application/json" \
  -d '{"transactions": [ {...}, {...} ]}'
```

Response includes a `decision` field:
- `APPROVE` — score below half the threshold
- `STEP-UP AUTHENTICATION` — moderate risk, ask for OTP/biometric
- `BLOCK / REVIEW` — high risk, send to manual review / block

## Extending this to production

- **Real data**: swap `data/transactions.csv` for real (anonymized) transaction logs with the same schema, or adapt `features.py` to your schema.
- **Streaming**: wrap `FraudDetector.score_transaction` in a Kafka/Kinesis consumer for real-time event scoring instead of REST-per-request.
- **Model monitoring**: track prediction drift and periodically retrain (`src/train.py`) as fraud patterns evolve.
- **Explainability**: add SHAP values for per-transaction feature attribution beyond the rule-based `risk_reasons`.
- **Persistent user profiles**: store rolling user statistics (avg amount, known devices, home location) in a feature store (e.g. Redis) instead of recomputing from raw history each time.
