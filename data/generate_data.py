"""
Synthetic Financial Transaction Data Generator
------------------------------------------------
Generates a realistic labeled dataset of financial transactions with
embedded fraud patterns (account takeover, card testing, high-velocity
spending, geo-anomalies, odd-hour transactions) for training/testing
the fraud detection system.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "restaurant", "fuel",
    "online_retail", "utilities", "entertainment", "jewelry", "cash_advance"
]

HIGH_RISK_CATEGORIES = {"electronics", "jewelry", "cash_advance", "online_retail"}


def generate_legit_transaction(user_id, base_time, home_country="US"):
    amount = round(np.random.lognormal(mean=3.2, sigma=1.0), 2)
    amount = min(amount, 3000)
    hour_offset = np.random.normal(14, 4)  # people mostly transact in daytime
    ts = base_time + timedelta(hours=float(np.clip(hour_offset, 0, 23)),
                                minutes=random.randint(0, 59))
    category = random.choices(
        MERCHANT_CATEGORIES,
        weights=[20, 8, 5, 15, 12, 15, 10, 10, 3, 2]
    )[0]
    return {
        "user_id": user_id,
        "timestamp": ts,
        "amount": amount,
        "merchant_category": category,
        "country": home_country,
        "is_foreign": 0,
        "device_known": 1,
        "distance_from_home_km": round(abs(np.random.normal(10, 15)), 1),
        "is_fraud": 0,
    }


def generate_fraud_transaction(user_id, base_time, home_country="US", pattern=None):
    pattern = pattern or random.choice(
        ["account_takeover", "card_testing", "high_velocity", "geo_anomaly"]
    )

    foreign_countries = ["NG", "RU", "CN", "BR", "RO", "VN"]

    if pattern == "card_testing":
        amount = round(np.random.uniform(0.5, 5.0), 2)  # small test charges
        category = "online_retail"
        hour = random.randint(1, 5)  # odd hours
        is_foreign = 1
        device_known = 0
        distance = round(np.random.uniform(500, 8000), 1)

    elif pattern == "account_takeover":
        amount = round(np.random.uniform(800, 5000), 2)  # large drain
        category = random.choice(list(HIGH_RISK_CATEGORIES))
        hour = random.randint(0, 4)
        is_foreign = 1
        device_known = 0
        distance = round(np.random.uniform(1000, 12000), 1)

    elif pattern == "high_velocity":
        amount = round(np.random.uniform(100, 900), 2)
        category = random.choice(list(HIGH_RISK_CATEGORIES))
        hour = random.randint(0, 23)
        is_foreign = 0
        device_known = 1
        distance = round(np.random.uniform(0, 50), 1)

    else:  # geo_anomaly
        amount = round(np.random.uniform(200, 2500), 2)
        category = random.choice(MERCHANT_CATEGORIES)
        hour = random.randint(0, 23)
        is_foreign = 1
        device_known = 0
        distance = round(np.random.uniform(2000, 15000), 1)

    ts = base_time + timedelta(hours=hour, minutes=random.randint(0, 59))
    country = random.choice(foreign_countries) if is_foreign else home_country

    return {
        "user_id": user_id,
        "timestamp": ts,
        "amount": amount,
        "merchant_category": category,
        "country": country,
        "is_foreign": is_foreign,
        "device_known": device_known,
        "distance_from_home_km": distance,
        "is_fraud": 1,
    }


def generate_dataset(n_users=2000, days=60, fraud_rate=0.012, out_path="transactions.csv"):
    records = []
    start_date = datetime(2026, 1, 1)

    for user_id in range(1, n_users + 1):
        n_tx = np.random.poisson(lam=days * 0.7)  # avg ~0.7 tx/day per user
        n_tx = max(n_tx, 3)
        for _ in range(n_tx):
            day_offset = random.randint(0, days - 1)
            base_time = start_date + timedelta(days=day_offset)

            if random.random() < fraud_rate:
                records.append(generate_fraud_transaction(user_id, base_time))
                # high_velocity pattern -> add a burst of follow-up fraud tx
                if random.random() < 0.4:
                    for _ in range(random.randint(1, 4)):
                        burst_time = base_time + timedelta(minutes=random.randint(1, 30))
                        records.append(generate_fraud_transaction(
                            user_id, burst_time, pattern="high_velocity"))
            else:
                records.append(generate_legit_transaction(user_id, base_time))

    df = pd.DataFrame(records)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", ["TXN{:08d}".format(i) for i in range(len(df))])
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} transactions "
          f"({df['is_fraud'].sum()} fraud, {df['is_fraud'].mean()*100:.2f}% fraud rate)")
    print(f"Saved to {out_path}")
    return df


if __name__ == "__main__":
    generate_dataset(n_users=2000, days=60, fraud_rate=0.012,
                      out_path="/home/claude/fraud_detection/data/transactions.csv")
