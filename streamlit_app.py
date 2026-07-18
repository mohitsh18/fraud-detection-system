"""
Fraud Detection - Streamlit App
----------------------------------
Interactive web UI for the fraud detection system:
  - Single transaction scoring form
  - Batch CSV upload & scoring
  - Dataset / model insights dashboard

Run:
  streamlit run streamlit_app.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.predict import FraudDetector

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "restaurant", "fuel",
    "online_retail", "utilities", "entertainment", "jewelry", "cash_advance"
]

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_detector():
    return FraudDetector()


@st.cache_data
def load_sample_data():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "transactions.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def gauge_chart(score: float, threshold: float):
    color = "#e74c3c" if score >= threshold else ("#f39c12" if score >= threshold * 0.5 else "#2ecc71")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        number={"suffix": "%", "font": {"size": 40}},
        title={"text": "Fraud Score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, threshold * 50], "color": "#eafaf1"},
                {"range": [threshold * 50, threshold * 100], "color": "#fef5e7"},
                {"range": [threshold * 100, 100], "color": "#fdedec"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.85,
                "value": threshold * 100,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def decision_badge(decision: str):
    colors = {
        "APPROVE": ("#2ecc71", "✅"),
        "STEP-UP AUTHENTICATION": ("#f39c12", "⚠️"),
        "BLOCK / REVIEW": ("#e74c3c", "🚫"),
    }
    color, icon = colors.get(decision, ("#7f8c8d", "❔"))
    st.markdown(
        f"""
        <div style="background-color:{color}22; border:2px solid {color};
                    border-radius:10px; padding:16px; text-align:center; margin-top:10px;">
            <span style="font-size:28px;">{icon}</span>
            <div style="font-size:20px; font-weight:700; color:{color}; margin-top:4px;">
                {decision}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------- Sidebar navigation ----------------
st.sidebar.title("🛡️ Fraud Detection")
page = st.sidebar.radio("Navigate", ["Single Transaction", "Batch Scoring", "Dashboard"])

detector = load_detector()

# ============================================================
# PAGE 1: Single transaction scoring
# ============================================================
if page == "Single Transaction":
    st.title("Score a Single Transaction")
    st.caption("Enter transaction details to get a real-time fraud risk assessment.")

    col1, col2 = st.columns([1, 1])

    with col1:
        with st.form("tx_form"):
            st.subheader("Transaction Details")
            c1, c2 = st.columns(2)
            with c1:
                user_id = st.number_input("User ID", min_value=1, value=12345)
                amount = st.number_input("Amount ($)", min_value=0.01, value=250.0, step=10.0)
                merchant_category = st.selectbox("Merchant Category", MERCHANT_CATEGORIES)
                country = st.text_input("Country Code", value="US", max_chars=2)
            with c2:
                date = st.date_input("Date")
                time = st.time_input("Time")
                is_foreign = st.checkbox("Foreign transaction")
                device_known = st.checkbox("Known device", value=True)
            distance = st.slider("Distance from home (km)", 0, 15000, 10)

            submitted = st.form_submit_button("🔍 Score Transaction", use_container_width=True)

    with col2:
        if submitted:
            timestamp = pd.Timestamp.combine(date, time)
            tx = {
                "user_id": int(user_id),
                "timestamp": str(timestamp),
                "amount": float(amount),
                "merchant_category": merchant_category,
                "country": country.upper(),
                "is_foreign": int(is_foreign),
                "device_known": int(device_known),
                "distance_from_home_km": float(distance),
            }
            result = detector.score_transaction(tx)

            st.subheader("Result")
            st.plotly_chart(gauge_chart(result["fraud_score"], result["threshold_used"]),
                             use_container_width=True)
            decision_badge(result["decision"])

            m1, m2 = st.columns(2)
            m1.metric("RF Model Probability", f"{result['rf_probability']*100:.1f}%")
            m2.metric("Anomaly Score", f"{result['anomaly_score']*100:.1f}%")

            if result["risk_reasons"]:
                st.markdown("**Risk Factors Detected:**")
                for r in result["risk_reasons"]:
                    st.markdown(f"- ⚠️ {r}")
            else:
                st.success("No specific risk factors detected — transaction looks normal.")
        else:
            st.info("Fill out the form and click **Score Transaction** to see the result here.")

# ============================================================
# PAGE 2: Batch CSV scoring
# ============================================================
elif page == "Batch Scoring":
    st.title("Batch Transaction Scoring")
    st.caption(
        "Upload a CSV with columns: user_id, timestamp, amount, merchant_category, "
        "country, is_foreign, device_known, distance_from_home_km"
    )

    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])

    sample = load_sample_data()
    if sample is not None:
        with st.expander("Or try it with sample data (first 200 rows)"):
            if st.button("Load sample data"):
                st.session_state["batch_df"] = sample.head(200)

    if uploaded is not None:
        st.session_state["batch_df"] = pd.read_csv(uploaded)

    if "batch_df" in st.session_state:
        df = st.session_state["batch_df"]
        st.write(f"Loaded **{len(df)}** transactions.")
        st.dataframe(df.head(10), use_container_width=True)

        if st.button("🚀 Score All Transactions", use_container_width=True):
            with st.spinner("Scoring transactions..."):
                results = []
                grouped = df.sort_values("timestamp").groupby("user_id")
                for uid, group in grouped:
                    history = pd.DataFrame()
                    for i in range(len(group)):
                        tx = group.iloc[i].to_dict()
                        result = detector.score_transaction(tx, user_history=history)
                        results.append({**tx, **result})
                        history = pd.concat([history, group.iloc[[i]]], ignore_index=True)

                results_df = pd.DataFrame(results)
                st.session_state["results_df"] = results_df

    if "results_df" in st.session_state:
        results_df = st.session_state["results_df"]
        st.subheader("Scoring Results")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Scored", len(results_df))
        c2.metric("Flagged (Block/Review)", (results_df["decision"] == "BLOCK / REVIEW").sum())
        c3.metric("Step-Up Auth", (results_df["decision"] == "STEP-UP AUTHENTICATION").sum())

        fig = px.histogram(results_df, x="fraud_score", nbins=40, color="decision",
                            title="Fraud Score Distribution",
                            color_discrete_map={
                                "APPROVE": "#2ecc71",
                                "STEP-UP AUTHENTICATION": "#f39c12",
                                "BLOCK / REVIEW": "#e74c3c",
                            })
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            results_df[["user_id", "timestamp", "amount", "merchant_category",
                        "fraud_score", "decision", "risk_reasons"]]
            .sort_values("fraud_score", ascending=False),
            use_container_width=True,
        )

        csv = results_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Results CSV", csv, "fraud_scores.csv", "text/csv")

# ============================================================
# PAGE 3: Dashboard
# ============================================================
elif page == "Dashboard":
    st.title("Dataset & Model Dashboard")

    df = load_sample_data()
    if df is None:
        st.warning("No sample dataset found at data/transactions.csv")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Transactions", f"{len(df):,}")
        c2.metric("Fraud Cases", f"{df['is_fraud'].sum():,}")
        c3.metric("Fraud Rate", f"{df['is_fraud'].mean()*100:.2f}%")
        c4.metric("Unique Users", f"{df['user_id'].nunique():,}")

        col1, col2 = st.columns(2)
        with col1:
            cat_fraud = df.groupby("merchant_category")["is_fraud"].mean().sort_values(ascending=False)
            fig1 = px.bar(cat_fraud, title="Fraud Rate by Merchant Category",
                          labels={"value": "Fraud Rate", "merchant_category": "Category"})
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
            hour_fraud = df.groupby("hour")["is_fraud"].mean()
            fig2 = px.line(hour_fraud, title="Fraud Rate by Hour of Day",
                           labels={"value": "Fraud Rate", "hour": "Hour"})
            st.plotly_chart(fig2, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig3 = px.box(df, x="is_fraud", y="amount", title="Amount Distribution: Fraud vs Legit",
                         labels={"is_fraud": "Is Fraud"}, log_y=True)
            st.plotly_chart(fig3, use_container_width=True)

        with col4:
            country_fraud = df[df["is_foreign"] == 1].groupby("country")["is_fraud"].mean().sort_values(ascending=False)
            fig4 = px.bar(country_fraud, title="Fraud Rate by Foreign Country",
                         labels={"value": "Fraud Rate", "country": "Country"})
            st.plotly_chart(fig4, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("AI-Powered Financial Fraud Detection System")
