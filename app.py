"""
app.py  -  Interactive Sentiment Analysis dashboard (Streamlit)
---------------------------------------------------------------
Three things in one screen:
  1. Live analyser  - type any sentence, get sentiment + confidence instantly.
  2. Batch analysis - upload a CSV (or use the demo data) and see charts.
  3. Trends         - how opinion moves over time and across sources.

Run:  streamlit run app.py
The model is trained by src/train_model.py and loaded from models/.
"""

import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "sentiment_model.joblib")
DATA_PATH = os.path.join(HERE, "data", "reviews.csv")

COLORS = {"positive": "#2e9b57", "negative": "#d64545", "neutral": "#9aa0a6"}
EMOJI = {"positive": "😊", "negative": "😞", "neutral": "😐"}

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="wide")


@st.cache_resource
def load_model():
    """Load the trained model once and keep it in memory."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def predict_df(model, texts):
    """Return predictions + per-class confidence for a list of texts."""
    preds = model.predict(texts)
    proba = model.predict_proba(texts)
    classes = list(model.classes_)
    conf = proba.max(axis=1)
    return preds, conf, proba, classes


model = load_model()

st.title("💬 Sentiment Analysis Dashboard")
st.caption("Classify text as positive / negative / neutral and explore public "
           "opinion & trends.  Model: TF-IDF + Logistic Regression (scikit-learn).")

if model is None:
    st.error("Model not found. Run `python src/train_model.py` first.")
    st.stop()

tab_live, tab_batch, tab_trends = st.tabs(
    ["🔎 Live analyser", "📁 Batch analysis", "📈 Trends"]
)

# --------------------------------------------------------------------------- #
# 1. LIVE ANALYSER
# --------------------------------------------------------------------------- #
with tab_live:
    st.subheader("Analyse a single piece of text")
    text = st.text_area(
        "Type or paste a review / tweet / comment:",
        value="The delivery was super fast and the product quality is amazing!",
        height=120,
    )
    if st.button("Analyse", type="primary"):
        if text.strip():
            preds, conf, proba, classes = predict_df(model, [text])
            label = preds[0]
            st.markdown(f"## {EMOJI[label]}  **{label.upper()}**  "
                        f"&nbsp;·&nbsp; confidence {conf[0]:.0%}")
            prob_df = pd.DataFrame({"sentiment": classes, "probability": proba[0]})
            fig = px.bar(prob_df, x="sentiment", y="probability",
                         color="sentiment", color_discrete_map=COLORS,
                         range_y=[0, 1], title="Confidence per class")
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Please enter some text first.")

    st.divider()
    st.caption("Try tricky ones: \"not bad at all\", \"could be better\", "
               "\"it's okay I guess\" — see how the model handles nuance.")

# --------------------------------------------------------------------------- #
# 2. BATCH ANALYSIS
# --------------------------------------------------------------------------- #
with tab_batch:
    st.subheader("Analyse many texts at once")
    st.write("Upload a CSV with a **text** column, or use the built-in demo data.")

    uploaded = st.file_uploader("Upload CSV", type="csv")
    use_demo = st.checkbox("Use demo dataset instead", value=uploaded is None)

    df = None
    if uploaded is not None and not use_demo:
        df = pd.read_csv(uploaded)
    elif use_demo and os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    if df is not None:
        if "text" not in df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            preds, conf, _, _ = predict_df(model, df["text"].astype(str).tolist())
            df["predicted"] = preds
            df["confidence"] = conf

            c1, c2, c3 = st.columns(3)
            total = len(df)
            for col, s in zip((c1, c2, c3), ["positive", "neutral", "negative"]):
                n = int((df["predicted"] == s).sum())
                col.metric(f"{EMOJI[s]} {s.title()}", f"{n}", f"{n / total:.0%}")

            dist = (df["predicted"].value_counts()
                    .reindex(["positive", "neutral", "negative"]).fillna(0)
                    .reset_index())
            dist.columns = ["sentiment", "count"]
            fig = px.bar(dist, x="sentiment", y="count", color="sentiment",
                         color_discrete_map=COLORS, title="Sentiment distribution")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(df[["text", "predicted", "confidence"]].head(50),
                         use_container_width=True)
            st.download_button(
                "⬇️ Download predictions CSV",
                df.to_csv(index=False).encode("utf-8"),
                "predictions.csv", "text/csv",
            )

# --------------------------------------------------------------------------- #
# 3. TRENDS
# --------------------------------------------------------------------------- #
with tab_trends:
    st.subheader("Public opinion over time and by source")
    if not os.path.exists(DATA_PATH):
        st.info("Demo data not found. Run `python src/generate_data.py`.")
    else:
        df = pd.read_csv(DATA_PATH, parse_dates=["date"])
        df["predicted"] = model.predict(df["text"].astype(str))

        df["week"] = df["date"].dt.to_period("W").dt.start_time
        weekly = (df.groupby(["week", "predicted"]).size()
                  .reset_index(name="count"))
        fig = px.line(weekly, x="week", y="count", color="predicted",
                      color_discrete_map=COLORS, markers=True,
                      title="Weekly sentiment trend")
        st.plotly_chart(fig, use_container_width=True)

        by_src = (df.groupby(["source", "predicted"]).size()
                  .reset_index(name="count"))
        fig2 = px.bar(by_src, x="source", y="count", color="predicted",
                      color_discrete_map=COLORS, barmode="group",
                      title="Sentiment by source")
        st.plotly_chart(fig2, use_container_width=True)
