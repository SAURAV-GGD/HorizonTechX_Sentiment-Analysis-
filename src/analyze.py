"""
analyze.py
----------
The "data science" story: take raw text, predict sentiment with the trained
model, then turn the results into charts that explain public opinion & trends.

Generates in outputs/:
    1. sentiment_distribution.png  - overall positive/negative/neutral split
    2. sentiment_by_source.png     - how opinion differs per channel
    3. sentiment_trend.png         - how opinion moves over time
    4. wordcloud_positive.png      - words driving positive sentiment
    5. wordcloud_negative.png      - words driving negative sentiment
And a predictions file:  outputs/predictions.csv

Run:  python src/analyze.py
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from wordcloud import WordCloud

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "..", "data", "reviews.csv")
MODEL_PATH = os.path.join(HERE, "..", "models", "sentiment_model.joblib")
OUT_DIR = os.path.join(HERE, "..", "outputs")

# Consistent colours across every chart: green=good, red=bad, grey=neutral.
COLORS = {"positive": "#2e9b57", "negative": "#d64545", "neutral": "#9aa0a6"}
ORDER = ["positive", "neutral", "negative"]


def load():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    model = joblib.load(MODEL_PATH)
    # Predict instead of trusting labels — this is what a real pipeline does
    # when fresh, unlabelled text comes in.
    df["predicted"] = model.predict(df["text"])
    return df


def chart_distribution(df):
    counts = df["predicted"].value_counts().reindex(ORDER).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(counts.index, counts.values, color=[COLORS[s] for s in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{int(v)}\n({v / len(df):.0%})", ha="center", fontsize=10)
    ax.set_title("Overall Sentiment Distribution")
    ax.set_ylabel("Number of texts")
    ax.set_ylim(0, counts.max() * 1.15)
    _save(fig, "sentiment_distribution.png")


def chart_by_source(df):
    pivot = (df.groupby(["source", "predicted"]).size()
             .unstack(fill_value=0).reindex(columns=ORDER, fill_value=0))
    # Convert to % within each source so channels are comparable.
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    pct.plot(kind="bar", stacked=True, ax=ax,
             color=[COLORS[s] for s in ORDER])
    ax.set_title("Sentiment by Source (%)")
    ax.set_ylabel("Share of texts (%)")
    ax.set_xlabel("")
    ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=20, ha="right")
    _save(fig, "sentiment_by_source.png")


def chart_trend(df):
    # Group by week to smooth daily noise, then plot each sentiment as a line.
    df = df.copy()
    df["week"] = df["date"].dt.to_period("W").dt.start_time
    weekly = (df.groupby(["week", "predicted"]).size()
              .unstack(fill_value=0).reindex(columns=ORDER, fill_value=0))
    fig, ax = plt.subplots(figsize=(9, 5))
    for s in ORDER:
        ax.plot(weekly.index, weekly[s], marker="o", label=s, color=COLORS[s])
    ax.set_title("Sentiment Trend Over Time (weekly)")
    ax.set_ylabel("Number of texts")
    ax.set_xlabel("Week")
    ax.legend(title="Sentiment")
    plt.xticks(rotation=30, ha="right")
    _save(fig, "sentiment_trend.png")


def chart_wordcloud(df, sentiment):
    text = " ".join(df.loc[df["predicted"] == sentiment, "text"].astype(str))
    if not text.strip():
        return
    wc = WordCloud(width=800, height=400, background_color="white",
                   colormap="Greens" if sentiment == "positive" else "Reds",
                   stopwords={"the", "is", "it", "this", "and", "a", "to", "of",
                              "for", "was", "with", "my", "i"}).generate(text)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Common words in {sentiment} texts")
    _save(fig, f"wordcloud_{sentiment}.png")


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {os.path.relpath(path)}")


def main():
    print("Loading data and predicting sentiment...")
    df = load()

    print("\nPublic-opinion snapshot (model predictions):")
    dist = df["predicted"].value_counts(normalize=True).reindex(ORDER)
    for s in ORDER:
        print(f"  {s:<9} {dist[s]:.0%}")

    print("\nGenerating charts:")
    chart_distribution(df)
    chart_by_source(df)
    chart_trend(df)
    chart_wordcloud(df, "positive")
    chart_wordcloud(df, "negative")

    out_csv = os.path.join(OUT_DIR, "predictions.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved predictions -> {os.path.relpath(out_csv)}")
    print("Done. Open the PNGs in outputs/ to see the results.")


if __name__ == "__main__":
    main()
