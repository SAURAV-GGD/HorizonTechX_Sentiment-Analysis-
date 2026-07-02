<p align="center">
  <img src="dem11.gif" width="700">
</p>

# 💬 Sentiment Analysis (AI + Data Science)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-95.6%25-2e9b57)
![License](https://img.shields.io/badge/License-MIT-blue)

Classify text — product reviews, social-media posts, news snippets — as
**positive**, **negative** or **neutral**, then visualise public opinion and how
it trends over time.

Built with **Python + scikit-learn** (machine-learning model) and a
**Streamlit** interactive dashboard.

---

## What it does

1. **Generates a realistic demo dataset** of 1,800 labelled texts across three
   sources (product reviews, social media, news), spread over ~4 months.
2. **Trains an ML model** — TF-IDF features + Logistic Regression — to predict
   sentiment. Reaches **~95% accuracy** on a held-out test set.
3. **Analyses & visualises** the data: sentiment distribution, breakdown by
   source, trend over time, and word clouds.
4. **Interactive dashboard** where you can type any sentence and get an instant
   prediction with a confidence score, or upload your own CSV for batch analysis.

---

## How the model works (the simple version)

| Step | What happens |
|------|--------------|
| **TF-IDF** | Turns each sentence into numbers — frequent-but-rare words (like *amazing*, *terrible*) get higher weight than common ones (*the*, *is*). It also looks at word pairs so *"not good"* isn't read as positive. |
| **Logistic Regression** | A classic ML classifier that learns, from the labelled examples, which word-patterns point to each sentiment. |
| **Train / test split** | 80% of data trains the model, 20% is hidden to honestly measure accuracy. |

The dataset deliberately includes **negation, mixed signals, typos and ~4%
label noise**, so the model has to learn real patterns instead of memorising
keywords — which is why accuracy is a believable 95% and not a fake 100%.

---

## Project structure

```
sentiment/
├── data/
│   └── reviews.csv              # demo dataset (auto-generated)
├── src/
│   ├── generate_data.py         # creates the labelled dataset
│   ├── train_model.py           # trains + evaluates the ML model
│   └── analyze.py               # predicts + generates all charts
├── models/
│   └── sentiment_model.joblib   # saved trained model
├── outputs/                     # charts + predictions (auto-generated)
│   ├── confusion_matrix.png
│   ├── sentiment_distribution.png
│   ├── sentiment_by_source.png
│   ├── sentiment_trend.png
│   ├── wordcloud_positive.png
│   ├── wordcloud_negative.png
│   └── predictions.csv
├── app.py                       # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Setup & run

```bash
# 1. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the full pipeline (in order)
python src/generate_data.py        # creates data/reviews.csv
python src/train_model.py          # trains model + confusion matrix
python src/analyze.py              # generates all charts + predictions.csv

# 3. Launch the interactive dashboard
streamlit run app.py               # opens http://localhost:8501
```

> Tip: steps 1–3 are already done in this repo, so you can jump straight to
> `streamlit run app.py`.

---

## Sample results

- **Test accuracy:** ~95.6%
- **Per-class F1:** positive 0.97 · negative 0.96 · neutral 0.93
- The confusion matrix shows most errors are neutral↔positive/negative — exactly
  where humans also disagree, which is a good sign the model learned real nuance.

---

## Visual output

Every chart below is produced automatically by `src/analyze.py` and saved to
`outputs/`.

| Model evaluation | Overall sentiment |
|---|---|
| ![Confusion matrix](outputs/confusion_matrix.png) | ![Distribution](outputs/sentiment_distribution.png) |

**Public opinion trend over time**

![Trend](outputs/sentiment_trend.png)

| Sentiment by source | What people say (positive) |
|---|---|
| ![By source](outputs/sentiment_by_source.png) | ![Positive word cloud](outputs/wordcloud_positive.png) |

---

## Using your own data

Replace `data/reviews.csv` with your own file (it must have a **text** column;
a `date` and `source` column unlock the trend charts), then re-run
`train_model.py` and `analyze.py`. Or just upload a CSV directly in the
dashboard's **Batch analysis** tab — no retraining needed.

---

## Tech stack

`Python` · `scikit-learn` · `pandas` · `matplotlib` · `wordcloud` ·
`plotly` · `Streamlit`

---

## Possible improvements

Ideas to take this further (good talking points for a review/interview):

- **Try transformer models** (e.g. a fine-tuned BERT/DistilBERT) and compare
  accuracy vs. the lightweight TF-IDF baseline.
- **Add real data sources** — pull live tweets or Google/Amazon reviews via an
  API instead of synthetic data.
- **Aspect-based sentiment** — not just *positive/negative* but *what* people
  are positive or negative about (price, delivery, quality…).
- **Deploy the dashboard** to Streamlit Community Cloud so it has a public URL.
- **Handle more languages** (e.g. Hindi / Hinglish) with a multilingual model.

---

## License

Released under the **MIT License** — free to use, modify and share.
