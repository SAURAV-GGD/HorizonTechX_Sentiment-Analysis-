"""
generate_data.py
----------------
Creates a realistic, labelled demo dataset for sentiment analysis.

We don't have a real Twitter/Amazon feed here, so we synthesise text that
*looks* like real-world reviews, social-media posts and news snippets. Each
row is labelled positive / negative / neutral so a model can learn from it.

Output: data/reviews.csv  with columns:
    id, date, source, topic, text, sentiment

Run:  python src/generate_data.py
"""

import csv
import os
import random
from datetime import date, timedelta

# Reproducible output so everyone gets the same dataset.
random.seed(42)

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "reviews.csv")

# Things people talk about, grouped by where they talk about them.
SOURCES = {
    "product_review": ["the phone", "this laptop", "the headphones", "the camera",
                        "this blender", "the smartwatch", "the backpack", "these shoes"],
    "social_media":   ["the new update", "their customer service", "the app",
                        "the concert", "the food delivery", "this airline", "the game"],
    "news":           ["the economy", "the election result", "the new policy",
                       "the company earnings", "the climate report", "the match"],
}

# Word banks give variety so the model sees many ways to say the same feeling.
POS_ADJ = ["amazing", "fantastic", "excellent", "wonderful", "brilliant",
           "outstanding", "superb", "great", "delightful", "impressive", "lovely"]
NEG_ADJ = ["terrible", "awful", "horrible", "disappointing", "frustrating",
           "useless", "poor", "broken", "overpriced", "annoying", "pathetic"]
POS_VERB = ["love", "adore", "highly recommend", "am thrilled with", "enjoy"]
NEG_VERB = ["hate", "regret buying", "can't stand", "am fed up with", "avoid"]

# Sentence templates. {x} = topic, {a} = adjective, {v} = verb.
POSITIVE_TEMPLATES = [
    "I absolutely {v} {x}, it is {a}!",
    "{x} is {a}. Best decision I made this year.",
    "Honestly {x} exceeded my expectations, totally {a}.",
    "So happy with {x} — {a} quality and worth every rupee.",
    "{x} works perfectly and the experience was {a}.",
    "Five stars for {x}, simply {a} and reliable.",
]
NEGATIVE_TEMPLATES = [
    "I really {v} {x}, it is {a}.",
    "{x} is {a}. Complete waste of money.",
    "Very {a} experience with {x}, would not recommend.",
    "{x} stopped working in a week, absolutely {a}.",
    "Disappointed by {x} — {a} and not worth it.",
    "One star for {x}, {a} from start to finish.",
]
NEUTRAL_TEMPLATES = [
    "{x} is okay, nothing special but does the job.",
    "{x} arrived on time. It is average overall.",
    "Mixed feelings about {x} — some good points, some bad.",
    "{x} is fine for the price, neither great nor bad.",
    "I have been using {x} for a week, it is fairly standard.",
    "Reports today mentioned {x} without major changes.",
]

# Real text is messy. These templates deliberately blur the line between
# classes (negation, mixed signals, faint praise) so the model has to work
# for its score instead of memorising obvious keywords.
TRICKY_TEMPLATES = {
    # "not bad" / "not the worst" actually lean positive.
    "positive": [
        "{x} is not bad at all, pleasantly surprised honestly.",
        "Was sceptical but {x} turned out better than expected.",
        "{x} had a rough start yet ended up being quite good.",
    ],
    # faint praise that flips negative; "could be better", "not great".
    "negative": [
        "{x} is not great, expected a lot more for the price.",
        "{x} looks nice but breaks far too easily, let down.",
        "Decent idea, however {x} fails where it actually matters.",
    ],
    "neutral": [
        "{x} is good in some ways and bad in others, hard to say.",
        "Not sure how I feel about {x} yet, too early to tell.",
        "{x} does what it claims, no strong opinion either way.",
    ],
}


def _maybe_typo(text: str) -> str:
    """Occasionally introduce a small typo, like real user-generated text."""
    if random.random() < 0.08 and len(text) > 12:
        i = random.randint(1, len(text) - 2)
        return text[:i] + text[i + 1] + text[i] + text[i + 2:]  # swap 2 chars
    return text


def make_text(sentiment: str, topic: str) -> str:
    """Build one realistic sentence for the given sentiment and topic."""
    # ~25% of the time use the deliberately ambiguous templates.
    if random.random() < 0.25:
        tpl = random.choice(TRICKY_TEMPLATES[sentiment])
        return _maybe_typo(tpl.format(x=topic))

    if sentiment == "positive":
        tpl = random.choice(POSITIVE_TEMPLATES)
        text = tpl.format(x=topic, a=random.choice(POS_ADJ), v=random.choice(POS_VERB))
    elif sentiment == "negative":
        tpl = random.choice(NEGATIVE_TEMPLATES)
        text = tpl.format(x=topic, a=random.choice(NEG_ADJ), v=random.choice(NEG_VERB))
    else:
        tpl = random.choice(NEUTRAL_TEMPLATES)
        text = tpl.format(x=topic)
    return _maybe_typo(text)


def generate(n_rows: int = 1800) -> list[dict]:
    """Generate n_rows labelled records spread over the last ~120 days."""
    rows = []
    sentiments = ["positive", "negative", "neutral"]
    # Slightly uneven mix, like real life (more positive + negative than neutral).
    weights = [0.42, 0.38, 0.20]
    start = date.today() - timedelta(days=120)

    for i in range(n_rows):
        source = random.choice(list(SOURCES.keys()))
        topic = random.choice(SOURCES[source])
        sentiment = random.choices(sentiments, weights=weights)[0]
        text = make_text(sentiment, topic)
        day = start + timedelta(days=random.randint(0, 120))

        # ~4% label noise: humans labelling real data make mistakes too.
        # This keeps the model honest and the accuracy realistic.
        label = sentiment
        if random.random() < 0.04:
            label = random.choice([s for s in sentiments if s != sentiment])

        rows.append({
            "id": i + 1,
            "date": day.isoformat(),
            "source": source,
            "topic": topic,
            "text": text,
            "sentiment": label,
        })
    return rows


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    rows = generate()
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "date", "source", "topic", "text", "sentiment"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {os.path.relpath(OUT_PATH)}")
    # Quick label distribution summary.
    from collections import Counter
    dist = Counter(r["sentiment"] for r in rows)
    for k, v in dist.most_common():
        print(f"  {k:<9} {v:>5}  ({v / len(rows):.0%})")


if __name__ == "__main__":
    main()
