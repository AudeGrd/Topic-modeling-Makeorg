"""
Exploratory analysis of the Make.org proposals.

Run from the project root:
    python eda.py

Tables and figures are saved to outputs/eda/, which is ignored by Git.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from utils.preprocessing import load_data, preprocess

OUTPUT_DIR = Path("outputs/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VOTE_SHARES = ["% pour", "% contre", "% neutre"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

raw = load_data()
data = preprocess(raw)


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

# Size, numeric summary and missing values
print(raw.shape)
raw.describe().T.round(2).to_csv(OUTPUT_DIR / "01_numeric_summary.csv", sep=";")
raw.isnull().sum().to_csv(OUTPUT_DIR / "01_missing_values.csv", sep=";")


# ---------------------------------------------------------------------------
# Votes
# ---------------------------------------------------------------------------

# Shares (should sum to 1), their distribution, and exposure
shares = data[VOTE_SHARES]
shares.assign(total=shares.sum(axis=1)).describe().round(3) \
    .to_csv(OUTPUT_DIR / "02_vote_share_summary.csv", sep=";")

for column in VOTE_SHARES:
    plt.figure(figsize=(7, 3.5))
    sns.histplot(data=data, x=column, bins=30, kde=True,
                 color="steelblue", edgecolor="black")
    plt.xlabel(f"Share of votes ({column})")
    plt.ylabel("Number of proposals")
    plt.savefig(OUTPUT_DIR / f"02_distribution_{column[2:]}.png", dpi=150, bbox_inches="tight")
    plt.close()

plt.figure(figsize=(7, 3.5))
plt.hist(data["Nb de votes"], bins=40, color="steelblue")
plt.xlabel("Number of votes per proposal")
plt.ylabel("Number of proposals")
plt.savefig(OUTPUT_DIR / "02_exposure.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 3.5))
plt.scatter(data.index, data["Nb de votes"], s=8, alpha=0.5)
plt.xlabel("Row index (file order)")
plt.ylabel("Number of votes")
plt.savefig(OUTPUT_DIR / "02_votes_by_order.png", dpi=150, bbox_inches="tight")
plt.close()


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

# Length of the proposals
lengths = pd.DataFrame({
    "n_chars_raw": data["Proposition"].str.len(),
    "n_chars": data["text_clean"].str.len(),
    "n_words": data["text_clean"].str.split().str.len(),
})
lengths.describe().round(1).to_csv(OUTPUT_DIR / "03_length_summary.csv", sep=";")

plt.figure(figsize=(7, 3.5))
plt.hist(lengths["n_chars_raw"], bins=40, color="steelblue")
plt.axvline(140, color="red", linestyle="--", label="140-character limit")
plt.xlabel("Characters per proposal (raw)")
plt.ylabel("Number of proposals")
plt.legend()
plt.savefig(OUTPUT_DIR / "03_length.png", dpi=150, bbox_inches="tight")
plt.close()


# Most frequent words and first word after "Il faut"
words = data["tokens"].explode().value_counts()
words.head(30).to_csv(OUTPUT_DIR / "03_top_words.csv", sep=";")

first_words = data["tokens"].str[0].value_counts()
first_words.head(25).to_csv(OUTPUT_DIR / "03_first_words.csv", sep=";")


# ---------------------------------------------------------------------------
# Effect of preprocessing
# ---------------------------------------------------------------------------

# Raw tokens vs lemmas vs lemmas without stopwords
effect = {}
for name, column in [("raw_tokens", "tokens"), ("lemmas", "lemmas_all"),
                     ("lemmas_no_stopwords", "lemmas")]:
    words = data[column].explode().value_counts()
    effect[name] = {
        "n_tokens": words.sum(),
        "vocabulary_size": len(words),
        "n_hapax": (words == 1).sum(),
        "n_words_count_ge_5": (words >= 5).sum(),
    }
pd.DataFrame(effect).to_csv(OUTPUT_DIR / "04_preprocessing_effect.csv", sep=";")

words.head(30).to_csv(OUTPUT_DIR / "04_top_lemmas_no_stopwords.csv", sep=";")

print(f"Done: {OUTPUT_DIR}")