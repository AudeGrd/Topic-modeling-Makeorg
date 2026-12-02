"""
Loading and preprocessing of the Make.org proposals (choices explained in the report, section 3).
"""

from pathlib import Path

import pandas as pd
import spacy

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "MasterSmartData_IA_propositions.xlsx"

nlp = spacy.load("fr_core_news_md", disable=["parser", "ner"])
EXTRA_STOPWORDS = {"faut", "falloir"}


def load_data():
    return pd.read_excel(DATA_FILE)


def preprocess(data):
    """Add the cleaned text, its raw tokens, and its lemmas with and without stopwords."""
    data = data.copy()

    # Normalise apostrophes and remove the leading "Il faut" imposed by the platform
    data["text_clean"] = (data["Proposition"]
                          .str.replace("’", "'").str.strip()
                          .str.replace(r"^il faut\s+", "", regex=True, case=False))

    # Raw tokens: lowercase words, letters only ("l'ia" -> "l", "ia")
    data["tokens"] = data["text_clean"].str.lower().str.findall(r"[a-zàâäçéèêëîïôöùûüÿœæ]+")

    # Lemmas: all of them (to measure the effect of lemmatization alone),
    # and without stopwords (the corpus used by the methods)
    lemmas_all, lemmas = [], []
    for doc in nlp.pipe(data["text_clean"], batch_size=64):
        words = [token for token in doc if token.is_alpha]
        lemmas_all.append([token.lemma_.lower() for token in words])
        lemmas.append([token.lemma_.lower() for token in words
                       if not (token.is_stop
                               or token.lower_ in EXTRA_STOPWORDS
                               or token.lemma_.lower() in EXTRA_STOPWORDS)])
    data["lemmas_all"] = lemmas_all
    data["lemmas"] = lemmas

    return data