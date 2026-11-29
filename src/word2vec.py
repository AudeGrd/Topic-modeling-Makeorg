"""Word2Vec training and analysis on the preprocessed corpus.

Initial exploration and model setup by Jeanne Cizeau (Word2Vec training, CBOW / Skip-gram,
PCA projection of word vectors); structured into reusable functions by Aude Guerand.

Input: the corpus built by preprocessing.add_lemma_columns, i.e. one list of lemmas
per proposal (df["lemmas"].tolist()).

Reproducibility: models are trained with a fixed seed and a single worker thread.
For a fully deterministic run, gensim also requires the PYTHONHASHSEED environment
variable to be set before Python starts (e.g. PYTHONHASHSEED=0); the run scripts in
scripts/ set it automatically.

This module contains code only: no data and no results.
"""

from itertools import product

import matplotlib.pyplot as plt
import pandas as pd
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

SEED = 42

# Shared test words, so that CBOW and Skip-gram results stay comparable.
# Provisional (Anne-Cécile: frequent but not the most frequent words);
# to finalise from outputs/eda/04_top_lemmas_no_stopwords.csv.
TEST_WORDS = ["enfant", "école", "éducation", "santé", "emploi", "travail",
              "donnée", "formation", "entreprise", "environnement"]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_word2vec(corpus, sg=1, vector_size=100, window=5, min_count=5, epochs=50, seed=SEED):
    """Train one Word2Vec model.

    corpus: list of token lists (one per proposal).
    sg: 0 for CBOW, 1 for Skip-gram.
    vector_size: dimension of the word vectors.
    window: maximum distance between the central word and a context word, within a proposal.
    min_count: minimum number of occurrences for a word to get a vector (a frequency, not a length).
    epochs: number of passes over the corpus (gensim's default, 5, is too low for a small corpus).
    """
    return Word2Vec(
        sentences=corpus,
        sg=sg,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
        seed=seed,
        workers=1,
    )


def config_name(params):
    """Short readable name for a configuration, e.g. 'sg1_d100_w3_mc3_e50'."""
    return (f"sg{params['sg']}_d{params['vector_size']}_w{params['window']}"
            f"_mc{params['min_count']}_e{params['epochs']}")


def param_grid(**values):
    """All combinations of hyperparameter values, as a list of dicts.

    Example: param_grid(sg=[1], vector_size=[50, 100], window=[2, 5], min_count=[3], epochs=[50])
    """
    keys = list(values)
    return [dict(zip(keys, combo)) for combo in product(*(values[k] for k in keys))]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def neighbours_table(model, test_words, topn=10):
    """Nearest neighbours (cosine similarity) of each test word, one row per neighbour.

    Test words missing from the model's vocabulary (too rare for min_count) get one row
    marked '(not in vocabulary)'.
    """
    rows = []
    for word in test_words:
        if word not in model.wv:
            rows.append({"test_word": word, "rank": None,
                         "neighbour": "(not in vocabulary)", "similarity": None})
            continue
        for rank, (neighbour, similarity) in enumerate(model.wv.most_similar(word, topn=topn), start=1):
            rows.append({"test_word": word, "rank": rank,
                         "neighbour": neighbour, "similarity": round(similarity, 3)})
    return pd.DataFrame(rows)


def run_grid(corpus, grid, test_words, topn=10):
    """Train one model per configuration and collect the neighbours of the test words.

    Returns:
    - neighbours: long table, one row per (configuration, test word, neighbour);
    - summary: one row per configuration (parameters, vocabulary size, test words found);
    - models: dict {configuration name: trained model}.
    """
    tables, summary, models = [], [], {}
    for params in grid:
        name = config_name(params)
        model = train_word2vec(corpus, **params)
        models[name] = model

        table = neighbours_table(model, test_words, topn)
        table.insert(0, "config", name)
        tables.append(table)

        summary.append({
            "config": name,
            **params,
            "vocabulary_size": len(model.wv),
            "test_words_found": sum(w in model.wv for w in test_words),
        })
    return pd.concat(tables, ignore_index=True), pd.DataFrame(summary), models


def neighbours_wide(neighbours):
    """One row per (test word, rank), one column per configuration: easy to compare by eye.

    Each cell reads 'neighbour (similarity)'.
    """
    found = neighbours.dropna(subset=["rank"]).copy()
    found["cell"] = found["neighbour"] + " (" + found["similarity"].map("{:.2f}".format) + ")"
    found["rank"] = found["rank"].astype(int)
    return found.pivot_table(index=["test_word", "rank"], columns="config",
                             values="cell", aggfunc="first")


def word_frequencies(corpus, words):
    """Number of occurrences of each word in the corpus (to check test words against min_count)."""
    counts = pd.Series([token for tokens in corpus for token in tokens]).value_counts()
    return pd.Series({w: int(counts.get(w, 0)) for w in words}, name="count")


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_words_2d(model, test_words, topn=5, title=None):
    """PCA projection of the test words and their nearest neighbours.

    Only these words are plotted: annotating the whole vocabulary is unreadable.
    Test words are shown in red, neighbours in grey.
    """
    words = [w for w in test_words if w in model.wv]
    neighbours = [n for w in words for n, _ in model.wv.most_similar(w, topn=topn)]
    selected = list(dict.fromkeys(words + neighbours))  # keep order, drop duplicates

    coords = PCA(n_components=2, random_state=SEED).fit_transform(model.wv[selected])

    fig, ax = plt.subplots(figsize=(9, 7))
    for (x, y), word in zip(coords, selected):
        is_test = word in words
        ax.scatter(x, y, s=40 if is_test else 15, color="tab:red" if is_test else "grey")
        ax.annotate(word, (x, y), fontsize=10 if is_test else 8,
                    fontweight="bold" if is_test else "normal",
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title(title or "Test words and their nearest neighbours (PCA)")
    ax.grid(alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# Run a grid and export the results (shared by the CBOW and Skip-gram scripts)
# ---------------------------------------------------------------------------

def run_and_export(corpus, sg, grid_values, output_dir, test_words=TEST_WORDS):
    """Train one model per combination of grid_values and save the results.

    Writes in output_dir:
    - word2vec_<cbow|skipgram>.xlsx with the sheets summary, neighbours_wide,
      neighbours_long and test_words;
    - figures_<cbow|skipgram>/<config>.png: 2D projection for each model.
    """
    name = "skipgram" if sg == 1 else "cbow"
    output_dir.mkdir(parents=True, exist_ok=True)

    grid = param_grid(sg=[sg], **grid_values)
    print(f"{name}: training {len(grid)} models...")
    neighbours, summary, models = run_grid(corpus, grid, test_words)

    excel_path = output_dir / f"word2vec_{name}.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        neighbours_wide(neighbours).to_excel(writer, sheet_name="neighbours_wide")
        neighbours.to_excel(writer, sheet_name="neighbours_long", index=False)
        word_frequencies(corpus, test_words).to_frame().to_excel(writer, sheet_name="test_words")

    figures_dir = output_dir / f"figures_{name}"
    figures_dir.mkdir(exist_ok=True)
    for config, model in models.items():
        fig = plot_words_2d(model, test_words, title=config)
        fig.savefig(figures_dir / f"{config}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"{name}: results saved to {excel_path}")
    return neighbours, summary
