"""
Word2Vec on the Make.org proposals: code shared by word2vec_skipgram.py and word2vec_cbow.py.

Each of those files sets its own parameters and calls run_word2vec.
"""

import sys
import zlib
from itertools import product
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))  # so that utils/ is found from methods/
from utils.preprocessing import load_data, preprocess


def stable_hash(text):
    """Same hash at every run, so results are reproducible without PYTHONHASHSEED."""
    return zlib.crc32(text.encode())


def run_word2vec(sg, grid, test_words):
    """Train one model per combination of the grid, then export neighbours and figures.

    sg: 0 for CBOW, 1 for Skip-gram.
    """
    arch = "skipgram" if sg == 1 else "cbow"
    output_dir = ROOT / "outputs" / "word2vec" / arch
    output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------------

    # Shared pipeline: spaCy md, lemmas, stopwords
    data = preprocess(load_data())
    preprocessed_prop = data["lemmas"].tolist()

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    rows = []
    for vector_size, window, min_count in product(grid["vector_size"], grid["window"], grid["min_count"]):
        name = f"vs{vector_size}_w{window}_mc{min_count}"
        model = Word2Vec(sentences=preprocessed_prop, sg=sg, vector_size=vector_size,
                         window=window, min_count=min_count, epochs=grid["epochs"],
                         seed=42, workers=1, hashfxn=stable_hash)

        # Evaluate the model: 10 nearest neighbours of each test word
        for word in test_words:
            if word not in model.wv:
                continue
            for rank, (neighbour, sim) in enumerate(model.wv.most_similar(word, topn=10), 1):
                rows.append({"model": name, "word": word, "rank": rank,
                             "neighbour": neighbour, "similarity": round(sim, 3)})

        # Plot the test words and their 5 nearest neighbours (PCA to 2 dimensions)
        words = [w for w in test_words if w in model.wv]
        words += [n for w in words for n, _ in model.wv.most_similar(w, topn=5)]
        words = sorted(set(words))
        result = PCA(n_components=2).fit_transform(model.wv[words])

        plt.figure(figsize=(10, 8))
        plt.scatter(result[:, 0], result[:, 1])
        for i, word in enumerate(words):
            plt.annotate(word, xy=(result[i, 0], result[i, 1]), fontsize=10)
        plt.title(f"{arch} {name}")
        plt.grid()
        plt.savefig(output_dir / f"{name}.png", dpi=150)
        plt.close()

    # -----------------------------------------------------------------------
    # Export
    # -----------------------------------------------------------------------

    # Neighbours: one column per model, to compare them side by side
    neighbours = pd.DataFrame(rows)
    wide = neighbours.pivot_table(index=["word", "rank"], columns="model",
                                  values="neighbour", aggfunc="first")
    wide.to_excel(output_dir / f"word2vec_{arch}.xlsx")

    print(f"Done: {output_dir}")
