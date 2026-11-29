"""CBOW (sg=0): train Word2Vec over a grid of hyperparameters and export the results.

Usage, from the project root (PowerShell):
    $env:PYTHONHASHSEED=0; python -m scripts.run_word2vec_cbow

Outputs in outputs/word2vec/ (ignored by Git): word2vec_cbow.xlsx and figures_cbow/.
Test words are shared with the Skip-gram script (src/word2vec.py, TEST_WORDS).
"""

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows

from src import word2vec as w2v
from src.preprocessing import PROJECT_ROOT, add_clean_columns, add_lemma_columns, load_data

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "word2vec"

# CBOW grid: adjust freely, each value list is iterated over.
GRID_VALUES = {
    "vector_size": [50, 100],
    "window": [2, 3, 5],
    "min_count": [2, 3, 5],
    "epochs": [50],
}


def main():
    corpus = add_lemma_columns(add_clean_columns(load_data()))["lemmas"].tolist()
    w2v.run_and_export(corpus, sg=0, grid_values=GRID_VALUES, output_dir=OUTPUT_DIR)


if __name__ == "__main__":
    main()
