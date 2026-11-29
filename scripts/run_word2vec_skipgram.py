"""Skip-gram (sg=1): train Word2Vec over a grid of hyperparameters and export the results.

Usage, from the project root:
    python -m scripts.run_word2vec_skipgram

For reproducible results, gensim needs PYTHONHASHSEED to be set before Python starts:
if it is not, the script relaunches itself with PYTHONHASHSEED=0 (nothing to do by hand).

Outputs in outputs/word2vec/ (ignored by Git): word2vec_skipgram.xlsx and figures_skipgram/.
Test words are shared with the CBOW script (src/word2vec.py, TEST_WORDS).
"""

import os
import subprocess
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    sys.exit(subprocess.run([sys.executable, "-m", "scripts.run_word2vec_skipgram", *sys.argv[1:]], env=env).returncode)

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save figures without opening windows

from src import word2vec as w2v  # noqa: E402
from src.preprocessing import PROJECT_ROOT, add_clean_columns, add_lemma_columns, load_data  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "word2vec"

# Skip-gram grid: adjust freely, each value list is iterated over.
GRID_VALUES = {
    "vector_size": [50, 100],
    "window": [2, 3, 5],
    "min_count": [2, 3, 5],
    "epochs": [50],
}


def main():
    corpus = add_lemma_columns(add_clean_columns(load_data()))["lemmas"].tolist()
    w2v.run_and_export(corpus, sg=1, grid_values=GRID_VALUES, output_dir=OUTPUT_DIR)


if __name__ == "__main__":
    main()
