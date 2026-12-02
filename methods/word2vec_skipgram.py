"""
Word2Vec (Skip-gram): parameters, then the shared code in word2vec.py.
"""

from word2vec import run_word2vec


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Hyperparameter grid: one model per combination
# vector_size : dimension of the word vectors
# window      : max distance between the current and the predicted word
# min_count   : words seen fewer times than this are ignored
# epochs      : passes over the corpus (default 5 is too low for 953 proposals)
GRID = {
    "vector_size": [50, 100],
    "window": [2, 3, 5],
    "min_count": [2, 3, 5],
    "epochs": 50,
}

# Words whose neighbours we inspect to judge each model, by theme
TEST_WORDS = [
    "enfant", "école", "éducation", "formation",
    "emploi", "travail", "entreprise",
    "santé",
    "environnement",
    "donnée",
]


run_word2vec(sg=1, grid=GRID, test_words=TEST_WORDS)   # 1 = Skip-gram
