"""
SST-2 sentiment data (stanfordnlp/sst2). No model calls.

  * load_sample(n, seed) : n rows from the train split, exactly n/2 per label,
                           drawn uniformly without replacement with numpy seed `seed`.

Sentences are phrase-level fragments, lowercased, often with a trailing space;
we strip whitespace so the last token is a real word/punctuation, not a space.
Labels: 0 = negative, 1 = positive.
"""
import numpy as np
from datasets import load_dataset

DATASET   = "stanfordnlp/sst2"
SPLIT     = "train"
N_SAMPLES = 1000
SEED      = 0
MIN_WORDS = 3   # SST-2 train has many 1-2 word phrases ("good", "the film"); too little context


def load_sample(n: int = N_SAMPLES, seed: int = SEED) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Returns (texts, labels, original_idx), label-balanced."""
    ds = load_dataset(DATASET, split=SPLIT)
    texts = [s.strip() for s in ds["sentence"]]
    labels = np.asarray(ds["label"])
    idx_all = np.asarray(ds["idx"])
    keep = np.array([len(t.split()) >= MIN_WORDS for t in texts])

    rng = np.random.default_rng(seed)
    chosen = []
    for y in (0, 1):
        pool = np.flatnonzero(keep & (labels == y))
        chosen.append(rng.choice(pool, size=n // 2, replace=False))
    chosen = rng.permutation(np.concatenate(chosen))
    return [texts[i] for i in chosen], labels[chosen], idx_all[chosen]
