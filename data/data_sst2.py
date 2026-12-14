"""
SST-2 sentiment data (stanfordnlp/sst2). No model calls.

  * load_train_draws(n_draws, n, seed) : n_draws mutually disjoint samples of n rows
        from the train split, each exactly n/2 per label. All draws are taken in one
        rng.choice without replacement (numpy seed `seed`), then partitioned, so no
        phrase appears in two draws.
  * load_val() : the full validation split (872 sentences, 428 neg / 444 pos), used
        as the single fixed test set. SST splits are by source sentence; no val
        sentence appears verbatim in train.

Train rows are phrase-level fragments (median ~11 words after the MIN_WORDS filter);
val rows are full sentences (median 19 words). Whitespace is stripped so the last
token is a real word/punctuation. Labels: 0 = negative, 1 = positive.
"""
import numpy as np
from datasets import load_dataset

DATASET   = "stanfordnlp/sst2"
N_SAMPLES = 1000
N_DRAWS   = 5
SEED      = 0
MIN_WORDS = 3   # SST-2 train has many 1-2 word phrases ("good", "the film"); too little context


def _load(split):
    ds = load_dataset(DATASET, split=split)
    return [s.strip() for s in ds["sentence"]], np.asarray(ds["label"]), np.asarray(ds["idx"])


def load_train_draws(n_draws: int = N_DRAWS, n: int = N_SAMPLES, seed: int = SEED):
    """Returns (texts, labels, original_idx, draw_id), each of length n_draws * n."""
    texts, labels, idx_all = _load("train")
    keep = np.array([len(t.split()) >= MIN_WORDS for t in texts])
    rng = np.random.default_rng(seed)

    per_label = {}
    for y in (0, 1):
        pool = np.flatnonzero(keep & (labels == y))
        per_label[y] = rng.choice(pool, size=n_draws * (n // 2), replace=False).reshape(n_draws, n // 2)

    chosen, draw_id = [], []
    for d in range(n_draws):
        rows = rng.permutation(np.concatenate([per_label[0][d], per_label[1][d]]))
        chosen.append(rows)
        draw_id.append(np.full(len(rows), d))
    chosen, draw_id = np.concatenate(chosen), np.concatenate(draw_id)
    return [texts[i] for i in chosen], labels[chosen], idx_all[chosen], draw_id


def load_val():
    """Returns (texts, labels, original_idx) for all 872 validation sentences."""
    return _load("validation")
