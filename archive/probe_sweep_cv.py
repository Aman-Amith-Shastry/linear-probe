"""
Per-layer linear sentiment probe on cached SST-2 activations, with a shuffled-label null.

Probe: logistic regression p(y=1 | h) = sigmoid(w^T z + b), z = (h - mu) / sigma,
w in R^d (d = 3072 for Llama-3B). L2-regularised with C fixed at --C for every
layer (not tuned per layer, so layers are compared at identical capacity).

Evaluation: stratified k-fold cross-validation (k = --folds, default 5). The N
examples are partitioned into k label-balanced folds; each fold serves once as the
held-out test fold while the probe is trained on the other k-1 folds
(N=1000, k=5: 800 train / 200 test per round). mu and sigma come from the
training split of each round only.

For each layer l (0 = embeddings, 1..L = block outputs) and each fold k:
  * acc         : test accuracy of the probe trained on true labels
  * null_acc    : test accuracy (against TRUE test labels) of the same probe trained
                  on a random permutation of the training labels; --n-null
                  permutations per fold. Mean is the chance floor (~0.5), spread is
                  the noise band.
  * selectivity : acc - null_acc. Named after Hewitt & Liang (2019), but their
                  control task assigns fixed random labels per word type and scores
                  on those control labels; this is a plain label-permutation null.

Fold assignment and permutations are seeded with --seed (default 0).
Reads activations/sst2_acts_<model>.npz; writes results/sst2_probe_linear_<model>.json
with per-fold raw accuracies alongside the means.

Usage:
    python experiments/probe_sweep.py
    python experiments/probe_sweep.py --tag Llama-3B --folds 5 --n-null 3 --C 0.01
"""
import argparse
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def fit_score(X_tr, y_tr, X_te, y_te, C):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X_tr), y_tr)
    return float(clf.score(sc.transform(X_te), y_te))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="Llama-3B")
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--n-null", type=int, default=3, help="label permutations per fold")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    d = np.load(_root / "activations" / f"sst2_acts_{args.tag}.npz")
    acts, y = d["acts"].astype(np.float32), d["labels"]
    N, Lp1, _ = acts.shape
    L = Lp1 - 1
    rng = np.random.default_rng(args.seed)
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(acts[:, 0], y))

    acc = np.zeros((Lp1, args.folds))
    null = np.zeros((Lp1, args.folds, args.n_null))
    for l in range(Lp1):
        X = acts[:, l]
        for k, (tr, te) in enumerate(folds):
            acc[l, k] = fit_score(X[tr], y[tr], X[te], y[te], args.C)
            for j in range(args.n_null):
                null[l, k, j] = fit_score(X[tr], rng.permutation(y[tr]), X[te], y[te], args.C)
        print(f"layer {l:>2} ({l / L:.2f})  acc {acc[l].mean():.3f}±{acc[l].std():.3f}  "
              f"null {null[l].mean():.3f}±{null[l].std():.3f}")

    out = {
        "tag": args.tag, "probe": "linear", "C": args.C, "folds": args.folds,
        "n_null": args.n_null, "seed": args.seed, "N": int(N), "L": int(L),
        "layer": list(range(Lp1)), "depth_frac": [l / L for l in range(Lp1)],
        "acc_mean": acc.mean(1).tolist(), "acc_std": acc.std(1).tolist(),
        "null_mean": null.mean((1, 2)).tolist(), "null_std": null.std((1, 2)).tolist(),
        "selectivity": (acc.mean(1) - null.mean((1, 2))).tolist(),
        "acc_raw": acc.tolist(), "null_raw": null.tolist(),
    }
    (_root / "results").mkdir(exist_ok=True)
    path = _root / "results" / f"sst2_probe_linear_{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    best = int(np.argmax(out["acc_mean"]))
    print(f"best layer {best} ({best / L:.2f} depth): {out['acc_mean'][best]:.3f}  -> {path}")


if __name__ == "__main__":
    main()
