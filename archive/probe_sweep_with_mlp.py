"""
Per-layer sentiment probe on cached SST-2 activations, with a shuffled-label null.

For each layer l (0 = embeddings, 1..L = block outputs) and each of K stratified folds:
  * acc      : held-out accuracy of a probe trained on (acts[train, l], labels[train])
  * null_acc : same probe, same folds, but trained on a random permutation of
               labels[train]; evaluated on the TRUE test labels. Its mean is the
               floor (≈0.5) that `acc` must clear, and its spread is the noise band.
  * selectivity = acc - null_acc  (Hewitt & Liang, 2019)

Probe types (--hidden):
  * 0  : linear probe, L2 logistic regression, C fixed at --C (not tuned per layer,
         so layers are compared under identical capacity)
  * h>0: one-hidden-layer MLP with h ReLU units. Nonlinear comparison only: if MLP
         >> linear at a layer, the feature is present but not linearly readable.

Features are z-scored with train-fold statistics only. Folds and permutations are
seeded with --seed (default 0). Layers are also reported as fraction of depth l/L.

Reads activations/sst2_acts_<model>.npz; writes results/sst2_probe_<probe>_<model>.json
with per-fold raw accuracies alongside the means.

Usage:
    python experiments/probe_sweep.py
    python experiments/probe_sweep.py --hidden 256
    python experiments/probe_sweep.py --tag Llama-3B --folds 5 --n-null 3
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
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def make_probe(hidden: int, C: float, seed: int):
    if hidden == 0:
        return LogisticRegression(C=C, max_iter=2000)
    return MLPClassifier(hidden_layer_sizes=(hidden,), alpha=1.0 / C, max_iter=500,
                         early_stopping=True, random_state=seed)


def fit_score(X_tr, y_tr, X_te, y_te, hidden, C, seed):
    sc = StandardScaler().fit(X_tr)
    clf = make_probe(hidden, C, seed).fit(sc.transform(X_tr), y_tr)
    return float(clf.score(sc.transform(X_te), y_te))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="Llama-3B")
    p.add_argument("--hidden", type=int, default=0)
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--n-null", type=int, default=3, help="label permutations per fold")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    d = np.load(_root / "activations" / f"sst2_acts_{args.tag}.npz")
    acts, y = d["acts"].astype(np.float32), d["labels"]
    N, Lp1, _ = acts.shape
    L = Lp1 - 1
    probe_name = "linear" if args.hidden == 0 else f"mlp{args.hidden}"
    rng = np.random.default_rng(args.seed)
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(acts[:, 0], y))

    acc = np.zeros((Lp1, args.folds))
    null = np.zeros((Lp1, args.folds, args.n_null))
    for l in range(Lp1):
        X = acts[:, l]
        for k, (tr, te) in enumerate(folds):
            acc[l, k] = fit_score(X[tr], y[tr], X[te], y[te], args.hidden, args.C, args.seed)
            for j in range(args.n_null):
                null[l, k, j] = fit_score(X[tr], rng.permutation(y[tr]), X[te], y[te],
                                          args.hidden, args.C, args.seed)
        print(f"layer {l:>2} ({l / L:.2f})  acc {acc[l].mean():.3f}±{acc[l].std():.3f}  "
              f"null {null[l].mean():.3f}±{null[l].std():.3f}")

    out = {
        "tag": args.tag, "probe": probe_name, "C": args.C, "folds": args.folds,
        "n_null": args.n_null, "seed": args.seed, "N": int(N), "L": int(L),
        "layer": list(range(Lp1)), "depth_frac": [l / L for l in range(Lp1)],
        "acc_mean": acc.mean(1).tolist(), "acc_std": acc.std(1).tolist(),
        "null_mean": null.mean((1, 2)).tolist(), "null_std": null.std((1, 2)).tolist(),
        "selectivity": (acc.mean(1) - null.mean((1, 2))).tolist(),
        "acc_raw": acc.tolist(), "null_raw": null.tolist(),
    }
    (_root / "results").mkdir(exist_ok=True)
    path = _root / "results" / f"sst2_probe_{probe_name}_{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    best = int(np.argmax(out["acc_mean"]))
    print(f"best layer {best} ({best / L:.2f} depth): {out['acc_mean'][best]:.3f}  -> {path}")


if __name__ == "__main__":
    main()
