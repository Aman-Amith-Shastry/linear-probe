"""
Per-layer linear sentiment probe: 5 disjoint training draws, one fixed test set.

Probe: logistic regression p(y=1 | h) = sigmoid(w^T z + b), z = (h - mu) / sigma,
w in R^d (d = 3072 for Llama-3B). L2-regularised with C fixed at --C for every
layer (not tuned per layer, so layers are compared at identical capacity).
mu and sigma come from the training draw only.

Data:
  * training draws : --n-draws mutually disjoint, label-balanced samples of 1000
                     SST-2 train phrases (activations/sst2-train_acts_<model>.npz).
  * test set       : the full SST-2 validation split, 872 sentences, identical for
                     every layer and every draw (activations/sst2-val_acts_<model>.npz).
Train rows are phrases, test rows are full sentences, so test accuracy includes
a phrase -> sentence transfer.

For each layer l (0 = embeddings, 1..L = block outputs) and each draw d:
  * correct[l, d, i] : whether the probe trained on draw d classifies test sentence i
  * acc[l, d]        : mean_i correct[l, d, i]
  * null_acc[l,d,j]  : test accuracy (against TRUE test labels) of the probe trained on
                       draw d with its labels permuted (balance preserved); --n-null
                       permutations per draw. A plain label-permutation null, not the
                       Hewitt & Liang (2019) control task.

Summaries per layer:
  * acc_mean       : mean over draws of acc[l, d]
  * acc_std_draws  : std over draws (training-sample variability alone)
  * acc_ci         : 95% percentile bootstrap CI of acc_mean. Each of --n-boot resamples
                     draws the training draws AND the test sentences with replacement,
                     so the interval covers both sources of variance. The same resample
                     indices are used for every layer, which makes layer differences paired.
  * diff_final     : acc_mean[l] - acc_mean[L], the pre-specified comparison against the
                     final layer, with its paired 95% bootstrap CI and a two-sided
                     bootstrap p-value (2 * min(P(diff <= 0), P(diff >= 0))).
  * peak           : argmax_l acc_mean and its diff vs the final layer. The peak is chosen
                     on the test set, so its diff is optimistically biased; peak_freq gives
                     how often each layer is the argmax across bootstrap resamples.
  * majority       : accuracy of always predicting the test-set majority class.

Seeds: label permutations use default_rng([--seed, 0]); bootstrap uses
default_rng([--seed, 1]). Default --seed 0.

Writes results/sst2_probe_linear_<model>.json (summaries) and
results/sst2_probe_linear_<model>.npz (correct, prob, acc, null_acc, boot_acc).

Usage:
    python experiments/probe_sweep.py
    python experiments/probe_sweep.py --tag Llama-3B --n-null 3 --n-boot 2000 --C 0.01
"""
import argparse
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fit_predict(X_tr, y_tr, X_te, C):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X_tr), y_tr)
    return clf.predict_proba(sc.transform(X_te))[:, 1]


def ci95(x, axis=0):
    lo, hi = np.percentile(x, [2.5, 97.5], axis=axis)
    return lo, hi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="Llama-3B")
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--n-null", type=int, default=3, help="label permutations per draw")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tr = np.load(_root / "activations" / f"sst2-train_acts_{args.tag}.npz")
    te = np.load(_root / "activations" / f"sst2-val_acts_{args.tag}.npz")
    A_tr, y_tr, draw = tr["acts"].astype(np.float32), tr["labels"], tr["draw"]
    A_te, y_te = te["acts"].astype(np.float32), te["labels"]
    n_draws = int(draw.max()) + 1
    Lp1, L, n_te = A_tr.shape[1], A_tr.shape[1] - 1, len(y_te)
    majority = float(max(y_te.mean(), 1 - y_te.mean()))

    rng_null = np.random.default_rng([args.seed, 0])
    rng_boot = np.random.default_rng([args.seed, 1])

    prob = np.zeros((Lp1, n_draws, n_te), dtype=np.float32)
    null_acc = np.zeros((Lp1, n_draws, args.n_null))
    for l in range(Lp1):
        for d in range(n_draws):
            m = draw == d
            X, y = A_tr[m, l], y_tr[m]
            prob[l, d] = fit_predict(X, y, A_te[:, l], args.C)
            for j in range(args.n_null):
                pn = fit_predict(X, rng_null.permutation(y), A_te[:, l], args.C)
                null_acc[l, d, j] = ((pn > 0.5) == y_te).mean()
        acc_l = ((prob[l] > 0.5) == y_te).mean(1)
        print(f"layer {l:>2} ({l / L:.2f})  acc {acc_l.mean():.3f} (draws {acc_l.min():.3f}-{acc_l.max():.3f})  "
              f"null {null_acc[l].mean():.3f}")

    correct = (prob > 0.5) == y_te                     # (Lp1, n_draws, n_te)
    acc = correct.mean(2)                              # (Lp1, n_draws)

    # Two-level bootstrap as weights: resampled draw counts x resampled sentence counts.
    Wd = np.stack([np.bincount(rng_boot.integers(0, n_draws, n_draws), minlength=n_draws)
                   for _ in range(args.n_boot)]) / n_draws
    Wi = np.stack([np.bincount(rng_boot.integers(0, n_te, n_te), minlength=n_te)
                   for _ in range(args.n_boot)]) / n_te
    boot_acc = np.einsum("bd,ldi,bi->bl", Wd, correct.astype(np.float64), Wi)   # (B, Lp1)

    acc_mean = acc.mean(1)
    lo, hi = ci95(boot_acc)
    diff = boot_acc - boot_acc[:, [L]]
    d_lo, d_hi = ci95(diff)
    d_p = np.minimum(1.0, 2 * np.minimum((diff <= 0).mean(0), (diff >= 0).mean(0)))
    d_p[L] = 1.0
    peak = int(np.argmax(acc_mean))
    peak_freq = np.bincount(boot_acc.argmax(1), minlength=Lp1) / args.n_boot

    out = {
        "tag": args.tag, "probe": "linear", "C": args.C, "n_draws": n_draws,
        "n_train_per_draw": int((draw == 0).sum()), "n_test": n_te,
        "n_null": args.n_null, "n_boot": args.n_boot, "seed": args.seed, "L": L,
        "majority": majority,
        "layer": list(range(Lp1)), "depth_frac": [l / L for l in range(Lp1)],
        "acc_mean": acc_mean.tolist(), "acc_std_draws": acc.std(1).tolist(),
        "acc_ci_lo": lo.tolist(), "acc_ci_hi": hi.tolist(),
        "acc_per_draw": acc.tolist(),
        "null_mean": null_acc.mean((1, 2)).tolist(), "null_std": null_acc.std((1, 2)).tolist(),
        "null_max": null_acc.max((1, 2)).tolist(),
        "diff_final": (acc_mean - acc_mean[L]).tolist(),
        "diff_final_ci_lo": d_lo.tolist(), "diff_final_ci_hi": d_hi.tolist(),
        "diff_final_p": d_p.tolist(),
        "peak_layer": peak, "peak_depth_frac": peak / L,
        "peak_diff_final": float(acc_mean[peak] - acc_mean[L]),
        "peak_diff_final_ci": [float(d_lo[peak]), float(d_hi[peak])],
        "peak_freq": peak_freq.tolist(),
    }
    (_root / "results").mkdir(exist_ok=True)
    stem = _root / "results" / f"sst2_probe_linear_{args.tag}"
    with open(stem.with_suffix(".json"), "w") as f:
        json.dump(out, f, indent=2)
    np.savez(stem.with_suffix(".npz"), correct=correct, prob=prob.astype(np.float16),
             acc=acc, null_acc=null_acc, boot_acc=boot_acc, y_test=y_te)

    print(f"\nmajority baseline {majority:.3f}; null mean over layers {null_acc.mean():.3f}, "
          f"max {null_acc.max():.3f}")
    print(f"final layer {L}: {acc_mean[L]:.3f} [{lo[L]:.3f}, {hi[L]:.3f}]")
    print(f"peak layer {peak} ({peak / L:.2f}): {acc_mean[peak]:.3f} [{lo[peak]:.3f}, {hi[peak]:.3f}]  "
          f"diff vs final {acc_mean[peak] - acc_mean[L]:+.3f} [{d_lo[peak]:+.3f}, {d_hi[peak]:+.3f}] "
          f"p={d_p[peak]:.3f}  (peak chosen on test set)")
    top = np.argsort(peak_freq)[::-1][:5]
    print("bootstrap argmax frequency: " + ", ".join(f"L{t}:{peak_freq[t]:.2f}" for t in top))
    sig = [l for l in range(L) if d_hi[l] < 0 or d_lo[l] > 0]
    print(f"layers whose diff vs final excludes 0: {sig}  -> {stem}.json")


if __name__ == "__main__":
    main()
