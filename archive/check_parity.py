"""
ARCHIVED: one-off check run when extraction moved from HF forward hooks to TransformerLens.
Outputs are in archive/results/parity/. A rerun writes to results/.

Parity of TransformerLens (TransformerBridge) activations against the cached HF-hook
activations, on the 872 SST-2 validation sentences.

Re-extracts the validation set with the current local_model.py (TransformerBridge) from
the exact texts stored in activations/archive_hf/sst2-val_acts_<model>.npz, in the same
order and batch size, and compares to the stored HF-hook activations h_hf (produced by
archive/local_model_hf.py under transformers 5.8.1). HF training activations are read
from activations/archive_hf/sst2-train_acts_<model>.npz.

Per layer l (0 = embeddings, 1..L = block outputs), with h_i = activation of sentence i:
  * max_abs     : max_{i,j} |h_tl[i,l,j] - h_hf[i,l,j]|
  * rel_err     : median_i ||h_tl[i,l] - h_hf[i,l]|| / ||h_hf[i,l]||; the fp16 unit
                  roundoff 2^-11 ~ 4.9e-4 is the floor to compare against
  * min_cos     : min_i cos(h_tl[i,l], h_hf[i,l])
  * agree_tl_hf : for the probe trained on HF train draw d (same probe as
                  probe_sweep.py, C = --C), the fraction of test sentences whose predicted
                  label is the same on h_tl as on h_hf; averaged over draws
  * agree_draws : floor for agree_tl_hf. Fraction of test sentences on which probes
                  trained on two different HF draws agree (both on h_hf), averaged over
                  all draw pairs. Disagreement from switching extraction code should be
                  far below disagreement from resampling the training data.
  * acc_tl, acc_hf : test accuracy of those probes on h_tl vs h_hf, averaged over draws

Deterministic: no resampling; probes are the same L2 logistic regressions as probe_sweep.

Writes results/sst2-val_parity_tl-vs-hf_<model>.json (summaries),
results/sst2-val_parity_tl-vs-hf_<model>.npz (per-layer per-draw arrays). The
TransformerBridge activations are not saved: they are what extract.py --split val writes.

Usage:
    python archive/check_parity.py
    python archive/check_parity.py --model meta-llama/Llama-3.2-3B-Instruct --C 0.01
"""
import argparse
import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

_mp = argparse.ArgumentParser(add_help=False)
_mp.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
_margs, _ = _mp.parse_known_args()
os.environ["LINEAR_PROBE_MODEL"] = _margs.model

import itertools
import json

import numpy as np

import local_model as lm
from experiments.probe_sweep import fit_predict

FP16_ROUNDOFF = 2.0 ** -11   # unit roundoff of fp16, the floor for rel_err
# HF-hook activations, archived so re-running extract.py (now TransformerLens) cannot
# overwrite the reference this script compares against.
HF_DIR = _root / "activations" / "archive_hf"


def main():
    p = argparse.ArgumentParser(parents=[_mp])
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    tag = lm.model_tag()
    hf_val = np.load(HF_DIR / f"sst2-val_acts_{tag}.npz")
    hf_tr  = np.load(HF_DIR / f"sst2-train_acts_{tag}.npz")
    texts, y_te = [str(t) for t in hf_val["texts"]], hf_val["labels"]
    H_hf = hf_val["acts"].astype(np.float32)

    H_tl = np.empty_like(hf_val["acts"])
    for s in range(0, len(texts), args.batch_size):
        H_tl[s:s + args.batch_size] = lm.last_token_residuals(texts[s:s + args.batch_size]).numpy()
    H_tl = H_tl.astype(np.float32)

    D = H_tl - H_hf
    max_abs = np.abs(D).max((0, 2))
    rel_err = np.median(np.linalg.norm(D, axis=2) / np.linalg.norm(H_hf, axis=2), axis=0)
    cos = (H_tl * H_hf).sum(2) / (np.linalg.norm(H_tl, axis=2) * np.linalg.norm(H_hf, axis=2))
    min_cos = cos.min(0)

    A_tr, y_tr, draw = hf_tr["acts"].astype(np.float32), hf_tr["labels"], hf_tr["draw"]
    n_draws, Lp1 = int(draw.max()) + 1, H_hf.shape[1]
    pred_hf = np.zeros((Lp1, n_draws, len(y_te)), dtype=bool)
    pred_tl = np.zeros_like(pred_hf)
    for l in range(Lp1):
        for d in range(n_draws):
            m = draw == d
            prob = fit_predict(A_tr[m, l], y_tr[m], np.concatenate([H_hf[:, l], H_tl[:, l]]), args.C)
            pred_hf[l, d], pred_tl[l, d] = prob[:len(y_te)] > 0.5, prob[len(y_te):] > 0.5
        print(f"layer {l:>2}  max|d| {max_abs[l]:.2e}  rel {rel_err[l]:.2e}  min cos {min_cos[l]:.6f}  "
              f"agree {(pred_tl[l] == pred_hf[l]).mean():.4f}")

    agree_tl_hf = (pred_tl == pred_hf).mean(2)                                    # (Lp1, n_draws)
    pairs = list(itertools.combinations(range(n_draws), 2))
    agree_draws = np.stack([(pred_hf[:, a] == pred_hf[:, b]).mean(1) for a, b in pairs], 1)
    acc_hf, acc_tl = (pred_hf == y_te).mean(2), (pred_tl == y_te).mean(2)

    out = {
        "tag": tag, "model": lm.MODEL_ID, "n_test": len(y_te), "C": args.C, "n_draws": n_draws,
        "fp16_roundoff": FP16_ROUNDOFF, "layer": list(range(Lp1)),
        "max_abs": max_abs.tolist(), "rel_err": rel_err.tolist(), "min_cos": min_cos.tolist(),
        "agree_tl_hf": agree_tl_hf.mean(1).tolist(), "agree_draws": agree_draws.mean(1).tolist(),
        "acc_hf": acc_hf.mean(1).tolist(), "acc_tl": acc_tl.mean(1).tolist(),
        "n_flipped_total": int((pred_tl != pred_hf).sum()),
    }
    stem = _root / "results" / f"sst2-val_parity_tl-vs-hf_{tag}"
    with open(stem.with_suffix(".json"), "w") as f:
        json.dump(out, f, indent=2)
    np.savez(stem.with_suffix(".npz"), pred_hf=pred_hf, pred_tl=pred_tl, cos=cos,
             agree_tl_hf=agree_tl_hf, agree_draws=agree_draws, acc_hf=acc_hf, acc_tl=acc_tl)

    print(f"\nrel_err max over layers {rel_err.max():.2e} (fp16 roundoff {FP16_ROUNDOFF:.1e}); "
          f"min cos {min_cos.min():.6f}")
    print(f"prediction agreement TL vs HF: min over layers {agree_tl_hf.mean(1).min():.4f}; "
          f"draw-vs-draw floor: max over layers {agree_draws.mean(1).max():.4f}")
    print(f"|acc_tl - acc_hf| max over layers {np.abs(acc_tl - acc_hf).mean(1).max():.4f}; "
          f"{out['n_flipped_total']} flipped predictions of {pred_hf.size}  -> {stem}.json")


if __name__ == "__main__":
    main()
