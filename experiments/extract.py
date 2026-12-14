"""
Cache last-token residual-stream activations for SST-2, all layers at once.

For each sentence x_i (raw text, BOS prepended by the tokenizer, no chat template):
  * acts[i, l, :] : residual stream at the final real token of x_i.
                    l = 0 is the token embedding; l = 1..L is the output of block l-1.
  * labels[i]     : SST-2 label (0 neg, 1 pos)
  * draw[i]       : (train only) which of the --n-draws disjoint training draws x_i is in

One forward pass yields every layer, so cost is independent of how many layers
are probed. --split train: --n-draws disjoint label-balanced draws of --n rows,
seed --seed (default 0). --split val: all 872 validation sentences (the test set).
Wall-clock per pass is recorded in the output so timing can be reported.

Writes activations/sst2-<split>_acts_<model>.npz (gitignored) and
results/sst2-<split>_extract_timing_<model>.json.

Usage:
    python experiments/extract.py --split train --n-draws 5 --n 1000
    python experiments/extract.py --split val
    python experiments/extract.py --model meta-llama/Llama-3.2-3B
"""
import argparse
import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

_mp = argparse.ArgumentParser(add_help=False)
_mp.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
_mp.add_argument("--quantize", default="", choices=["", "int8", "int4"])
_margs, _ = _mp.parse_known_args()
os.environ["LINEAR_PROBE_MODEL"]    = _margs.model
os.environ["LINEAR_PROBE_QUANTIZE"] = _margs.quantize

import json
import time

import numpy as np
import torch

import local_model as lm
from data.data_sst2 import load_train_draws, load_val

WARMUP_BATCHES = 2  # MPS compiles kernels on first calls; exclude from timing


def main():
    p = argparse.ArgumentParser(parents=[_mp])
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--n", type=int, default=1000, help="rows per training draw")
    p.add_argument("--n-draws", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    tag = lm.model_tag()
    if args.split == "train":
        texts, labels, idx, draw = load_train_draws(args.n_draws, args.n, args.seed)
    else:
        texts, labels, idx = load_val()
        draw = np.zeros(len(texts), dtype=int)
    print(f"{tag}: {len(texts)} sentences, L={lm.n_layers}, d={lm.d_model}, device={lm._device}")

    acts = np.empty((len(texts), lm.n_layers + 1, lm.d_model), dtype=np.float16)
    batch_times = []
    t0 = time.perf_counter()
    for b, s in enumerate(range(0, len(texts), args.batch_size)):
        tb = time.perf_counter()
        acts[s:s + args.batch_size] = lm.last_token_residuals(texts[s:s + args.batch_size]).numpy()
        if lm._device == "mps":
            torch.mps.synchronize()
        batch_times.append(time.perf_counter() - tb)
        if b % 10 == 0:
            print(f"  {s + args.batch_size:>5}/{len(texts)}  {batch_times[-1]:.2f}s/batch")
    total = time.perf_counter() - t0

    steady = np.array(batch_times[WARMUP_BATCHES:]) if len(batch_times) > WARMUP_BATCHES else np.array(batch_times)
    per_ex = float(steady.mean() / args.batch_size)
    n_tok = [len(lm.tokenizer(t)["input_ids"]) for t in texts]
    timing = {
        "model": lm.MODEL_ID, "tag": tag, "split": args.split, "device": lm._device, "n": len(texts),
        "batch_size": args.batch_size, "total_s": total,
        "steady_s_per_example": per_ex, "est_s_per_1000": per_ex * 1000,
        "tokens_mean": float(np.mean(n_tok)), "tokens_max": int(np.max(n_tok)),
        "acts_shape": list(acts.shape), "acts_MB": acts.nbytes / 1e6,
    }
    print(json.dumps(timing, indent=2))

    if not np.isfinite(acts.astype(np.float32)).all():
        print("WARNING: non-finite activations (fp16 overflow?)")

    (_root / "activations").mkdir(exist_ok=True)
    (_root / "results").mkdir(exist_ok=True)
    np.savez(_root / "activations" / f"sst2-{args.split}_acts_{tag}.npz",
             acts=acts, labels=labels, idx=idx, draw=draw, texts=np.array(texts),
             seed=args.seed, model=lm.MODEL_ID)
    with open(_root / "results" / f"sst2-{args.split}_extract_timing_{tag}.json", "w") as f:
        json.dump(timing, f, indent=2)


if __name__ == "__main__":
    main()
