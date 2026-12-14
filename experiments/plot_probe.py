"""
Plot per-layer probe accuracy from results/sst2_probe_linear_<model>.json. Computes nothing.

Left panel: test accuracy on the 872 SST-2 validation sentences against fraction of
depth l/L. Solid line = mean over training draws; shading = 95% bootstrap CI
(resampling draws and test sentences); thin lines = individual draws; dashed line =
label-permutation null mean; dotted grey line = majority-class baseline.

Right panel: paired difference acc[l] - acc[L] against the final layer, with its
95% bootstrap CI shaded; grey line at zero.

Usage:
    python experiments/plot_probe.py
    python experiments/plot_probe.py --tag Llama-3B
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_root = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="Llama-3B")
    args = p.parse_args()

    r = json.loads((_root / "results" / f"sst2_probe_linear_{args.tag}.json").read_text())
    x = np.array(r["depth_frac"])
    c = "C0"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for row in np.array(r["acc_per_draw"]).T:
        a1.plot(x, row, color=c, lw=0.5, alpha=0.35)
    a1.plot(x, r["acc_mean"], color=c, label=f"linear probe (mean of {r['n_draws']} draws)")
    a1.fill_between(x, r["acc_ci_lo"], r["acc_ci_hi"], color=c, alpha=0.2, label="95% bootstrap CI")
    a1.plot(x, r["null_mean"], color=c, ls="--", label="label-permutation null")
    a1.axhline(r["majority"], color="grey", ls=":", lw=0.8, label="majority class")
    a1.set_xlabel("layer depth (l / L)")
    a1.set_ylabel(f"test accuracy (n = {r['n_test']})")
    a1.set_title(f"SST-2 sentiment probe, last token, {args.tag}")
    a1.legend(fontsize=8)

    a2.plot(x, r["diff_final"], color=c)
    a2.fill_between(x, r["diff_final_ci_lo"], r["diff_final_ci_hi"], color=c, alpha=0.2)
    a2.axhline(0, color="grey", lw=0.8)
    a2.set_xlabel("layer depth (l / L)")
    a2.set_ylabel("acc[l] − acc[final layer]")
    a2.set_title("paired difference vs final layer")

    fig.tight_layout()
    out = _root / "results" / f"sst2_probe_acc_{args.tag}.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
