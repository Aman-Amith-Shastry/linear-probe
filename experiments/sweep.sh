#!/usr/bin/env bash
# Full reproduction: SST-2 sentiment probes on Llama-3.2-3B-Instruct.
# 5 disjoint training draws of 1000 train phrases; test set = 872 validation sentences.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python experiments/extract.py --split val --batch-size 16
uv run python experiments/extract.py --split train --n-draws 5 --n 1000 --batch-size 16
uv run python experiments/probe_sweep.py --n-null 3 --n-boot 2000
uv run python experiments/plot_probe.py
