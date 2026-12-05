"""Table of finished runs: mean over the hospitals of the final test metrics, mean +- SD over seeds per budget.

    python scripts/summarise.py runs/iamata25_b*_seed*
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

rows = defaultdict(list)
for run in map(Path, sys.argv[1:]):
    summary = run / "summary.json"
    if not summary.exists():
        print(f"skipped {run} (no summary.json: unfinished)")
        continue
    s = json.loads(summary.read_text())
    rows[s["stream"], s["budget"]].append((s["seed"], s["hospitals"], s["final"]))


def fmt(values):
    return f"{statistics.mean(values):6.2f} +- {statistics.stdev(values):4.2f}" if len(values) > 1 else f"{values[0]:6.2f}"


print(f"{'stream':8} {'budget':>6} {'seeds':>5} {'hospitals':>9}   {'balanced acc.':>15}   {'AUROC':>15}   {'accuracy':>15}")
for (stream, budget), runs in sorted(rows.items()):
    finals = [f for _, _, f in runs]
    print(f"{stream:8} {budget:>5}% {len(runs):>5} {runs[0][1]:>9}   {fmt([f['balanced_accuracy'] for f in finals]):>15}   "
          f"{fmt([f['auroc'] for f in finals]):>15}   {fmt([f['accuracy'] for f in finals]):>15}")
