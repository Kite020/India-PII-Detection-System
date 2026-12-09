#!/usr/bin/env python3
"""Reproduce the class-incremental-learning results.

    python scripts/run_cil_benchmark.py --seeds 3 --out docs
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from macie_plus_plus.ml import benchmark, trainer

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--out", default="docs")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
runs = []
t0 = time.time()
for sd in range(a.seeds):
    runs.append(benchmark.run(seed=sd))
    print(f"seed {sd} done ({time.time()-t0:.0f}s)", flush=True)
agg = benchmark.aggregate(runs)
md = benchmark.to_markdown(agg, a.seeds)
with open(os.path.join(a.out, "cil_results.json"), "w") as fh:
    json.dump({"aggregate": agg, "runs": runs}, fh, indent=2)
with open(os.path.join(a.out, "cil_results.md"), "w") as fh:
    fh.write(md + "\n")
benchmark.save_plot(runs, os.path.join(a.out, "cil_results.png"))
print(md)
