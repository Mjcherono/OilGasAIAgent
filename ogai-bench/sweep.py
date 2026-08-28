"""
sweep.py
--------
Expand a grid and run it. Locally by default; with --emit, print one shell
command per config so a sandbox orchestrator can fan them out.

    python sweep.py                      # run the default grid locally
    python sweep.py --emit > jobs.txt    # one job per line, for Daytona
"""
import argparse, itertools, json, subprocess, sys
from bench.run import run
from bench import metrics as Q

GRID = {
    "model": ["constant", "shipping_ols", "ridge", "random_forest",
              "extra_trees", "hist_gbr"],
    "features": ["raw4", "tgs_only"],
    "split": ["chronological"],
}

def expand(grid):
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, combo))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()

    cfgs = list(expand(GRID))
    if a.emit:
        for c in cfgs:
            flags = " ".join(f"--{k} {v}" for k, v in c.items())
            print(f"python -m bench.run {flags} --out {a.out}")
        return

    print(f"running {len(cfgs)} configs\n", file=sys.stderr)
    for c in cfgs:
        res = run(c)
        print(f"{c['model']:<15}{c['features']:<12}{Q.headline(res)}", file=sys.stderr)
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")

if __name__ == "__main__":
    main()
