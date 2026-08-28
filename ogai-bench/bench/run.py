"""
run.py
------
One config in, one JSONL line out.

This is deliberately the entire contract. A Daytona sandbox can run exactly
this with a config on stdin and append its line to shared results, so parallel
experimentation needs no extra machinery.

    python -m bench.run --config configs/baseline.json --out results.jsonl
    python -m bench.run --model random_forest --split random --tag leakage_demo
"""

from __future__ import annotations
import argparse, json, hashlib, time, sys, os
import numpy as np

from . import data as D
from . import models as M
from . import metrics as Q

DEFAULTS = {
    "data": ["Trainer.csv",
             "Predictor.csv"],
    "features": "raw4",
    "model": "random_forest",
    "params": {},
    "split": "chronological",
    "test_frac": 0.25,
    "subsample": 150_000,
    "seed": 0,
    "tag": "",
}

def run(cfg: dict) -> dict:
    cfg = {**DEFAULTS, **cfg}
    feats = D.FEATURE_SETS[cfg["features"]] if isinstance(cfg["features"], str) \
        else cfg["features"]

    t0 = time.time()
    df = D.load(cfg["data"], feats, subsample=cfg["subsample"], seed=cfg["seed"])
    train, test = D.split(df, how=cfg["split"], test_frac=cfg["test_frac"],
                          seed=cfg["seed"])

    Xtr, ytr = train[feats].values, train[D.TARGET].values
    Xte, yte = test[feats].values, test[D.TARGET].values

    model = M.build(cfg["model"], cfg["params"]).fit(Xtr, ytr)
    pred = model.predict(Xte)

    result = Q.evaluate(yte, pred, train_median=float(np.median(ytr)))
    result.update({
        "config": cfg,
        "n_train": len(train),
        "seconds": round(time.time() - t0, 2),
        "run_id": hashlib.md5(
            json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return result


def main():
    ap = argparse.ArgumentParser(description="Run one calibration experiment")
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--features")
    ap.add_argument("--split")
    ap.add_argument("--subsample", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()

    cfg = json.load(open(a.config)) if a.config else {}
    for k in ("model", "features", "split", "subsample"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.tag:
        cfg["tag"] = a.tag

    res = run(cfg)
    c = res["config"]
    print(f"[{c['model']:<14} {c['split']:<14} {c['features']:<12}] "
          f"{Q.headline(res)}  {res['seconds']}s", file=sys.stderr)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
