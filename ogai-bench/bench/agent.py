"""
agent.py
--------
Propose a feature transform, gate it, score it on the honest scoreboard, feed
the result back, repeat.

    python -m bench.agent --iters 6
    python -m bench.agent --iters 10 --proposer llm

The reward is detection F1 at 2.5 ppm on a chronological holdout, with a
constant baseline scored on the same split. That choice is what stops this from
being theatre: an agent optimising a leaky metric finds better leaks, so the
scoreboard has to be the thing you trust least willing to move.

Rejected candidates stay in the history with their rejection reason, so the
proposer learns that look-ahead is a dead end rather than rediscovering it.
"""

from __future__ import annotations
import argparse, json, time
import numpy as np

from . import data as D, models as M, metrics as Q, proposers as P
from .sandbox import prepare, RejectedTransform

BASE_FEATURES = D.FEATURE_SETS["raw4"]


def score_candidate(df, src, model_name="hist_gbr", test_frac=0.25):
    fn, new_cols = prepare(src, df)
    work = fn(df.copy())

    feats = BASE_FEATURES + new_cols
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=feats + [D.TARGET])
    if len(work) < 5000:
        raise RejectedTransform("transform destroyed too many rows")

    train, test = D.split(work, how="chronological", test_frac=test_frac)
    model = M.build(model_name).fit(train[feats].values, train[D.TARGET].values)
    pred = model.predict(test[feats].values)
    res = Q.evaluate(test[D.TARGET].values, pred,
                     train_median=float(np.median(train[D.TARGET].values)))
    res["new_columns"] = new_cols
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--proposer", default="scripted", choices=["scripted", "llm"])
    ap.add_argument("--subsample", type=int, default=120_000)
    ap.add_argument("--model", default="hist_gbr")
    ap.add_argument("--out", default="agent_results.jsonl")
    a = ap.parse_args()

    df = D.load(["Trainer.csv", "Predictor.csv"],
                BASE_FEATURES, subsample=a.subsample)

    # Control: no derived features at all. Everything must beat this.
    train, test = D.split(df, how="chronological")
    ctrl_model = M.build(a.model).fit(train[BASE_FEATURES].values,
                                      train[D.TARGET].values)
    ctrl = Q.evaluate(test[D.TARGET].values,
                      ctrl_model.predict(test[BASE_FEATURES].values),
                      float(np.median(train[D.TARGET].values)))
    ctrl_f1 = ctrl["detection"]["thr_2.5"]["model"]["f1"]
    print(f"control (raw features only): F1={ctrl_f1:.3f} "
          f"skill={ctrl['skill']['skill_rmse']:+.3f}\n")

    proposer = P.get(a.proposer)
    history, best = [], {"f1": ctrl_f1, "name": "control"}

    for i in range(1, a.iters + 1):
        got = proposer.propose(history)
        if got is None:
            print("proposer exhausted")
            break
        name, rationale, src = got
        print(f"[{i}/{a.iters}] {name}  ({rationale})")

        rec = {"iter": i, "name": name, "rationale": rationale, "code": src,
               "proposer": proposer.name, "ts": time.strftime("%H:%M:%S")}
        t0 = time.time()
        try:
            res = score_candidate(df, src, model_name=a.model)
            f1 = res["detection"]["thr_2.5"]["model"]["f1"]
            rec.update({"f1": f1, "skill": res["skill"]["skill_rmse"],
                        "rmse": res["point"]["rmse"],
                        "recall": res["detection"]["thr_2.5"]["model"]["recall"],
                        "new_columns": res["new_columns"], "result": res})
            delta = f1 - ctrl_f1
            flag = "  <-- new best" if f1 > best["f1"] else ""
            print(f"      F1={f1:.3f} ({delta:+.3f} vs control)  "
                  f"skill={res['skill']['skill_rmse']:+.3f}  "
                  f"{time.time()-t0:.1f}s{flag}")
            if f1 > best["f1"]:
                best = {"f1": f1, "name": name}
        except RejectedTransform as e:
            rec.update({"f1": 0.0, "error": str(e)})
            print(f"      REJECTED: {e}")
        except Exception as e:
            rec.update({"f1": 0.0, "error": f"{type(e).__name__}: {e}"})
            print(f"      FAILED: {type(e).__name__}: {e}")

        history.append(rec)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    print(f"\nbest: {best['name']} at F1={best['f1']:.3f} "
          f"(control was {ctrl_f1:.3f})")
    ok = [h for h in history if not h.get("error")]
    print(f"{len(ok)}/{len(history)} candidates passed the gates")


if __name__ == "__main__":
    main()
