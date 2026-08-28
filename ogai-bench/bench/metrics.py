"""
metrics.py
----------
The scoreboard.

Three rules, each of which exists because breaking it produced a misleading
number in the original project:

1. Every run scores a constant baseline alongside the model. If a model cannot
   beat "always predict the training median", it has learned nothing. That
   comparison was never made, and on aggregate RMSE the constant wins.

2. Error is always reported per concentration band. 83.5% of readings sit
   between 1.9 and 2.5 ppm, so a single aggregate number describes the
   background and nothing else.

3. Detection metrics are always reported. The sensor exists to notice elevated
   methane. The constant baseline scores RMSE 0.585 in the published band and
   F1 exactly 0.000 at every threshold. Point error alone cannot see the
   difference between a useful model and a flat line.
"""

from __future__ import annotations
import numpy as np

# Bands chosen around the physical structure of the data, not evenly spaced.
BANDS = [
    ("below_background", -np.inf, 1.9),
    ("background", 1.9, 2.5),
    ("elevated", 2.5, 5.85),
    ("high", 5.85, 20.0),
    ("spike", 20.0, np.inf),
]

# 2.5 ppm is roughly where this dataset leaves background. 5.85 is the top of
# the band the published +/-0.8 ppm claim refers to.
THRESHOLDS = [2.5, 5.85]


def _point(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(np.abs(e))),
        "bias": float(np.mean(e)),
    }


def _detection(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    ty, tp_ = y >= thr, p >= thr
    tp = int(np.sum(tp_ & ty))
    fp = int(np.sum(tp_ & ~ty))
    fn = int(np.sum(~tp_ & ty))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "n_events": int(np.sum(ty)),
            "false_alarms": fp, "missed": fn}


def evaluate(y_true, y_pred, train_median: float) -> dict:
    """
    Score one set of predictions. train_median must come from the TRAINING
    split, never the test split, or the baseline itself leaks.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    const = np.full_like(y, float(train_median))

    model, base = _point(y, p), _point(y, const)

    # Skill score: fraction of the constant's error removed. Negative means
    # the model is actively worse than predicting nothing.
    skill = {
        "skill_rmse": round(1 - model["rmse"] / base["rmse"], 4) if base["rmse"] else 0.0,
        "skill_mae": round(1 - model["mae"] / base["mae"], 4) if base["mae"] else 0.0,
    }

    bands = {}
    for name, lo, hi in BANDS:
        k = (y >= lo) & (y < hi)
        if not k.any():
            continue
        bands[name] = {
            "n": int(k.sum()),
            "pct": round(100 * float(k.mean()), 2),
            "rmse": round(float(np.sqrt(np.mean((p[k] - y[k]) ** 2))), 4),
            "rmse_constant": round(float(np.sqrt(np.mean((const[k] - y[k]) ** 2))), 4),
        }

    detection = {
        f"thr_{thr}": {
            "model": _detection(y, p, thr),
            "constant": _detection(y, const, thr),
        }
        for thr in THRESHOLDS
    }

    return {
        "point": {k: round(v, 4) for k, v in model.items()},
        "constant": {k: round(v, 4) for k, v in base.items()},
        "skill": skill,
        "bands": bands,
        "detection": detection,
        "n_test": int(len(y)),
    }


def headline(result: dict) -> str:
    """One line for the terminal, so a sweep is readable while it runs."""
    d = result["detection"][f"thr_{THRESHOLDS[0]}"]["model"]
    return (f"rmse={result['point']['rmse']:.3f} "
            f"skill={result['skill']['skill_rmse']:+.3f} "
            f"F1@{THRESHOLDS[0]}={d['f1']:.3f} "
            f"(recall={d['recall']:.3f} prec={d['precision']:.3f})")
