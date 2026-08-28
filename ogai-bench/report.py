"""
report.py
---------
Read results.jsonl and produce the two things you need at 4:45.

    python report.py                     # leaderboard to the terminal
    python report.py --chart demo.png    # the slide

Ranking is by detection F1 at the elevated threshold, not by RMSE. That choice
is the argument this project is making: RMSE on this dataset is dominated by
83.5% background, and a model that predicts a flat line scores well on it while
detecting nothing at all.

Skill scores compare a model to the constant baseline on the SAME test set.
They are not comparable across split strategies, because each split produces a
different test set with different variance. Compare within a split.
"""

from __future__ import annotations
import argparse, json


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def leaderboard(rows):
    rows = sorted(rows, key=lambda r: -r["detection"]["thr_2.5"]["model"]["f1"])
    print(f"\n{'model':<15}{'split':<15}{'feats':<13}"
          f"{'RMSE':>8}{'skill':>8}{'F1@2.5':>9}{'recall':>8}{'prec':>8}")
    print("-" * 84)
    for r in rows:
        c, d = r["config"], r["detection"]["thr_2.5"]["model"]
        print(f"{c['model']:<15}{c['split']:<15}{str(c['features']):<13}"
              f"{r['point']['rmse']:>8.3f}{r['skill']['skill_rmse']:>+8.3f}"
              f"{d['f1']:>9.3f}{d['recall']:>8.3f}{d['precision']:>8.3f}")
    print()


def bands(rows):
    """Where the aggregate number hides the truth."""
    if not rows:
        return
    r = rows[0]
    print(f"error by concentration band  [{r['config']['model']}, "
          f"{r['config']['split']} split]")
    print(f"{'band':<20}{'n':>9}{'% of data':>11}{'model':>10}{'constant':>11}")
    print("-" * 61)
    for name, b in r["bands"].items():
        print(f"{name:<20}{b['n']:>9}{b['pct']:>10.1f}%"
              f"{b['rmse']:>10.3f}{b['rmse_constant']:>11.3f}")
    print()


def chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["random", "chronological", "block"]
    seen = {}
    for r in rows:
        if r["config"]["model"] == "random_forest":
            seen[r["config"]["split"]] = r
    splits = [s for s in order if s in seen]
    if not splits:
        print("no random_forest runs to chart")
        return

    f1 = [seen[s]["detection"]["thr_2.5"]["model"]["f1"] for s in splits]
    rec = [seen[s]["detection"]["thr_2.5"]["model"]["recall"] for s in splits]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(splits))
    ax.bar([i - 0.18 for i in x], f1, width=0.36, label="F1", color="#2b6cb0")
    ax.bar([i + 0.18 for i in x], rec, width=0.36, label="recall", color="#90cdf4")
    ax.set_xticks(list(x))
    ax.set_xticklabels([s + ("\n(original method)" if s == "random" else "")
                        for s in splits])
    ax.set_ylabel("detection score at 2.5 ppm")
    ax.set_title("Can the model detect elevated methane?")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(f1):
        ax.text(i - 0.18, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"chart written to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.jsonl")
    ap.add_argument("--chart")
    a = ap.parse_args()
    rows = load(a.results)
    leaderboard(rows)
    bands(rows)
    if a.chart:
        chart(rows, a.chart)


if __name__ == "__main__":
    main()
