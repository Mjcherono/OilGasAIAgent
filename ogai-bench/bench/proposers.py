"""
proposers.py
------------
Two ways to get the next candidate transform.

`ScriptedProposer` walks a fixed list of drift-handling ideas. It needs no
network and cannot fail, which is why it is the default. If the wifi dies at
2pm the agent still runs and the demo still has a leaderboard.

`LLMProposer` asks Claude to write the next transform given everything tried so
far and what it scored. It is the upgrade, not the foundation.
"""

from __future__ import annotations
import json
import os
import re

# ── Scripted candidates ──────────────────────────────────────────────────────
# Each targets a specific hypothesis about why the baseline fails to transfer
# across a six-week gap. All are causal: trailing windows only.

SCRIPTED = [
    ("sensor_ratio", "just the two-sensor ratio: simplest possible idea", '''
def transform(df):
    df["tgs_ratio"] = df["TGS2600"] / df["TGS2611"].replace(0, 1)
    return df
'''),
    ("trailing_baseline", "subtract a long trailing median: explicit drift removal", '''
def transform(df):
    for c in ["TGS2600", "TGS2611"]:
        base = df[c].rolling(20000, min_periods=500).median()
        df[c + "_debiased"] = df[c] - base
        df[c + "_rel"] = df[c] / base.replace(0, 1)
    return df
'''),
    ("short_deviation", "deviation from a short trailing mean: transient response", '''
def transform(df):
    for c in ["TGS2600", "TGS2611"]:
        m = df[c].rolling(300, min_periods=30).mean()
        s = df[c].rolling(300, min_periods=30).std().replace(0, 1)
        df[c + "_z"] = (df[c] - m) / s
    return df
'''),
    ("multiscale", "fast response against slow baseline, both sensors", '''
def transform(df):
    for c in ["TGS2600", "TGS2611"]:
        fast = df[c].rolling(60, min_periods=10).mean()
        slow = df[c].rolling(10000, min_periods=500).median()
        df[c + "_ms"] = (fast - slow) / slow.replace(0, 1)
    df["ms_ratio"] = df["TGS2600_ms"] - df["TGS2611_ms"]
    return df
'''),
    ("env_normalised", "remove temperature and humidity dependence before drift", '''
def transform(df):
    t = df["DHT22_Temperature"]
    h = df["DHT22_Humidity"]
    for c in ["TGS2600", "TGS2611"]:
        adj = df[c] / (1 + (-0.018) * (t - 20) + 0.009 * (h - 50) / 100)
        base = adj.rolling(10000, min_periods=500).median()
        df[c + "_envnorm"] = adj - base
    return df
'''),
    ("delta", "first differences: baseline-invariant by construction", '''
def transform(df):
    for c in ["TGS2600", "TGS2611"]:
        df[c + "_d1"] = df[c].diff().fillna(0)
        df[c + "_d30"] = df[c].diff(30).fillna(0)
    return df
'''),
]


class ScriptedProposer:
    name = "scripted"

    def __init__(self):
        self.i = 0

    def propose(self, history: list[dict]) -> tuple[str, str, str] | None:
        if self.i >= len(SCRIPTED):
            return None
        n, r, src = SCRIPTED[self.i]
        self.i += 1
        return n, r, src.strip()


SYSTEM = """You write feature transforms for a methane sensor calibration benchmark.

Low-cost MOx sensors (TGS2600, TGS2611) plus DHT22 temperature and humidity are
used to predict methane concentration. Ground truth came from a reference
analyser that will NOT exist in deployment.

The problem: models trained on March data fail on April data because MOx sensor
baselines drift over weeks. Detection F1 for elevated methane collapses from
0.71 to 0.11 once evaluation stops leaking neighbouring seconds.

Write a Python function `transform(df)` that adds derived columns to help a
model survive that gap, and returns df.

Hard rules:
- Only these input columns: TGS2600, TGS2611, DHT22_Temperature, DHT22_Humidity
- NEVER reference the target or any reference-instrument column
- Rolling windows must be TRAILING ONLY. No center=True, no negative shift or
  diff. A truncation test will catch look-ahead and reject you.
- numpy and pandas only, available as np and pd. No import statements needed.
- Rows are ordered in time at roughly 1 Hz.

Respond with JSON only, no markdown fences:
{"name": "short_name", "rationale": "one sentence", "code": "def transform(df):\\n    ..."}"""


class LLMProposer:
    """Asks Claude for the next transform. Falls back to scripted on any error."""
    name = "llm"

    def __init__(self, model="claude-sonnet-4-6", fallback=None):
        self.model = model
        self.fallback = fallback or ScriptedProposer()

    def _history_text(self, history):
        if not history:
            return "Nothing tried yet. Start with an explicit drift-removal idea."
        lines = ["Tried so far, best last:"]
        for h in sorted(history, key=lambda r: r.get("f1", 0)):
            lines.append(
                f"- {h['name']}: F1={h.get('f1', 0):.3f} "
                f"skill={h.get('skill', 0):+.3f} "
                f"{'REJECTED: ' + h['error'] if h.get('error') else ''}")
        lines.append("\nPropose something meaningfully different from all of the above.")
        return "\n".join(lines)

    def propose(self, history):
        try:
            import httpx
            key = os.environ["ANTHROPIC_API_KEY"]
            r = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": self.model, "max_tokens": 1200, "system": SYSTEM,
                      "messages": [{"role": "user",
                                    "content": self._history_text(history)}]},
                timeout=90.0)
            r.raise_for_status()
            text = "".join(b.get("text", "") for b in r.json()["content"])
            text = re.sub(r"^```(?:json)?|```$", "", text.strip(),
                          flags=re.MULTILINE).strip()
            obj = json.loads(text)
            return obj["name"], obj.get("rationale", ""), obj["code"]
        except Exception as e:
            print(f"  [llm proposer unavailable: {type(e).__name__}, "
                  f"falling back to scripted]")
            return self.fallback.propose(history)


def get(name: str):
    return LLMProposer() if name == "llm" else ScriptedProposer()
