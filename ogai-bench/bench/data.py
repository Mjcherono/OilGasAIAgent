"""
data.py
-------
Loading and splitting for the OilGasAI calibration benchmark.

The split strategy is the whole point of this module. The original work used a
random split over 1 Hz sensor data, which puts the reading one second either
side of a held-out row into the training set. Those neighbours are nearly
identical in both features and target, so the model can look them up. Use
`random` only to demonstrate the inflation; use `chronological` or `block`
for any number you intend to report.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

TARGET = "CH4 (ppm)"
TIME = "Timestamp"

# Raw sensing unit only. Tgas, H2O and C2H6 come from the Aeris MIRA reference
# analyser, which does not exist at a wellpad. They are labels, not features.
FEATURE_SETS = {
    "raw4": ["TGS2600", "TGS2611", "DHT22_Temperature", "DHT22_Humidity"],
    "tgs2600_only": ["TGS2600", "DHT22_Temperature", "DHT22_Humidity"],
    "tgs_only": ["TGS2600", "TGS2611"],
    "raw4_derived": [
        "TGS2600", "TGS2611", "DHT22_Temperature", "DHT22_Humidity",
        "TGS2600Corr", "TGS2611Corr",
    ],
}

LEAKY_COLUMNS = {"Tgas(degC)", "Tgas_degC_", "H2O (ppm)", "H2O_ppm_",
                 "C2H6 (ppb)", "C2H6_ppb_"}


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """ML.csv uses mangled column names; map them onto the canonical ones."""
    renames = {
        "CH4_ppm_": "CH4 (ppm)", "H2O_ppm_": "H2O (ppm)",
        "C2H6_ppb_": "C2H6 (ppb)", "Tgas_degC_": "Tgas(degC)",
    }
    return df.rename(columns={k: v for k, v in renames.items() if k in df.columns})


def load(paths: list[str], features: list[str], subsample: int | None = None,
         seed: int = 0) -> pd.DataFrame:
    """
    Load one or more CSVs, sort by time, drop unusable rows.

    subsample takes an evenly spaced stride rather than a random sample, so the
    time structure survives and chronological splits still mean something.
    """
    frames = [_normalise(pd.read_csv(p)) for p in paths]
    df = pd.concat(frames, ignore_index=True)

    leaked = LEAKY_COLUMNS & set(features)
    if leaked:
        raise ValueError(
            f"Reference-instrument columns used as features: {sorted(leaked)}. "
            "These come from the MIRA analyser and will not exist in the field."
        )

    df["_t"] = pd.to_datetime(df[TIME], format="mixed", errors="coerce")
    df = df.dropna(subset=["_t", TARGET] + features)
    df = df.sort_values("_t").reset_index(drop=True)

    if subsample and subsample < len(df):
        stride = len(df) / subsample
        idx = (np.arange(subsample) * stride).astype(int)
        df = df.iloc[idx].reset_index(drop=True)

    return df


def split(df: pd.DataFrame, how: str = "chronological", test_frac: float = 0.25,
          n_blocks: int = 8, seed: int = 0):
    """
    Returns (train_df, test_df).

    chronological  train on the earlier portion, test on the later. The honest
                   default, and the closest analogue to deploying a model.
    block          cut into contiguous blocks and hold out every k-th block.
                   Fairer when conditions drift seasonally, still no neighbour
                   leakage inside a block.
    random         the original method. Kept only so the harness can quantify
                   how much it flatters the result.
    """
    n = len(df)
    if how == "chronological":
        cut = int(n * (1 - test_frac))
        return df.iloc[:cut].copy(), df.iloc[cut:].copy()

    if how == "block":
        block_id = (np.arange(n) * n_blocks // n)
        hold = set(range(n_blocks))
        rng = np.random.default_rng(seed)
        held = set(rng.choice(sorted(hold),
                              size=max(1, int(n_blocks * test_frac)),
                              replace=False).tolist())
        mask = np.isin(block_id, list(held))
        return df[~mask].copy(), df[mask].copy()

    if how == "random":
        rng = np.random.default_rng(seed)
        mask = rng.random(n) < test_frac
        return df[~mask].copy(), df[mask].copy()

    raise ValueError(f"unknown split: {how}")
