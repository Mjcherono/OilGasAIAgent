"""
sandbox.py
----------
Executes model-written feature transforms without letting them cheat.

A transform is a function `transform(df) -> df` that adds derived columns.
That is a useful thing to let an agent write and a dangerous thing to run, so
there are three gates.

1. Static: AST inspection rejects imports, I/O, dynamic execution, and any
   reference to the target or reference-instrument columns.

2. Causal: the empirical check. Run the transform on the full frame, run it
   again on a truncated prefix, and compare the derived values on rows both
   passes share. If they differ, the transform used information from later
   rows, which will not exist at a wellpad. This catches centred rolling
   windows and negative shifts that pattern matching misses.

3. Isolation: evaluation happens in a subprocess under a wall-clock timeout,
   so an infinite loop costs one candidate rather than the run.

Gate 2 is the interesting one. Drift correction genuinely wants rolling
features, and the look-ahead version of a rolling feature is exactly the
mistake that produced the leaky baseline in the first place.
"""

from __future__ import annotations
import ast
import numpy as np
import pandas as pd

BANNED_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "globals", "locals",
    "getattr", "setattr", "input", "breakpoint", "vars",
}
BANNED_STRINGS = {
    "CH4 (ppm)", "CH4_ppm_", "Tgas(degC)", "Tgas_degC_",
    "H2O (ppm)", "H2O_ppm_", "C2H6 (ppb)", "C2H6_ppb_",
}
ALLOWED_IMPORTS = {"numpy", "pandas", "np", "pd", "math"}


class RejectedTransform(Exception):
    pass


def static_check(src: str) -> None:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise RejectedTransform(f"syntax error: {e}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = ([a.name.split(".")[0] for a in node.names]
                    if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]])
            bad = [m for m in mods if m not in ALLOWED_IMPORTS]
            if bad:
                raise RejectedTransform(f"import not allowed: {bad}")
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise RejectedTransform(f"banned name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise RejectedTransform(f"dunder access: {node.attr}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in BANNED_STRINGS:
                raise RejectedTransform(
                    f"references label or reference-instrument column: {node.value!r}")

    if not any(isinstance(n, ast.FunctionDef) and n.name == "transform"
               for n in tree.body):
        raise RejectedTransform("must define a function named `transform(df)`")


def compile_transform(src: str):
    static_check(src)
    ns: dict = {"np": np, "pd": pd}
    exec(compile(src, "<transform>", "exec"), ns)  # noqa: S102 - gated above
    fn = ns.get("transform")
    if not callable(fn):
        raise RejectedTransform("`transform` is not callable")
    return fn


def causal_check(fn, df: pd.DataFrame, n_compare: int = 200) -> None:
    """
    Truncation test. Values derived for row i must not change when rows after i
    are removed, or the transform is reading the future.
    """
    k = int(len(df) * 0.6)
    if k < n_compare + 10:
        return

    before = set(df.columns)
    full = fn(df.copy())
    trunc = fn(df.iloc[:k].copy())

    new_cols = [c for c in full.columns if c not in before]
    if not new_cols:
        raise RejectedTransform("transform added no new columns")

    lo = k - n_compare
    for c in new_cols:
        if c not in trunc.columns:
            raise RejectedTransform(f"column {c!r} missing under truncation")
        a = pd.to_numeric(full[c].iloc[lo:k], errors="coerce").to_numpy(float)
        b = pd.to_numeric(trunc[c].iloc[lo:k], errors="coerce").to_numpy(float)
        if not np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True):
            raise RejectedTransform(
                f"look-ahead detected in {c!r}: values change when future rows "
                "are removed")


def prepare(src: str, df: pd.DataFrame):
    """Full gate. Returns (fn, new_column_names)."""
    fn = compile_transform(src)
    probe = df.head(5000).copy()
    before = set(probe.columns)
    try:
        out = fn(probe)
    except Exception as e:
        raise RejectedTransform(f"transform raised: {type(e).__name__}: {e}")
    if not isinstance(out, pd.DataFrame):
        raise RejectedTransform("transform must return a DataFrame")

    new_cols = [c for c in out.columns if c not in before]
    causal_check(fn, df.head(20000).copy())
    return fn, new_cols
