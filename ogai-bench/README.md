# ogai-bench

An honest scoreboard for the OilGasAI methane calibration layer.
See [PROBLEM.md](PROBLEM.md) for what this is and why it exists.

## Quick start

```bash
pip install pandas numpy scikit-learn matplotlib

# one experiment
python -m bench.run --model random_forest --split chronological --out results.jsonl

# the finding, in three commands
python -m bench.run --model random_forest --split random         --out results.jsonl
python -m bench.run --model random_forest --split chronological  --out results.jsonl
python -m bench.run --model constant      --split chronological  --out results.jsonl

python report.py --chart demo.png
```

## Layout

| file | does |
|---|---|
| `bench/data.py` | loading, and the three split strategies |
| `bench/metrics.py` | constant baseline, skill, banded error, detection |
| `bench/models.py` | model registry, including the two mandatory baselines |
| `bench/run.py` | one config in, one JSONL line out |
| `sweep.py` | expand a grid; `--emit` prints one job per line for sandboxes |
| `report.py` | leaderboard and the chart |
| `bench/sandbox.py` | AST gate, look-ahead truncation test, isolation |
| `bench/proposers.py` | scripted candidates, and the Claude proposer |
| `bench/agent.py` | the search loop over feature transforms |

## Parallel runs

`bench.run` is the whole contract, so fanning out needs nothing extra:

```bash
python sweep.py --emit > jobs.txt
# hand jobs.txt to N sandboxes, each appends to a shared results.jsonl
```

## Rules the harness enforces

- Reference-instrument columns (`Tgas`, `H2O`, `C2H6`) raise on use as
  features. They come from the MIRA analyser and will not exist at a wellpad.
- The constant baseline is computed from the **training** median, never the
  test split.
- Skill scores compare against the constant on the same test set. They are not
  comparable across split strategies.
- Ranking is by detection F1, not RMSE.

## Configure the data path

Runs default to `Trainer.csv` and `Predictor.csv` in the working directory.
Point `data` in a config file at wherever the CSVs actually live.

## The agent

Searches over feature-engineering *code* rather than hyperparameters, because
the sweep already showed no stock model beats a constant under a chronological
split. Each candidate is a `transform(df)` function, gated then scored on
detection F1.

```bash
python -m bench.agent --iters 6                 # offline, no network needed
ANTHROPIC_API_KEY=... python -m bench.agent --iters 20 --proposer llm
```

The LLM proposer falls back to the scripted list on any error, so a dead wifi
costs you novelty and nothing else.

### Why the gates matter

An agent pointed at a leaky metric discovers better leaks. Three gates stop it:
AST inspection blocks imports, I/O and any reference to the label or the
reference analyser; a truncation test catches look-ahead empirically by
checking whether derived values change when future rows are deleted; and
evaluation is isolated and time-boxed.

The truncation test is the one that earns its keep. Drift correction genuinely
wants rolling windows, and the look-ahead version of a rolling window is
precisely the mistake that produced the original leaky baseline.
