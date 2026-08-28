# The model was never wrong. The scoreboard was.

**Give(a)Go × Daytona HackSprint — Dublin, 29 August 2026**

---

## One sentence

A methane calibration model that reports ±0.8 ppm accuracy turns out to detect
almost nothing once it is evaluated on data it has not effectively already
seen, and nobody noticed because the metric that certified it cannot tell a
working model apart from a flat line.

## Where this comes from

OilGasAI runs low-cost metal-oxide sensors at oil and gas wellpads and converts
their readings into methane concentrations, which feed leak detection and EPA
compliance reporting. The calibration layer is a Random Forest trained on
943,227 paired readings collected at Colorado State University's METEC
facility, with an Aeris MIRA Strato analyser providing ground truth.

This is real deployed infrastructure making regulatory claims. It deserves a
real scoreboard. It did not have one.

## What we found

**The published accuracy figure is true and tells you nothing.** 88% of the
readings sit in a narrow band around 2 ppm of background methane. The target
barely moves. In the exact 1.85 to 5.85 ppm band the ±0.8 ppm claim refers to,
a model that ignores its inputs entirely and always predicts 2.03 ppm scores
RMSE 0.585, while the Random Forest scores 0.826. On the headline metric, doing
nothing wins.

**The validation split let the model look up the answer.** Training and test
sets covered the identical window, 1 March to 26 April 2024, randomly
interleaved with no shared timestamps. At 1 Hz sampling, the reading one second
either side of every held-out row was in training, and it is nearly identical in
both features and target. The model was not generalising. It was recalling its
neighbours.

**Remove the leak and detection collapses.** Same data, same model, same
features. Only the split changes:

| split | RMSE | F1 @ 2.5 ppm | recall | precision |
|---|---|---|---|---|
| random (original method) | 1.736 | **0.711** | 0.841 | 0.616 |
| chronological | 2.540 | **0.107** | 0.138 | 0.088 |
| contiguous blocks | 1.642 | **0.052** | 0.070 | 0.042 |

Train on March, test on April, and the model finds 14% of elevated methane
events. Under the original split it found 84%. The ability to detect a leak,
which is the entire reason the sensor exists, was an artifact of the evaluation
protocol.

The mechanism is drift. Metal-oxide sensor baselines wander over weeks, which
is precisely what the calibration layer is supposed to correct for. A random
split hides drift because every test point has a training point beside it. A
chronological split is the only one that asks the question that matters: will
this still work in six weeks, at a wellpad, unattended?

## Why this is not a methane problem

Any model trained on autocorrelated sensor data and validated with a random
split has this defect. Wearables, predictive maintenance, industrial telemetry,
grid load, anything sampled densely in time. The split looks principled, the
error metric looks respectable, the aggregate number is dominated by whatever
the signal does most of the time, and the failure is invisible right up until
deployment.

The defence is cheap and almost nobody builds it: **make the null model a
first-class citizen.** Score a constant predictor on every run, forever. If a
model cannot beat "always guess the median", the number certifying it is
measuring the dataset, not the model.

## What we are building

A benchmark harness that makes the honest number the easy number.

- Every run scores a constant baseline on the same test set, and reports skill
  as the fraction of the baseline's error actually removed. Negative skill is
  displayed, not hidden.
- Splits are chronological or block by default. Random is available only so the
  harness can quantify how much it flatters a result.
- Error is reported per concentration band, because one aggregate number over
  this dataset describes the background and nothing else.
- Detection metrics at LDAR-relevant thresholds sit alongside point error,
  because precision and recall on elevated readings are what the deployment
  actually cares about.
- One config in, one JSONL line out, so every experiment is a disposable
  sandbox and a sweep is just many of them at once.

Then we run the sweep the original work never ran: models, feature sets and
drift-handling strategies, scored in parallel against a scoreboard that cannot
be fooled by a flat signal, to find out whether anything genuinely detects
methane across a six-week gap.

## How we will know it worked

We arrive with a model reporting F1 0.711 that is really 0.107. We leave with a
harness that says 0.107 out loud, and an honest answer to whether any
configuration can do better.

If nothing beats the constant baseline on detection, that is the result, and we
will show it. A benchmark you can fail is the only kind worth building.

---

*Data: 943,227 paired readings, METEC, Colorado State University, March–April
2024. TGS2600 and TGS2611 MOx sensors with DHT22 environmental compensation,
ground truth from an Aeris MIRA Strato analyser.*
