# driftweight

> Recency sample weighting for **regime drift**. When the data-generating rule
> changes over time, old rows can actively hurt the model that will be scored on
> current rows. driftweight selects a transparent recency curve using only the
> early training block, then validates the chosen weights on a held-out tail
> against a magnitude-matched permutation null. numpy-only.

```python
from driftweight import held_out
from driftweight.synth import make_regime_drift

X, y, _ = make_regime_drift()
r = held_out(X, y)
print(r["best_mode"], r["uniform"], r["learned"], r["beats_null"])
```

```
$ driftweight demo
## 1. Regime drift (old rule first, current rule later)
  best recency mode : steep
  held-out transfer : 0.9847   (uniform 0.9510, lift +0.0337)
  null p95 / p      : 0.9422 / 0.000
  VERDICT           : REAL - beats held-out null

## 2. Stationary control (no drift - must NOT beat null)
  best recency mode : linear
  held-out transfer : 0.9689   (uniform 0.9692, lift -0.0003)
  null p95 / p      : 0.9694 / 0.830
  VERDICT           : no gain over null
```

## What It Does

`held_out` splits rows by order into LOW and HIGH. On LOW only, it tries a small
menu of recency curves (`uniform`, `linear`, `exp`, `tail`, `steep`) and selects
the one that best predicts the late part of LOW from the earlier part. It then
refits on all LOW rows with that curve and scores the untouched HIGH rows.

The null uses the same selected weights, permuted across LOW rows. A win means
placing high weights on the recent rows mattered; merely having nonuniform
weights was not enough.

MIT. Depends only on numpy.

## 0-100 Analog Epistemic Confidence Calibration & Teleion Labs Org Brain

Every validation run can be mapped onto a continuous `0-100` analog epistemic confidence scale (default usable floor `70.0`, governed by `config/analog_calibration_grid.json` with zero hardcoded magic literals and a deterministic SHA-256 receipt):

```python
from driftweight import calibrate_analog_confidence

receipt = calibrate_analog_confidence(
    lift_value=0.04,
    null_p_value=0.02,
    stability_ratio=0.92,
    evidence_coverage=1.0,
)
print(receipt["analog_confidence_0_100"], receipt["confidence_band"], receipt["receipt_sha256"])
```

- Connect structured calibration receipts directly into a free **Teleion Labs Org Brain** (vector + graph memory for AI agents): [teleionlabs.com](https://teleionlabs.com)
- Pair with **Computer-Use Org Brain** workflows: [teleionlabs.com/computer-use](https://teleionlabs.com/computer-use)
- Local MIT companion toolkit: [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)
