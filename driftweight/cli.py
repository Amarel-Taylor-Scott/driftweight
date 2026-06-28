"""driftweight CLI."""

from __future__ import annotations

import argparse

from .synth import make_regime_drift, make_stationary
from .validate import held_out


def _verdict(r):
    return "REAL - beats held-out null" if r["beats_null"] else "no gain over null"


def _show(r):
    print("  best recency mode : %s" % r["best_mode"])
    print("  held-out transfer : %.4f   (uniform %.4f, lift %+.4f)" %
          (r["learned"], r["uniform"], r["lift"]))
    print("  null p95 / p      : %.4f / %.3f" % (r["null_p95"], r["null_p"]))
    print("  VERDICT           : %s" % _verdict(r))


def cmd_demo(_args) -> int:
    print("driftweight learns whether recent rows deserve more weight, then")
    print("requires the selected recency curve to beat a held-out permutation null.\n")
    print("## 1. Regime drift (old rule first, current rule later)")
    X, y, _ = make_regime_drift(seed=0)
    _show(held_out(X, y, seed=0))
    print("\n## 2. Stationary control (no drift - must NOT beat null)")
    X, y, _ = make_stationary(seed=0)
    _show(held_out(X, y, seed=0))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="driftweight", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
