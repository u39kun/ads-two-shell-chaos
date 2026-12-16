"""Log-log fit at BCR's type (ii) 1-to-3 transition (Appendix B 4).

Uses the coarse-scan row range and reference values recorded in the original
notebook: rows 1000 through Length[table]-762, delta_ref=0.055863200000002625,
and archive M0=0.031129429797722596. The reconstructed curve uses its own M0,
computed after the third crossing at the same reference energy. The reference
trajectory later has four crossings, so M0 is a continuation of the
third-crossing middle-mass curve, not its final black-hole mass.

Fits log(M-M0)=log(A)+gamma*log(delta_ref-delta) by unweighted least squares.
Formal regression errors condition on the chosen references and window;
they are not full uncertainties on an asymptotic critical exponent.

usage (from the repository root): python addendum/critical_logfit.py OUT.json [--max-step STEP]
Reads addendum/results/collapse_zoom.json and addendum/data/bcr_zoom_w02_coarse.npy.
Only the reference mass requires a new integration, stopped after three crossings.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import linregress

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
import fastshells as F
import n_shells as N


def reference_mass(delta, max_step):
    m = 0.9 * 20 ** (-0.4) * delta
    shells = [N.Shell("A", m, 0.2), N.Shell("B", m, 0.2)]
    va = -np.sqrt(-N.potential(1.5, 0.0, delta / 2, shells[0]))
    vb = np.sqrt(-N.potential(1.5, delta / 2, delta, shells[1]))
    q = F.simulate(shells, [0.0, delta / 2, delta], [1.5, va, 1.5, vb],
                   order=[0, 1], tmax=1000.0, anchor=2, rtol=1e-12, atol=1e-14,
                   max_step=max_step, max_events=3, horizon_cutoff=1e-6)
    assert len(q["events"]) == 3 and q["status"] == "event_limit", q["status"]
    assert all(a * b >= 0 for e in q["events"] for a, b in zip(e["v_before"], e["v_after"]))
    return dict(M0=q["events"][-1]["masses_after"][1], delta=delta,
                crossings=3, clock="boundary time", max_step=max_step,
                rtol=1e-12, atol=1e-14, max_constraint_residual=q["max_constraint_residual"])


def logfit(delta, mass, reference_delta, M0):
    eps, excess = reference_delta - delta, mass - M0
    assert np.all(eps > 0) and np.all(excess > 0)
    f = linregress(np.log(eps), np.log(excess))
    return dict(points=len(delta), delta=[float(delta.min()), float(delta.max())],
                reference_delta=float(reference_delta), M0=float(M0),
                gamma=float(f.slope), formal_regression_stderr=float(f.stderr),
                log_amplitude=float(f.intercept), r_squared=float(f.rvalue**2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--max-step", type=float, default=0.00125)
    args = p.parse_args()
    archived = np.load(HERE / "data/bcr_zoom_w02_coarse.npy")
    saved = json.loads((HERE / "results/collapse_zoom.json").read_text())
    rows = [r for r in saved["rows"] if r["grid"] == "coarse"]
    np.testing.assert_array_equal(archived, [[r["delta"], r["bcr_crossings"], r["bcr_mass"]] for r in rows])
    reference_delta, archive_M0 = 0.055863200000002625, 0.031129429797722596
    assert len(rows) == 1892
    assert rows[1130]["delta"] == reference_delta and rows[1130]["bcr_mass"] == archive_M0
    reference = reference_mass(reference_delta, args.max_step)
    delta = archived[:, 0]
    mass = np.array([r["signed"]["mid_mass"] for r in rows])
    windows = []
    for count in (30, 50, 100, 131, 200, 300, 1130):
        start, stop = 1130 - count, 1130
        assert all(r["identical"] and r["signed"]["crossings"] == r["copied_crossings"] == 3
                   for r in rows[start:stop])
        windows.append(dict(points=count,
            archive=logfit(delta[start:stop], archived[start:stop, 2], reference_delta, archive_M0),
            reconstruction=logfit(delta[start:stop], mass[start:stop], reference_delta, reference["M0"])))
    selected = next(w for w in windows if w["points"] == 131)
    result = dict(method="unweighted log-log least squares with fixed curve-specific reference mass",
                  rows_inclusive=[1000, len(rows) - 762], reference_integration=reference,
                  archive=selected["archive"], reconstruction=selected["reconstruction"],
                  window_sensitivity=windows)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"archive gamma={result['archive']['gamma']:.9f}; reconstructed gamma={result['reconstruction']['gamma']:.9f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
