"""Cutoff sensitivity of collapse mass assignment (Appendix B 4).

The fixed_delta_runs field compares the selected shell and assigned mass at one fixed delta for cutoffs
1e-6, 1e-8, and 1e-10, supplying the manuscript's three-cutoff example. This delta is 1e-7 below the
default-cutoff edge. Supplementary scans repeat the bcr_critical.py bisection and 44-point sweep at
each cutoff with all other settings unchanged; those sweeps are outside the manuscript.
usage: python addendum/critical_cutoff.py [OUT.json]
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import bcr_critical as C
import bcr_validation as B


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results" / "critical_cutoff.json"
    scans = []
    for cutoff in (1e-6, 1e-8, 1e-10):
        result = C.compute(cutoff)
        scans.append(dict(cutoff=cutoff, **result))
        fit = result["fits"]["1e-09-3e-06"]
        print(f"cutoff {cutoff:g}: narrow fit n={fit['n']}, gamma={fit['gamma']:.6f}", flush=True)
    delta = scans[0]["delta3_star"] - 1e-7
    fixed = [dict(cutoff=s["cutoff"], **B.run(delta, s["cutoff"])) for s in scans]
    for r in fixed:
        print(f"fixed delta {delta:.16g}, cutoff {r['cutoff']:g}: rank={r['trapped_rank']}, M={r['M_BH']:.9f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(scans=scans, fixed_delta=delta, fixed_delta_runs=fixed), indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
