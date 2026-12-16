"""Check the paired elliptic points at the five cut energies (Sec. IV B).

Read layer_delta.json. From one listed elliptic point, advance to the next shell crossing and exchange the
identical material labels. Check both resulting section points with the full return map and variational tangent.
usage: python addendum/fixed_point_pairs.py [INPUT.json [OUT.json]]
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import numpy as np
import bcr_delta_scan as DS
import tangent_map as TM
from common import N


def pair(row):
    delta = row["delta"]
    x = next(p["x"] for p in row["fixed_points"] if p["kind"] == "elliptic")
    R, M = x
    A, B = DS.shells(delta)
    va = np.sqrt(-N.potential(R, 0.0, M, A))
    vb = -np.sqrt(-N.potential(R, M, delta, B))
    mid, na, nb, _, _ = N.crossing(R, va, vb, 0.0, M, delta, A, B)
    s = N.simulate([A, B], [0.0, mid, delta], [R, na, R, nb], order=[1, 0],
                   tmax=200.0, anchor=1, rtol=1e-12, atol=1e-14*delta/0.03, max_step=0.02, max_events=1)
    event = s["events"][0]
    assert event["loser"] == "B" and event["v_before"][0] > 0 > event["v_before"][1]
    companion = [event["r"], event["masses_before"][1]]
    P = TM.TwoShellMap(m=A.m, Mt=delta, atol=1e-14*delta/0.03)
    points = []
    for start in sorted([x, companion], key=lambda p: p[1]):
        end, DF = P(start, tangent=True)
        residual = float(np.max(np.abs(end - start)))
        trace = float(np.trace(DF))
        assert residual < 1e-11 and abs(trace) < 2
        points.append(dict(x=start, return_residual=residual, trace=trace))
    assert points[0]["x"][1] < row["saddle"][1] < points[1]["x"][1]
    return dict(delta=delta, saddle=row["saddle"], elliptic=points)


def main():
    root = Path(__file__).resolve().parent.parent
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results" / "bcr_section" / "layer_delta.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "addendum" / "results" / "fixed_point_pairs.json"
    rows = [pair(row) for row in json.loads(source.read_text())["summary"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(energies=rows), indent=1) + "\n")
    for row in rows:
        print(f"delta {row['delta']:g}: two elliptic points, max residual "
              f"{max(p['return_residual'] for p in row['elliptic']):.2e}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
