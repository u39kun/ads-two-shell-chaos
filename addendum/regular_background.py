"""Tangent checks for the gray orbits in Figures 2 and 7 (Appendix B 2 c).

Check every stored inner-background start and a radial sequence outside BCR-5 at
fixed saddle mass. Follow the variational tangent through middle-region time T,
using actual return-bounded times for the late window [T/4, T]. A completed run
with absolute rate below 1e-3 is consistent with regular motion over this window;
this is a finite-time check, not a proof of an invariant curve. Keep section
points for the outer runs so the figure can be drawn without a new integration.

usage: python addendum/regular_background.py OUT.json [--workers N] [--T 20000]
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
import numpy as np
from scipy.optimize import brentq
import tangent_map as TM
import tip_sampling as TS

THRESHOLD = 1e-3
STATUS = {1: "forbidden start", 2: "integrator failure", 3: "return-time limit"}


def follow(case):
    delta, m, x0, target = case["delta"], case["m"], case["x0"], case["T"]
    scale = np.array([1.0, 3.0 / delta])
    model = TM.TwoShellMap(m=m, w=0.2, Min=0.0, Mt=delta, rtol=1e-12,
                          atol=1e-14 * delta / 0.03, max_step=0.02, tmax=5000.0)
    x = np.array(x0)
    v = np.array([1.0, 1.0]) / scale
    v /= np.linalg.norm(v * scale)
    clock, growth, counts = 0.0, 0.0, []
    cumulative = [[0.0, 0.0]]
    points = [x.tolist()] if case["source"] == "outer" else None
    status = "ok"
    while clock < target:
        st, x, derivative, duration, crossings = TM._return(
            x, model.m, model.w, model.Min, model.Mt, model.rtol, model.atol,
            model.max_step, True, model.tmax)
        if st:
            status = STATUS.get(st, str(st))
            break
        v = derivative @ v
        norm = np.linalg.norm(v * scale)
        if not np.isfinite(norm) or norm <= 0 or not np.isfinite(duration) or duration <= 0:
            status = "invalid tangent or duration"
            break
        growth += float(np.log(norm))
        v /= norm
        clock += float(duration)
        counts.append(int(crossings))
        cumulative.append([clock, growth])
        if points is not None:
            points.append(x.tolist())
    out = dict(source=case["source"], index=case["index"], x0=x0, status=status,
               returns=len(counts), time=clock,
               crossings_per_return_mean=float(np.mean(counts)) if counts else None,
               kind="incomplete")
    if points is not None:
        out["points"] = points
    if status == "ok":
        c = np.asarray(cumulative)
        first = int(np.searchsorted(c[:, 0], target / 4))
        elapsed = c[-1, 0] - c[first, 0]
        rate = float((c[-1, 1] - c[first, 1]) / elapsed)
        out.update(rate_per_time=rate, window_returns=[first, len(counts)],
                   window_times=[float(c[first, 0]), float(c[-1, 0])],
                   kind="regular" if np.isfinite(rate) and abs(rate) < THRESHOLD else "flagged")
    return out


def cases(section, target):
    delta, m = section["params"]["masses"][-1], section["params"]["m"]
    saddle = next(fp["x"] for fp in section["fixed_points"] if fp["kind"] == "hyperbolic")
    bcr = np.asarray(section["bcr_orbit"][0]["points"])
    arcs = []
    for side in (bcr[bcr[:, 0] < saddle[0]], bcr[bcr[:, 0] > saddle[0]]):
        arcs.append(float(side[np.argmin(abs(side[:, 1] - saddle[1])), 0]))
    small, large = TS.tips(delta)
    lower = lambda radius: TS.folds(delta, radius)[0] - saddle[1]
    upper = lambda radius: TS.folds(delta, radius)[1] - saddle[1]
    edge_small = brentq(lower, small, saddle[0]) if lower(small) > 0 else small
    edge_large = brentq(upper, saddle[0], large) if upper(large) < 0 else large
    margin, spacing = 0.03, 0.06
    first, last = arcs[1] + margin, edge_large - margin
    count = max(2, int(round((last - first) / spacing)) + 1)
    inner = [dict(source="inner", index=i, x0=r["x0"], delta=delta, m=m, T=target)
             for i, r in enumerate(section["background"]) if r["points"]]
    outer = [dict(source="outer", index=i, x0=[float(radius), saddle[1]], delta=delta, m=m, T=target)
             for i, radius in enumerate(np.linspace(first, last, count))]
    metadata = dict(parameters=dict(delta=delta, m=m, w=0.2, T=target, threshold=THRESHOLD,
                                   rtol=1e-12, atol=1e-14 * delta / 0.03, max_step=0.02,
                                   return_time_limit=5000.0, spacing=spacing, margin=margin),
                    saddle=saddle, bcr5_arcs_on_saddle_line=arcs,
                    saddle_line_edges=[edge_small, edge_large])
    return inner + outer, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--T", type=float, default=20000.0)
    args = parser.parse_args()
    if args.T <= 0 or args.workers < 1:
        parser.error("T and workers must be positive")
    section = json.loads((ROOT / "results/bcr_section/bcr_section.json").read_text())
    jobs, result = cases(section, args.T)
    started = time.time()
    with Pool(args.workers) as pool:
        result["runs"] = pool.map(follow, jobs, chunksize=1)
    result["seconds"] = time.time() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result))
    for source in ("inner", "outer"):
        rows = [r for r in result["runs"] if r["source"] == source]
        regular = [r for r in rows if r["kind"] == "regular"]
        print(f"{source}: {len(regular)} regular of {len(rows)} starts, T = {args.T:g}")
        for row in rows:
            rate = f"{row['rate_per_time']:+.6e}" if "rate_per_time" in row else "unavailable"
            print(f"  {row['index']:2d} R0={row['x0'][0]:.9f}, M0={row['x0'][1]:.12f}: "
                  f"{row['kind']}, rate {rate}, {row['returns']} returns, {row['status']}")


if __name__ == "__main__":
    main()
