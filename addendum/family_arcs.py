"""Check a resonant family trace and finite sampling of another trace (Appendix B 3 c).

Refine an elliptic 23-return cycle at delta=0.018 and check its tangent at two settings. At delta=0.024, compare
the head-on point groups at t=20,000 and 100,000, using linking distance 0.006 in (R, 3 M_mid/delta). Repeat the
flight integration with a smaller step and tighter relative tolerance. These finite-resolution groups are not
a count of invariant islands.
usage: python addendum/family_arcs.py [OUT.json]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import bcr_delta_scan as B
from common import N
from tangent_map import TwoShellMap


def iterate(T, x, period):
    points, y, D = [], np.array(x), np.eye(2)
    for _ in range(period):
        points.append(y.tolist())
        y, J = T(y, tangent=True)
        D = J @ D
    return y, D, np.array(points)


def resonant_cycle():
    delta, period = 0.018, 23
    seed = [0.44798915, 0.00901096]
    scale = np.array([1.0, 3 / delta])
    x = np.array(seed)
    T = TwoShellMap(B.MFAC * delta, Mt=delta, atol=1e-14 * delta / 0.03)
    for _ in range(10):
        end, D, _ = iterate(T, x, period)
        if np.linalg.norm(scale * (end - x)) < 1e-11:
            break
        x -= np.linalg.solve(D - np.eye(2), end - x)
    else:
        raise RuntimeError("23-return cycle refinement did not converge")
    checks = []
    for rtol, step in ((1e-12, 0.02), (1e-13, 0.005)):
        P = TwoShellMap(B.MFAC * delta, Mt=delta, atol=1e-14 * delta / 0.03, rtol=rtol, max_step=step)
        end, D, points = iterate(P, x, period)
        residual = float(np.linalg.norm(scale * (end - x)))
        trace, det = float(np.trace(D)), float(np.linalg.det(D))
        earlier = float(np.min(np.linalg.norm(scale * (points[1:] - x), axis=1)))
        assert residual < 1e-9 and earlier > 1e-6 and abs(trace) < 2 and abs(det - 1) < 1e-7
        checks.append(dict(rtol=rtol, atol=P.atol, max_step=step, closure_residual=residual,
                           nearest_earlier_return=earlier, trace=trace, det=det, tangent=D.tolist()))
    return dict(delta=delta, m=B.MFAC * delta, period=period, seed=seed, x=x.tolist(),
                orbit=points.tolist(), orbit_chart=(points * scale).tolist(), checks=checks)


def sampled_arcs(rtol, step):
    delta, radius, tmax, link = 0.024, 1.5, 1e5, 0.006
    A, C = B.shells(delta)
    inward = -np.sqrt(-N.potential(radius, 0.0, delta / 2, A))
    outward = np.sqrt(-N.potential(radius, delta / 2, delta, C))
    atol = 1e-14 * delta / 0.03
    run = N.simulate([A, C], [0.0, delta / 2, delta], [radius, inward, radius, outward], order=[0, 1],
                     tmax=tmax, anchor=1, rtol=rtol, atol=atol, max_step=step, max_events=2_000_000)
    assert run["status"] == "time_limit" and run["t_end"] >= tmax
    points, times = B.section_points(run["events"])
    windows = []
    for stop in (2e4, tmax):
        q = points[times <= stop] * [1.0, 3 / delta]
        pairs = cKDTree(q).query_pairs(link, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(q), len(q)))
        groups, _ = connected_components(graph, directed=False)
        windows.append(dict(tmax=stop, headon_points=len(q), groups=int(groups)))
    assert [w["groups"] for w in windows] == [58, 2]
    return dict(delta=delta, m=A.m, w=A.w, R_i=radius, initial_order="A inside, contracting; B outside, expanding",
                rtol=rtol, atol=atol, max_step=step, linking_distance=link,
                chart="R, 3 M_mid/delta", status=run["status"], t_end=run["t_end"], windows=windows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", type=Path, default=ROOT / "addendum/results/family_arcs.json")
    a = p.parse_args()
    cycle = resonant_cycle()
    print(f"23-return elliptic cycle: {cycle['x']}, trace {cycle['checks'][0]['trace']:.6f}", flush=True)
    samples = []
    for rtol, step in ((1e-12, 0.02), (1e-13, 0.01)):
        sample = sampled_arcs(rtol, step)
        samples.append(sample)
        print(f"delta 0.024, rtol {rtol:g}, step {step:g}: {sample['windows']}", flush=True)
    result = dict(section="A inside and moving outward, B outside and moving inward; before crossing",
                  cycle=cycle, sampling=samples)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
