"""Check the small-tip elliptic center and the stored confined section trace (Appendix C 4 d).

At BCR-5 parameters, refine a nearby seed with the variational return map, then check the same point at default
and tighter settings. The winding check uses the saved A-inside head-on crossings of the low-growth control in
section_overview.json; it does not rerun the 20,000-time-unit orbit.
usage: python addendum/tip_fixed_point.py [OUT.json] [--overview INPUT.json]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
import numpy as np
from bcr_delta_scan import MFAC
from tangent_map import TwoShellMap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", type=Path, default=ROOT / "addendum/results/tip_fixed_point.json")
    p.add_argument("--overview", type=Path, default=ROOT / "results/bcr_section/section_overview.json")
    a = p.parse_args()
    delta, m = 0.03, MFAC * 0.03
    scale = np.array([1.0, 100.0])
    seed = [0.1863, 0.0157112]
    x = np.array(seed)
    T = TwoShellMap(m, Mt=delta)
    for _ in range(10):
        end, D = T(x, tangent=True)
        if np.linalg.norm(scale * (end - x)) < 1e-13:
            break
        x -= np.linalg.solve(D - np.eye(2), end - x)
    else:
        raise RuntimeError("fixed-point refinement did not converge")
    checks = []
    for rtol, step in ((1e-12, 0.02), (1e-13, 0.005)):
        P = TwoShellMap(m, Mt=delta, rtol=rtol, max_step=step)
        end, D = P(x, tangent=True)
        info = P.info(x)
        residual = float(np.linalg.norm(scale * (end - x)))
        trace, det = float(np.trace(D)), float(np.linalg.det(D))
        assert residual < 1e-10 and abs(trace) < 2 and abs(det - 1) < 1e-7
        assert info["status"] == 0 and info["crossings"] == 6
        checks.append(dict(rtol=rtol, atol=P.atol, max_step=step, return_point=end.tolist(),
                           return_residual=residual, tangent=D.tolist(), trace=trace, det=det,
                           linearized_rotation=float(np.arccos(trace / 2) / (2 * np.pi)),
                           crossings_per_return=info["crossings"], return_time=info["time"]))
    overview = json.loads(a.overview.read_text())
    assert np.isclose(overview["parameters"]["m"], m, rtol=1e-13, atol=0)
    assert overview["parameters"]["w"] == 0.2 and overview["parameters"]["masses"] == [0.0, 0.015, delta]
    control = next(r for r in overview["orbits"] if r["x0"] == [0.185, 0.0157])
    points = np.array(control["headon"])
    shifted = scale * (points - x)
    angle = np.unwrap(np.arctan2(shifted[:, 1], shifted[:, 0]))
    turns = np.diff(angle) / (2 * np.pi)
    assert np.all(turns < 0)
    winding = dict(x0=control["x0"], section_points=len(points), R_range=control["R_range"],
                   mean_signed_turns_per_return=float(turns.mean()),
                   mean_absolute_turns_per_return=float(np.abs(turns).mean()))
    result = dict(parameters=dict(delta=delta, m=m, w=0.2),
                  section="A inside and moving outward, B outside and moving inward; before crossing",
                  seed=seed, x=x.tolist(), orbit_chart=(scale * x).tolist(), checks=checks, control=winding)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"elliptic center (R, 100 M_mid) = {result['orbit_chart']}")
    for c in checks:
        print(f"rtol {c['rtol']:g}, step {c['max_step']:g}: residual {c['return_residual']:.2e}, "
              f"trace {c['trace']:.6f}, {c['crossings_per_return']} crossings per return")
    print(f"stored control: {len(points)} head-on points, "
          f"mean absolute winding {winding['mean_absolute_turns_per_return']:.6f} turns per return")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
