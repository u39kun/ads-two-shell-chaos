"""Compare signed and copied incoming signs in selected type (ii) trajectories.

The copied-sign kernel is isolated from the production solver. It retains the
updated speed magnitudes, changing only the outgoing material-shell signs.
usage: python addendum/sign_scope.py OUT.json
"""

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
import numpy as np
from numba import njit
import fastshells as F
import n_shells as N


@njit(cache=True)
def copied_crossing(R, va, vb, lo, mid, hi, ma, wa, mb, wb):
    mp, na, nb, gamma, transfer, fm = F._crossing(R, va, vb, lo, mid, hi, ma, wa, mb, wb)
    return mp, np.copysign(abs(na), va), np.copysign(abs(nb), vb), gamma, transfer, fm


def copied_solver():
    """Bind a separate compiled kernel without changing fastshells globals."""
    source = F._core.py_func
    assert "_crossing" in source.__code__.co_names
    scope = dict(vars(F), _crossing=copied_crossing)
    core = types.FunctionType(source.__code__, scope, source.__name__, source.__defaults__, source.__closure__)
    scope["_core"] = njit(cache=False)(core)
    sim = types.FunctionType(F.simulate.__code__, scope, "simulate_copied", F.simulate.__defaults__)
    sim.__kwdefaults__ = F.simulate.__kwdefaults__.copy()
    return sim


def run(sim, delta, tmax, radius=1.5, anchor=1):
    m = 0.9 * 20 ** (-0.4) * delta
    shells = [N.Shell("A", m, 0.2), N.Shell("B", m, 0.2)]
    va = -np.sqrt(-N.potential(radius, 0.0, delta / 2, shells[0]))
    vb = np.sqrt(-N.potential(radius, delta / 2, delta, shells[1]))
    return sim(shells, [0.0, delta / 2, delta], [radius, va, radius, vb], order=[0, 1],
               tmax=tmax, anchor=anchor, rtol=1e-12, atol=1e-14 if anchor == 2 else 1e-14 * delta / 0.03,
               max_step=0.02, horizon_cutoff=1e-6, max_events=100000)


def summarize(q):
    flips = [e for e in q["events"] if np.any(np.array(e["v_before"]) * e["v_after"] < 0)]
    return dict(status=q["status"], crossings=len(q["events"]), t_end=q["t_end"],
                direction_reversing_crossings=len(flips), first_reversal_t=flips[0]["t"] if flips else None)


def main():
    copied = copied_solver()
    result = dict(rtol=1e-12, max_step=0.02, horizon_cutoff=1e-6,
                  initial_data="type (ii); A inside contracting, B outside expanding; R_i=1.5",
                  collapse=[], family={}, critical=[])
    for delta in (0.0370, 0.0374, 0.05586):
        row = dict(delta=delta, clock="middle", tmax=1000)
        for rule, sim in (("signed", F.simulate), ("copied", copied)):
            row[rule] = summarize(run(sim, delta, 1000))
        result["collapse"].append(row)
        print(row, flush=True)
    family = dict(delta=0.03, clock="middle", tmax=2000, displacement=1e-9,
                  observable="absolute endpoint difference of the outermost radii")
    for rule, sim in (("signed", F.simulate), ("copied", copied)):
        ref = run(sim, 0.03, 2000)
        twin = run(sim, 0.03, 2000, radius=1.5 + 1e-9)
        assert ref["status"] == twin["status"] == "time_limit"
        family[rule] = dict(**summarize(ref), endpoint_separation=abs(
            max(ref["state_end"][::2]) - max(twin["state_end"][::2])))
    result["family"] = family
    print(family, flush=True)
    source = json.loads((ROOT / "results/paper/bcr_critical.json").read_text())
    for eps, row in zip(source["eps"], source["runs"]):
        if eps > 3e-6 or row.get("crossings") != 3 or row.get("trapped_rank") != 0:
            continue
        signed = run(F.simulate, row["delta"], 1000, anchor=2)
        other = run(copied, row["delta"], 1000, anchor=2)
        record = dict(delta=row["delta"], eps=eps, clock="boundary", **summarize(signed),
                      identical_events=signed["events"] == other["events"],
                      identical_endpoint=signed["state_end"] == other["state_end"],
                      identical_status=signed["status"] == other["status"])
        assert record["direction_reversing_crossings"] == 0
        assert record["identical_events"] and record["identical_endpoint"] and record["identical_status"]
        result["critical"].append(record)
    assert len(result["critical"]) == 15
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + "\n")
    print("critical: all 15 runs have no direction reversals and identical events/endpoints", flush=True)


if __name__ == "__main__":
    main()
