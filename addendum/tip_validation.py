"""Independent crossing sequences, short reversal and twins for a tip and a control.

usage: python addendum/tip_validation.py OUT.json
Reads the confirmed starts in addendum/results/tip_sampling/checks.json.
The independent solver uses coordinate velocities and a geometric crossing rule.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
import numpy as np
import independent_check as I
import fastshells as F
import n_shells as N


def seeds(x):
    R, mid = x
    delta, w = 0.03, 0.2
    m = 0.9 * 20 ** (-2 * w) * delta
    shells = [N.Shell("A", m, w), N.Shell("B", m, w)]
    va = np.sqrt(I.Rdot2(R, 0.0, mid, m, w))
    vb = -np.sqrt(I.Rdot2(R, mid, delta, m, w))
    mp, xa, xb, _ = I.crossing(R, I.X_from_Rdot(va, R, mid), I.X_from_Rdot(vb, R, mid),
                              0.0, mid, delta, m, m, w)
    independent = dict(m=[m, m], w=w, masses=[0.0, mp, delta], state=[R, xa, R, xb], order=[1, 0])
    mq, pa, pb, _, _ = N.crossing(R, va, vb, 0.0, mid, delta, shells[0], shells[1])
    compiled = dict(shells=shells, masses=[0.0, mq, delta], state=[R, pa, R, pb], order=[1, 0])
    return independent, compiled


def compiled_run(seed, tmax, rtol=1e-12, step=0.02):
    q = F.simulate(**seed, tmax=tmax, anchor=1, rtol=rtol, atol=rtol * 0.01,
                   max_step=step, max_events=100000)
    assert q["status"] == "time_limit"
    return q


def reversal(seed, stop, rtol, step):
    ref = compiled_run(seed, 10.0, rtol, step)
    fwd = compiled_run(seed, stop, rtol, step)
    state = np.array(fwd["state_end"])
    state[1::2] *= -1
    back = compiled_run(dict(shells=seed["shells"], masses=fwd["masses_end"], state=state,
                             order=["AB".index(k) for k in fwd["order_end"]]), stop - 10.0, rtol, step)
    target = np.array(ref["state_end"])
    target[1::2] *= -1
    assert back["order_end"] == ref["order_end"]
    return dict(T=stop, t0=10.0, rtol=rtol, max_step=step, same_order=True,
                max_state_difference=float(np.max(abs(target - back["state_end"]))),
                max_mass_difference=float(np.max(abs(np.array(ref["masses_end"]) - back["masses_end"]))))


def twin_growth(x, times=(200.0, 225.0)):
    """Outermost-radius endpoint differences before the twins decorrelate."""
    displacement = 1e-9
    actual_displacement = float((x[0] + displacement) - x[0])
    first = seeds(x)
    second = seeds([x[0] + displacement, x[1]])
    rows = []
    for t in times:
        for solver, rtol, atol, step in (
            ("independent", 1e-13, 1e-15, None),
            ("independent", 3e-14, 3e-16, None),
            ("compiled", 1e-12, 1e-14, 0.02),
            ("compiled", 1e-13, 1e-15, 0.005),
        ):
            if solver == "independent":
                states = [I.evolve(**seed[0], tmax=t, rtol=rtol, atol=atol,
                                   return_endpoint=True)[2]["state"] for seed in (first, second)]
            else:
                states = [compiled_run(seed[1], t, rtol, step)["state_end"] for seed in (first, second)]
            separation = abs(max(states[0][::2]) - max(states[1][::2]))
            rows.append(dict(time=t, solver=solver, rtol=rtol, atol=atol, max_step=step,
                             endpoint_separation=float(separation), amplification=float(separation / displacement)))
    return dict(displacement=displacement, actual_displacement=actual_displacement,
                observable="outermost radius at endpoint",
                clock="middle", samples=rows)


def check(row):
    x = row["x0"]
    independent, compiled = seeds(x)
    events, worst = I.evolve(**independent, tmax=100)
    refined, _ = I.evolve(**independent, tmax=100, rtol=3e-14, atol=3e-16)
    assert len(events) == len(refined) and all(e["inner"] == q["inner"] for e, q in zip(events, refined))
    self_check = dict(rtol=[1e-13, 3e-14], crossings=len(events),
                      max_dt=max(abs(e["t"] - q["t"]) for e, q in zip(events, refined)),
                      max_dR=max(abs(e["r"] - q["r"]) for e, q in zip(events, refined)),
                      max_dM=max(abs(e["M_after"] - q["M_after"]) for e, q in zip(events, refined)))
    comparisons = []
    for rtol, step in ((1e-12, 0.02), (1e-13, 0.005)):
        q = compiled_run(compiled, 100, rtol, step)
        ev = q["events"]
        same = len(ev) == len(events) and all(e["loser"] == "AB"[i["inner"]] for e, i in zip(ev, events))
        assert same
        differences = {name: max(abs(e[key] - i[other]) for e, i in zip(ev, events))
                       for name, key, other in (("max_dt", "t", "t"), ("max_dR", "r", "r"))}
        differences["max_dM"] = max(abs(e[k][1] - i[v]) for e, i in zip(ev, events)
                                       for k, v in (("masses_before", "M_before"), ("masses_after", "M_after")))
        gaps = np.diff([0.0] + [e["t"] for e in ev])
        relative_sinh = []
        for e in ev:
            fm = I.fz(e["r"], e["masses_before"][1])
            a, b = e["v_before"]
            relative_sinh.append(abs((np.sqrt(b * b + fm) * a - np.sqrt(a * a + fm) * b) / fm))
        comparisons.append(dict(rtol=rtol, max_step=step, crossings=len(ev), same_sequence=same,
                                min_detected_crossing_gap=float(min(gaps)),
                                min_abs_relative_sinh=float(min(relative_sinh)), **differences))
    out = dict(id=row["id"], delta=0.03, m=independent["m"][0], w=independent["w"],
               x0=x, control=row["control"], clock="middle", tmax=100,
               independent_rtol=1e-13, independent_atol=1e-15, junction_check=worst,
               comparisons=comparisons, independent_self=self_check,
               twin=twin_growth(x),
               reversal=[reversal(compiled, 100, rt, step) for rt, step in ((1e-12, 0.02), (1e-13, 0.005))])
    print(out, flush=True)
    return out


def main():
    rows = json.loads((ROOT / "addendum/results/tip_sampling/checks.json").read_text())["rows"]
    ids = ("0.03|small|base|11|0.9", "0.03|control|1")
    selected = [next(r for r in rows if r["id"] == key) for key in ids]
    out = dict(event_detection_limit="A minimum detected gap does not exclude an undetected crossing pair.",
               cases=[check(row) for row in selected])
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
