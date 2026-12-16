"""Addendum: crossing counts before collapse along BCR's type (ii) series under both crossing rules (Fig. 10).

Brito, Cardoso & Rocha (PRD 94, 024003) archived the number of shell crossings before collapse for their type (ii)
data with w = 0.2 at 5598 energies, delta = 0.03698 to 0.065 (addendum/data/bcr_crossings_w02.npy: rows
20*delta, count, converted from the archived table without changing a value). Each archived row is evolved twice from the same initial state, once with the
signed crossing update of fastshells.py and once with the copied-incoming-sign kernel of sign_scope.py, which keeps
the updated speed magnitudes and changes only the outgoing signs. Initial data, tolerances and clock are those of
sign_scope.run: both shells at R_i = 1.5, inner contracting and outer expanding, region masses 0, delta/2, delta,
rest-mass parameter 0.9*20^(-0.4)*delta, relative tolerance 1e-12, static time of the region between the shells.
Every encounter after the start is counted, including overtaking crossings. A run that reaches the time limit
without meeting the horizon cutoff is recorded as such and never as a count before collapse.

Stages, all saved in one file:
  series       every archived row under both rules: t <= 1000, maximum step 0.02, horizon cutoff 1e-6;
  refinement   the archived rows with delta <= 0.0375 (these include every row whose outcome differs between the
               rules) repeated at maximum step 0.005 and 0.00125, at cutoff 1e-8 and 1e-10, and at 0.00125 with 1e-10;
  survivors    every row whose signed run reaches t = 1000, continued to t = 1e5, and three of them to t = 1e6;
  brackets     new energies, not archive rows, at spacing 1e-7 between each pair of adjacent archived rows across
               which the outcome changes (signed rule: all such pairs up to delta = 0.0375; copied rule: its
               13-to-11 step), at the series settings and at maximum step 0.00125 with cutoff 1e-10; the pair that
               separates surviving from collapsing signed runs is followed to t = 1e5;
  trace        the first 16 crossings at delta = 0.037 under both rules.

usage (from the repository root): python addendum/collapse_counts.py OUT.json [--workers N]      (about 6 minutes)"""

import argparse, json, os, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
sys.path.insert(0, str(HERE))
import numpy as np
import fastshells as F
import n_shells as N
import sign_scope as SS

DATA = HERE / "data" / "bcr_crossings_w02.npy"
BASE = dict(tmax=1000.0, max_step=0.02, cutoff=1e-6)
FINE = dict(max_step=0.00125, cutoff=1e-10)
REFINE_BELOW = 0.0375
REFINEMENTS = (dict(max_step=0.005), dict(max_step=0.00125), dict(cutoff=1e-8), dict(cutoff=1e-10), FINE)
SIMS = {}


def archive_rows():
    """Archived rows in file order: row number, archived first column 20*delta, delta, count."""
    return [dict(line=k, scaled_delta=float(x), delta=float(x) / 20.0, bcr=int(n))
            for k, (x, n) in enumerate(np.load(DATA), 1)]


def init():
    SIMS["signed"] = F.simulate
    SIMS["copied"] = SS.copied_solver()


def evolve(rule, delta, tmax, max_step, cutoff, radius=1.5):
    m = 0.9 * 20 ** (-0.4) * delta
    shells = [N.Shell("A", m, 0.2), N.Shell("B", m, 0.2)]
    va = -np.sqrt(-N.potential(radius, 0.0, delta / 2, shells[0]))
    vb = np.sqrt(-N.potential(radius, delta / 2, delta, shells[1]))
    return SIMS[rule](shells, [0.0, delta / 2, delta], [radius, va, radius, vb], order=[0, 1], tmax=tmax, anchor=1,
                      rtol=1e-12, atol=1e-14 * delta / 0.03, max_step=max_step, horizon_cutoff=cutoff,
                      max_events=1_000_000)


def summarize(q, events=0):
    ev = q["events"]
    t = np.array([e["t"] for e in ev])
    flips = [k for k, e in enumerate(ev) if any(a * b < 0 for a, b in zip(e["v_before"], e["v_after"]))]
    out = dict(status=q["status"], crossings=len(ev), t_end=q["t_end"], reversals=len(flips),
               first_reversal=[flips[0] + 1, float(t[flips[0]])] if flips else None,
               min_gap=float(np.min(np.diff(np.concatenate([[0.0], t])))) if len(ev) else None)
    if events:
        out["events"] = [dict(number=e["number"], t=e["t"], r=e["r"], pair=e["pair"], v_before=e["v_before"],
                              v_after=e["v_after"], mid_mass_after=e["masses_after"][1]) for e in ev[:events]]
    return out


def task(args):
    key, rule, delta, kw, events = args
    try:
        out = summarize(evolve(rule, delta, **kw), events)
    except ValueError as err:  # solver failure: kept apart from both physical outcomes
        out = dict(status="solver_error", error=str(err))
    return key, out


def outcome(x):
    """What a run is compared by: its status, and its count if it met the horizon cutoff."""
    return x["status"], x["crossings"] if x["status"] == "horizon_approach" else None


def dumps(o, ind=0):
    """JSON with one line per record: dicts are indented, lists of records put each record on its own line."""
    pad = " " * ind
    if isinstance(o, dict) and o:
        return "{\n" + ",\n".join(f"{pad} {json.dumps(k)}: {dumps(v, ind + 1)}" for k, v in o.items()) + "\n" + pad + "}"
    if isinstance(o, list) and o and all(isinstance(x, (dict, list)) for x in o):
        return "[\n" + ",\n".join(pad + " " + json.dumps(x) for x in o) + "\n" + pad + "]"
    return json.dumps(o)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    t0 = time.time()
    rows = archive_rows()
    with Pool(a.workers, initializer=init) as pool:

        def run(jobs):
            """jobs: (key, rule, delta, settings, events) -> {key: summary}; long runs are spread over the pool."""
            return dict(pool.imap_unordered(task, jobs, chunksize=1 if max(j[3]["tmax"] for j in jobs) > 1000 else 16))

        # series
        res = run([((k, r), r, row["delta"], BASE, 0) for k, row in enumerate(rows) for r in ("signed", "copied")])
        for (k, r), out in res.items():
            rows[k][r] = out
        assert not any(row[r]["status"] == "solver_error" for row in rows for r in ("signed", "copied"))
        changed = [k for k, row in enumerate(rows) if outcome(row["signed"]) != outcome(row["copied"])]
        print(f"series: {len(rows)} rows; copied rule matches the archived count in "
              f"{sum(outcome(r['copied']) == ('horizon_approach', r['bcr']) for r in rows)}; "
              f"signed outcome differs from copied in {len(changed)} ({time.time() - t0:.0f} s)", flush=True)

        # refinement
        low = [k for k, row in enumerate(rows) if row["delta"] <= REFINE_BELOW + 1e-12]
        assert set(changed) <= set(low)
        refinement = []
        for change in REFINEMENTS:
            kw = dict(BASE, **change)
            res = run([((k, r), r, rows[k]["delta"], kw, 0) for k in low for r in ("signed", "copied")])
            rec = dict(max_step=kw["max_step"], cutoff=kw["cutoff"], rows=len(low))
            for r in ("signed", "copied"):
                both = [(rows[k][r], res[(k, r)]) for k in low]
                shift = [abs(x["t_end"] - y["t_end"]) for x, y in both if x["status"] == y["status"] == "horizon_approach"]
                rec[r] = dict(changed_outcomes=sum(outcome(x) != outcome(y) for x, y in both),
                              changed_crossings_at_time_limit=sum(x["crossings"] != y["crossings"] for x, y in both
                                                                  if x["status"] == y["status"] == "time_limit"),
                              max_cutoff_time_shift=max(shift))
            refinement.append(rec)
        print(f"refinement: {len(low)} rows at {len(REFINEMENTS)} settings ({time.time() - t0:.0f} s)", flush=True)

        # survivors
        alive = [k for k, row in enumerate(rows) if row["signed"]["status"] == "time_limit"]
        res = run([(k, "signed", rows[k]["delta"], dict(BASE, tmax=1e5), 0) for k in alive])
        survivors = [dict(line=rows[k]["line"], delta=rows[k]["delta"], **res[k]) for k in alive]
        pick = sorted({alive[0], min(alive, key=lambda k: abs(rows[k]["delta"] - 0.037)), alive[-1]})
        res = run([(k, "signed", rows[k]["delta"], dict(BASE, tmax=1e6), 0) for k in pick])
        longest = [dict(line=rows[k]["line"], delta=rows[k]["delta"], **res[k]) for k in pick]
        print(f"survivors: {len(alive)} rows to t = 1e5, {len(pick)} to t = 1e6 ({time.time() - t0:.0f} s)", flush=True)

        # brackets
        pairs = [("signed", k) for k in low[:-1] if outcome(rows[k]["signed"]) != outcome(rows[k + 1]["signed"])]
        pairs += [("copied", k) for k in low[:-1] if (rows[k]["copied"]["crossings"], rows[k + 1]["copied"]["crossings"]) == (13, 11)]
        brackets = []
        for rule, k in pairs:
            lo, hi = rows[k]["delta"], rows[k + 1]["delta"]
            n = round((hi - lo) / 1e-7)
            deltas = [round(lo + j * 1e-7, 10) for j in range(1, n)]
            tmax = 1e5 if "time_limit" in (rows[k][rule]["status"], rows[k + 1][rule]["status"]) else 1000.0
            base = run([(j, rule, d, dict(BASE, tmax=tmax), 0) for j, d in enumerate(deltas)])
            fine = run([(j, rule, d, dict(BASE, tmax=tmax, **FINE), 0) for j, d in enumerate(deltas)])
            samples = [dict(delta=d, status=base[j]["status"], crossings=base[j]["crossings"], t_end=base[j]["t_end"],
                            fine_status=fine[j]["status"], fine_crossings=fine[j]["crossings"],
                            fine_t_end=fine[j]["t_end"]) for j, d in enumerate(deltas)]
            step = next(j for j in range(len(samples) + 1)
                        if j == len(samples) or outcome(base[j]) != outcome(rows[k][rule]))
            brackets.append(dict(rule=rule, between=[lo, hi], tmax=tmax,
                                 outcomes=[list(outcome(rows[k][rule])), list(outcome(rows[k + 1][rule]))],
                                 last_like_lower=deltas[step - 1] if step else lo,
                                 first_unlike_lower=deltas[step] if step < len(deltas) else hi,
                                 changed_at_fine_settings=[s["delta"] for s in samples
                                                           if (s["status"], s["crossings"]) != (s["fine_status"], s["fine_crossings"])],
                                 samples=samples))
        print(f"brackets: {len(brackets)} transitions ({time.time() - t0:.0f} s)", flush=True)

        # trace
        res = run([(r, r, 0.037, BASE, 16) for r in ("signed", "copied")])
        trace = dict(delta=0.037, signed=res["signed"], copied=res["copied"])

    same_count = [row for k, row in enumerate(rows) if k not in set(changed)]
    summary = dict(
        rows=len(rows), delta=[rows[0]["delta"], rows[-1]["delta"]],
        copied_matches_archive=sum(outcome(r["copied"]) == ("horizon_approach", r["bcr"]) for r in rows),
        signed_differs_from_copied=len(changed), last_changed_delta=rows[changed[-1]]["delta"],
        signed_survives_to_1000=len(alive), survivors_delta=[rows[alive[0]]["delta"], rows[alive[-1]]["delta"]],
        survivors_reaching_1e5=sum(s["status"] == "time_limit" for s in survivors),
        survivors_reaching_1e6=sum(s["status"] == "time_limit" for s in longest),
        changed_counts=dict(Counter(f"{rows[k]['copied']['crossings']} to {rows[k]['signed']['crossings']}"
                                    for k in changed if rows[k]["signed"]["status"] == "horizon_approach")),
        equal_count_rows_with_reversal=sum(r["signed"]["reversals"] > 0 for r in same_count),
        equal_count_rows_with_different_cutoff_time=sum(r["signed"]["t_end"] != r["copied"]["t_end"] for r in same_count),
        max_cutoff_time_difference_at_equal_count=max(abs(r["signed"]["t_end"] - r["copied"]["t_end"]) for r in same_count),
        last_delta_with_reversal=max(r["delta"] for r in rows if r["signed"]["reversals"] > 0),
        min_crossing_gap=min(r[x]["min_gap"] for r in rows for x in ("signed", "copied")),
    )
    result = dict(
        settings=dict(BASE, rtol=1e-12, atol="1e-14*delta/0.03", clock="static time of the region between the shells",
                      initial_data="type (ii); A inside contracting, B outside expanding; R_i=1.5",
                      rules=dict(signed="fastshells crossing update", copied="sign_scope copied-sign kernel"),
                      archive="data/bcr_crossings_w02.npy (rows: 20*delta, count)"),
        summary=summary, refinement=refinement, survivors_t1e5=survivors, survivors_t1e6=longest, brackets=brackets,
        trace=trace, series=rows, seconds=time.time() - t0)
    Path(a.out).write_text(dumps(result) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
