"""Addendum: both crossing rules at BCR's archived energies around the upper edge of the three-crossing branch.

Brito, Cardoso & Rocha (PRD 94, 024003) archived the crossing count and the black-hole mass for their type (ii)
data with w = 0.2 on two grids around the transition they call 1 -> 3: 1892 rows at spacing 1e-7
(addendum/data/bcr_zoom_w02_coarse.npy) and 2261 rows at spacing 1e-10 (bcr_zoom_w02_fine.npy). The rows are
delta, count, mass, converted from the archived tables without changing a value. Each row is evolved with the signed crossing update of
fastshells.py and with the copied-incoming-sign kernel of sign_scope.py, at the settings of
core/bcr_validation.py: exterior (boundary) time to t = 1000, relative tolerance 1e-12, absolute tolerance 1e-14,
maximum step 0.02, horizon cutoff 1e-6. Two masses are recorded at the cutoff: the mass of the region between the
shells, and the estimator of bcr_validation.py (the mass outside the shell with the smallest exterior metric
function, with that shell's rank: 0 inner, 1 outer).

Saved with the rows:
  summary   per grid: distinct and repeated energies, rows where the two rules give identical counts and end
            states, rows with a direction-reversing crossing, agreement of the counts with the archive; agreement of
            the middle-region mass with the archived mass; on the fine rows where the archive records three
            crossings and both rules four, the time and radius of the fourth crossing;
  cutoffs   signed rule on the fine grid at horizon cutoffs 1e-4 to 0.4: last row with three crossings and
            agreement with the archived counts;
  steps     signed-rule counts at six fine-grid energies for maximum step 0.02, 0.005 and 0.00125;
  fits      least-squares fits of M = M0 + A (delta_ref - delta)^gamma to the archived masses, unweighted:
            the fine rows where the archive keeps the inner-shell mass, for three reference energies (the bisected
            edge delta3_star of results/paper/bcr_critical.json, the archive's last three-crossing energy, and its
            first total-mass energy), with dM/d(delta) in three 100-row windows; and the coarse three-crossing rows
            within four distances of the bisected edge. The fitted exponent depends on the window.

usage (from the repository root): python addendum/collapse_zoom.py OUT.json [--workers N]      (about 20 seconds)"""

import argparse, json, os, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
sys.path.insert(0, str(HERE))
import numpy as np
from scipy.optimize import curve_fit
import fastshells as F
import n_shells as N
import sign_scope as SS
from collapse_counts import dumps

DATA = HERE / "data"
GRIDS = (("coarse", "bcr_zoom_w02_coarse.npy"), ("fine", "bcr_zoom_w02_fine.npy"))
CUTOFFS = (1e-4, 1e-3, 1e-2, 1e-1, 0.2, 0.3, 0.4)
STEPS = (0.02, 0.005, 0.00125)
STEP_ENERGIES = (0.0558631934, 0.0558631949, 0.0558631950, 0.0558631980, 0.0558632000, 0.0558632219)
SIMS = {}


def archive_rows():
    rows = []
    for grid, name in GRIDS:
        rows += [dict(grid=grid, line=k, delta=float(d), bcr_crossings=int(n), bcr_mass=float(m))
                 for k, (d, n, m) in enumerate(np.load(DATA / name), 1)]
    return rows


def init():
    SIMS["signed"] = F.simulate
    SIMS["copied"] = SS.copied_solver()


def task(args):
    key, rule, delta, max_step, cutoff = args
    m = 0.9 * 20 ** (-0.4) * delta
    shells = [N.Shell("A", m, 0.2), N.Shell("B", m, 0.2)]
    va = -np.sqrt(-N.potential(1.5, 0.0, delta / 2, shells[0]))
    vb = np.sqrt(-N.potential(1.5, delta / 2, delta, shells[1]))
    q = SIMS[rule](shells, [0.0, delta / 2, delta], [1.5, va, 1.5, vb], order=[0, 1], tmax=1000.0, rtol=1e-12,
                   atol=1e-14, max_step=max_step, max_events=100000, horizon_cutoff=cutoff)
    assert q["status"] == "horizon_approach", (delta, q["status"])
    ev, st, ms = q["events"], q["state_end"], q["masses_end"]
    order = [0 if n == "A" else 1 for n in q["order_end"]]
    rank = int(np.argmin([float(N.f(st[2 * i], ms[j + 1])) for j, i in enumerate(order)]))
    flips = [e["number"] for e in ev if any(a * b < 0 for a, b in zip(e["v_before"], e["v_after"]))]
    return key, dict(crossings=len(ev), t_end=q["t_end"], mid_mass=ms[1], rank=rank, estimator_mass=ms[rank + 1],
                     reversals=len(flips), first_reversal=flips[0] if flips else None,
                     t_last_two=[e["t"] for e in ev[-2:]], r_last=ev[-1]["r"] if ev else None, state_end=st)


def fit(eps, mass, p0=(0.031129, 7.0, 0.97)):
    p, c = curve_fit(lambda e, M0, A, g: M0 + A * e**g, eps, mass, p0=p0, maxfev=40000)
    return dict(n=len(eps), distance=[float(eps.min()), float(eps.max())], gamma=float(p[2]),
                gamma_err=float(np.sqrt(c[2, 2])), M0=float(p[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    t0 = time.time()
    rows = archive_rows()
    edge = json.loads((HERE.parent / "results" / "paper" / "bcr_critical.json").read_text())["delta3_star"]
    fine_idx = [k for k, r in enumerate(rows) if r["grid"] == "fine"]
    nominal = {round(rows[k]["delta"], 10): rows[k]["delta"] for k in fine_idx}
    with Pool(a.workers, initializer=init) as pool:
        run = lambda jobs: dict(pool.imap_unordered(task, jobs, chunksize=16))
        res = run([((k, r), r, row["delta"], 0.02, 1e-6) for k, row in enumerate(rows) for r in ("signed", "copied")])
        cut = {c: run([(k, "signed", rows[k]["delta"], 0.02, c) for k in fine_idx]) for c in CUTOFFS}
        stp = run([((e, kind, s), "signed", d, s, 1e-6) for e in STEP_ENERGIES
                   for kind, d in (("nominal", e), ("archive", nominal[e])) for s in STEPS])
    for k, row in enumerate(rows):
        s, c = res[(k, "signed")], res[(k, "copied")]
        row["identical"] = s["state_end"] == c["state_end"] and s["crossings"] == c["crossings"]
        row["copied_crossings"] = c["crossings"]
        row["signed"] = {x: s[x] for x in s if x != "state_end"}

    grids = {}
    for grid, _ in GRIDS:
        z = [r for r in rows if r["grid"] == grid]
        cnt = Counter(r["delta"] for r in z)
        rev = [r for r in z if r["signed"]["reversals"]]
        mis = [r for r in z if r["signed"]["crossings"] != r["bcr_crossings"]]
        grids[grid] = dict(
            rows=len(z), delta=[z[0]["delta"], z[-1]["delta"]], distinct_energies=len(cnt),
            repeated_energies=sorted(x for x, n in cnt.items() if n > 1),
            identical_under_both_rules=sum(r["identical"] for r in z),
            signed_three_crossing_rows=sum(r["signed"]["crossings"] == 3 for r in z),
            signed_three_crossing_rows_identical=sum(r["identical"] for r in z if r["signed"]["crossings"] == 3),
            reversal_rows=len(rev), reversal_delta=[rev[0]["delta"], rev[-1]["delta"]] if rev else None,
            reversal_at_crossing=sorted({r["signed"]["first_reversal"] for r in rev}),
            counts_at_reversal_rows=dict(signed=sorted({r["signed"]["crossings"] for r in rev}),
                                         copied=sorted({r["copied_crossings"] for r in rev})),
            count_matches_archive=dict(signed=len(z) - len(mis),
                                       copied=sum(r["copied_crossings"] == r["bcr_crossings"] for r in z)),
            count_mismatches=dict(rows=len(mis), distinct_energies=len({r["delta"] for r in mis}),
                                  delta=[mis[0]["delta"], mis[-1]["delta"]],
                                  pairs_archive_ours=dict(Counter(f"{r['bcr_crossings']} vs {r['signed']['crossings']}" for r in mis))))

    fine = [rows[k] for k in fine_idx]
    coarse = [r for r in rows if r["grid"] == "coarse"]
    inner = [r for r in fine if r["bcr_crossings"] == 3 and abs(r["bcr_mass"] - r["delta"]) > 1e-12]
    total = [r for r in fine if abs(r["bcr_mass"] - r["delta"]) <= 1e-12]
    tail = [r for r in fine if r["bcr_crossings"] == 4]
    three = [r for r in coarse if r["bcr_crossings"] == 3 and r["signed"]["crossings"] == 3]
    diff = lambda z: np.array([r["signed"]["mid_mass"] - r["bcr_mass"] for r in z])
    masses = dict(
        bisected_edge=edge,
        fine_inner_mass_rows=len(inner), fine_inner_delta=[inner[0]["delta"], inner[-1]["delta"]],
        fine_inner_distance_from_edge=[edge - inner[-1]["delta"], edge - inner[0]["delta"]],
        fine_inner_max_abs_difference=float(abs(diff(inner)).max()),
        estimator_selects_inner_shell_rows=sum(r["signed"]["rank"] == 0 for r in inner),
        estimator_first_outer_shell_delta=min(r["delta"] for r in inner if r["signed"]["rank"] == 1),
        archive_total_mass_rows=len(total), archive_total_mass_delta=[total[0]["delta"], total[-1]["delta"]],
        archive_total_mass_rows_by_outcome=dict(Counter(
            f"{r['signed']['crossings']} crossings, cutoff on {'inner' if r['signed']['rank'] == 0 else 'outer'} shell"
            for r in total)),
        mid_mass_where_cutoff_on_inner_shell_after_four=[
            [r["signed"]["mid_mass"] for r in total if r["signed"]["rank"] == 0][0],
            [r["signed"]["mid_mass"] for r in total if r["signed"]["rank"] == 0][-1]],
        fine_four_crossing_rows=len(tail), fine_four_crossing_max_abs_difference=float(abs(diff(tail)).max()),
        coarse_three_crossing_rows=len(three),
        coarse_archive_minus_mid_mass=[float((-diff(three)).min()), float((-diff(three)).max())],
        shared_energies=[dict(delta=round(f["delta"], 10), coarse=[c["bcr_crossings"], c["bcr_mass"]],
                              fine=[f["bcr_crossings"], f["bcr_mass"]], signed_crossings=f["signed"]["crossings"])
                         for f in fine for c in coarse if abs(c["delta"] - f["delta"]) < 2e-11])

    band = [r for r in fine if r["bcr_crossings"] == 3 and r["signed"]["crossings"] == 4]
    lead = [r["signed"]["t_end"] - r["signed"]["t_last_two"][1] for r in band]
    gap = [r["signed"]["t_last_two"][1] - r["signed"]["t_last_two"][0] for r in band]
    fext = lambda r: 1 - 2 * r["delta"] / r["signed"]["r_last"] + r["signed"]["r_last"] ** 2
    roots = np.roots([1, 0, 1, -2 * band[0]["delta"]])
    fourth = dict(rows=len(band), distinct_energies=len({r["delta"] for r in band}),
                  delta=[band[0]["delta"], band[-1]["delta"]], copied_crossings=sorted({r["copied_crossings"] for r in band}),
                  time_before_cutoff=[min(lead), max(lead)], time_after_third_crossing=[min(gap), max(gap)],
                  radius_first_and_last=[band[0]["signed"]["r_last"], band[-1]["signed"]["r_last"]],
                  total_mass_horizon_radius_first=float(roots[np.argmin(abs(roots.imag))].real),
                  exterior_metric_function_first_and_last=[fext(band[0]), fext(band[-1])])

    cutoffs = {}
    for c in (1e-6,) + CUTOFFS:
        counts = [fine[j]["signed"]["crossings"] if c == 1e-6 else cut[c][k]["crossings"] for j, k in enumerate(fine_idx)]
        threes = [r["delta"] for r, n in zip(fine, counts) if n == 3]
        cutoffs[f"{c:g}"] = dict(last_three_crossing_delta=max(threes) if threes else None,
                                 count_matches_archive=sum(n == r["bcr_crossings"] for r, n in zip(fine, counts)),
                                 counts={str(n): v for n, v in sorted(Counter(counts).items())})
    steps = [dict(nominal=e, archive_value=nominal[e], max_steps=list(STEPS),
                  nominal_counts=[stp[(e, "nominal", s)]["crossings"] for s in STEPS],
                  archive_value_counts=[stp[(e, "archive", s)]["crossings"] for s in STEPS]) for e in STEP_ENERGIES]

    x = np.array([r["delta"] for r in inner]); am = np.array([r["bcr_mass"] for r in inner])
    om = np.array([r["signed"]["mid_mass"] for r in inner])
    xc = np.array([r["delta"] for r in three]); mc = np.array([r["bcr_mass"] for r in three])
    windows = (0, 900, len(x) - 100)
    fits = dict(
        fine_archive_mass=fit(edge - x, am), fine_mid_mass=fit(edge - x, om),
        fine_slope_windows=[dict(mean_distance=float(np.mean(edge - x[i:i + 100])),
                                 archive=float(np.polyfit(x[i:i + 100], am[i:i + 100], 1)[0]),
                                 mid_mass=float(np.polyfit(x[i:i + 100], om[i:i + 100], 1)[0])) for i in windows],
        fine_archive_mass_by_reference={
            name: dict(reference=ref, **fit(ref - x, am))
            for name, ref in (("bisected_edge", edge), ("archive_last_three_crossing_energy", band[-1]["delta"]),
                              ("archive_first_total_mass_energy", total[0]["delta"]))},
        coarse_archive_mass_by_window={f"{hi:g}": fit((edge - xc)[edge - xc <= hi], mc[edge - xc <= hi], p0=(0.031129, 5.0, 0.95))
                                       for hi in (1.2e-4, 3e-5, 1e-5, 3e-6)})

    result = dict(
        settings=dict(clock="exterior (boundary) time", tmax=1000.0, rtol=1e-12, atol=1e-14, max_step=0.02,
                      horizon_cutoff=1e-6, initial_data="type (ii); A inside contracting, B outside expanding; R_i=1.5",
                      rules=dict(signed="fastshells crossing update", copied="sign_scope copied-sign kernel"),
                      archive="data/bcr_zoom_w02_coarse.npy, data/bcr_zoom_w02_fine.npy (rows: delta, count, mass)"),
        summary=grids, masses=masses, fourth_crossing=fourth, cutoffs=cutoffs, steps=steps, fits=fits, rows=rows,
        seconds=time.time() - t0)
    Path(a.out).write_text(dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in ("summary", "masses", "fourth_crossing", "cutoffs", "steps", "fits")}, indent=1))
    print(f"wrote {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
