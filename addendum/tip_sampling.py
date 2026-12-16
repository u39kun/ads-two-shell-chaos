"""Sample the physical tips of the head-on section across BCR's type (ii) family.

Produces the addendum data for Sec. IV C, Fig. 8, Table I, the archived tip inventory, and App. C 4.
The integration uses the shared tangent map and crossing solver.

Geometry: the tips are limiting states where both shells are at turning points.
For identical shells with mu(R) = m R^(-2w), m = MFAC delta, w = 0.2, and M_in = 0,
the ordinary-branch junction conditions give
    lower fold (A at a turning point): M_mid/mu + mu/(2R) = sqrt(f(R, 0)),
    upper fold (B at a turning point): (delta - M_mid)/mu - mu/(2R) = sqrt(f(R, delta)),
where f(R, M) = 1 - 2M/R + R^2. The allowed interval is M_lo(R) < M_mid < M_hi(R).
The tip radii are where the folds meet: delta = mu (sqrt(f(R, 0)) + sqrt(f(R, delta))).

The base grid uses 24 logarithmically spaced distances from each tip: 1e-3 to 0.15
at the small-R tip and 1e-3 to 0.25 at the large-R tip. At each radius it samples
M_mid = M_lo + q (M_hi - M_lo), with q = 0.1, 0.25, 0.5, 0.75, 0.9. This gives
120 starts per tip and energy, or 2880 at the twelve energies of bcr_survey.py ends.
Each start has an ID "delta|end|pass|i|q", with zero-based radial index i increasing
away from the tip. Integration uses full-precision x0 = (R, md delta), md = M_mid/delta.

Steps:
  geometry  compute tips, fold bounds, the outline, all starts, and their full
            admissibility checks using bcr_section_domain.py;
  pilot     check the construction at delta = 0.006, 0.012, 0.020 and run 18 starts:
            the nearest radius at both tips, with q = 0.1, 0.5, 0.9;
  screen    run the base grid and off-grid references to T = 2000, following the
            bcr_survey.run() protocol with actual window endpoints recorded;
  confirm   apply the long-run rule below, then obtain event-located crossing
            statistics and the embedded-norm check for selected starts and two
            regular controls. Crossing zones are the outermost fifths of the
            physical section's radial extent; the norm check calls bcr_chart_check.py.
Run geometry before pilot or screen. Confirmation reads geometry and screen outputs.

Screening rates use middle-region time and the chart (R, 3 M_mid/delta). Accumulated
log growth is saved every tenth return. The nominal [T/4, T] window begins at the
first saved return at or after T/4 and ends at the first return at or after T.
Actual return indices and times are saved for this window and four nominal blocks;
missing or zero-duration windows have no rate. Failed returns are checked for
collapse with the event-located solver, as in bcr_survey.run().

Confirmation rule, fixed before production: rank finite short rates above 1e-2
within each (delta, tip). Select the first candidate that passes at both settings
of bcr_survey_checks.py: rtol 1e-12 with steps <= 0.02, and rtol 1e-13 with steps
<= 0.005. Each run must reach T = 2e4 with status ok and have rates above 1e-3 in
blocks 2-4. Each nominal 5000-unit block uses the first return at or after each
boundary; both boundaries must exist. Stop at the first pass or exhaust the list.
Counts record screened, finite, eligible, examined in rank order, and selected starts.
The field "tested" counts candidates examined through selection; parallel batches
can integrate additional candidates that do not enter the selection or its counts.

Refinement rule, also fixed before production: if no base candidate passes but an
off-grid reference at that (delta, tip) does, run one "mid" pass. It uses only the
23 geometric distance midpoints crossed with the four mass-fraction midpoints
q = 0.175, 0.375, 0.625, 0.825: 92 starts, with the same screening and confirmation.
Report references separately; they never enter systematic-grid maxima.

Usage (from the repository root):
  python addendum/tip_sampling.py geometry|pilot|screen|confirm [--out-dir DIR] [--workers N]
  Default DIR: addendum/results/tip_sampling.
"""

import os, sys, json, time, argparse, hashlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
import tangent_map as TM
import bcr_delta_scan as DS
import bcr_survey_checks as SCK
import bcr_section_domain as SD
import bcr_chart_check as CC
from common import N

DELTAS = (0.006, 0.010, 0.012, 0.014, 0.017, 0.020, 0.022, 0.024, 0.026, 0.028, 0.030, 0.037)
ENDS = ("small", "large")
D_MIN, D_MAX, ND = 1e-3, {"small": 0.15, "large": 0.25}, 24
Q = (0.1, 0.25, 0.5, 0.75, 0.9)
Q_MID = (0.175, 0.375, 0.625, 0.825)
T_SHORT, T_LONG, NB = 2000.0, SCK.T, SCK.NB
SHORT_THR, LONG_THR = 1e-2, 1e-3
SETTINGS = SCK.SETTINGS
PILOT_DELTAS = (0.006, 0.012, 0.020)
STATUS = {1: "forbidden start", 2: "integrator failure", 3: "return-time limit"}
# Off-grid references: four additional starts and seven earlier section-end starts.
# Fields: (name, delta, end, R, md), with md = M_mid/delta.
REFERENCE = [
    ("independent large-R start", 0.006, "large", 2.425538656353904, 0.5001856131595632),
    ("restart of the delta 0.006 large-R orbit", 0.006, "small", 0.2246803019490417, 0.503993836181912),
    ("independent large-R start", 0.012, "large", 2.4144932913594364, 0.5000910272536616),
    ("independent large-R start", 0.017, "large", 2.4272877914774087, 0.49998625661472246),
] + [
    ("earlier rectangular-grid start" if d < 0.03 else "earlier preliminary-scan start", d, lab.split()[0], R, md)
    for d, R, md, lab in SCK.ROWS
    if not lab.startswith("control")
]
CONTROLS = [(d, R, md, lab) for d, R, md, lab in SCK.ROWS if lab.startswith("control")]


# ---------------------------------------------------------------- geometry


def mu(delta, R):
    return DS.shells(delta)[0].mu(R)


def folds(delta, R):
    """Return the lower (A turning) and upper (B turning) mass bounds from the unsquared junction conditions."""
    u = mu(delta, R)
    return u * (np.sqrt(1 + R * R) - u / (2 * R)), delta - u * (np.sqrt(1 + R * R - 2 * delta / R) + u / (2 * R))


def tips(delta):
    """Return the two main-component fold roots in 2.5 delta <= R <= 3.

    Smaller roots, when present, bound the excluded near-horizon component.
    """
    g = lambda R: mu(delta, R) * (np.sqrt(1 + R * R) + np.sqrt(1 + R * R - 2 * delta / R)) - delta
    Rs = np.geomspace(2.5 * delta, 3.0, 40000)
    Rs = Rs[1 + Rs**2 - 2 * delta / Rs > 0]
    gv = g(Rs)
    sc = np.where(np.diff(np.sign(gv)) != 0)[0]
    roots = [brentq(g, Rs[i], Rs[i + 1], xtol=1e-15) for i in sc]
    assert len(roots) == 2, (delta, roots)
    return roots[0], roots[1]


def admissible(delta, R, M):
    return bool(SD.admissible(delta, DS.MFAC * delta, R, M)[1])


def distances(end, which="base"):
    d = np.geomspace(D_MIN, D_MAX[end], ND)
    return d if which == "base" else np.sqrt(d[:-1] * d[1:])


def starts(delta, end, which="base"):
    rt = tips(delta)[0 if end == "small" else 1]
    out = []
    for i, d in enumerate(distances(end, which)):
        R = rt + d if end == "small" else rt - d
        lo, hi = folds(delta, R)
        for q in Q if which == "base" else Q_MID:
            M = lo + q * (hi - lo)
            out.append(
                dict(
                    id=f"{delta:g}|{end}|{which}|{i}|{q:g}",
                    delta=delta,
                    end=end,
                    sampling=which,
                    i=i,
                    q=q,
                    d=float(d),
                    R=float(R),
                    md=float(M / delta),
                    R_tip=rt,
                    M_lo=float(lo),
                    M_hi=float(hi),
                )
            )
    return out


def reference_starts():
    out = []
    for k, (name, delta, end, R, md) in enumerate(REFERENCE):
        rt = tips(delta)[0 if end == "small" else 1]
        lo, hi = folds(delta, R)
        out.append(
            dict(
                id=f"{delta:g}|{end}|reference|{k}",
                name=name,
                delta=delta,
                end=end,
                sampling="reference",
                R=R,
                md=md,
                d=float(abs(R - rt)),
                q=float((md * delta - lo) / (hi - lo)),
                R_tip=rt,
                M_lo=float(lo),
                M_hi=float(hi),
            )
        )
    return out


def geometry():
    out = dict(deltas=list(DELTAS), q=list(Q), distances={e: distances(e).tolist() for e in ENDS}, energies=[])
    for dl in DELTAS:
        rs, rl = tips(dl)
        ss = [s for e in ENDS for s in starts(dl, e)]
        bad = [s["id"] for s in ss if not admissible(dl, s["R"], s["md"] * dl)]
        # the section's outline (both folds), denser towards the tips, for plotting
        u = np.linspace(0, 1, 401)
        Ro = rs + (rl - rs) * (1 - np.cos(np.pi * u)) / 2
        fo = np.array([folds(dl, R) for R in Ro])
        out["energies"].append(
            dict(
                delta=dl,
                tip_small=rs,
                tip_large=rl,
                starts=len(ss),
                not_admissible=bad,
                outline=dict(R=Ro.tolist(), M_lo=fo[:, 0].tolist(), M_hi=fo[:, 1].tolist()),
                sample=ss,
            )
        )
    out["reference"] = reference_starts()
    return out


# ---------------------------------------------------------------- short runs (screening)


def window(c, a, b, last=False):
    """Return a rate and actual endpoints for nominal window [a, b].

    Rows of c are (time, log growth, return index). Use the first saved point at
    or after each boundary, or the final point when last=True. Missing boundaries
    or nonpositive duration give rate=None.
    """
    i = int(np.searchsorted(c[:, 0], a))
    j = len(c) - 1 if last else int(np.searchsorted(c[:, 0], b))
    if i >= len(c) or j >= len(c):
        return dict(rate=None, returns=None, t=None)
    return dict(
        rate=float((c[j, 1] - c[i, 1]) / (c[j, 0] - c[i, 0])) if c[j, 0] > c[i, 0] else None,
        returns=[int(c[i, 2]), int(c[j, 2])],
        t=[float(c[i, 0]), float(c[j, 0])],
    )


def short(case):
    """Screen one start with the bcr_survey.run() protocol, recording window endpoints and unavailable rates."""
    delta, R, md, T = case["delta"], case["R"], case["md"], T_SHORT
    t0 = time.time()
    sc = np.array([1.0, 3.0 / delta])
    P = TM.TwoShellMap(
        m=DS.MFAC * delta, w=0.2, Min=0.0, Mt=delta, rtol=1e-12, atol=1e-14 * delta / 0.03, max_step=0.02, tmax=5000.0
    )
    x = np.array([R, md * delta])
    v = np.array([1.0, 1.0]) / sc
    v /= np.linalg.norm(v * sc)
    S, clock, k, ncs = 0.0, 0.0, 0, []
    cum = [[0.0, 0.0, 0]]
    status = "ok"
    while clock < T:
        st, x1, DF, tr, nc = TM._return(x, P.m, P.w, P.Min, P.Mt, P.rtol, P.atol, P.max_step, True, P.tmax)
        if st != 0:
            status = STATUS.get(st, str(st))
            break
        v = DF @ v
        g = np.linalg.norm(v * sc)
        S += float(np.log(g))
        v /= g
        clock += float(tr)
        ncs.append(int(nc))
        k += 1
        if k % 10 == 0:
            cum.append([clock, S, k])
        x = x1
    cum.append([clock, S, k])
    out = dict(
        id=case["id"],
        x0=[R, md * delta],
        status=status,
        returns=k,
        time=clock,
        crossings_per_return_mean=float(np.mean(ncs)) if ncs else None,
    )
    if status == "ok":
        c = np.array(cum, dtype=float)
        w = window(c, T / 4, T, last=True)
        out.update(rate_per_time=w["rate"], window_returns=w["returns"], window_t=w["t"])
        e = np.linspace(0, T, 5)
        bl = [window(c, a, b, last=(n == 3)) for n, (a, b) in enumerate(zip(e[:-1], e[1:]))]
        out.update(block_rates=[b["rate"] for b in bl], block_returns=[b["returns"] for b in bl], block_t=[b["t"] for b in bl])
    else:
        A, B = DS.shells(delta)
        M = md * delta
        va, vb = np.sqrt(-N.potential(R, 0.0, M, A)), -np.sqrt(-N.potential(R, M, delta, B))
        mid, na, nb, _, _ = N.crossing(R, va, vb, 0.0, M, delta, A, B)
        s = N.simulate(
            [A, B],
            [0.0, mid, delta],
            [R, na, R, nb],
            order=[1, 0],
            tmax=T,
            anchor=1,
            rtol=1e-12,
            atol=1e-14 * delta / 0.03,
            max_step=0.02,
            max_events=10**7,
        )
        out.update(event_status=s["status"], event_t_end=float(s["t_end"]), event_crossings=len(s["events"]))
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------- long runs (confirmation)


def long(args):
    """Apply the bcr_survey_checks.tangent() protocol, requiring complete blocks and recording their endpoints."""
    delta, R, md, setting = args
    rtol, ms = SETTINGS[setting]
    t0 = time.time()
    sc = np.array([1.0, 3.0 / delta])
    P = TM.TwoShellMap(
        m=DS.MFAC * delta,
        w=0.2,
        Min=0.0,
        Mt=delta,
        rtol=rtol,
        atol=rtol * 1e-2 * delta / 0.03,
        max_step=ms,
        tmax=5000.0,
    )
    x = np.array([R, md * delta])
    v = np.array([1.0, 1.0]) / sc
    v /= np.linalg.norm(v * sc)
    S, clock, k, status, cum, ncs = 0.0, 0.0, 0, "ok", [(0.0, 0.0, 0)], []
    while clock < T_LONG:
        st, x1, DF, tr, nc = TM._return(x, P.m, P.w, P.Min, P.Mt, P.rtol, P.atol, P.max_step, True, P.tmax)
        if st != 0:
            status = STATUS[st]
            break
        v = DF @ v
        g = np.linalg.norm(v * sc)
        S += np.log(g)
        v /= g
        clock += tr
        k += 1
        ncs.append(nc)
        cum.append((clock, S, k))
        x = x1
    c = np.array(cum, dtype=float)
    complete = status == "ok" and c[-1, 0] >= T_LONG
    e = np.linspace(0, T_LONG, NB + 1)
    blocks = []
    for a, b in zip(e[:-1], e[1:]):
        w = window(c, a, b)
        # as in bcr_survey_checks.tangent(): no rate over a window shorter than 100 time units
        if w["rate"] is not None and not w["t"][1] > w["t"][0] + 100:
            w["rate"] = None
        blocks.append(w)
    late = [b["rate"] for b in blocks[1:]]
    return dict(
        setting=setting,
        rtol=rtol,
        max_step=ms,
        status=status,
        complete=bool(complete),
        time=float(clock),
        returns=k,
        crossings_per_return=float(np.mean(ncs)) if ncs else None,
        blocks=[b["rate"] for b in blocks],
        block_returns=[b["returns"] for b in blocks],
        block_t=[b["t"] for b in blocks],
        passes=bool(complete and all(r is not None and np.isfinite(r) and r > LONG_THR for r in late)),
        seconds=time.time() - t0,
    )


def crossings(args):
    """Measure crossings to T = 2e4 with bcr_survey_checks.crossings settings.

    End zones are the outermost fifths of [R_small_tip, R_large_tip]. Switches
    count transitions between these zones from the first recorded return,
    excluding the starting crossing and ignoring intervening central crossings.
    """
    delta, R, md = args
    A, B, mid, na, nb = SCK.start(delta, R, md)
    s = N.simulate(
        [A, B],
        [0.0, mid, delta],
        [R, na, R, nb],
        order=[1, 0],
        tmax=T_LONG,
        anchor=1,
        rtol=1e-12,
        atol=1e-14 * delta / 0.03,
        max_step=0.02,
        max_events=10**7,
    )
    ain = [e for e in s["events"] if e["loser"] == "A"]
    head = [e for e in ain if e["v_before"][0] > 0 > e["v_before"][1]]
    lo, hi = tips(delta)
    r = np.array([e["r"] for e in head])
    zone = np.where(r < lo + 0.2 * (hi - lo), 0, np.where(r > hi - 0.2 * (hi - lo), 2, 1))
    ends = zone[zone != 1]
    return dict(
        status=s["status"],
        t_end=float(s["t_end"]),
        a_inside=len(ain),
        overtaking_share=(len(ain) - len(head)) / max(len(ain), 1),
        section_R=[lo, hi],
        headon=len(head),
        headon_R=[float(r.min()), float(r.max())] if len(r) else None,
        near_small_end=int((zone == 0).sum()),
        middle=int((zone == 1).sum()),
        near_large_end=int((zone == 2).sum()),
        end_switches=int((np.diff(ends) != 0).sum()),
    )


# ---------------------------------------------------------------- caching and drivers


def key(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def cached(fn, args, outdir):
    cache_key = [fn.__name__, args]
    if fn.__name__ in ("short", "long"):
        # Version 2 retains zero-duration endpoints and requires finite rates.
        cache_key.append(2)
    path = os.path.join(outdir, f"{fn.__name__}_{key(cache_key)}.json")
    if os.path.exists(path):
        with open(path) as stream:
            return json.load(stream)
    r = fn(args)
    with open(path, "w") as stream:
        json.dump(r, stream)
    return r


def _short(job):
    return cached(short, *job)


def _long(job):
    return cached(long, *job)


def _crossings(job):
    return cached(crossings, *job)


def _chart(job):
    return cached(chart, *job)


def chart(args):
    delta, R, md, label = args
    return CC.row((delta, R, md, label))


def run_short(pool, cases, parts):
    jobs = [(dict(id=c["id"], delta=c["delta"], R=c["R"], md=c["md"]), parts) for c in cases]
    return {r["id"]: r for r in pool.map(_short, jobs, chunksize=1)}


def run_long(pool, cases, parts):
    jobs = [((c["delta"], c["R"], c["md"], s), parts) for c in cases for s in SETTINGS]
    res = pool.map(_long, jobs, chunksize=1)
    return {c["id"]: {s: res[2 * n + k] for k, s in enumerate(SETTINGS)} for n, c in enumerate(cases)}


def confirm_cells(pool, groups, screen, parts, batch):
    """Select the first passing candidate for each (delta, tip, sampling pass).

    Integrate candidates in parallel batches, then examine each group in rank
    order. The tested count and tested_ids include only candidates considered
    through the first pass, excluding extra integrations in that batch.
    """
    state = []
    for cases in groups:
        valid = [
            c for c in cases
            if screen[c["id"]].get("rate_per_time") is not None
            and np.isfinite(screen[c["id"]]["rate_per_time"])
        ]
        elig = sorted(
            [c for c in valid if screen[c["id"]]["rate_per_time"] > SHORT_THR],
            key=lambda c: -screen[c["id"]]["rate_per_time"],
        )
        state.append(dict(screened=len(cases), finite=len(valid), eligible=len(elig), elig=elig, tested=0, selected=None))
    longs = {}
    while True:
        todo = [(k, st["elig"][st["tested"] : st["tested"] + batch]) for k, st in enumerate(state)]
        todo = [(k, ch) for k, ch in todo if ch and state[k]["selected"] is None]
        if not todo:
            break
        res = run_long(pool, [c for _, ch in todo for c in ch], parts)
        for k, ch in todo:
            for c in ch:
                state[k]["tested"] += 1
                longs[c["id"]] = res[c["id"]]
                if all(res[c["id"]][s]["passes"] for s in SETTINGS):
                    state[k]["selected"] = c["id"]
                    break
    cells = []
    for st in state:
        ids = [c["id"] for c in st["elig"][: st["tested"]]]
        cells.append(
            dict(
                screened=st["screened"],
                finite=st["finite"],
                eligible=st["eligible"],
                tested=st["tested"],
                selected=st["selected"],
                tested_ids=ids,
            )
        )
    return cells, {i: longs[i] for c in cells for i in c["tested_ids"]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("geometry", "pilot", "screen", "confirm"))
    p.add_argument("--out-dir", default=os.path.join("addendum", "results", "tip_sampling"))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--batch", type=int, default=4, help="confirm: candidates per (delta, tip) run together")
    a = p.parse_args()
    t0 = time.time()
    od = a.out_dir
    parts = os.path.join(od, "runs_parts")
    os.makedirs(parts, exist_ok=True)
    path = lambda name: os.path.join(od, name)

    if a.step == "geometry":
        G = geometry()
        for e in G["energies"]:
            print(
                f"delta {e['delta']:g}: tips R = {e['tip_small']:.6f}, {e['tip_large']:.6f}; {e['starts']} starts, "
                f"{len(e['not_admissible'])} not admissible"
            )
        json.dump(G, open(path("geometry.json"), "w"), indent=1)
        print(f"wrote {path('geometry.json')}")
        return

    G = json.load(open(path("geometry.json")))
    E = {e["delta"]: e for e in G["energies"]}
    base = [s for e in G["energies"] for s in e["sample"]]
    ref = G["reference"]

    if a.step == "pilot":
        out = dict(energies=[], reference=[], runs=[])
        for dl in PILOT_DELTAS:
            e = E[dl]
            for end in ENDS:
                near = [s for s in e["sample"] if s["end"] == end and s["i"] == 0]
                lo, hi = near[0]["M_lo"], near[0]["M_hi"]
                out["energies"].append(
                    dict(
                        delta=dl,
                        end=end,
                        R_tip=near[0]["R_tip"],
                        folds_at_tip=folds(dl, near[0]["R_tip"]),
                        nearest_d=near[0]["d"],
                        nearest_R=near[0]["R"],
                        nearest_interval_3M_over_delta=[3 * lo / dl, 3 * hi / dl],
                        nearest_admissible=all(admissible(dl, s["R"], s["md"] * dl) for s in near),
                    )
                )
        out["reference"] = [r for r in ref if r["delta"] in PILOT_DELTAS]
        cases = [
            s for dl in PILOT_DELTAS for s in E[dl]["sample"] if s["i"] == 0 and s["q"] in (0.1, 0.5, 0.9)
        ]
        with Pool(a.workers) as pool:
            res = run_short(pool, cases, parts)
        out["runs"] = [dict(start=c, short=res[c["id"]]) for c in cases]
        for x in out["energies"]:
            print(
                f"delta {x['delta']:g} {x['end']}: tip {x['R_tip']:.6f}, folds there {x['folds_at_tip'][0]/x['delta']:.9f} "
                f"{x['folds_at_tip'][1]/x['delta']:.9f}; nearest d {x['nearest_d']:g} R {x['nearest_R']:.6f}, "
                f"3M/delta {x['nearest_interval_3M_over_delta'][0]:.8f}-{x['nearest_interval_3M_over_delta'][1]:.8f}, "
                f"admissible {x['nearest_admissible']}"
            )
        for r in out["reference"]:
            print(f"reference {r['id']} ({r['name']}): d {r['d']:.6f}, q {r['q']:.4f}")
        for r in out["runs"]:
            s = r["short"]
            print(
                f"{r['start']['id']:22s} {s['status']:8s} rate {s.get('rate_per_time')} window t {s.get('window_t')} "
                f"blocks {s.get('block_rates')}"
            )
        json.dump(out, open(path("pilot.json"), "w"), indent=1)
        print(f"wrote {path('pilot.json')}; {time.time() - t0:.0f} s")
        return

    if a.step == "screen":
        with Pool(a.workers) as pool:
            res = run_short(pool, base + ref, parts)
        out = dict(T=T_SHORT, threshold=SHORT_THR, base=[], reference=[])
        for c in base:
            out["base"].append(dict(start=c, short=res[c["id"]]))
        for c in ref:
            out["reference"].append(dict(start=c, short=res[c["id"]]))
        for dl in DELTAS:
            for end in ENDS:
                rr = [r["short"] for r in out["base"] if r["start"]["delta"] == dl and r["start"]["end"] == end]
                rates = [r["rate_per_time"] for r in rr
                         if r.get("rate_per_time") is not None and np.isfinite(r["rate_per_time"])]
                coll = sum(1 for r in rr if r.get("event_status") == "horizon_approach")
                print(
                    f"delta {dl:g} {end:5s}: {len(rr)} starts, {len(rates)} finite, > 1e-2: "
                    f"{sum(x > SHORT_THR for x in rates)}, max {max(rates) if rates else None}, collapse {coll}, "
                    f"other stops {sum(1 for r in rr if r['status'] != 'ok') - coll}"
                )
        json.dump(out, open(path("screen.json"), "w"))
        print(f"wrote {path('screen.json')}; {len(base) + len(ref)} starts, {time.time() - t0:.0f} s")
        return

    # confirm
    Sc = json.load(open(path("screen.json")))
    screen = {r["start"]["id"]: r["short"] for r in Sc["base"] + Sc["reference"]}
    cells, longs = [], {}
    with Pool(a.workers) as pool:
        # reference starts: the long test, for the refinement trigger and for reporting
        rl = run_long(pool, ref, parts)
        longs.update(rl)
        keys = [(dl, end) for dl in DELTAS for end in ENDS]
        cb, lg = confirm_cells(
            pool, [[s for s in E[dl]["sample"] if s["end"] == end] for dl, end in keys], screen, parts, a.batch
        )
        longs.update(lg)
        trig = []
        for (dl, end), cell in zip(keys, cb):
            cell.update(delta=dl, end=end, sampling="base")
            cell["reference_passing"] = [
                r["id"]
                for r in ref
                if r["delta"] == dl and r["end"] == end and all(rl[r["id"]][s]["passes"] for s in SETTINGS)
            ]
            cells.append(cell)
            if cell["selected"] is None and cell["reference_passing"]:
                trig.append((dl, end))
        if trig:
            mids = [starts(dl, end, "mid") for dl, end in trig]
            res = run_short(pool, [c for m in mids for c in m], parts)
            screen.update(res)
            Sc["mid"] = [dict(start=c, short=res[c["id"]]) for m in mids for c in m]
            cm, lg = confirm_cells(pool, mids, screen, parts, a.batch)
            longs.update(lg)
            for (dl, end), cell in zip(trig, cm):
                cell.update(delta=dl, end=end, sampling="mid", reference_passing=None)
                cells.append(cell)
        for c in cells:
            print(
                f"delta {c['delta']:g} {c['end']:5s} {c['sampling']}: {c['finite']}/{c['screened']} finite, "
                f"{c['eligible']} eligible, {c['tested']} tested, selected {c['selected']}"
                + ("" if c["sampling"] == "mid" else f"; passing reference starts {c['reference_passing']}"),
                flush=True,
            )
        allstarts = {s["id"]: s for s in base + ref + [r["start"] for r in Sc.get("mid", [])]}
        sel = [allstarts[c["selected"]] for c in cells if c["selected"]]
        ctl = [
            dict(id=f"{d:g}|control|{k}", delta=d, end=None, sampling="control", R=R, md=md, name=lab)
            for k, (d, R, md, lab) in enumerate(CONTROLS)
        ]
        longs.update(run_long(pool, ctl, parts))
        rows_in = sel + ctl
        cr = pool.map(_crossings, [((c["delta"], c["R"], c["md"]), parts) for c in rows_in], chunksize=1)
        ch = pool.map(_chart, [((c["delta"], c["R"], c["md"], c["id"]), parts) for c in rows_in], chunksize=1)
    rows = []
    for c, x, y in zip(rows_in, cr, ch):
        rows.append(
            dict(
                id=c["id"],
                delta=c["delta"],
                end=c["end"],
                sampling=c["sampling"],
                start=c,
                R=c["R"],
                md=c["md"],
                x0=[c["R"], c["md"] * c["delta"]],
                label=c.get("name") or f"{c['end']} R",
                control=c["sampling"] == "control",
                short=screen.get(c["id"]),
                tangent=longs[c["id"]],
                crossings=x,
                chart=y,
            )
        )
    reference = [dict(start=r, short=screen[r["id"]], tangent=longs[r["id"]]) for r in ref]
    if "mid" in Sc:
        json.dump(Sc, open(path("screen.json"), "w"))
    out = dict(T=T_LONG, threshold=LONG_THR, cells=cells, rows=rows, reference=reference, seconds=time.time() - t0)
    json.dump(out, open(path("checks.json"), "w"), indent=1, default=float)
    for r in rows:
        f = lambda bl: [None if v is None else round(v, 4) for v in bl]
        print(
            f"{r['id']:24s} R {r['R']!r} md {r['md']!r}: overtaking {100 * r['crossings']['overtaking_share']:.1f}%, "
            f"head-on R {r['crossings']['headon_R']}, near ends {r['crossings']['near_small_end']}/"
            f"{r['crossings']['middle']}/{r['crossings']['near_large_end']}, switches {r['crossings']['end_switches']}; "
            f"default {f(r['tangent']['default']['blocks'])}; tight {f(r['tangent']['tight']['blocks'])}; "
            f"chart-norm max difference {r['chart'].get('max_rate_difference')}"
        )
    print(f"wrote {path('checks.json')}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
