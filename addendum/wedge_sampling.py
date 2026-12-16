"""Dense sampling of the near-horizon wedge of the head-on section (Sec. IV C and App. C 4 c).

Next to the exterior horizon the admissible head-on section has a second component, the wedge, bounded by the
horizon radius R_h of the total mass and by the two fold curves of addendum/tip_sampling.py:
    lower fold (A at a turning point): M_mid/mu + mu/(2R) = sqrt(f(R, 0)),
    upper fold (B at a turning point): (delta - M_mid)/mu - mu/(2R) = sqrt(f(R, delta)).
The folds meet at the wedge tip R_tip. bcr_section_domain.py follows a coarse grid of wedge starts; this script
follows a dense one that also approaches the horizon, the tip, and both folds.

Coordinates on the wedge: x = (R - R_h)/(R_tip - R_h) and q = (M_mid - M_lo(R))/(M_hi(R) - M_lo(R)).
Radial columns: 96 uniform cell centers in x; 98 uniform values in 0.75 <= x < 0.995; 28 values with 1 - x
geometric from 1e-9 to 5e-3; 16 values with x geometric from the smallest radius with f(R, delta) above three times
the horizon cutoff to 5e-3. In each column: 48 uniform cell centers in q and 16 values geometric from 1e-10 to 5e-3
in the distance from each fold. A start is kept if it passes the full admissibility test of bcr_section_domain.py
and both squared proper radial velocities are at least 1e-13, the level resolved in double precision.

Each start is a head-on crossing with A inside. It is followed as in bcr_section_domain.follow(): the crossing is
applied, then the event-located solver runs at the survey's tolerances (rtol 1e-12, horizon cutoff 1e-6, middle-region
clock) until it stops. Later crossings are classified by the incoming state: head-on if the inner shell moves outward
and the outer one inward, overtaking otherwise; a head-on crossing with A inside is a return to the section.

The solver tests for a crossing at the ends of each integration step. Near the tip the shells overtake each other
at intervals far shorter than the survey's maximum step of 0.02, so these runs use maximum steps of 1e-6 or 2e-6, and
the BCR-5 scan is repeated at both to show which outcomes do not depend on the step.

Scans (label, delta, shell mass, maximum step):
  bcr5          BCR's Fig. 5 parameters, 1e-6;
  bcr5_step2e-6 the same starts, 2e-6;
  delta0.037    the type (ii) family member delta = 0.037, 2e-6.
Outputs in --out-dir (default addendum/results/wedge):
  <label>.json.gz   one record per start, stored by column: R, M, the column sets it belongs to, status, stopping
                    time, and the numbers of overtaking crossings and of head-on crossings with A or B inside;
  summary.json      wedge endpoints, counts, the latest stopping time, and the comparison of the two BCR-5 scans;
  bcr5_plot.json.gz the BCR-5 starts with at least one overtaking crossing, sorted, retained as additional data.

usage (from the repository root): python addendum/wedge_sampling.py [--out-dir DIR] [--workers N]      (about 4 minutes)
"""

import os, sys, json, gzip, time, argparse
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core"))
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
import bcr5
import bcr_delta_scan as DS
import bcr_section_domain as SD
from common import N

W = 0.2
CUTOFF = 1e-6  # horizon cutoff, as in every scan
VMIN2 = 1e-13  # smallest squared proper radial velocity kept
EVENT_CAP = 200000  # never reached at these maximum steps
SCANS = [
    ("bcr5", 0.03, bcr5.M, 1e-6),
    ("bcr5_step2e-6", 0.03, bcr5.M, 2e-6),
    ("delta0.037", 0.037, DS.MFAC * 0.037, 2e-6),
]
X_SETS = {
    "uniform": lambda xmin: (np.arange(96) + 0.5) / 96,
    "horizon": lambda xmin: np.geomspace(xmin, 5e-3, 16),
    "tip": lambda xmin: 1 - np.geomspace(1e-9, 5e-3, 28),
    "pretip": lambda xmin: np.linspace(0.75, 0.995, 99)[:-1],
}
Q_SETS = {
    "uniform": (np.arange(48) + 0.5) / 48,
    "lower": np.geomspace(1e-10, 5e-3, 16),  # toward the fold where A turns
    "upper": 1 - np.geomspace(1e-10, 5e-3, 16),  # toward the fold where B turns
}


def geometry(delta, m):
    """Horizon radius, wedge tip, and the fold bounds M_lo(R), M_hi(R) from the unsquared junction conditions."""
    S = N.Shell("A", m, W)
    rh = SD.horizon(delta)

    def folds(R):
        u = S.mu(R)
        return u * (np.sqrt(1 + R * R) - u / (2 * R)), delta - u * (
            np.sqrt(np.maximum(1 + R * R - 2 * delta / R, 0.0)) + u / (2 * R)
        )

    width = lambda R: folds(R)[1] - folds(R)[0]
    Rs = np.linspace(rh, 2.5 * delta, 20001)[1:]
    wv = width(Rs)
    k = np.where(np.diff(np.sign(wv)) != 0)[0]
    assert len(k) == 1 and wv[0] > 0, (delta, len(k))
    rtip = brentq(width, Rs[k[0]], Rs[k[0] + 1], xtol=1e-16, rtol=1e-15)
    return rh, rtip, folds


def starts(delta, m):
    """The dense grid: (R, M_mid, x set, q set) for every kept start, and the number dropped."""
    rh, rtip, folds = geometry(delta, m)
    wid = rtip - rh
    S = N.Shell("A", m, W)
    xmin = 3.0 * CUTOFF / ((2 * delta / rh**2 + 2 * rh) * wid)  # f(R, delta) about three times the cutoff
    pts, dropped = [], 0
    for xn, xf in X_SETS.items():
        for x in xf(xmin):
            R = rh + x * wid
            lo, hi = folds(R)
            for qn, qv in Q_SETS.items():
                for q in qv:
                    # the offset is taken from the nearer fold, so it survives rounding
                    M = lo + q * (hi - lo) if q <= 0.5 else hi - (1 - q) * (hi - lo)
                    ok = bool(SD.admissible(delta, m, np.array(R), np.array(M))[1])
                    va2, vb2 = -N.potential(R, 0.0, M, S), -N.potential(R, M, delta, S)
                    if not ok or min(va2, vb2) < VMIN2:
                        dropped += 1
                        continue
                    pts.append((float(R), float(M), xn, qn))
    return pts, dropped, dict(R_horizon=rh, R_tip=rtip, M_tip=float(folds(rtip)[0]), x_min=float(xmin))


def follow(args):
    delta, m, R, M, max_step = args
    S = N.Shell("A", m, W), N.Shell("B", m, W)
    va, vb = np.sqrt(-N.potential(R, 0.0, M, S[0])), -np.sqrt(-N.potential(R, M, delta, S[1]))
    mid, na, nb, _, _ = N.crossing(R, va, vb, 0.0, M, delta, *S)
    s = N.simulate(
        list(S),
        [0.0, mid, delta],
        [R, na, R, nb],
        order=[1, 0],
        tmax=500.0,
        anchor=1,
        rtol=1e-12,
        atol=1e-14 * delta / 0.03,
        max_step=max_step,
        max_events=EVENT_CAP,
        horizon_cutoff=CUTOFF,
    )
    ev = s["events"]
    headon = [e["v_before"][0] * e["v_before"][1] < 0 for e in ev]  # inner shell outgoing, outer shell ingoing
    return dict(
        status=s["status"],
        t_end=float(s["t_end"]),
        crossings=len(ev),
        overtaking=sum(not h for h in headon),
        headon_A_inside=sum(h and e["pair"][0] == "A" for h, e in zip(headon, ev)),
        headon_B_inside=sum(h and e["pair"][0] == "B" for h, e in zip(headon, ev)),
    )


def scan(label, delta, m, max_step, pool):
    t0 = time.time()
    pts, dropped, geo = starts(delta, m)
    res = pool.map(follow, [(delta, m, R, M, max_step) for R, M, _, _ in pts], chunksize=4)
    runs = dict(R=[p[0] for p in pts], M=[p[1] for p in pts], x_set=[p[2] for p in pts], q_set=[p[3] for p in pts])
    for key in res[0]:
        runs[key] = [r[key] for r in res]
    return dict(
        label=label,
        delta=delta,
        m=m,
        cutoff=CUTOFF,
        max_step=max_step,
        event_cap=EVENT_CAP,
        **geo,
        starts=len(pts),
        dropped=dropped,
        runs=runs,
        seconds=time.time() - t0,
    )


def summarize(sc):
    r = sc["runs"]
    n = sc["starts"]
    x = (np.array(r["R"]) - sc["R_horizon"]) / (sc["R_tip"] - sc["R_horizon"])
    over = np.array(r["overtaking"]) > 0
    return dict(
        label=sc["label"],
        delta=sc["delta"],
        m=sc["m"],
        max_step=sc["max_step"],
        R_horizon=sc["R_horizon"],
        R_tip=sc["R_tip"],
        starts=n,
        dropped=sc["dropped"],
        statuses=dict(Counter(r["status"])),
        collapsed=sum(s == "horizon_approach" for s in r["status"]),
        latest_stop=max(r["t_end"]),
        starts_with_overtaking=int(over.sum()),
        starts_with_headon_B_inside=sum(c > 0 for c in r["headon_B_inside"]),
        selected_returns=sum(c > 0 for c in r["headon_A_inside"]),
        crossings_max=max(r["crossings"]),
        smallest_x_with_overtaking=float(x[over].min()) if over.any() else None,
        largest_x_without_crossing=float(x[np.array(r["crossings"]) == 0].max()),
    )


def compare(a, b):
    """Two scans of the same starts at different maximum steps."""
    ra, rb = a["runs"], b["runs"]
    assert ra["R"] == rb["R"] and ra["M"] == rb["M"]
    x = (np.array(ra["R"]) - a["R_horizon"]) / (a["R_tip"] - a["R_horizon"])
    diff = np.abs(np.array(ra["crossings"]) - np.array(rb["crossings"]))
    return dict(
        scans=[a["label"], b["label"]],
        max_steps=[a["max_step"], b["max_step"]],
        starts=a["starts"],
        same_status=sum(p == q for p, q in zip(ra["status"], rb["status"])),
        same_overtaking_starts=sum((p > 0) == (q > 0) for p, q in zip(ra["overtaking"], rb["overtaking"])),
        selected_returns=[sum(c > 0 for c in ra["headon_A_inside"]), sum(c > 0 for c in rb["headon_A_inside"])],
        crossing_counts_differ=int((diff > 0).sum()),
        largest_count_difference=int(diff.max()),
        largest_tip_distance_among_differing=float((1 - x[diff > 0]).max()) if (diff > 0).any() else None,
    )


def plot_data(sc):
    r = sc["runs"]
    return dict(
        delta=sc["delta"],
        m=sc["m"],
        cutoff=sc["cutoff"],
        max_step=sc["max_step"],
        sampled=sc["starts"],
        collapsed=sum(s == "horizon_approach" for s in r["status"]),
        selected_returns=sum(c > 0 for c in r["headon_A_inside"]),
        overtaking_starts=sorted([R, M] for R, M, c in zip(r["R"], r["M"], r["overtaking"]) if c > 0),
    )


def write_gz(obj, path):
    """Compact JSON, gzip without a timestamp or file name, so reruns give identical files."""
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0, filename="") as g:
        g.write(json.dumps(obj, separators=(",", ":")).encode())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", default=os.path.join("addendum", "results", "wedge"))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    path = lambda name: os.path.join(a.out_dir, name)
    if os.environ.get("SOLVER", "fast") == "fast":
        import fastshells

        fastshells.warmup()
    scans = {}
    with Pool(a.workers) as pool:
        for label, delta, m, max_step in SCANS:
            sc = scans[label] = scan(label, delta, m, max_step, pool)
            write_gz({k: v for k, v in sc.items() if k != "seconds"}, path(label + ".json.gz"))
            s = summarize(sc)
            print(
                f"{label}: delta {delta:g}, max step {max_step:g}; wedge R {s['R_horizon']:.7f} to {s['R_tip']:.7f}; "
                f"{s['starts']} starts ({s['dropped']} dropped), {s['statuses']}, latest stop {s['latest_stop']:.4f}; "
                f"starts with overtaking {s['starts_with_overtaking']}, with a head-on crossing with B inside "
                f"{s['starts_with_headon_B_inside']}, returning to the section {s['selected_returns']}; "
                f"most crossings {s['crossings_max']}; {sc['seconds']:.0f} s",
                flush=True,
            )
    cmp = compare(scans["bcr5"], scans["bcr5_step2e-6"])
    print(
        f"BCR-5 at maximum steps {cmp['max_steps'][0]:g} and {cmp['max_steps'][1]:g}: same status for "
        f"{cmp['same_status']} of {cmp['starts']} starts, same starts with overtaking for "
        f"{cmp['same_overtaking_starts']}, returns to the section {cmp['selected_returns']}; crossing counts differ "
        f"for {cmp['crossing_counts_differ']} starts, by at most {cmp['largest_count_difference']}, all within "
        f"1 - x <= {cmp['largest_tip_distance_among_differing']:.1e} of the tip"
    )
    summary = dict(scans=[summarize(s) for s in scans.values()], step_comparison=cmp)
    json.dump(summary, open(path("summary.json"), "w"), indent=1)
    write_gz(plot_data(scans["bcr5"]), path("bcr5_plot.json.gz"))
    print(
        f"wrote {path('summary.json')}, {path('bcr5_plot.json.gz')}, and one record file per scan; "
        f"{time.time() - t0:.0f} s"
    )


if __name__ == "__main__":
    main()
