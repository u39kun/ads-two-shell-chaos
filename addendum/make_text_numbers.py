"""Numbers quoted in the paper's text that figure_numbers.json does not hold, collected from the saved results.

make_figures_bcr.py writes the numbers quoted with the figures and tables (figure_numbers.json). The text also quotes
values that come directly from results/ and addendum/results/, and a few that follow from stored values by one step
of arithmetic (a ratio, a difference, a range over stored runs). This script gathers both kinds into
text_numbers.json, so that every number in the text can be traced to one of the two files.

Each top-level entry of the output names where the paper quotes the numbers ("where") and the files they are read
from ("source"); the other fields are the values at full precision. Nothing is integrated: the script reads saved
results only, and writes no result file of its own. The cross-machine entry is filled only when the archived rerun
under reruns/ is present.

usage (from the repository root): python addendum/make_text_numbers.py figs/figure_numbers.json figs/text_numbers.json
"""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "results" / "bcr_section"
P = ROOT / "results" / "paper"
A = ROOT / "addendum" / "results"
TS = A / "tip_sampling"
RERUN = ROOT / "reruns" / "amd-epyc-avx512_py3.13" / "results" / "bcr_section"

W = 0.2  # equation-of-state parameter of both shells


def load(path):
    return json.load(open(path))


def span(values):
    values = list(values)
    return [min(values), max(values)]


def at(pairs, n):
    """Value at N in a stored [[N, value], ...] list."""
    return dict((int(k), v) for k, v in pairs)[n]


def bcr5(numbers):
    """Secs. II A and III A-C: the BCR-5 mass, section arcs, and rates per unit time."""
    fig6 = load(A / "bcr_fig6.json")
    checks = load(S / "bcr_checks.json")
    background = load(A / "regular_background.json")
    wba = {r["case"]["label"]: r for r in load(S / "bcr_wba.json")["runs"]}
    saddle_R = background["saddle"][0]
    R = [p[0] for p in checks["long_points"]]
    left, right = [r for r in R if r < saddle_R], [r for r in R if r > saddle_R]
    section, layer = numbers["fig_bcr_section"], numbers["fig_bcr_layer"]
    total = 2 * 0.015  # total mass of the BCR-5 data
    elliptic = sorted(p["x"][1] for p in section["fixed_points"] if p["kind"] == "elliptic")
    long = layer["long"]
    chaotic = [at(long[k]["lambda_N"], 50000) for k in ("M- 0.0001", "R+ 0.0001")]
    return dict(
        where="Secs. II A, III A-C; Fig. 2",
        source="addendum/results/bcr_fig6.json, regular_background.json; results/bcr_section/bcr_checks.json, "
        "bcr_wba.json; figure_numbers.json (fig_bcr_section, fig_bcr_layer)",
        shell_mass=fig6["m_paper_units"],
        headon_points=len(R),
        last_headon_time=checks["long_times"][-1],
        arc_R=[span(left), span(right)],
        headon_gap_R=[max(left), min(right)],
        arc_distance_from_saddle_on_saddle_line=[abs(r - saddle_R) for r in background["bcr5_arcs_on_saddle_line"]],
        # share of the total energy carried by A (larger middle mass) and by B (smaller) at the elliptic points
        elliptic_energy_share=dict(A=elliptic[1] / total, B=1 - elliptic[0] / total),
        weighted_average_run_time=wba["example D"]["t_end"],
        # exponent per return divided by the mean return time
        rate_per_time=at(long["BCR's example"]["lambda_N"], 50000) / section["return_time"],
        chaotic_rate_per_time=[x / layer["return_time_chaotic"] for x in chaotic],
    )


def fig4a():
    """Sec. III C and App. B 1 a: the first copied-sign crossing and the separation comparison."""
    d = load(A / "bcr_fig6.json")
    replay = d["mathematica_replay"]
    last = str(int(d["t_end"]))
    return dict(
        where="Sec. III C, App. B 1 a; Fig. 4a",
        source="addendum/results/bcr_fig6.json",
        t_end=d["t_end"],
        first_sign_difference=d["first_sign_difference"],
        max_separation=d["max_separation"],
        replay_copied_vs_archived_rms=replay["rms_copied_vs_archived"][last],
        replay_corrected_vs_reconstruction_rms={
            k: v["rms_vs_reconstruction"][last] for k, v in replay["corrected_settings_sweep"].items()
        },
    )


def family(numbers):
    """Sec. IV A and App. B 3 c: the resonant cycle, arc sampling, and weighted averages of the BCR-T2 family."""
    arcs = load(A / "family_arcs.json")
    runs = [r for r in load(S / "bcr_wba.json")["runs"] if r["case"]["kind"] == "family" and r["case"]["start"] == "D"]
    digits = lambda table, n: min(v["n_vs_2n"] for v in table[n].values())
    all_8000 = {f"{r['case']['delta']:g}": digits(r["all_a_inside"], "8000") for r in runs}
    weakest = sorted(all_8000, key=all_8000.get)[:2]
    headon_n = sorted({max(r["head_on"], key=int) for r in runs}, key=int)
    headon = [digits(r["head_on"], max(r["head_on"], key=int)) for r in runs]
    cycle = arcs["cycle"]
    return dict(
        where="Sec. IV A, App. B 3 c",
        source="addendum/results/family_arcs.json; results/bcr_section/bcr_wba.json",
        cycle=dict(
            delta=cycle["delta"],
            period=cycle["period"],
            x=cycle["x"],
            trace=[c["trace"] for c in cycle["checks"]],
            closure_residual=[c["closure_residual"] for c in cycle["checks"]],
        ),
        arc_groups=[
            dict(delta=s["delta"], rtol=s["rtol"], max_step=s["max_step"], windows=s["windows"])
            for s in arcs["sampling"]
        ],
        energies=len(runs),
        # digits of agreement between the first N and 2N samples, least over the three observables
        all_crossings_digits_8000_weakest={k: all_8000[k] for k in weakest},
        all_crossings_digits_by_N={
            k: {n: digits(r["all_a_inside"], n) for n in r["all_a_inside"]}
            for r in runs
            for k in [f"{r['case']['delta']:g}"]
            if k in weakest
        },
        headon_largest_N=[int(n) for n in headon_n],
        headon_digits_range=span(headon),
        headon_digits_between_2_and_4=sum(2 <= x < 4 for x in headon),
    )


def collapse():
    """Sec. IV A and App. B 4: crossing counts before collapse and the critical-scaling comparison."""
    counts = load(A / "collapse_counts.json")
    zoom = load(A / "collapse_zoom.json")
    logfit = load(A / "critical_logfit.json")
    cutoff = load(A / "critical_cutoff.json")
    s = counts["summary"]
    survivors = [r for r in counts["series"] if r["signed"]["status"] == "time_limit"]
    bracket = counts["brackets"][0]
    fine = [r for r in zoom["rows"] if r["grid"] == "fine"]
    shared = zoom["masses"]["shared_energies"][-1]
    nearest = lambda grid: min(
        (r["delta"] for r in zoom["rows"] if r["grid"] == grid), key=lambda x: abs(x - shared["delta"])
    )
    stored = dict(coarse=nearest("coarse"), fine=nearest("fine"))
    return dict(
        where="Sec. IV A, App. B 4; Fig. 10",
        source="addendum/results/collapse_counts.json, collapse_zoom.json, critical_logfit.json, critical_cutoff.json",
        counts=dict(
            energies=s["rows"],
            delta=s["delta"],
            copied_matches_archive=s["copied_matches_archive"],
            changed=s["signed_differs_from_copied"],
            changed_fraction=s["signed_differs_from_copied"] / s["rows"],
            changed_counts=s["changed_counts"],
            last_changed_delta=s["last_changed_delta"],
            equal_count=s["rows"] - s["signed_differs_from_copied"],
            equal_count_with_reversal=s["equal_count_rows_with_reversal"],
            equal_count_with_different_cutoff_time=s["equal_count_rows_with_different_cutoff_time"],
            survivors=len(survivors),
            survivors_delta=span(r["delta"] for r in survivors),
            survivors_archived_counts=sorted({r["bcr"] for r in survivors}),
            survivors_reaching_1e5=s["survivors_reaching_1e5"],
            survivors_followed_to_1e6=[r["delta"] for r in counts["survivors_t1e6"]],
            refinement=[
                dict(
                    max_step=r["max_step"],
                    cutoff=r["cutoff"],
                    rows=r["rows"],
                    changed_outcomes=[r[k]["changed_outcomes"] for k in ("signed", "copied")],
                    changed_crossings_at_time_limit=[
                        r[k]["changed_crossings_at_time_limit"] for k in ("signed", "copied")
                    ],
                )
                for r in counts["refinement"]
            ],
            no_collapse_boundary=dict(
                tmax=bracket["tmax"],
                last_surviving=bracket["last_like_lower"],
                first_collapsing=bracket["first_unlike_lower"],
            ),
        ),
        zoom=dict(
            three_crossing_rows_identical={
                k: [
                    zoom["summary"][k]["signed_three_crossing_rows_identical"],
                    zoom["summary"][k]["signed_three_crossing_rows"],
                ]
                for k in ("coarse", "fine")
            },
            coarse_reversal_rows=zoom["summary"]["coarse"]["reversal_rows"],
            fine_rows=len(fine),
            fine_rows_archived_three=sum(r["bcr_crossings"] == 3 for r in fine),
            fine_rows_archived_four=sum(r["bcr_crossings"] == 4 for r in fine),
            fine_rows_four_where_archive_has_three=zoom["fourth_crossing"]["rows"],
            shared_energy=dict(
                nominal_delta=shared["delta"],
                coarse=shared["coarse"],
                fine=shared["fine"],
                stored_delta=stored,
                stored_delta_difference=stored["fine"] - stored["coarse"],
            ),
        ),
        log_fit=dict(
            delta=logfit["archive"]["delta"],
            reference_delta=logfit["archive"]["reference_delta"],
            points=logfit["archive"]["points"],
            gamma=dict(archive=logfit["archive"]["gamma"], reconstruction=logfit["reconstruction"]["gamma"]),
            M0=dict(archive=logfit["archive"]["M0"], reconstruction=logfit["reconstruction"]["M0"]),
            gamma_by_window={
                str(w["points"]): dict(archive=w["archive"]["gamma"], reconstruction=w["reconstruction"]["gamma"])
                for w in logfit["window_sensitivity"]
            },
        ),
        cutoff_example=dict(
            delta=cutoff["fixed_delta"],
            runs=[
                dict(
                    cutoff=r["cutoff"], crossings=r["crossings"], mass=r["M_BH"], selected_shell_rank=r["trapped_rank"]
                )
                for r in cutoff["fixed_delta_runs"]
            ],
        ),
    )


def radial_cuts(numbers):
    """Sec. IV B and App. C 3: saddles, distances of the family orbits, and the longer follow-ups."""
    summary = load(S / "layer_delta.json")["summary"]
    extend = load(S / "layer_tangent_extend.json")
    late = [x for energy in numbers["fig_bcr_layer_delta"].values() for side in energy.values() for x in side["late"]]
    threshold = numbers["fig_bcr_layer"]["threshold"]
    return dict(
        where="Sec. IV B, App. C 3; Fig. 6",
        source="results/bcr_section/layer_delta.json, layer_tangent_extend.json; "
        "figure_numbers.json (fig_bcr_layer_delta)",
        # late-block exponents (returns 2000-6000) of the starts on the cuts
        late_exponent_counts=dict(
            starts=len(late),
            above_threshold=sum(x > threshold for x in late),
            at_least_1e_2=sum(x >= 1e-2 for x in late),
            between_1e_3_and_1e_2=sum(1e-3 < abs(x) < 1e-2 for x in late),
        ),
        saddles={
            f"{s['delta']:g}": dict(
                R=s["saddle"][0],
                M_mid_over_delta=s["saddle"][1] / s["delta"],
                family_orbit_distance=dict(inner=s["orbit_distance"]["-1"], outer=s["orbit_distance"]["1"]),
            )
            for s in summary
        },
        family_orbit_distance_range=dict(
            inner=span(s["orbit_distance"]["-1"] for s in summary),
            outer=span(s["orbit_distance"]["1"] for s in summary),
        ),
        follow_up_returns=extend["returns"],
        follow_up={
            f"{r['case']['delta']:g}|{r['case']['side']:+d}|{r['case']['dist']:g}": {
                k: r["late"][k] for k in ("2000-6000", "10000-20000")
            }
            for r in extend["runs"]
        },
    )


def independent_checks():
    """App. B 1 b-d: the second implementation, the tip-orbit checks, and time reversal."""
    ind = load(P / "independent_check.json")
    tip = load(A / "tip_validation.json")
    rev = load(S / "bcr_reversal.json")
    worst = lambda rows, key: max(r[key] for r in rows)
    cases = {
        c["case"]: dict(
            crossings=c["rows"][0]["crossings"][0],
            same_sequence=all(r["same_sequence"] for r in c["rows"]),
            max_dt=worst(c["rows"], "max_dt"),
            max_dR=worst(c["rows"], "max_dR"),
            max_dM=worst(c["rows"], "max_dM"),
            self_refinement={k: c["independent_self"][k] for k in ("max_dt", "max_dR", "max_dM")},
        )
        for c in ind["cases"]
    }
    tips = {
        ("control" if c["control"] else "tip"): dict(
            id=c["id"],
            tmax=c["tmax"],
            crossings=c["comparisons"][0]["crossings"],
            same_sequence=all(r["same_sequence"] for r in c["comparisons"]),
            max_dt=worst(c["comparisons"], "max_dt"),
            max_dR=worst(c["comparisons"], "max_dR"),
            max_dM=worst(c["comparisons"], "max_dM"),
            min_detected_crossing_gap=min(r["min_detected_crossing_gap"] for r in c["comparisons"]),
            min_abs_relative_sinh=min(r["min_abs_relative_sinh"] for r in c["comparisons"]),
            self_refinement={k: c["independent_self"][k] for k in ("max_dt", "max_dR", "max_dM")},
            reversal_max_state_difference=[r["max_state_difference"] for r in c["reversal"]],
            twin_amplification={
                f"{t:g}": span(s["amplification"] for s in c["twin"]["samples"] if s["time"] == t)
                for t in sorted({s["time"] for s in c["twin"]["samples"]})
            },
        )
        for c in tip["cases"]
    }
    return dict(
        where="App. B 1 b-d",
        source="results/paper/independent_check.json, bcr_crossings.json; addendum/results/tip_validation.json; "
        "results/bcr_section/bcr_reversal.json",
        constraint_residual=load(P / "bcr_crossings.json")["max_constraint_residual"],
        second_implementation=dict(
            tmax=ind["tmax"], crossings=span(c["crossings"] for c in cases.values()), cases=cases
        ),
        tip_orbits=dict(
            cases=tips,
            reversal_max_state_difference=max(x for c in tips.values() for x in c["reversal_max_state_difference"]),
        ),
        time_reversal=[
            dict(
                case=c["case"],
                t0=c["t0"],
                runs=[
                    dict(
                        T=r["T"],
                        back=r["T"] - c["t0"],
                        max_state_difference=r["max_state_difference"],
                        max_mass_difference=r["max_mass_difference"],
                    )
                    for r in c["runs"]
                ],
            )
            for c in rev["cases"]
        ],
    )


def regular_background():
    """App. B 2 c: the regular orbits drawn in Figs. 2 and 7 and the two outer starts that pass the chaos checks."""
    d = load(A / "regular_background.json")
    conf = load(A / "outer_background_confirmation.json")
    regular = [r for r in d["runs"] if r["kind"] == "regular"]
    outer = [r for r in regular if r["source"] == "outer"]
    return dict(
        where="App. B 2 c; Figs. 2, 7",
        source="addendum/results/regular_background.json, outer_background_confirmation.json",
        regular_orbits=len(regular),
        rate_per_time=span(r["rate_per_time"] for r in regular),
        outer_regular_R=span(r["x0"][0] for r in outer),
        outer_confirmed=[
            dict(
                R=r["x0"][0],
                classification=r["classification"],
                persistence=r["persistence_passes"],
                regular_norm=r["regular_norm_passes"],
            )
            for r in conf["rows"]
        ],
    )


def tangent_checks(numbers):
    """Apps. C 1-2: checks of the variational tangent, its refinement, and the two-orbit estimates at 3000 returns."""
    jac = load(S / "jacobian_check.json")
    two_orbit = load(S / "bcr_checks.json")["benettin"] + load(S / "bcr_benettin_long.json")
    refinement = {}
    for key, value in numbers["table_refinement"].items():
        refinement.setdefault(key.split("|")[0], []).append(value)
    return dict(
        where="Apps. C 1-2; Table II",
        source="results/bcr_section/jacobian_check.json, bcr_checks.json, bcr_benettin_long.json; "
        "figure_numbers.json (table_refinement)",
        central_difference_relative_error=[v["fd_rel_error"] for v in jac["validation"]],
        measure_residual_at_test_points=max(abs(v["log_residual"]) for v in jac["validation"]),
        measure_residual_median_along_orbit=jac["exact"][0]["measure_residual_median"],
        orbit_returns=jac["exact"][0]["lambda_N"][-1][0],
        # largest minus smallest late-block exponent over the four settings of Table II
        refinement_spread={k: max(v) - min(v) for k, v in refinement.items()},
        two_orbit_lambda_3000=[
            dict(d0=r["d0"], rtol=r["rtol"], renorm=r["renorm"], value=at(r["lambda_N"], 3000))
            for r in two_orbit
            if r["name"] == "BCR"
        ],
    )


def tip_sampling(numbers):
    """Sec. IV C and App. C 4 a-b, e: tips, tip grids, confirmation runs, and the coarse survey near the tips."""
    geometry = load(TS / "geometry.json")
    screen = load(TS / "screen.json")
    checks = load(TS / "checks.json")
    survey = load(S / "survey.json")
    tips = {f"{e['delta']:g}": [e["tip_small"], e["tip_large"]] for e in geometry["energies"]}
    rows = [r for r in checks["rows"] if not r["control"]]
    controls = [r for r in checks["rows"] if r["control"]]
    settings = ("default", "tight")
    late_span = lambda t: t["block_t"][3][1] - t["block_t"][1][0]

    def late_average(t):  # blocks 2-4, weighted by their elapsed times
        dt = [b[1] - b[0] for b in t["block_t"][1:]]
        return sum(x * y for x, y in zip(t["blocks"][1:], dt)) / sum(dt)

    def largest(setting):
        r = max(rows, key=lambda r: late_average(r["tangent"][setting]))
        return dict(id=r["id"], rate=late_average(r["tangent"][setting]), time_span=late_span(r["tangent"][setting]))

    gap = {"small": [], "large": []}
    for r in rows:
        small, large = tips[f"{r['delta']:g}"]
        gap["small"].append(r["crossings"]["headon_R"][0] - small)
        gap["large"].append(large - r["crossings"]["headon_R"][1])
    nearest = {}
    for g in survey["grids"]:
        R = [r["case"]["R"] for r in g["runs"]]
        small, large = tips[f"{g['delta']:g}"]
        nearest[f"{g['delta']:g}"] = [min(R) - small, large - max(R)]
    stops = {f"{g['delta']:g}": sum(r["status"] == "return-time limit" for r in g["runs"]) for g in survey["grids"]}
    unranked = [r for r in screen["base"] if r["short"]["status"] != "ok"]
    blocks = lambda r: [b for s in settings for b in r["tangent"][s]["blocks"][1:]]
    return dict(
        where="Sec. IV C, App. C 4 a-b, e; Fig. 8",
        source="addendum/results/tip_sampling/geometry.json, screen.json, checks.json; "
        "results/bcr_section/survey.json; figure_numbers.json (chart_check_numbers)",
        tips_R=tips,
        grid_starts=sum(e["starts"] for e in geometry["energies"]),
        grid_starts_not_admissible=sum(len(e["not_admissible"]) for e in geometry["energies"]),
        unranked=[
            dict(id=r["start"]["id"], status=r["short"]["status"], returns=r["short"]["returns"]) for r in unranked
        ],
        confirmed=len(rows),
        # share of A-inside crossings that are overtaking: counted in the event-located runs, and estimated as
        # 1 - 2/(crossings per return) from the default tangent runs
        overtaking_share_counted=span(r["crossings"]["overtaking_share"] for r in rows),
        overtaking_share_from_crossings_per_return=span(
            1 - 2 / r["tangent"]["default"]["crossings_per_return"] for r in rows
        ),
        late_average_span={s: span(late_span(r["tangent"][s]) for r in rows) for s in settings},
        largest_late_average={s: largest(s) for s in settings},
        # actual block boundaries and durations where a long return delays them (default setting)
        block_times={
            r["id"]: dict(
                times=r["tangent"]["default"]["block_t"],
                spans=[b[1] - b[0] for b in r["tangent"]["default"]["block_t"]],
            )
            for r in rows
            if r["id"].startswith("0.006|large")
        },
        control_blocks={r["id"]: {s: r["tangent"][s]["blocks"] for s in settings} for r in controls},
        control_max_abs_rate_blocks_2_to_4=max(abs(b) for r in controls for b in blocks(r)),
        headon_gap_to_tip={k: max(v) for k, v in gap.items()},
        coarse_grid_nearest_R_distance_to_tips=nearest,
        coarse_grid_nearest_R_distance_range=[
            span(v[0] for v in nearest.values()),
            span(v[1] for v in nearest.values()),
        ],
        coarse_grid_return_time_stops=stops,
        max_norm_ratio=math.exp(numbers["chart_check_numbers"]["tips"]["max_abs_log_distortion"]),
    )


def wedge_and_tip_point():
    """App. C 4 c-d, f: the near-horizon wedge, the small-R tip fixed point, and the long crossing-coverage runs."""
    wedge = load(A / "wedge" / "summary.json")
    point = load(A / "tip_fixed_point.json")
    long = load(A / "long_orbits.json")["runs"]
    background = load(S / "bcr_section.json")["background"]
    scans = {s["label"]: s for s in wedge["scans"]}
    # mass bounds at R = 0.1, between the wedge and the teardrop, from the two shells' turning conditions (BCR-5)
    delta, R = scans["bcr5"]["delta"], 0.1
    mu = scans["bcr5"]["m"] * R ** (-2 * W)
    lower = mu * (math.sqrt(1 + R * R) - mu / (2 * R))
    upper = delta - mu * (math.sqrt(1 + R * R - 2 * delta / R) + mu / (2 * R))
    tip, saddle = long[0], long[1:]
    table = tip["crossing_table"]
    extent = lambda curves: span(p[0] for b in curves for p in b["points"])
    between = [b for b in background if abs(b["x0"][0] - background[0]["x0"][0]) < 1e-9]
    return dict(
        where="App. C 4 c-d, f",
        source="addendum/results/wedge/summary.json, tip_fixed_point.json, long_orbits.json; "
        "results/bcr_section/bcr_section.json",
        wedge={
            k: dict(
                delta=s["delta"],
                max_step=s["max_step"],
                R_horizon=s["R_horizon"],
                R_tip=s["R_tip"],
                starts=s["starts"],
                collapsed=s["collapsed"],
                selected_returns=s["selected_returns"],
            )
            for k, s in scans.items()
        },
        wedge_step_comparison={
            k: wedge["step_comparison"][k]
            for k in ("max_steps", "starts", "same_status", "selected_returns", "crossing_counts_differ")
        },
        mass_bounds_100M_at_R_0p1=dict(lower_from_A=100 * lower, upper_from_B=100 * upper),
        tip_fixed_point=dict(
            x_chart=point["orbit_chart"],
            trace=[c["trace"] for c in point["checks"]],
            crossings_per_return=[c["crossings_per_return"] for c in point["checks"]],
        ),
        tip_orbit=dict(
            start=tip["start"],
            headon_between_0p4_and_2=[table["0.4-2.0 | A inside | head-on"], table["0.4-2.0 | B inside | head-on"]],
            overtaking_between_0p4_and_2=[
                table["0.4-2.0 | A inside | overtaking"],
                table["0.4-2.0 | B inside | overtaking"],
            ],
            section_by_zone=tip["section_by_zone"],
        ),
        saddle_orbits=dict(
            n=len(saddle),
            headon_R=[min(r["section_R_range"][0] for r in saddle), max(r["section_R_range"][1] for r in saddle)],
        ),
        # the regular curves of Fig. 2a: all of them, and those started on the line through the elliptic points
        regular_curves=dict(
            n=[len(background), len(between)], R=dict(all=extent(background), between_elliptic_points=extent(between))
        ),
    )


def clocks(tips):
    """Sec. IV C and App. C 4 g: saddle-cut and auxiliary tip-region orbits in the two clocks."""
    runs = load(S / "boundary_rates.json")["runs"]
    cuts = [r for r in runs if r["job"]["kind"] == "cuts"]
    table = [r for r in runs if r["job"]["kind"] == "table" and "control" not in r["job"]["label"]]
    aux = [r for r in load(S / "survey_checks.json")["rows"] if not r["control"]]
    top = max(cuts, key=lambda r: r["late"]["rate_mid"])
    return dict(
        where="Sec. IV C, App. C 4 g",
        source="results/bcr_section/boundary_rates.json, survey_checks.json",
        saddle_cut_orbits=len(cuts),
        saddle_cut_max=dict(
            label=top["job"]["label"],
            rate_mid=top["late"]["rate_mid"],
            rate_bdry=top["late"]["rate_bdry"],
            time_span_mid=top["late"]["dt_mid"],
        ),
        # largest tip average over blocks 2-4 divided by the largest saddle-cut rate, middle-region clock
        tip_to_saddle_cut_ratio={
            s: v["rate"] / top["late"]["rate_mid"] for s, v in tips["largest_late_average"].items()
        },
        auxiliary_orbits=len(table),
        auxiliary_max_rate_bdry=max(r["T4_T"]["rate_bdry"] for r in table),
        auxiliary_min_rate_blocks_2_to_4=min(
            b for r in aux for s in ("default", "tight") for b in r["tangent"][s]["blocks"][1:]
        ),
    )


def cross_machine():
    """App. C 5: the one start whose classification differs between the AVX2 reference and the AVX-512 rerun."""
    label = "delta 0.012 side +1 dist 0.1"
    late = lambda path: next(r["late"]["2000-6000"] for r in load(path)["runs"] if r["case"]["label"] == label)
    return dict(
        where="App. C 5",
        source="results/bcr_section/layer_tangent_delta.json and the same file under reruns/amd-epyc-avx512_py3.13/",
        start=label,
        late_exponent=dict(avx2=late(S / "layer_tangent_delta.json"), avx512=late(RERUN / "layer_tangent_delta.json")),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("numbers", help="figure_numbers.json written by core/make_figures_bcr.py")
    p.add_argument("out")
    a = p.parse_args()
    numbers = load(a.numbers)
    out = dict(
        bcr5=bcr5(numbers),
        fig4a=fig4a(),
        family=family(numbers),
        collapse=collapse(),
        radial_cuts=radial_cuts(numbers),
        independent_checks=independent_checks(),
        regular_background=regular_background(),
        tangent_checks=tangent_checks(numbers),
        tip_sampling=tip_sampling(numbers),
        wedge_and_tip_point=wedge_and_tip_point(),
    )
    out["clocks"] = clocks(out["tip_sampling"])
    if (RERUN / "layer_tangent_delta.json").exists():
        out["cross_machine"] = cross_machine()
    json.dump(out, open(a.out, "w"), indent=1)
    count = (
        lambda x: sum(map(count, x.values()))
        if isinstance(x, dict)
        else sum(map(count, x))
        if isinstance(x, list)
        else int(isinstance(x, (int, float)) and not isinstance(x, bool))
    )
    print(f"wrote {a.out}: {len(out)} groups, {count(out)} numbers")


if __name__ == "__main__":
    main()
