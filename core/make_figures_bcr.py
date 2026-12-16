"""Figures of "Interacting shells in anti-de Sitter space: Poincaré section, chaos, and an invariant measure" from the saved results in results/.
Writes vector PDFs fig1.pdf through fig8.pdf and bcr_collapse_validation.pdf, the archived tip inventory and refinement table plus the archived convergence sweep (table_edge.tex, table_refinement.tex,
table_convergence.tex),
and the numbers quoted with them (figure_numbers.json) to OUTDIR (default: figs). Set RESULTS_DIR to read another
results folder (compare_results.py). Fig. 4a reads addendum/results/bcr_fig6.npz and .json (addendum/bcr_fig6.py) in either case;
Fig. 7a derives the section components from the junction conditions; Fig. 7b reads
addendum/results/tip_fixed_point.json and regular_background.json (the corresponding addendum scripts).
Fig. 5a reads addendum/results/bcr_fig7_t400.json; the longer fixed-radius record stays archived in results/.
Fig. 8 (coverage and panels f-g), tip table, and the chart-norm numbers read the tip sampling in DIR
(addendum/tip_sampling.py; default addendum/results/tip_sampling).
usage: python core/make_figures_bcr.py [OUTDIR] [--tips DIR]"""

import sys, os, json, hashlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import brentq, curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
# Tip-survey input for Fig. 8, tip table, and norm checks; independent of RESULTS_DIR.
_argv = sys.argv[1:]
TIPS = os.path.join(ROOT, "addendum", "results", "tip_sampling")
if "--tips" in _argv:
    _k = _argv.index("--tips")
    TIPS = _argv[_k + 1]
    del _argv[_k : _k + 2]
OUT = _argv[0] if _argv else "figs"
os.makedirs(OUT, exist_ok=True)

C1, C2, C3 = "#2a78d6", "#eb6834", "#199e70"  # categorical colors
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e4e3df"
SEQ = ["#a9c9ef", "#6fa3e3", "#2a78d6", "#174a8c"]  # one hue, light -> dark
DW = 7.0  # figure width (inches)
# point clouds: one small dot per crossing, no outline, so a curve's drawn width is not mistaken for spread in the data
DOT = dict(marker="o", ms=0.6, mew=0, ls="none", rasterized=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "savefig.dpi": 600,  # resolution of the rasterized point clouds
    }
)


def panel(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right", color=INK)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})  # no timestamp: reruns give identical files
    plt.close(fig)
    print("wrote", name)


def _label_bcr_arcs(ax, points, saddle_radius):
    # Match the text-edge clearance on both sides; each pointer ends on a saved crossing.
    for side, alignment in ((-1, "right"), (1, "left")):
        arc = points[side * (points[:, 0] - saddle_radius) > 0]
        target = arc[np.argmin(np.abs(100 * arc[:, 1] - 1.515))]
        ax.annotate(
            "BCR-5\norbit", xy=(target[0], 100 * target[1]),
            xytext=(side * 15, 0), textcoords="offset points",
            color=C1, ha=alignment, va="center", fontsize=5.5, linespacing=0.9,
            arrowprops=dict(arrowstyle="->", color=C1, lw=0.6, shrinkA=2, shrinkB=1,
                            mutation_scale=5),
        )


# ------------------------------------------------------------------ Fig. 1: crossing types and two head-on returns
def fig_crossings():
    """An ordinary return and a longer return containing overtaking encounters."""
    data = json.load(open(os.path.join(RES, "paper", "bcr_crossings.json")))
    fig, axes = plt.subplots(1, 2, figsize=(DW, 2.6), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.7], wspace=0.18))
    for index, (ax, example) in enumerate(zip(axes, data["examples"])):
        _crossing_panel(ax, example, index)
    axes[0].set_ylabel(r"shell radius $R$")
    save(fig, "fig1.pdf")
    return {
        example["name"]: dict(
            return_times=example["return_times"], crossings_per_return=example["crossings_per_return"]
        )
        for example in data["examples"]
    }


def _crossing_panel(ax, data, index):
    t0, t1 = data["return_times"]
    duration = t1 - t0
    for flight in data["segments"]:
        times = np.array(flight["t"]) - t0
        ax.plot(times, flight["R_A"], color=C1, lw=1.15)
        ax.plot(times, flight["R_B"], color=C2, lw=1.05)
    for event in data["events"]:
        if event["pair"][0] != "A":
            ax.plot(event["t"] - t0, event["R"], "s", ms=3.3, mfc="white", mec=INK2, mew=0.5, zorder=5)
            continue
        selected = event["kind"] == "selected"
        ax.plot(
            event["t"] - t0,
            event["R"],
            "o",
            ms=4.3 if selected else 3.7,
            mfc=INK if selected else "white",
            mec=INK if selected else INK2,
            mew=0.75,
            zorder=5,
        )

    def label(event, text, position, connectionstyle="arc3"):
        ax.annotate(
            text,
            xy=(event["t"] - t0, event["R"]),
            xytext=position,
            ha="center",
            va="center",
            fontsize=7,
            color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, ls="--", connectionstyle=connectionstyle),
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.9),
        )

    selected = [event for event in data["events"] if event["kind"] == "selected"]
    opposite = next(event for event in data["events"] if event["kind"] == "opposite_head_on")
    if index == 0:
        label(
            selected[-1],
            "head-on, recorded\nA inside",
            (0.66 * duration, 3.5),
            connectionstyle="angle,angleA=0,angleB=90,rad=3",
        )
        label(opposite, "B inside", (0.15 * duration, 2.9), connectionstyle="angle,angleA=0,angleB=90,rad=3")
        arrow_event = selected[-1]
    else:
        overtaking = [event for event in data["events"] if event["kind"] == "overtaking" and event["pair"][0] == "A"]
        position = (overtaking[1]["t"] - t0, 4.5)
        # Route the shared leader above every shell arc, then descend directly to each crossing.
        branch_y = 4.1
        for event in overtaking:
            x = event["t"] - t0
            if event is overtaking[1]:
                ax.plot([x, x], [event["R"], position[1]], color=INK2, lw=0.6, ls="--", zorder=2)
            else:
                ax.annotate(
                    "",
                    xy=(x, event["R"]),
                    xytext=(position[0], branch_y),
                    zorder=2,
                    arrowprops=dict(
                        arrowstyle="-",
                        color=INK2,
                        lw=0.6,
                        ls="--",
                        shrinkA=0,
                        shrinkB=0,
                        connectionstyle="angle,angleA=0,angleB=90,rad=3",
                    ),
                )
        ax.text(
            *position,
            "overtaking, omitted\nA inside but both inward",
            ha="center",
            va="center",
            fontsize=7,
            color=INK,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.9),
        )
        arrow_event = overtaking[0]
        ax.annotate(
            r"$\ast$",
            xy=(selected[0]["t"] - t0, selected[0]["R"]),
            xytext=(2, 1),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9,
            color=INK,
            zorder=6,
        )
    for name, color in (("A", C1), ("B", C2)):
        points = [
            (t - t0, r)
            for flight in data["segments"]
            for t, r in zip(flight["t"], flight["R_" + name])
            if 0.2 * duration < t - t0 < 0.8 * duration
        ]
        x, y = max(points, key=lambda p: p[1])
        if index == 1 and name == "A":
            x, y = 7.3, 1.0
        if index == 1 and name == "B":
            x, y = 6.5, 3.45
        ax.text(x, y + 0.16, name, color=color, fontsize=9, ha="center", va="bottom")
    for phase in (0, duration):
        ax.plot(
            [phase, phase], [0, 1.02], transform=ax.get_xaxis_transform(), color=GRID, lw=0.7, zorder=0, clip_on=False
        )
    # Fixed-size end markers show (initial, final] without shifting either endpoint off its guide.
    ax.plot(
        [0, duration],
        [1.02, 1.02],
        transform=ax.get_xaxis_transform(),
        color=INK2,
        lw=0.7,
        clip_on=False,
    )
    left = Path([(0.35, 0.5), (-0.35, 0), (0.35, -0.5)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    right = Path(
        [(-0.35, 0.5), (0, 0.5), (0, -0.5), (-0.35, -0.5)], [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]
    )
    for phase, marker in ((0, left), (duration, right)):
        ax.plot(
            phase,
            1.02,
            marker=marker,
            ms=8,
            mfc="none",
            mec=INK2,
            mew=0.7,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
    ax.text(
        duration / 2,
        1.045,
        "one return",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8,
        color=INK,
    )
    ax.set_xlim(data["window"][0] - t0, data["window"][1] - t0)
    ax.set_ylim(0, 4.9)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xticks([0, 2, 4] if index == 0 else [0, 4, 8, 12, 16])
    ax.set_xlabel(r"middle-region time $t-t_0$")
    # One pair of arrows follows the curves on a monotonic incoming flight, clear of the crossing marker.
    a, b = arrow_event["t"] - 0.65, arrow_event["t"] - 0.25
    flight = next(s for s in data["segments"] if s["t"][0] <= a and s["t"][-1] >= b)
    times = np.linspace(a, b, 40)
    for name, color, velocity in zip(("R_A", "R_B"), (C1, C2), arrow_event["incoming_dR_dt"]):
        radii = np.interp(times, flight["t"], flight[name])
        if not np.all(np.diff(radii) * velocity > 0):
            raise ValueError("The illustrative arrow must not straddle a turning point")
        path = Path(np.column_stack((times - t0, radii)))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=8.5, color=color, lw=0.8, zorder=4))
    title = "(a) Two crossings" if index == 0 else "(b) Eight crossings, including overtaking"
    ax.text(0.5, 1.22, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)


# ------------------------------------------------------------------ Fig. 4: nearby-orbit separation, as in BCR Fig. 6
# Panel (a) uses addendum/bcr_fig6.py outputs in the paper's units.
FIG6 = os.path.join(ROOT, "addendum", "results", "bcr_fig6.npz")


def fig_bcr_lyapunov():
    D = json.load(open(os.path.join(RES, "paper", "bcr_lyapunov.json")))
    pc = os.path.join(RES, "paper", "bcr_lyapunov_C.json")
    C = json.load(open(pc)) if os.path.exists(pc) else None
    S = np.load(FIG6)
    with open(os.path.splitext(FIG6)[0] + ".json") as f:
        diagnostics = json.load(f)
    # maxima in successive unit-time windows (n - 1, n], each holding exactly 200 samples spaced by 0.005
    assert len(S["t"]) == 128000 and np.allclose(S["t"], 0.005 * np.arange(1, 128001), rtol=0, atol=1e-10)
    windows = np.arange(1, 641)
    maxima = {k: S[k].reshape(640, 200).max(axis=1) for k in ("archived", "corrected")}
    style = {"axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "savefig.pad_inches": 0.03}
    with plt.rc_context(style):
        fig, (a, b) = plt.subplots(1, 2, figsize=(DW, 2.6), gridspec_kw=dict(wspace=0.34))
        a.semilogy(windows, maxima["archived"], color="#a14d26", lw=0.7, label="BCR archived data", zorder=3)
        a.semilogy(windows, maxima["corrected"], color=C1, lw=0.7, label="Corrected code", zorder=2)
        first_error = min(diagnostics["copied_run_sign_differences"], key=lambda event: event["t"])
        a.axvline(first_error["t"], ymax=0.88, color=INK2, lw=0.55, alpha=0.6, zorder=1)
        a.annotate(rf"$t\approx{first_error['t']:.3f}$, first sign error",
                   xy=(first_error["t"], 0.88), xycoords=a.get_xaxis_transform(),
                   xytext=(-6, 4), textcoords="offset points", fontsize=6.5, color=INK2,
                   ha="left", va="bottom")
        a.set(xlim=(0, 640), ylim=(1e-5, 4), xlabel="time $t$", ylabel=r"unit-window maximum of $|\Delta R_1|$")
        for label, color, position in (
            ("BCR archived data", "#a14d26", (110, 0.18)),
            ("Corrected code", C1, (150, 10**-4.5)),
        ):
            a.text(*position, label, fontsize=7, color=color, ha="left", va="center",
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        for run, color, ls in zip(D["clocks"]["between_shells"]["runs"], (SEQ[3], SEQ[2], SEQ[1]), ("-", "--", ":")):
            e = run["eps"]
            tt = np.asarray(run["t"])
            k = tt > 0
            b.loglog(tt[k], np.asarray(run["envelope_outermost"])[k] / e, color=color, ls=ls, lw=1.15,
                     label=rf"$\epsilon = 5\times10^{{{int(np.floor(np.log10(e)))}}}$")
        x = np.geomspace(30, 2000, 40)
        b.loglog(x, 0.15 * x, color=INK2, lw=0.9, ls=(0, (1, 2)), label=r"$\propto t$")
        b.set(xlim=(1, 2000), ylim=(0.5, 600), xlabel="time $t$",
              ylabel=r"running maximum of $|\Delta R_1|\,/\,\epsilon$")
        b.set_xticks([1, 10, 100, 1000, 2000],
                     labels=[r"$10^0$", r"$10^1$", r"$10^2$", r"$10^3$", r"$2000$"])
        b.text(0.95, 0.08, r"All three $\epsilon$ curves coincide", transform=b.transAxes,
               fontsize=7, color=C1, ha="right", va="bottom")
        b.legend(loc="upper left")
        for ax, s in ((a, "a"), (b, "b")):
            ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
        save(fig, "fig4.pdf")
    # numbers quoted in Sec. III C and App. B 3 a, computed at full sampling by bcr_lyapunov.py: log-log slopes, threshold
    # times, and exponential-rate fits of the envelope over growing windows 0 < t <= T, for both observables
    nums = {}
    for name, data in (("reconstruction", D), ("opposite", C)):
        if data is None:
            continue
        for clock, v in data["clocks"].items():
            for run in v["runs"]:
                nums[f'{name}|{clock}|{run["eps"]:g}'] = dict(
                    outermost=dict(
                        loglog_slope=run["loglog_slope_outermost"],
                        fit_start=run["fit_start_outermost"],
                        thresholds=run["thresholds_outermost"],
                        window_rates=run["window_rates_outermost"],
                    ),
                    outer_shell=dict(
                        loglog_slope=run["loglog_slope"],
                        fit_start=run["fit_start"],
                        thresholds=run["thresholds"],
                        window_rates=run["window_rates"],
                    ),
                )
    return nums


# ------------------------------------------------------------------ Fig. 2: return map at BCR's Fig. 5 parameters
def fig_bcr_section():
    d = os.path.join(RES, "bcr_section")
    Sx = json.load(open(os.path.join(d, "bcr_section.json")))
    Ck = json.load(open(os.path.join(d, "bcr_checks.json")))
    LG = json.load(open(os.path.join(d, "bcr_benettin_long.json")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(DW, 2.25), subplot_kw=dict(aspect="equal"),
                               gridspec_kw=dict(wspace=0.28))
    for bg in Sx["background"]:
        p = np.array(bg["points"])
        if len(p):
            a.plot(p[:, 0], p[:, 1] * 100, color=MUTED, **DOT)
    L = np.array(Ck["long_points"])
    a.plot(L[:, 0], L[:, 1] * 100, color=C1, **DOT)
    for fp in Sx["fixed_points"]:
        a.plot(fp["x"][0], fp["x"][1] * 100, "x" if fp["kind"] == "hyperbolic" else "o", color=INK, ms=3.5, mew=0.8)
    saddle_R = next(fp["x"][0] for fp in Sx["fixed_points"] if fp["kind"] == "hyperbolic")
    _label_bcr_arcs(a, L, saddle_R)
    a.set_xlabel("crossing radius $R$")
    a.set_ylabel(r"$100\,M_{\rm mid}$")
    # Archived local smoothness check at the right head-on arc's waist; outside the manuscript, not plotted.
    k = (L[:, 1] * 1e3 > 14.6) & (L[:, 1] * 1e3 < 15.6) & (L[:, 0] > 0.9)
    x = L[k, 1] * 1e3
    y = L[k, 0]
    c0 = np.median(x)
    k0 = np.abs(x - c0) < 0.05
    pf = np.polyfit(x[k0] - c0, y[k0], 8)
    res = float(np.sqrt(np.mean((y[k0] - np.polyval(pf, x[k0] - c0)) ** 2)))
    # (b) The BCR-5 orbit alone, resolved by the incoming radial-velocity signs of its A-inside crossings.
    E = np.array(json.load(open(os.path.join(d, "section_overview.json")))["edges"])
    b.plot(E[:, 0], 100 * E[:, 1], color=INK2, lw=0.7)  # lower fold edge: A at a turning point
    b.plot(E[:, 0], 100 * E[:, 2], color=INK2, lw=0.7, ls="--")  # upper fold edge: B at a turning point
    b.plot(L[:, 0], L[:, 1] * 100, color=C1, **DOT)
    ov = [r for r in json.load(open(os.path.join(d, "bcr_overtaking.json")))["runs"] if r["label"] == "BCR-5"][0]
    for branch, mk, col in (("both_out", "^", C2), ("both_in", "v", C3)):
        q = np.array(ov[branch])
        b.plot(q[:, 0], 100 * q[:, 1], color=col, **DOT)
        # Retain every saved crossing; space larger direction markers along the projected branch.
        q = q[np.argsort(q[:, 0])]
        b.plot(q[:, 0], 100 * q[:, 1], marker=mk, ls="none", markevery=0.08,
               ms=3.2, mew=0.55, mfc="white", color=col)
    lab = dict(ha="center", va="center", fontsize=5.5, linespacing=0.9)
    for xt in (0.56, 1.16):
        b.text(xt, 1.515, "head-on\narc", color=C1, **lab)
    b.text(0.86, 1.775, "overtaking (both outward)", color=C2, **lab)
    b.text(0.86, 1.255, "overtaking (both inward)", color=C3, **lab)
    for fp in Sx["fixed_points"]:
        b.plot(fp["x"][0], fp["x"][1] * 100, "x" if fp["kind"] == "hyperbolic" else "o",
               color=INK, ms=3.5, mew=0.8)
    b.text(1.36, 1.86, "B turning", color=INK2, **dict(lab, ha="right"))
    b.text(1.36, 1.125, "A turning", color=INK2, **dict(lab, ha="right"))
    b.set_xlim(a.get_xlim())
    b.set_ylim(a.get_ylim())
    b.set_xlabel("crossing radius $R$")
    b.set_ylabel(r"$100\,M_{\rm mid}$")
    # Method comparisons remain in the numerical summary and archived results.
    JC = json.load(open(os.path.join(d, "jacobian_check.json")))
    tr = 20000.0 / len(Sx["bcr_orbit"][0]["points"])
    panel(a, "a")
    panel(b, "b")
    save(fig, "fig2.pdf")
    lam_end = [r["lambda_N"][-1] for r in LG]
    return dict(
        zoom_rms=res,
        zoom_n=int(k.sum()),
        zoom_strip_n=int(k0.sum()),
        return_time=tr,
        lambda_final=lam_end,
        exact_tangent={str(v["v0"]): v["lambda_N"] for v in JC["exact"]},  # 'exact' = variational tangent
        fd_lambda_3000={f"h={r['h']:g},rtol={r['rtol']:g}": (r["lambda_N"][-1], r["stopped"]) for r in JC["fd"]},
        validation=JC["validation"],
        fold=JC["fold_diagnosis"]["median_error"],
        fixed_points=[dict(x=fp["x"], kind=fp["kind"], rho=fp["rotation_number"]) for fp in Sx["fixed_points"]],
    )


# ------------------------------------------------------------------ Fig. 5: type (ii) family across delta
def fig_bcr_delta():
    D = json.load(open(os.path.join(RES, "bcr_section", "delta_scan.json")))
    F7 = json.load(open(os.path.join(ROOT, "addendum", "results", "bcr_fig7_t400.json")))
    assert F7["params"]["tmax"] == 400 and F7["params"]["R_probe"] == 2
    assert all(r["status"] == "time_limit" and r["t_end"] == 400 for r in F7["runs"])
    runs = sorted(D["runs"], key=lambda r: r["delta"])
    f7_runs = sorted(F7["runs"], key=lambda r: r["delta"])
    fig, (f7, b, c) = plt.subplots(1, 3, figsize=(DW, 2.25), gridspec_kw=dict(wspace=0.48))
    # (a) The section described in BCR's Fig. 7: dR_1/dt at passages through R_1 = 2 (both directions).
    f7stats = {}
    for r in f7_runs:
        v = np.array(r["values"])
        dl = r["delta"]
        vp = v[v > 0]  # outward passages; inward ones are the same values negated
        f7.plot(np.full(len(v), dl), v, color=C1, **DOT)  # both directions, as in BCR's figure
        f7stats[f"{dl:g}"] = dict(n=int(len(v)), out_min=float(vp.min()), out_max=float(vp.max()))
    f7.set_ylim(-3.6, 3.6)
    f7.set_xlim(0, 0.038)
    f7.set_xticks([0.01, 0.02, 0.03])
    f7.set_xlabel(r"$\delta$")
    f7.set_ylabel(r"$dR_1/dt$ where $R_1 = 2$")
    pick = [0.006, 0.018, 0.030, 0.037]
    cols = [SEQ[0], SEQ[1], SEQ[2], SEQ[3]]
    for dl, col in zip(pick, cols):
        r = [x for x in runs if abs(x["delta"] - dl) < 1e-9][0]
        p = np.array(r["points"])
        b.plot(p[:, 0], 3 * p[:, 1] / dl, color=col, **DOT)
        b.plot([], [], "o", ms=3, color=col, label=f"{dl:g}")
    b.set_xlabel("crossing radius $R$")
    b.set_ylabel(r"$3M_{\rm mid}/\delta$")
    b.legend(
        loc="center", bbox_to_anchor=(0.47, 0.5), fontsize=5.4, handletextpad=0.1, title=r"$\delta$", title_fontsize=6
    )
    dl = np.array([r["delta"] for r in runs])
    lam = np.array([dict((k, l) for k, l in r["benettin"])[4000] for r in runs])
    slope = np.array([r["loglog_slope"] for r in runs])
    tr = np.array([r["return_time"] for r in runs])
    DC = json.load(open(os.path.join(RES, "bcr_section", "delta_scan_C.json")))
    rc = sorted(DC["runs"], key=lambda r: r["delta"])
    assert all(r["params"].get("scale") == [1.0, 3.0 / r["delta"]] for r in runs + rc), \
        "Rerun delta_scan and delta_scan_C with the (R, 3 M_mid/delta) norm."
    lamc = np.array([dict((k, l) for k, l in r["benettin"])[4000] for r in rc])
    pt = os.path.join(RES, "bcr_section", "layer_tangent_family.json")
    lamt = None
    if os.path.exists(pt):
        T = json.load(open(pt))["runs"]
        assert all(r["case"]["scale"] == [1.0, 3.0 / r["case"]["delta"]] for r in T), \
            "Rerun tangent_family with the (R, 3 M_mid/delta) norm."
        lamt = np.array([dict(r["lambda_N"])[4000] for r in T])
    # The main panel shows the longest test; shorter two-orbit comparisons stay archived.
    F = json.load(open(os.path.join(RES, "bcr_section", "family_long.json")))
    long_runs = sorted(F["runs"], key=lambda r: r["delta"])
    assert all(r.get("scale") == [1.0, 3.0 / r["delta"]] for r in long_runs), \
        "Rerun family_long with the (R, 3 M_mid/delta) norm."
    assert [r["delta"] for r in long_runs] == [r["delta"] for r in runs] == [r["delta"] for r in f7_runs]
    assert len(long_runs) == 37 and all(r["status"] == "ok" for r in long_runs)
    n = F["returns"]
    assert n == 50000
    c.semilogy([r["delta"] for r in long_runs],
               [r["lambda_N"][str(n)] for r in long_runs],
               "o", ms=3.0, color=C1)
    c.axhline(np.log(n) / n, color=INK2, lw=0.8, ls=":")
    c.annotate(r"$\ln N/N$ (linear growth)", xy=(0.98, np.log(n) / n),
               xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
               fontsize=6, color=INK2, ha="right", va="bottom")
    c.axhline(THR, color=INK2, lw=0.8, ls="--")
    c.annotate("chaos threshold", xy=(0.98, THR), xycoords=("axes fraction", "data"),
               xytext=(0, 4), textcoords="offset points", fontsize=6, color=INK2, ha="right")
    c.set_ylim(5e-5, 6e-3)
    c.set_yticks([1e-4, 1e-3, THR], labels=[r"$10^{-4}$", r"$10^{-3}$", r"$3\times10^{-3}$"])
    c.set_xlabel(r"$\delta$")
    c.set_ylabel(r"$\lambda_{50000}$ per return")
    panel(f7, "a")
    panel(b, "b")
    panel(c, "c")
    save(fig, "fig5.pdf")
    slc = np.array([r["loglog_slope"] for r in rc])
    return dict(
        deltas=dl.tolist(),
        lambda_4000=lam.tolist(),
        loglog_slope=slope.tolist(),
        return_time=tr.tolist(),
        lambda_4000_range=[float(lam.min()), float(lam.max())],
        slope_range=[float(slope.min()), float(slope.max())],
        lambda_4000_range_C=[float(lamc.min()), float(lamc.max())],
        slope_range_C=[float(slc.min()), float(slc.max())],
        lambda_4000_tangent_range=None if lamt is None else [float(lamt.min()), float(lamt.max())],
        fig7=f7stats,
        fig7_tmax=F7["params"]["tmax"],
    )


# ------------------------------------------------------------------ Fig. 3: chaotic orbits at the example's parameters
THR = 3e-3  # late-block exponent per return above which an orbit is classified as chaotic over the tested interval (Sec. III B)


def late_block(run, n1=2000, n2=6000):
    c = run["cumulative_log"]
    e = run.get("every", 10)
    return float((c[n2 // e - 1] - c[n1 // e - 1]) / (n2 - n1))


def fig_bcr_layer():
    d = os.path.join(RES, "bcr_section")
    T = json.load(open(os.path.join(d, "layer_tangent_example.json")))["runs"]
    TL = json.load(open(os.path.join(d, "tangent_long.json")))
    Ck = json.load(open(os.path.join(d, "bcr_checks.json")))
    Sx = json.load(open(os.path.join(d, "bcr_section.json")))
    saddle = np.array([fp["x"] for fp in Sx["fixed_points"] if fp["kind"] == "hyperbolic"][0])
    runs = {(r["case"]["direction"], r["case"]["dist"]): r for r in T}
    for r in T:
        r["late"] = late_block(r)
    chaotic = [r for r in T if r["case"]["direction"] != "example" and r["late"] > THR]
    regular = [r for r in T if r["case"]["direction"] != "example" and r["late"] <= THR]
    fig, axs = plt.subplots(2, 2, figsize=(5.6, 4.6), gridspec_kw=dict(wspace=0.38, hspace=0.42))
    a, z, b, c = axs.flat
    L = np.array(Ck["long_points"])
    P = np.vstack([np.array(r["points"]) for r in chaotic])
    for ax, regs in ((a, (("R+", 0.07), ("R-", 0.07))), (z, (("R+", 0.01), ("R-", 0.01)))):
        ax.plot(L[:, 0], L[:, 1] * 100, color=C1, **DOT)
        zo = 3  # regular curves on top of the chaotic points, so they stay visible in (a) too
        ax.plot(P[:, 0], P[:, 1] * 100, color=C2, zorder=2, **DOT)
        for key in regs:
            q = np.array(runs[key]["points"])
            ax.plot(q[:, 0], q[:, 1] * 100, color=C3 if ax is z else INK2, zorder=zo, **DOT)
        ax.plot(saddle[0], saddle[1] * 100, "x", color=INK, ms=3.5, mew=0.8)
    direct_label = dict(ha="center", va="center", fontsize=5.5, linespacing=0.9)
    _label_bcr_arcs(a, L, saddle[0])
    for ax, distance, label, label_y, pointer_offset, pointer_rise, color in (
        (a, 0.07, "R+ 0.07 (regular)", 1.30, 0.135, 0.02, INK2),
        (z, 0.01, r"R+ $10^{-2}$ (regular)", saddle[1] * 100 - 0.025,
         0.010, 0.002, C3),
    ):
        ax.text(saddle[0], label_y, label, color=color, **direct_label)
        q = np.array(runs[("R+", distance)]["points"])
        # Point to each arc's radial extremum at the narrow waist, using saved crossings.
        for side in (-1, 1):
            arc = q[(q[:, 0] - saddle[0]) * side > 0]
            index = np.argmax(arc[:, 0]) if side < 0 else np.argmin(arc[:, 0])
            target = arc[index] * (1, 100)
            ax.annotate("", xy=target,
                        xytext=(saddle[0] + side * pointer_offset, label_y + pointer_rise),
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.55, ls=":",
                                        shrinkA=0, shrinkB=0))
    a.text(saddle[0], 1.61, "Chaotic layer", color=C2, **direct_label)
    z.text(saddle[0], saddle[1] * 100 + 0.012, "Chaotic layer", color=C2, **direct_label)
    elliptic = [fp["x"] for fp in Sx["fixed_points"] if fp["kind"] == "elliptic"]
    for e in elliptic:
        a.plot(e[0], 100 * e[1], "o", color=INK, ms=2.2, mew=0, zorder=4, scalex=False, scaley=False)
    limits = a.get_xlim(), a.get_ylim()
    edges = np.asarray(json.load(open(os.path.join(d, "section_overview.json")))["edges"])
    a.plot(edges[:, 0], 100 * edges[:, 1], color=INK2, lw=0.7, zorder=0)
    a.plot(edges[:, 0], 100 * edges[:, 2], color=INK2, lw=0.7, ls="--", zorder=0)
    a.set_xlim(*limits[0])
    a.set_ylim(*limits[1])
    zx = (saddle[0] - 0.03, saddle[0] + 0.03)
    zy = (saddle[1] * 100 - 0.03, saddle[1] * 100 + 0.03)  # equal scales in (R, 100 M)
    a.add_patch(plt.Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec=INK, lw=0.6, ls=":"))
    a.annotate("b", xy=(saddle[0], zy[0]), xytext=(0, -3), textcoords="offset points",
               ha="center", va="top", fontsize=6, color=INK)
    z.set_xlim(*zx)
    z.set_ylim(*zy)
    z.set_aspect("equal", adjustable="box")  # one unit of R and of 100 M_mid have the same length
    z.axhline(saddle[1] * 100, color=INK2, lw=0.5, ls=":")
    a.set_xlabel("crossing radius $R$")
    a.set_ylabel(r"$100\,M_{\rm mid}$")
    z.set_xlabel("crossing radius $R$")
    # extent of the chaotic points along the cut M = M_saddle (scaled chart), outer and inner side
    near = np.abs(P[:, 1] - saddle[1]) * 100 < 1e-3
    ext = dict(
        outer=float((P[near, 0] - saddle[0]).max()), inner=float((saddle[0] - P[near, 0]).max()), n=int(near.sum())
    )
    # where the regular orbits started 1e-2 from the saddle (R+ and R-) cross the same strip
    reg_cut = {}
    for key in (("R+", 0.01), ("R-", 0.01)):
        q = np.array(runs[key]["points"])
        qn = np.abs(q[:, 1] - saddle[1]) * 100 < 1e-3
        reg_cut[key[0]] = [float(np.abs(q[qn, 0] - saddle[0]).min()), float(np.abs(q[qn, 0] - saddle[0]).max())]
    marks = {"R+": "o", "R-": "s", "M+": "^", "M-": "v"}
    cols = {"R+": SEQ[3], "R-": SEQ[2], "M+": C2, "M-": "#b8501f"}
    for dr in marks:
        pts = sorted([(ds, r) for (d2, ds), r in runs.items() if d2 == dr])
        b.semilogx(
            [ds for ds, _ in pts],
            [r["late"] for _, r in pts],  # signed: the symlog axis shows negative exponents
            marks[dr] + "-",
            ms=2.4,
            lw=0.7,
            color=cols[dr],
            label=dr,
        )
    b.set_yscale("symlog", linthresh=1e-3, linscale=0.4)
    b.axhline(THR, color=INK2, lw=0.6, ls=":")
    b.annotate(
        'chaos threshold',
        xy=(0.03, THR),
        xycoords=b.get_yaxis_transform(),
        xytext=(0, 2),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=6,
        color=INK2,
    )
    b.axvspan(0.149, 0.174, color=C1, alpha=0.7, lw=0)
    b.text(0.105, 0.018, "BCR-5 orbit", rotation=90, ha="center", va="center", fontsize=6, color=C1)
    b.set_xlim(5e-10, 0.4)
    b.set_ylim(-2e-3, 0.1)
    b.set_yticks([-1e-3, 0, 1e-3, 1e-2, 1e-1])
    b.set_xlabel("initial distance from the saddle")
    b.set_ylabel(r"$\lambda_{[2000,6000]}$ per return", labelpad=1)
    b.legend(loc="lower left", fontsize=6, ncol=2, handlelength=1.2, columnspacing=0.6)
    sty = {
        "R+ 0.0001": (C2, "-"),
        "M- 0.0001": ("#b8501f", "-"),
        "BCR's example": (C1, "-"),
    }
    lab = {
        "R+ 0.0001": r"R+ $10^{-4}$",
        "M- 0.0001": r"M$-$ $10^{-4}$",
        "BCR's example": "BCR-5 orbit",
    }
    for r in TL["runs"]:
        if r["label"] not in sty:
            continue
        cc = np.array(r["cumulative_log"])
        N = 10 * np.arange(1, len(cc) + 1)
        k = N >= 100
        c.semilogx(
            N[k],
            cc[k] / N[k],
            color=sty[r["label"]][0],
            ls=sty[r["label"]][1],
            lw=0.9,
            label=lab[r["label"]],
        )
        label_N = 35000 if r["label"] == "BCR's example" else 50000
        index = np.searchsorted(N, label_N)
        below = r["label"] in ("M- 0.0001", "BCR's example")
        c.annotate(lab[r["label"]], xy=(N[index], cc[index]/N[index]),
                   xytext=(-2, -3 if below else 3), textcoords="offset points",
                   ha="right", va="top" if below else "bottom", fontsize=6.5,
                   color=sty[r["label"]][0])
    n = np.logspace(2, 4.7, 10)
    c.semilogx(n, 1.2 * np.log(n) / n, ":", color=INK, lw=0.8)
    c.set_yscale("log")
    c.set_ylim(1e-4, 0.3)
    c.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    c.set_xlabel("returns $N$")
    c.set_ylabel(r"$\lambda_N$ per return", labelpad=1)
    guide_N = 3500.0
    near_N = np.array([guide_N/1.3, guide_N*1.3])
    near_xy = c.transData.transform(np.column_stack([near_N, 1.2*np.log(near_N)/near_N]))
    guide_angle = np.degrees(np.arctan2(*(near_xy[1] - near_xy[0])[::-1]))
    c.annotate(r"$\propto \ln N/N$ (linear growth)", xy=(guide_N, 1.2*np.log(guide_N)/guide_N),
               xytext=(0, 1), textcoords="offset points", fontsize=6, color=INK,
               rotation=guide_angle, rotation_mode="anchor", ha="center", va="bottom")
    panel(a, "a")
    panel(z, "b")
    panel(b, "c")
    panel(c, "d")
    save(fig, "fig3.pdf")
    core = [r for r in chaotic]
    out = dict(
        threshold=THR,
        extent_along_cut=ext,  # strip |100 (M_mid - M_saddle)| < 1e-3, i.e. |M_mid - M_saddle| < 1e-5
        regular_along_cut=reg_cut,
        chaotic=[
            (r["case"]["direction"], r["case"]["dist"], r["late"], dict(r["lambda_N"]).get(6000)) for r in chaotic
        ],
        regular=[
            (r["case"]["direction"], r["case"]["dist"], r["late"], dict(r["lambda_N"]).get(6000)) for r in regular
        ],
        example=[(r["late"], dict(r["lambda_N"]).get(6000)) for r in T if r["case"]["direction"] == "example"],
        chaotic_late_range=[min(r["late"] for r in core), max(r["late"] for r in core)],
        regular_late_range=[min(r["late"] for r in regular), max(r["late"] for r in regular)],
        return_time_chaotic=float(np.mean([r["return_time"] for r in core])),
        long={r["label"]: dict(lambda_N=r["lambda_N"], late=r["late"]) for r in TL["runs"]},
    )
    # Retain the archived projection diagnostic in the numerical summary.
    overtaking_path = os.path.join(d, "bcr_overtaking.json")
    if os.path.exists(overtaking_path):
        out["overtaking_near_elliptic"] = overtaking_near_elliptic(
            Sx["params"], elliptic, json.load(open(overtaking_path))["runs"]
        )
    return out


def overtaking_near_elliptic(params, elliptic, runs):
    """Archived diagnostic: overtaking crossings nearest each elliptic point in (R, 100 M_mid), over all orbits and for the
    BCR-5 orbit. The junction conditions fix both speeds at a crossing from (R, M_mid), so an overtaking crossing and a
    head-on one at nearly the same (R, M_mid) differ mainly in the sign of one shell's velocity (B's when both move
    out, A's when both move in): its velocity gap to the elliptic state measures how far apart the two states are."""
    sys.path.insert(0, HERE)
    import n_shells as N

    S = N.Shell("A", params["m"], params["w"])
    _, _, tot = params["masses"]
    vel = lambda R, M: (np.sqrt(-N.potential(R, 0.0, M, S)), np.sqrt(-N.potential(R, M, tot, S)))
    out = []
    for e in elliptic:
        ea, eb = vel(*e)
        row = dict(x=e, Rdot=[float(ea), float(-eb)])
        for key, sel in (("all", lambda lab: True), ("BCR-5", lambda lab: lab == "BCR-5")):
            pts = [
                (R, M, br, r["label"])
                for r in runs
                if sel(r["label"])
                for br in ("both_in", "both_out")
                for R, M in r[br]
            ]
            R, M, br, lab = min(pts, key=lambda p: np.hypot(p[0] - e[0], 100 * (p[1] - e[1])))
            sa, sb = vel(R, M)
            va, vb = (sa, sb) if br == "both_out" else (-sa, -sb)
            row[key] = dict(
                orbit=lab,
                branch=br,
                x=[R, M],
                distance=float(np.hypot(R - e[0], 100 * (M - e[1]))),
                Rdot=[float(va), float(vb)],
                velocity_gap=[float(abs(va - ea)), float(abs(vb + eb))],
            )
        out.append(row)
    return out


# ------------------------------------------------------------------ Fig. 6: chaotic orbits across delta
def fig_bcr_layer_delta():
    D = json.load(open(os.path.join(RES, "bcr_section", "layer_delta.json")))
    T = json.load(open(os.path.join(RES, "bcr_section", "layer_tangent_delta.json")))["runs"]
    fig, axs = plt.subplots(1, 2, figsize=(DW, 2.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    shades = ["#8fb8ea", "#6fa3e3", "#4f8fdc", "#2a78d6", "#174a8c"]
    markers = ["o", "s", "^", "D", "v"]
    out = {}
    for ax, side, name in (
        (axs[0], -1, "inner side ($R < R_{\\rm saddle}$)"),
        (axs[1], 1, "outer side ($R > R_{\\rm saddle}$)"),
    ):
        od = []
        for s_, col, marker in zip(D["summary"], shades, markers):
            dl = s_["delta"]
            rows = sorted(
                [r for r in T if abs(r["case"]["delta"] - dl) < 1e-12 and r["case"]["side"] == side],
                key=lambda r: r["case"]["dist"],
            )
            x = [r["case"]["dist"] for r in rows]
            y = [late_block(r) for r in rows]
            ax.semilogx(x, y, marker=marker, ls="-", ms=3.1, lw=0.9, color=col, label=rf"$\delta = {dl:g}$")
            od.append(s_["orbit_distance"][str(side)])
            ext = None
            for xx, yy in zip(x, y):
                if yy > THR:
                    ext = xx
                else:
                    break
            nxt = [xx for xx in x if ext is None or xx > ext]
            if ext is not None and nxt:  # the first sampled start beyond the above-threshold ones
                ax.plot(nxt[0], y[x.index(nxt[0])], marker=marker, ls="none", ms=5.0, mfc="white", mew=0.8,
                        color=col, zorder=4)
            out.setdefault(f"{dl:g}", {})[side] = dict(
                dist=x,
                late=y,
                extent=[ext, nxt[0] if nxt else None],
                lam6000=[dict(r["lambda_N"]).get(6000) for r in rows],
                return_time=[r["return_time"] for r in rows],
            )
        ax.set_yscale("symlog", linthresh=1e-3, linscale=0.4)
        ax.axvspan(min(od), max(od), color=C1, alpha=0.7, lw=0)
        ax.text(min(od) / 1.12, 0.03, "BCR-T2 orbits", rotation=90, ha="right", va="center", fontsize=6, color=C1)
        ax.axhline(THR, color=INK2, ls=":", lw=0.8)
        ax.annotate("chaos threshold", xy=(0.98, THR), xycoords=("axes fraction", "data"),
                    xytext=(0, 3), textcoords="offset points", ha="right", va="bottom", fontsize=6, color=INK2)
        ax.set_xlim(7e-4, 1.0)
        ax.set_ylim(-3e-3, 0.1)
        ax.set_xlabel("initial distance from the saddle along $R$")
        ax.set_title(name, fontsize=7)
    axs[0].set_ylabel(r"$\lambda_{[2000,6000]}$ per return")
    axs[0].legend(loc="lower right", fontsize=6.8, ncol=3, handlelength=1.2, columnspacing=0.6,
                  labelspacing=0.3, frameon=False)
    panel(axs[0], "a")
    panel(axs[1], "b")
    save(fig, "fig6.pdf")
    return out


# ------------------------------------------------------------------ Archived convergence sweep
def table_convergence():
    d = os.path.join(RES, "bcr_section")
    C = json.load(open(os.path.join(d, "layer_convergence.json")))
    T = json.load(open(os.path.join(d, "layer_tangent_example.json")))["runs"]
    orbits = [
        ("layer", "R+", 1e-4, "R+", 1e-4, r"R+, $10^{-4}$"),
        ("layer", "M-", 1e-4, "M-", 1e-4, r"M$-$, $10^{-4}$"),
        ("edge", "R+", 1e-2, "R+", 1e-2, r"R+, $10^{-2}$"),
        ("edge", "R-", 2e-2, "R-", 2e-2, r"R$-$, 0.02"),
        ("outside", "R+", 7e-2, "R+", 7e-2, "R+, 0.07"),
        ("example", "BCR", None, "example", None, "BCR-5"),
    ]
    rows = (
        [("variational tangent", None)]
        + [
            (rf"$d_0 = 10^{{{int(round(np.log10(x)))}}}$" + (" (scans)" if x == 1e-10 else ""), ("d0", x))
            for x in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12)
        ]
        + [
            ("renormalized every return", ("renorm", 1)),
            ("every 50 returns", ("renorm", 50)),
            (r"rtol $= 10^{-11}$", ("rtol", 1e-11)),
            (r"rtol $= 10^{-13}$", ("rtol", 1e-13)),
            ("max step 0.01", ("max_step", 0.01)),
            (r"separation along $(1, -1)$", ("sep", [1.0, -1.0])),
        ]
    )
    base = C["base"]

    def find(kind, dr, dist, setting):
        want = dict(base)
        if setting is not None:
            want[setting[0]] = setting[1]
        for r in C["runs"]:
            c = r["case"]
            if (c["kind"], c["direction"], c["dist"], c["returns"]) == (kind, dr, dist, 6000) and all(
                c[k] == want[k] for k in base
            ):
                return r
        return None

    def cell(v):
        if v is None:
            return "--"
        x = v * 1e3
        a = abs(x)
        t = f"{a:.0f}" if a >= 10 else (f"{a:.1f}" if a >= 1 else f"{a:.2f}")
        return ("$-$" if x < 0 else "") + t

    vals = {}
    lines = []
    for name, setting in rows:
        row = [name]
        for kind, dr, dist, tdr, tdist, _ in orbits:
            if setting is None:
                r = [q for q in T if q["case"]["direction"] == tdr and q["case"]["dist"] == tdist][0]
                v = late_block(r)
            else:
                r = find(kind, dr, dist, setting)
                v = None
                if r is not None:
                    S = np.array(r["cumulative_log"])
                    B = r["block"]
                    v = float((S[6000 // B - 1] - S[2000 // B - 1]) / 4000)
            vals[(name, dr, dist)] = v
            row.append(cell(v))
        lines.append(" & ".join(row) + r" \\")
    head = " & ".join(["setting"] + [o[5] for o in orbits]) + r" \\"
    tex = (
        r"""\begin{table}[!tbp]
\centering\small
\caption{Late-block exponents $\lambda_{[2000,6000]}$ in units of $10^{-3}$ per return, at BCR-5 parameters.
Columns give the start direction and distance from the saddle, or the BCR-5 orbit.
The first row uses the variational tangent; subsequent rows vary one two-orbit setting from the scan baseline:
$d_0 = 10^{-10}$ in $(R,100\,\Mmid)$, renormalization every 10 returns, rtol $=10^{-12}$, maximum step 0.02, and
initial separation along $(1,1)$; --: not run.
Changing $d_0$ preserves the reference orbit, allowing direct comparison.
Other settings and the variational method follow different numerical chaotic orbits after a few hundred
returns, sampling different finite-time exponents.}
\label{tab:convergence}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{l"""
        + "r" * len(orbits)
        + r"""}
\toprule
"""
        + head
        + "\n\\midrule\n"
        + "\n".join(lines[:1])
        + "\n\\midrule\n"
        + "\n".join(lines[1:8])
        + "\n\\midrule\n"
        + "\n".join(lines[8:])
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    open(os.path.join(OUT, "table_convergence.tex"), "w").write(tex)
    print("wrote table_convergence.tex")
    return {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in vals.items()}


def table_refinement():
    """refinement table: the variational tangent with a tighter and a looser tolerance and a smaller maximum step."""
    path = os.path.join(RES, "bcr_section", "tangent_refinement.json")
    if not os.path.exists(path):  # e.g. a rerun made before this check was added
        print("no tangent_refinement.json: refinement table skipped")
        return None
    R = json.load(open(path))
    orbits = [
        ("R+ 1e-4", r"R+, $10^{-4}$ (saddle layer)", 1),
        ("R+ 1e-2", r"R+, $10^{-2}$", 3),
        ("BCR's example", "BCR-5", 6),
    ]
    vals, lines = {}, []
    for rt, ms in R["settings"]:
        name = rf"rtol $= 10^{{{int(round(np.log10(rt)))}}}$, max step {ms:g}" + (
            " (scans)" if (rt, ms) == (1e-12, 0.02) else ""
        )
        row = [name]
        for orb, _, nd in orbits:
            r = [
                q
                for q in R["runs"]
                if q["case"]["orbit"] == orb and q["case"]["rtol"] == rt and q["case"]["max_step"] == ms
            ][0]
            v = r["late"]["2000-6000"]
            vals[f"{orb}|{rt:g}|{ms:g}"] = v
            x = v * 1e3
            row.append(("$-$" if x < 0 else "") + f"{abs(x):.{nd}f}")
        lines.append(" & ".join(row) + r" \\")
    head = " & ".join(["setting"] + [o[1] for o in orbits]) + r" \\"
    tex = (
        r"""\begin{table}[!tbp]
\centering\small
\caption{Refinement of the variational tangent: late-block exponent
$\lambda_{[2000,6000]}$ in units of
$10^{-3}$ per return at BCR-5 parameters.
Columns identify a chaotic orbit, a nearby regular orbit, and the BCR-5 orbit; rows vary tolerance and maximum step.
The chaotic orbit changes with the settings, but its exponent remains well above the classification threshold
of 3 in these units.}
\label{tab:refinement}
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lrrr}
\toprule
"""
        + head
        + "\n\\midrule\n"
        + "\n".join(lines)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    open(os.path.join(OUT, "table_refinement.tex"), "w").write(tex)
    print("wrote table_refinement.tex")
    return vals


# ------------------------------------------------------------------ section components and clocks (Secs. II and IV C, App. C 4)
def domain_clock_numbers():
    """The section's components (bcr_section_domain.py), the collapse criterion (bcr_collapse_criterion.py), and rates
    in boundary time (bcr_boundary_rates.py); no figure."""
    d = os.path.join(RES, "bcr_section")
    paths = {k: os.path.join(d, f"{k}.json") for k in ("section_domain", "collapse_criterion", "boundary_rates")}
    if not all(os.path.exists(p) for p in paths.values()):
        print("no section_domain/collapse_criterion/boundary_rates.json: their numbers skipped")
        return None
    D, C, B = (json.load(open(p)) for p in paths.values())
    near = lambda c: c["components"][0] if c["components"][0]["R"][1] < 0.1 else None
    out = dict(
        components={
            f"{c['label']} {c['delta']:g}": dict(
                R_horizon=c["R_horizon"],
                near_horizon=near(c),
                near_horizon_at_horizon=c["lowest_component_at_horizon"],
                main=c["components"][-1],
            )
            for c in D["components"]
        },
        near_horizon_onset_between=D["onset_bracket"],
        survey_starts_failing_full_test={f"{g['delta']:g}": g["allowed_not_full"] for g in D["survey_grids"]},
        near_horizon_fate={
            f"{f['delta']:g}": dict(
                starts=f["starts"], outcomes=f["outcomes"], t_max=f["t_end_max"], crossings_max=f["crossings_max"]
            )
            for f in D["fate"]
        },
    )
    sh = [s for st in C["starts"] for v in st["shift_per_factor_100"].values() for s in v]
    bm = [st["boundary_over_middle"] for st in C["starts"]]
    out["collapse_cutoff"] = dict(
        shift_per_factor_100=[min(sh), max(sh)],
        crossings_unchanged=all(len(st["crossings"]) == 1 for st in C["starts"]),
        sequences_identical=all(
            v["kinds_identical"] and v["max_dt"] == 0 and v["max_dr"] == 0
            for st in C["starts"]
            for v in st["sequence_vs_cutoff"].values()
        ),
        all_collapse=all(st["statuses"] == ["horizon_approach"] for st in C["starts"]),
        boundary_over_middle_collapse_time=[min(bm), max(bm)],
    )
    out["threshold"] = {f"anchor {t['anchor']}": t["threshold"] for t in C["threshold"]}
    cuts = [r for r in B["runs"] if r["job"]["kind"] == "cuts"]
    tab = [r for r in B["runs"] if r["job"]["kind"] == "table" and "control" not in r["job"]["label"]]
    fc = [r["late"]["bdry_per_mid"] for r in cuts]
    ft = [b["bdry_per_mid"] for r in tab for b in r["blocks"]]
    out["boundary_time"] = dict(
        cuts_factor=[min(fc), max(fc)],
        cuts_rate_drop=1 - 1 / max(fc),
        table_block_factor=[min(ft), max(ft)],
        table_rate_drop=[1 - 1 / min(ft), 1 - 1 / max(ft)],
        cuts_max_rate={k: max(r["late"][f"rate_{k}"] for r in cuts) for k in ("mid", "bdry")},
        table_max_block_rate={k: max(b[f"rate_{k}"] for r in tab for b in r["blocks"]) for k in ("mid", "bdry")},
        reproduces_stored_tangent=max(r["max_deviation_from_stored"] for r in cuts),
        end_orbit_mismatches={r["job"]["label"]: [r["mismatched_returns"], r["returns"]]
                              for r in tab if r["mismatched_returns"]},
    )
    return out


def family_long_numbers():
    """The type (ii) family followed with the variational tangent for F["returns"] returns (5e4 in the paper;
    bcr_family_long.py, Sec. IV A): lambda_N at 4000 returns and at the end of the run, the late block, and rates per
    unit time; the final exponents are plotted in Fig. 5c."""
    path = os.path.join(RES, "bcr_section", "family_long.json")
    if not os.path.exists(path):
        print("no family_long.json: its numbers skipped")
        return None
    F = json.load(open(path))
    n = F["returns"]
    ok = [r for r in F["runs"] if r["status"] == "ok"]
    lam = lambda N: [r["lambda_N"][str(N)] for r in ok]
    late = [r["late_block"] for r in ok if r["late_block"]]
    return dict(
        returns=n,
        deltas=len(ok),
        stopped=[r["delta"] for r in F["runs"] if r["status"] != "ok"],
        lambda_4000=[min(lam(4000)), max(lam(4000))] if n >= 4000 else None,
        lambda_end=[min(lam(n)), max(lam(n))],
        lnN_over_N=ok[0]["lnN_over_N"],
        late_block=dict(
            returns=late[0]["returns"], exponent=[min(b["exponent"] for b in late), max(b["exponent"] for b in late)]
        )
        if late
        else None,
        per_unit_time_end=[
            min(r["lambda_N"][str(n)] / r["return_time"] for r in ok),
            max(r["lambda_N"][str(n)] / r["return_time"] for r in ok),
        ],
    )


def chart_check_numbers():
    """tip table rates in the chart and in a norm regular at the folds, and the fixed points' periods
    (bcr_chart_check.py; Sec. IV C, Apps. B 2 a and C 4 e); no figure."""
    path = os.path.join(RES, "bcr_section", "chart_check.json")
    if not os.path.exists(path):
        print("no chart_check.json: its numbers skipped")
        return None
    C = json.load(open(path))
    rows = [r for r in C["rows"] if r["status"] == "ok"]
    chaotic = [r for r in rows if "control" not in r["label"]]
    # Tip-sampling table rows; retain the auxiliary-start summaries separately below.
    _, _, Tc = tip_data()
    trows = [r["chart"] for r in Tc["rows"] if r["chart"]["status"] == "ok"]
    tchaotic = [r["chart"] for r in Tc["rows"] if not r["control"] and r["chart"]["status"] == "ok"]
    tips = dict(
        rows=len(trows),
        max_rate_difference=max(r["max_rate_difference"] for r in trows),
        chaotic_block_rates_chart=[
            min(b["rate_chart"] for r in tchaotic for b in r["blocks"]),
            max(b["rate_chart"] for r in tchaotic for b in r["blocks"]),
        ],
        chaotic_late_block_rates_embedded_min=min(b["rate_embedded"] for r in tchaotic for b in r["blocks"][1:]),
        max_abs_log_distortion=max(r["max_abs_distortion"] for r in trows),
        chart_equals_table=all(
            [b["rate_chart"] for b in r["chart"]["blocks"]] == r["tangent"]["default"]["blocks"] for r in Tc["rows"]
        ),
    )
    return dict(
        tips=tips,
        max_rate_difference=max(r["max_rate_difference"] for r in rows),
        chaotic_block_rates_chart=[
            min(b["rate_chart"] for r in chaotic for b in r["blocks"]),
            max(b["rate_chart"] for r in chaotic for b in r["blocks"]),
        ],
        max_abs_log_distortion=max(r["max_abs_distortion"] for r in rows),
        fixed_points=C["fixed_points"],
    )


def ends_followup_numbers():
    """The strongest starts of the finer end grids that detect nothing, followed to T = 2e4 (bcr_ends_followup.py;
    outside the manuscript), and the rate that linear tangent growth gives over each classification window
    (Table I); no figure."""
    path = os.path.join(RES, "bcr_section", "ends_followup.json")
    if not os.path.exists(path):
        print("no ends_followup.json: its numbers skipped")
        return None
    F = json.load(open(path))["runs"]
    decay = [r for r in F if r["rate"] < SURVEY_THR]
    keep = [r for r in F if r["rate"] >= SURVEY_THR]
    return dict(
        grids=sorted({f"{r['region']}|{r['delta']:g}" for r in F}),
        short_rate_max=max(r["short_rate"] for r in F),
        decaying=dict(n=len(decay), long_rate_max=max(r["rate"] for r in decay)),
        persisting=[
            dict(
                region=r["region"],
                delta=r["delta"],
                rate=r["rate"],
                blocks=r["blocks"],
                crossings_per_return=r["crossings_per_return"],
                distance_from_saddle=r["distance_from_saddle"],
            )
            for r in keep
        ],
        linear_growth=dict(
            per_return_2000_6000=float(np.log(3) / 4000),
            survey_T4_T=float(np.log(4) / 15000),
            ends_T4_T=float(np.log(4) / 1500),
            blocks_2_to_4=[float(np.log(k / (k - 1)) / 5000) for k in (2, 3, 4)],
        ),
    )


# ------------------------------------------------------------------ weighted Birkhoff averages (Secs. III C, IV A, App. B 3)
def wba_numbers():
    """Agreement in digits of weighted Birkhoff averages (bcr_wba.py): the least over the three observables of d(N),
    over N vs 2N samples, at all crossings with A inside and on the head-on section; no figure."""
    path = os.path.join(RES, "bcr_section", "bcr_wba.json")
    if not os.path.exists(path):
        print("no bcr_wba.json: weighted Birkhoff numbers skipped")
        return None
    W = {r["case"]["label"]: r for r in json.load(open(path))["runs"]}
    d = lambda t, key="n_vs_2n": {n: min(v[key] for v in obs.values()) for n, obs in t.items()}
    out = {}
    for lab in ("example D", "example C"):
        r = W[lab]
        out[lab] = dict(
            all_crossings=d(r["all_a_inside"]),
            halves=d(r["all_a_inside"], "halves"),
            head_on=d(r["head_on"]),
            overtaking=1 - r["counts"]["head_on"] / r["a_inside"],
        )
    out["controls"] = {lab: d(r["all_a_inside"]) for lab, r in W.items() if lab.startswith("control")}
    out["tolerance_8000"] = {
        f"{r['case']['rtol']:g}|{r['case']['max_step']:g}": d(r["all_a_inside"]).get("8000")
        for lab, r in W.items()
        if lab.startswith("tolerance")
    }
    # The paper's family uses the primary initial directions (start D).
    fam = [r for lab, r in W.items() if lab.startswith("family") and r["case"]["start"] == "D"]
    allc = [d(r["all_a_inside"]).get("8000") for r in fam]
    head = [d(r["head_on"])[max(r["head_on"], key=int)] for r in fam]
    ov = [1 - r["counts"]["head_on"] / r["a_inside"] for r in fam]
    out["family"] = dict(
        all_crossings_8000=[min(allc), max(allc)],
        head_on_at_largest_N=sorted(head),
        overtaking=[min(ov), max(ov)],
    )
    # the BCR-5 orbit to t = 2e4 (bcr_section.py, start D): the inner shell alternates, so half of the crossings have
    # A inside, and the head-on ones are the section points
    S = json.load(open(os.path.join(RES, "bcr_section", "bcr_section.json")))
    r = [x for x in S["bcr_orbit"] if x["start"] == "D"][0]
    out["bcr5_overtaking_t2e4"] = 1 - len(r["points"]) / (r["crossings"] / 2)
    return out


# ------------------------------------------------------------------ Figs. 7-8 and tip table: chaos away from the saddle
C4 = "#b5267a"  # chaos at the section's ends; orange (C2) stays chaos near the saddle, as in Fig. 3a
TIP_THR = 1e-2  # detection threshold per unit time on the short runs of the finer end grids
SURVEY_THR = 1e-3  # rate per unit time over [T/4, T] that flags a survey start (T = 20000)
FEW = 3.0  # mean crossings per return separating the two kinds of flagged survey start


def cut_band():
    """Late-block rates per unit time of selected above-threshold starts along the cuts (Fig. 6, late >= 1e-2 per
    return), excluding starts with smaller exponents at the edge of the detected layer: the band near the saddle in Figs. 8f and 8g."""
    # The clock check stores actual elapsed times for returns 2000--6000 and selects these same cut starts.
    T = json.load(open(os.path.join(RES, "bcr_section", "boundary_rates.json")))["runs"]
    r = [x["late"]["rate_mid"] for x in T if x["job"]["kind"] == "cuts"]
    return min(r), max(r)


def plot_section_components(geometry, portrait, overview):
    """Add the two admissible components, fold curves, and wedge inset."""
    parameters = overview["parameters"]
    delta = parameters["masses"][-1]

    def folds(delta, r):
        u = parameters["m"] * np.asarray(r)**(-2*parameters["w"])
        return (u * (np.sqrt(1 + r*r) - u/(2*r)),
                delta - u * (np.sqrt(1 + r*r - 2*delta/r) + u/(2*r)))

    horizon = brentq(lambda r: r * (1 + r*r) - 2*delta, 0, 2*delta, xtol=1e-16)
    # Evaluate the exterior square root on the untrapped side of its zero.
    start = np.nextafter(horizon, np.inf)

    def width(r):
        lower, upper = folds(delta, r)
        return upper - lower

    wedge_tip = brentq(width, start, 0.1)
    small_tip, small_mass = overview["ends"]["small_R"]
    large_tip, large_mass = overview["ends"]["large_R"]
    end = 0.26
    radii = np.unique(np.r_[start + (end - start) * np.linspace(0, 1, 1801)**2, wedge_tip, small_tip])
    lower, upper = folds(delta, radii)

    def draw_folds(ax):
        ax.fill_between(radii, 100*lower, 100*upper, where=lower <= upper, interpolate=True,
                        color="#f7f6f3", lw=0)
        ax.plot(radii, 100*upper, color=INK2, lw=0.7, ls="--", label="Fold curve, B turns (max mass)")
        ax.plot(radii, 100*lower, color=INK2, lw=0.7, label="Fold curve, A turns (min mass)")

    draw_folds(geometry)
    geometry.set(xlim=(0.055, end), ylim=(1.355, 2.52), xticks=np.arange(0.06, 0.261, 0.02),
                 yticks=np.arange(1.4, 2.5, 0.2), xlabel=r"$R$", ylabel=r"$100\,M_{\rm mid}$")
    horizon_style = dict(color="#645c55", lw=0.8, ls="-.", zorder=2)
    geometry.axvline(horizon, **horizon_style, label=r"Horizon radius $R_h(M_{\rm out})$")
    portrait.axvline(horizon, **horizon_style)
    geometry.legend(loc="upper right", bbox_to_anchor=(1, 0.98), borderaxespad=0.2, handlelength=2.2)
    for ax, label, r, mass, label_height in (
        (geometry, r"Small-$R$ tip", small_tip, small_mass, 1.75),
        (portrait, r"Small-$R$ tip", small_tip, small_mass, 1.81),
        (portrait, r"Large-$R$ tip", large_tip, large_mass, 1.69),
    ):
        ax.annotate(label, xy=(r, 100*mass), xytext=(r, label_height), fontsize=6.5, ha="center",
                    va="bottom", arrowprops=dict(arrowstyle="-", lw=0.55, color=INK2, shrinkB=1.5))
    geometry.text(0.103, 1.642, "No admissible crossing", fontsize=7, ha="center", va="center")
    label_r = 0.232
    geometry.text(label_r, 100*np.mean(folds(delta, label_r)), "Teardrop (panel b)",
                  fontsize=7, ha="center", va="center")

    # The inset shares the vertical coordinate of the box and magnifies only the radial axis.
    left, right, bottom, top = 0.05905, 0.06322, 1.95, 2.515
    inset_left = 0.101
    inset = geometry.inset_axes([inset_left, bottom, 15*(right-left), top-bottom], transform=geometry.transData)
    draw_folds(inset)
    inset.axvline(horizon, **horizon_style)
    inset.set(xlim=(left, right), ylim=(bottom, top), xticks=[0.060, 0.061, 0.062], yticks=[])
    inset.tick_params(labelsize=6.2, length=2, pad=1.8)
    inset.text(0.97, 0.92, "Near-horizon wedge", transform=inset.transAxes, ha="right", va="top", fontsize=6.5)
    inset.text(0.97, 0.73, "(all sampled orbits collapse)", transform=inset.transAxes,
               ha="right", va="top", fontsize=6)
    guide = dict(color="#90908b", lw=0.45)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set(color=guide["color"], linewidth=guide["lw"])
    geometry.add_patch(plt.Rectangle((left, bottom), right-left, top-bottom, fill=False,
                                     edgecolor=guide["color"], linewidth=guide["lw"], zorder=4))
    mid = (bottom + top) / 2
    geometry.plot([right, inset_left], [mid, mid], **guide)
    geometry.text((right + inset_left)/2, mid + 0.025, r"$15\times$ in $R$", ha="center", va="bottom", fontsize=6.5)


def fig_bcr_overview():
    """Fig. 7: (a) the section's two components; (b) orbits in the teardrop."""
    d = os.path.join(RES, "bcr_section")
    O = json.load(open(os.path.join(d, "section_overview.json")))
    Sx = json.load(open(os.path.join(d, "bcr_section.json")))
    T = json.load(open(os.path.join(d, "layer_tangent_example.json")))["runs"]
    with open(os.path.join(ROOT, "addendum", "results", "regular_background.json"), "rb") as handle:
        background_raw = handle.read()
    background = json.loads(background_raw)
    confirmation = json.load(open(os.path.join(ROOT, "addendum", "results", "outer_background_confirmation.json")))
    assert confirmation["background_sha256"] == hashlib.sha256(background_raw).hexdigest(), "outer confirmation is stale"
    confirmed = {r["index"]: r for r in confirmation["rows"] if r["classification"] == "confirmed chaotic"}
    parameters = background["parameters"]
    inner = [r for r in background["runs"] if r["source"] == "inner"]
    outer = [r for r in background["runs"] if r["source"] == "outer" and r["kind"] == "regular"]
    outer_chaotic = [r for r in background["runs"] if r["source"] == "outer" and r["index"] in confirmed]
    assert len(outer_chaotic) == len(confirmed)
    assert all(r["x0"] == confirmed[r["index"]]["x0"] for r in outer_chaotic)
    compatible = (parameters["delta"] == O["parameters"]["masses"][-1]
                  and parameters["m"] == O["parameters"]["m"]
                  and parameters["w"] == O["parameters"]["w"]
                  and len(inner) == len(Sx["background"])
                  and all(np.allclose(r["x0"], b["x0"], rtol=0, atol=1e-8)
                          for r, b in zip(inner, Sx["background"])))
    if compatible:
        assert all(r["kind"] == "regular" and abs(r["rate_per_time"]) < parameters["threshold"] for r in inner)
    else:
        print("Fig. 7: skipping the added regular background: its parameters or inner starts differ "
              "from the supplied section results.", file=sys.stderr)
        inner, outer, outer_chaotic = [], [], []
    E = np.array(O["edges"])
    fig = plt.figure(figsize=(DW, 5.28))
    geometry = fig.add_axes([0.100, 0.672, 0.875, 0.246])
    ax = fig.add_axes([0.100, 0.088, 0.875, 0.425], aspect="equal")
    ax.fill_between(E[:, 0], 100 * E[:, 1], 100 * E[:, 2], color="#f7f6f3", lw=0)
    ax.plot(E[:, 0], 100 * E[:, 1], color=INK2, lw=0.7)  # lower edge: A at a turning point
    ax.plot(E[:, 0], 100 * E[:, 2], color=INK2, lw=0.7, ls="--")  # upper edge: B at a turning point
    allp = []
    for b in Sx["background"]:
        p = np.array(b["points"])
        if len(p):
            ax.plot(p[:, 0], 100 * p[:, 1], color=MUTED, **DOT)
            allp.append(p)
    for run in outer:
        p = np.asarray(run["points"])
        ax.plot(p[:, 0], 100 * p[:, 1], color=MUTED, **DOT)
    for run in outer_chaotic:
        p = np.asarray(run["points"])
        ax.plot(p[:, 0], 100 * p[:, 1], color=C3, **DOT)
    p = np.array(Sx["bcr_orbit"][0]["points"])
    allp.append(p)
    ax.plot(p[:, 0], 100 * p[:, 1], color=C1, **DOT)
    chaotic = [r for r in T if r["case"]["direction"] != "example" and late_block(r) > THR]
    Pch = np.vstack([np.array(r["points"]) for r in chaotic])
    ax.plot(Pch[:, 0], 100 * Pch[:, 1], color=C2, zorder=2, **DOT)
    tip = O["orbits"][0]
    q = np.array(tip["headon"])
    ax.plot(q[:, 0], 100 * q[:, 1], **{**DOT, "ms": 0.9}, color=C4)
    for fp in Sx["fixed_points"]:
        if fp["kind"] == "hyperbolic":
            ax.plot(fp["x"][0], 100 * fp["x"][1], "x", color=INK, ms=3.5, mew=0.8)
        else:
            ax.plot(fp["x"][0], 100 * fp["x"][1], "o", color=INK, ms=2.2, mew=0)
    small_tip = json.load(open(os.path.join(ROOT, "addendum", "results", "tip_fixed_point.json")))
    params = small_tip["parameters"]
    if (params["delta"] == O["parameters"]["masses"][-1] and params["m"] == O["parameters"]["m"]
            and params["w"] == O["parameters"]["w"]):
        R, mass = small_tip["x"]
        ax.plot(R, 100 * mass, "o", ms=3.2, color=INK, mec="white", mew=0.55, zorder=12)
    else:
        print("Fig. 7: skipping the small-tip elliptic point: its shell parameters differ from the "
              "section overview.", file=sys.stderr)
    # range of Fig. 2a (data extent plus matplotlib's default 5% margins)
    A = np.vstack(allp)
    x0, x1, y0, y1 = A[:, 0].min(), A[:, 0].max(), 100 * A[:, 1].min(), 100 * A[:, 1].max()
    mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    ax.add_patch(
        plt.Rectangle((x0 - mx, y0 - my), x1 - x0 + 2 * mx, y1 - y0 + 2 * my, fill=False, ls=":", lw=0.7, ec=INK2)
    )
    ax.text(x1 + mx, y1 + my + 0.02, "Fig. 2a", fontsize=6.5, color=INK2, ha="right", va="bottom")
    ax.set_xlabel(r"$R$")
    ax.set_ylabel(r"$100\,M_{\rm mid}$")
    ax.set_xlim(0, 2.55)
    ax.set_xticks([0.06, 0.5, 1, 1.5, 2, 2.5], labels=["0.06", "0.5", "1.0", "1.5", "2.0", "2.5"])
    ax.set_ylim(1.05, 1.98)
    for text, col, offset, alignment in (
        ("upper fold curve: B turning", 2, 5, "bottom"),
        ("lower fold curve: A turning", 1, -5, "top"),
    ):
        Rl = 1.85
        y = lambda R: 100 * np.interp(R, E[:, 0], E[:, col])
        p0, p1 = ax.transData.transform((Rl - 0.1, y(Rl - 0.1))), ax.transData.transform((Rl + 0.1, y(Rl + 0.1)))
        ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax.annotate(
            text,
            xy=(Rl, y(Rl)),
            xytext=(0, offset),
            textcoords="offset points",
            fontsize=6.5,
            color=INK2,
            rotation=ang,
            rotation_mode="anchor",
            ha="center",
            va=alignment,
        )
    plot_section_components(geometry, ax, O)
    # Show the radial ranges of the displayed chaotic tip orbit, without
    # assigning sharp boundaries to the surrounding mixed regular/chaotic regions.
    for points in (q[q[:, 0] < O["near_end_cuts"][0]], q[q[:, 0] > O["near_end_cuts"][1]]):
        lo, hi = points[:, 0].min(), points[:, 0].max()
        lower_lo, lower_hi = 100*np.interp([lo, hi], E[:, 0], E[:, 1])
        ax.plot([lo, lo, hi, hi], [lower_lo - 0.02, 1.28, 1.28, lower_hi - 0.02],
                color=C4, lw=0.8)
        ax.plot([(lo + hi)/2]*2, [1.28, 1.245], color=C4, lw=0.8)
        ax.text((lo + hi)/2, 1.24, "strong chaos\nregion", color=C4, fontsize=6.5,
                ha="center", va="top")
    panel(geometry, "a")
    panel(ax, "b")
    save(fig, "fig7.pdf")
    orbits = [{k: v for k, v in o.items() if k != "headon"} | dict(headon=len(o["headon"])) for o in O["orbits"]]
    numbers = dict(
        ends=O["ends"],
        near_end_cuts=O["near_end_cuts"],
        orbits=orbits,
        near_saddle_chaotic=len(chaotic),
        fig1a_box=[x0 - mx, x1 + mx, y0 - my, y1 + my],
        regular_background=dict(
            inner=len(inner), outer=len(outer),
            outer_confirmed_chaotic=len(outer_chaotic),
            outer_tested=sum(r["source"] == "outer" for r in background["runs"]),
            time=parameters["T"], threshold=parameters["threshold"],
            max_abs_inner_rate=max(abs(r["rate_per_time"]) for r in inner),
            outer_rate_range=[min(r["rate_per_time"] for r in outer), max(r["rate_per_time"] for r in outer)],
        ) if compatible else None,
    )
    return numbers


def tip_data():
    """Read geometry by delta, base-grid screening results, and confirmation checks from TIPS."""
    G = json.load(open(os.path.join(TIPS, "geometry.json")))
    S = json.load(open(os.path.join(TIPS, "screen.json")))
    C = json.load(open(os.path.join(TIPS, "checks.json")))
    return {e["delta"]: e for e in G["energies"]}, S["base"], C


def tip_late_average(run):
    """Rate over late blocks 2--4, weighted by their actual middle-region elapsed times."""
    rates, windows = run["blocks"][1:4], run["block_t"][1:4]
    durations = [b - a for a, b in windows]
    if (not run["complete"] or len(rates) != 3 or len(durations) != 3
            or any(dt <= 0 for dt in durations) or not np.all(np.isfinite(rates))):
        raise ValueError("late average requires three complete finite blocks with positive durations")
    return sum(rate * dt for rate, dt in zip(rates, durations)) / sum(durations)


def fig_bcr_survey():
    """Fig. 8: survey of the head-on section across the type (ii) family, and the rates near the section's ends."""
    d = os.path.join(RES, "bcr_section")
    Sv = json.load(open(os.path.join(d, "survey.json")))
    En = json.load(open(os.path.join(d, "survey_ends.json")))
    saddles = {s["delta"]: s["saddle"] for s in json.load(open(os.path.join(d, "layer_delta.json")))["summary"]}
    Tg, Ts, Tc = tip_data()
    band = cut_band()
    fig = plt.figure(figsize=(DW, 6.2))
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.05], hspace=0.65, wspace=0.9, top=0.90)
    axes = [fig.add_subplot(gs[i // 3, 2 * (i % 3) : 2 * (i % 3) + 2]) for i in range(5)]
    sub = gs[2, :].subgridspec(1, 2, wspace=0.24)
    axes += [fig.add_subplot(sub[0, 0])]
    axes += [fig.add_subplot(sub[0, 1], sharey=axes[5])]
    out = dict(T=Sv["T"], threshold=SURVEY_THR, few_crossings=FEW, near_saddle_band=list(band), survey={}, ends={})
    for k, (ax, g) in enumerate(zip(axes[:5], Sv["grids"])):
        dl = g["delta"]
        runs = g["runs"]
        R = np.array([r["x0"][0] for r in runs])
        m = np.array([3 * r["x0"][1] / dl for r in runs])
        lam = np.array([r.get("rate_per_time", np.nan) for r in runs])
        cpr = np.array([r["crossings_per_return_mean"] or 0 for r in runs])
        coll = np.array([r.get("event_status") == "horizon_approach" for r in runs])
        stop = np.array([r["status"] != "ok" for r in runs]) & ~coll  # stopped but not collapsing (none expected)
        below = ~coll & ~stop & ~(lam > SURVEY_THR)
        few = ~coll & (lam > SURVEY_THR) & (cpr <= FEW)
        many = ~coll & (lam > SURVEY_THR) & (cpr > FEW)
        ax.plot(R[below], m[below], "o", ms=1.1, mew=0, color=MUTED, rasterized=True)
        ax.plot(R[coll], m[coll], marker=(6, 2, 0), ls="none", ms=2.4, mew=0.45, color=INK2, rasterized=True)
        ax.plot(R[stop], m[stop], "s", ms=2.0, mew=0, color=INK)
        ax.plot(R[few], m[few], "o", ms=3.0, mew=0.35, mec="white", color=C2, zorder=4)
        ax.plot(R[many], m[many], "^", ms=3.5, mew=0.35, mec="white", color=C4, zorder=4)
        # Physical fold curves and base-grid starts, including the narrow tips.
        ge = Tg[dl]
        o = ge["outline"]
        ax.plot(o["R"] + o["R"][::-1], [3 * x / dl for x in o["M_lo"] + o["M_hi"][::-1]], "-", lw=0.4, color=INK2)
        tr = np.array([[x["R"], 3 * x["md"]] for x in ge["sample"]])
        ax.plot(tr[:, 0], tr[:, 1], "o", ms=0.9, mew=0, color=C1, rasterized=True, zorder=3)
        s = saddles[dl]
        ax.plot([s[0]], [3 * s[1] / dl], "x", ms=3.5, mew=0.8, color=INK, zorder=5)
        ax.set_xlim(0.1, 2.45)
        ax.set_ylim(1.08, 1.95)
        ax.set_title(rf"$\delta = {dl:g}$", pad=2)
        ax.set_xlabel("crossing radius $R$", labelpad=1)
        if k in (0, 3):
            ax.set_ylabel(r"$3M_{\rm mid}/\delta$")
        panel(ax, "abcde"[k])
        dist = np.hypot(R[few] - s[0], m[few] - 3 * s[1] / dl)
        tcol = np.array([r.get("event_t_end", np.nan) for r in runs])[coll]
        out["survey"][f"{dl:g}"] = dict(
            starts=len(runs),
            spacing_R=(g["box"][1] - g["box"][0]) / g["nr"],
            flagged_few=int(few.sum()),
            flagged_many=int(many.sum()),
            flagged_few_max_distance_from_saddle=float(dist.max()) if len(dist) else None,
            flagged_many_rates=sorted(lam[many].tolist()),
            collapse=int(coll.sum()),
            collapse_fraction=float(coll.mean()),
            collapse_time_max=float(tcol.max()) if len(tcol) else None,
            stopped_other=int(stop.sum()),
        )
    # key to the markers of panels a-e, above the top row
    from matplotlib.lines import Line2D

    key = [
        Line2D([], [], marker="o", ls="none", ms=2.2, mew=0, color=MUTED, label=r"rate $\leq 10^{-3}$"),
        Line2D([], [], marker="o", ls="none", ms=3.0, mew=0, color=C2, label=r"$> 10^{-3}$, $\leq 3$ crossings/return"),
        Line2D([], [], marker="^", ls="none", ms=3.5, mew=0, color=C4, label=r"$> 10^{-3}$, $> 3$ crossings/return"),
        Line2D([], [], marker=(6, 2, 0), ls="none", ms=4.5, mew=0.7, color=INK2, label="collapse"),
        Line2D([], [], marker="x", ls="none", ms=3.5, mew=0.8, color=INK, label="saddle"),
        Line2D([], [], marker="o", ls="none", ms=2.2, mew=0, color=C1, label="tip-grid point"),
        Line2D([], [], marker="o", ls="none", ms=2.6, mfc="none", mew=0.6, color=MUTED, label="(f, g) tip-grid maximum, 2000"),
        Line2D(
            [], [], ls="-", lw=1.4, color=C4,
            label="(f, g) all four time blocks, both settings",
        ),
        Line2D([], [], marker="o", ls="none", ms=2.8, mfc=C4, mec="white", mew=0.4, color=C4,
               label="(f, g) average over time blocks 2-4, default setting"),
    ]
    fig.legend(
        handles=key[:6],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        fontsize=7,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.2,
    )
    rate_key = fig.add_subplot(gs[1, 4:6])
    rate_key.axis("off")
    key[6].set_label("Tip-grid maximum\n2000 time units (f, g)")
    key[7].set_label("All four time blocks\nboth settings (f, g)")
    key[8].set_label("Average over time blocks 2–4\ndefault setting (f, g)")
    rate_key.legend(handles=key[6:], loc="center", fontsize=7.5, handlelength=2,
                    labelspacing=1.0)
    # Panels f-g: base-grid short-run maxima (hollow) and selected starts' ranges
    # over all four blocks at both settings (bars); filled markers give the
    # time-weighted average of blocks 2-4 at the default setting.
    sel = {(r["delta"], r["end"]): r for r in Tc["rows"] if not r["control"]}
    out["tips"] = {}
    for k, (end, mk) in enumerate((("small", "o"), ("large", "o"))):
        ax = axes[5 + k]
        ds, mx = [], []
        for dl in sorted(Tg):
            rates = [r["short"].get("rate_per_time") for r in Ts if r["start"]["delta"] == dl and r["start"]["end"] == end]
            fin = [x for x in rates if x is not None and np.isfinite(x)]
            maximum = max(fin) if fin else None
            if maximum is not None:
                ds.append(dl)
                mx.append(maximum)
            cell = [c for c in Tc["cells"] if c["delta"] == dl and c["end"] == end and c["sampling"] == "base"][0]
            row = sel.get((dl, end))
            out["tips"][f"{end}|{dl:g}"] = dict(
                starts=len(rates),
                finite=len(fin),
                above_1e2=sum(x > TIP_THR for x in fin),
                max=maximum,
                base_tested=cell["tested"],
                selected=row["id"] if row else None,
                selected_sampling=row["sampling"] if row else None,
                selected_d=row["start"]["d"] if row else None,
            )
            if row:
                out["tips"][f"{end}|{dl:g}"]["late_average_rate"] = {
                    st: tip_late_average(row["tangent"][st]) for st in ("default", "tight")
                }
                b = [x for st in ("default", "tight") for x in row["tangent"][st]["blocks"]]
                x = dl + 0.00035
                ax.plot([x, x], [min(b), max(b)], "-", lw=1.4, color=C4, solid_capstyle="butt")
                average = out["tips"][f"{end}|{dl:g}"]["late_average_rate"]["default"]
                ax.plot([x], [average], mk, ms=2.8, mfc=C4, mec="white", mew=0.4, color=C4)
        ax.plot(ds, mx, mk, ms=2.6, mfc="none", mew=0.6, color=MUTED, ls="none")
        ax.axhline(TIP_THR, ls=":", lw=0.7, color=MUTED)
        ax.axhspan(*band, color=C2, alpha=0.15, lw=0)
        ax.set_yscale("log")
        ax.set_xlim(0.003, 0.040)
        ax.set_xticks([0.01, 0.02, 0.03])
        ax.set_xticklabels(["0.01", "0.02", "0.03"])
        ax.set_ylim(1e-3, 1.5)
        ax.text(0.5, 0.97, f"{end}-$R$ tip", transform=ax.transAxes, fontsize=8, ha="center", va="top")
        ax.set_xlabel(r"$\delta$", labelpad=1)
        ax.set_ylabel(r"rate per unit $t$", labelpad=1)
        if k == 0:
            ax.text(0.039, np.sqrt(band[0] * band[1]), "saddle layer", fontsize=7, color=C2, va="center", ha="right")
            panel(ax, "f")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            panel(ax, "g")
    for end in ("small", "large"):
        for region in (f"{end} R",):
            for e in En["grids"]:
                if e["region"] == region:
                    rates = [r.get("rate_per_time", 0.0) for r in e["runs"]]
                    out["ends"][f"{region}|{e['delta']:g}"] = dict(
                        starts=len(rates),
                        above_1e2=sum(x > TIP_THR for x in rates),
                        above_3e3=sum(x > 3e-3 for x in rates),
                        max=max(rates),
                    )
    save(fig, "fig8.pdf")
    C = json.load(open(os.path.join(d, "collapse_delay.json")))
    out["collapse_delay"] = dict(C["summary"], r0=C["r0"], r1=C["r1"], md=C["md"], tmax=C["tmax"])
    return out


def table_edge():
    """tip table: the confirmed tip-grid start at each delta and tip, and two controls (addendum/tip_sampling.py)."""
    _, _, C = tip_data()
    f3 = lambda x: f"{x:.3f}"
    lines, vals = {False: [], True: []}, {}
    rows = sorted(C["rows"], key=lambda r: (r["control"], r["delta"], r["end"] != "small", r["id"]))
    for row in rows:
        dl, ctl = row["delta"], row["control"]
        blk = {s: [x for x in row["tangent"][s]["blocks"] if x is not None] for s in ("default", "tight")}
        cr = row["crossings"]
        if ctl:  # blocks 2-4, after the initial transient
            rate = {
                s: r"$|\cdot| \le " + f"{max(abs(x) for x in b[1:]) * 1e4:.1f}" + r"\times10^{-4}$"
                for s, b in blk.items()
            }
            # Three decimals retain the exact control coordinates.
            start = rf"\multicolumn{{3}}{{l}}{{({row['R']:.3f}, {3 * row['md']:.3f})}}"
            name = "control"
        else:
            rate = {s: f"{f3(min(b))}--{f3(max(b))}" for s, b in blk.items()}
            st = row["start"]
            d3 = f"{st['d']:.{2 - int(np.floor(np.log10(st['d'])))}f}"  # three significant figures
            start = f"{st['i']} & {st['q']:g} & {d3}"
            name = f"{row['end']} $R$"
        hr = cr["headon_R"]
        lines[ctl].append(
            f"{dl:.3f} & {name} & {start} & {hr[0]:.2f}--{hr[1]:.2f} & "
            f"{100 * cr['overtaking_share']:.0f}\\% & {rate['default']} & {rate['tight']} \\\\"
        )
        vals[row["id"]] = dict(
            overtaking=cr["overtaking_share"],
            default=[min(blk["default"]), max(blk["default"])],
            tight=[min(blk["tight"]), max(blk["tight"])],
            late_min=min(x for s in ("default", "tight") for x in row["tangent"][s]["blocks"][1:]),
            headon_R=hr,
            headon_near_ends=[cr[k] for k in ("near_small_end", "middle", "near_large_end")],
            end_switches=cr["end_switches"],
            crossings_per_return=row["tangent"]["default"]["crossings_per_return"],
            status=[row["tangent"]["default"]["status"], row["tangent"]["tight"]["status"], cr["status"]],
        )
    tips = [v for k, v in vals.items() if "control" not in k]
    vals["tips"] = dict(
        n=len(tips),
        overtaking=[min(v["overtaking"] for v in tips), max(v["overtaking"] for v in tips)],
        blocks=[
            min(min(v["default"][0], v["tight"][0]) for v in tips),
            max(max(v["default"][1], v["tight"][1]) for v in tips),
        ],
        late_min=min(v["late_min"] for v in tips),
        end_switches=[min(v["end_switches"] for v in tips), max(v["end_switches"] for v in tips)],
        crossings_per_return=[
            min(v["crossings_per_return"] for v in tips),
            max(v["crossings_per_return"] for v in tips),
        ],
    )
    tex = (
        r"""\begin{table}[!hbp]
\centering\small
\caption{Confirmed chaotic starts near the section's tips, and two controls.}
\label{tab:edge}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lllllllcc}
\toprule
 & & & & & & & \multicolumn{2}{c}{rate} \\
\cmidrule(lr){8-9}
$\delta$ & tip & $i$ & $q$ & $d$ & head-on $R$ & overtaking & default & tighter \\
\midrule
"""
        + "\n".join(lines[False] + [r"\midrule"] + lines[True])
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    open(os.path.join(OUT, "table_edge.tex"), "w").write(tex)
    print("wrote table_edge.tex")
    return vals


# ------------------------------------------------------------------ Archived collapse comparison plot (outside the manuscript)
# (collapse threshold, crossing ladder, and critical scaling)
def fig_bcr():
    V = json.load(open(os.path.join(RES, "paper", "bcr_validation.json")))
    Cc = json.load(open(os.path.join(RES, "paper", "bcr_critical.json")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(DW, 2.2))
    thr = 0.5 * sum(V["threshold"])
    a.axvspan(0.030, thr, color=GRID, lw=0)
    a.text(
        0.0322,
        6.5,
        r"no collapse by boundary time $10^3$",
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.5,
        color=INK2,
    )
    col = [s for s in V["scan"] if s["status"] == "horizon_approach"]
    a.plot([s["delta"] for s in col], [s["crossings"] for s in col], "o", ms=2.0, color=C1)
    a.axvline(0.0370, color=INK2, lw=0.8, ls=(0, (3, 2)))
    a.text(0.0352, 6.5, "BCR: 0.0370", rotation=90, ha="center", va="center", fontsize=6.5, color=INK2)
    a.set_xlim(0.030, 0.090)
    a.set_ylim(-0.8, 14)
    a.set_yticks([0, 1, 3, 5, 7, 9, 11, 13])
    a.set_xlabel(r"$\delta$ (BCR-T2 data)")
    a.set_ylabel("crossings before collapse")
    panel(a, "a")
    eps = np.array(Cc["eps"])
    R = Cc["runs"]
    sel = [(e, r["M_BH"]) for e, r in zip(eps, R) if r.get("crossings") == 3 and r.get("trapped_rank") == 0]
    e = np.array([q[0] for q in sel])
    M = np.array([q[1] for q in sel])
    f = lambda x, M0, A, g: M0 + A * x**g
    s3 = e <= 3e-6
    p, cv = curve_fit(f, e[s3], M[s3], p0=[M.min() - 1e-6, 1.0, 0.9], maxfev=50000)
    b.loglog(e, M - p[0], "o", ms=2.6, color=C1, label="3 crossings; cutoff on inner shell")
    xx = np.geomspace(e.min(), 3e-6, 50)
    b.loglog(
        xx,
        p[1] * xx ** p[2],
        color=INK2,
        lw=0.9,
        label=rf"fit, $\gamma = {p[2]:.2f}$ ($\varepsilon \leq 3\times10^{{-6}}$)",
    )
    b.set_xlabel(r"$\varepsilon = \delta_3^* - \delta$")
    b.set_ylabel(r"$M_{\rm BH} - M_c$")
    b.legend(loc="upper left")
    panel(b, "b")
    save(fig, "bcr_collapse_validation.pdf")
    return dict(gamma=p[2], gamma_err=float(np.sqrt(cv[2, 2])), delta3=Cc["delta3_star"], thr=thr)


if __name__ == "__main__":
    nums = {}
    for f in (
        fig_crossings,
        fig_bcr_lyapunov,
        fig_bcr_section,
        fig_bcr_delta,
        fig_bcr_layer,
        fig_bcr_layer_delta,
        fig_bcr_overview,
        fig_bcr_survey,
        fig_bcr,
        table_edge,
        table_convergence,
        table_refinement,
        wba_numbers,
        domain_clock_numbers,
        ends_followup_numbers,
        chart_check_numbers,
        family_long_numbers,
    ):
        nums[f.__name__] = f()
    # the numbers quoted in the text, for checking against it
    json.dump(nums, open(os.path.join(OUT, "figure_numbers.json"), "w"), indent=1, default=float)
