"""Addendum: Figure 10, changes in crossing counts before collapse along BCR's type (ii) series.

Reads the saved series of collapse_counts.py (no integration). The archived count (Brito, Cardoso & Rocha,
PRD 94, 024003) and the count with the copied-sign rule are equal at every archived energy (checked here).
Plot the corrected count minus the archived count, including zero differences. Each horizontal segment spans
a run of consecutive archived energies with the same difference. Labels in the zoom identify the count changes.
Signed runs that reach the time limit have no count before collapse: their energies are shaded. The zoom labels
the change from their archived count to no collapse; the caption states the time limit.
The long runs saved in the same file are joined by archive row to verify survival.
Two shallow stacked panels: (a) the whole series, with the range of (b) outlined;
(b) the low-energy end, where the two rules differ. Sized for a single manuscript column.

Prints the numbers of rows in each group.
usage (from the repository root): python addendum/make_fig_counts.py [IN.json] OUT.pdf"""

import json, logging, sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# embedding the Computer Modern fonts makes fontTools warn about their header timestamps; harmless
logging.getLogger("fontTools").setLevel(logging.ERROR)

# style of make_figures_bcr.py (not imported: it creates its output folder on import)
C1, C2 = "#2a78d6", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9893"
SW = 3.4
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
        "savefig.dpi": 600,
    }
)
DIFFERENCE = dict(color=C1, lw=1.2, solid_capstyle="butt")
ZOOM = (0.03694, 0.03752, -0.3, 2.5)


def runs(delta, count):
    """Maximal runs of consecutive archived energies with equal count: (first delta, last delta, count, rows)."""
    out, start = [], 0
    for k in range(1, len(delta) + 1):
        if k == len(delta) or count[k] != count[start] or delta[k] - delta[k - 1] > 1.5e-5:
            out.append((delta[start], delta[k - 1], count[start], k - start))
            start = k
    return out


def staircase(ax, delta, count, half):
    for lo, hi, n, rows in runs(delta, count):
        style = {**DIFFERENCE, "color": MUTED if n == 0 else C1}
        ax.plot([lo - half, hi + half], [n, n], **style)


def panel(ax, s):
    ax.text(0.01, 0.97, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)


def main():
    here = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 2 else here / "results" / "collapse_counts.json"
    out = sys.argv[-1]
    d = json.loads(src.read_text())
    rows = d["series"]
    long_runs = {r["line"]: r for r in d["survivors_t1e5"]}
    alive = []
    for r in rows:
        if r["signed"]["status"] == "time_limit":
            rec = long_runs[r["line"]]  # every row alive at the series time limit has a long run
            assert rec["status"] == "time_limit", "a long run met the cutoff: it needs its own marker"
            alive.append((r["delta"], rec["t_end"]))
    reached = {t for _, t in alive}
    assert len(reached) == 1
    exponent = len(f"{int(reached.pop())}") - 1
    assert all(r["copied"]["status"] == "horizon_approach" for r in rows)
    met = [r for r in rows if r["signed"]["status"] == "horizon_approach"]

    assert all(r["copied"]["crossings"] == r["bcr"] for r in rows)
    assert len(met) + len(alive) == len(rows)
    delta = [r["delta"] for r in met]
    difference = [r["signed"]["crossings"] - r["bcr"] for r in met]
    half = 0.5 * min(b["delta"] - a["delta"] for a, b in zip(rows, rows[1:]))
    fig, (a, b) = plt.subplots(2, 1, figsize=(SW, 2.6), gridspec_kw=dict(height_ratios=[1, 0.65]))
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.14, top=0.96, hspace=0.55)
    for ax in (a, b):
        staircase(ax, delta, difference, half)
        ax.set_ylim(-0.5, 3.0)
        ax.set_yticks([0, 2], labels=["0", "+2"])
    b.set_xlabel(r"$\delta$")
    a.set_xlim(0.0355, 0.0660)
    a.set_xticks([0.04, 0.05, 0.06])
    fig.text(0.01, 0.52, r"$\Delta N = N_{\mathrm{corrected}} - N_{\mathrm{BCR}}$",
             rotation=90, va="center", ha="left", fontsize=8)
    x0, x1, y0, y1 = ZOOM
    a.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=INK2, lw=0.6)
    a.annotate("(b)", (x1, y1), xytext=(3, 0), textcoords="offset points", fontsize=7, color=INK2, va="top")
    b.set_xlim(x0, x1)
    b.set_xticks([0.0370, 0.0372, 0.0374])
    bands = {}
    for r, change in zip(met, difference):
        if change:
            bands.setdefault((r["bcr"], r["signed"]["crossings"]), []).append(r["delta"])
    for (old, new), energies in bands.items():
        b.annotate(rf"${old}\to {new}$", ((min(energies) + max(energies)) / 2, new - old),
                   xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK)
    lo, hi = alive[0][0] - half, alive[-1][0] + half
    for ax in (a, b):
        ax.axvspan(lo, hi, color=C1, alpha=0.12, lw=0)
    archived_survivor_counts = {r["bcr"] for r in rows if r["signed"]["status"] == "time_limit"}
    assert len(archived_survivor_counts) == 1
    archived_count = archived_survivor_counts.pop()
    b.text((lo + hi) / 2, 1.0, rf"${archived_count}\to$" + "\nNo collapse",
           ha="center", va="center", fontsize=6.5, linespacing=1.25, color=INK)
    panel(a, "a")
    panel(b, "b")
    fig.savefig(out, metadata={"CreationDate": None})  # no timestamp: reruns give identical files
    s = d["summary"]
    print(f"rows {len(rows)}; copied count equals archive in {s['copied_matches_archive']}; corrected differs in "
          f"{s['signed_differs_from_copied']}: {len(alive)} without collapse by t = 1e{exponent}, changed counts "
          f"{s['changed_counts']}; last changed delta {s['last_changed_delta']:.6f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
