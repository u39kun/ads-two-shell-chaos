"""Generate Table I from make_figures_bcr.py and the archived tip-confirmation block rates.

usage (from the repository root): python addendum/make_table_criteria.py figs/figure_numbers.json figs/table_criteria.tex
                    --checks addendum/results/tip_sampling/checks.json
"""

import argparse
import json
from pathlib import Path


def scientific(value):
    """Two significant figures, without trailing zeros in the mantissa."""
    mantissa, exponent = f"{value:.1e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    power = rf"10^{{{int(exponent)}}}"
    return power if mantissa == "1" else rf"{mantissa}\times{power}"


def late_blocks(checks):
    """Blocks 2-4 at both settings: least confirmed rate and largest control magnitude."""
    chaotic, control = [], []
    for row in checks["rows"]:
        late = [b for s in ("default", "tight") for b in row["tangent"][s]["blocks"][1:]]
        (control if row["control"] else chaotic).extend(late)
    return min(chaotic), max(abs(b) for b in control)


def table_criteria(numbers, checks):
    growth = numbers["ends_followup_numbers"]["linear_growth"]
    radial_threshold = scientific(numbers["fig_bcr_layer"]["threshold"])
    survey_threshold = scientific(numbers["fig_bcr_survey"]["threshold"])
    chaotic_min, control_max = (scientific(x) for x in late_blocks(checks))
    radial_growth = scientific(growth["per_return_2000_6000"])
    block_growth = growth["blocks_2_to_4"]
    block_range = rf"$({min(block_growth) * 1e4:.1f}$--${max(block_growth) * 1e4:.1f})\times10^{{-4}}$"

    # The regular-like and tip-grid thresholds are analysis choices, not measured values.
    regular_threshold, end_threshold = 1e-3, 1e-2
    rows = [
        (
            r"Cuts through the saddle, chaos test (Secs.~\ref{sec:layer},~\ref{sec:layerdelta})",
            "exponent per return, returns 2000--6000",
            rf"$> {radial_threshold}$",
            rf"${radial_growth}$",
        ),
        (
            r"Radial cuts, regular-like (Sec.~\ref{sec:layerdelta})",
            "exponent per return, returns 2000--6000",
            rf"$|\lambda| < {scientific(regular_threshold)}$",
            rf"${radial_growth}$",
        ),
        (
            r"Survey, flagged (Sec.~\ref{sec:survey})",
            r"rate per unit time, $[5000, 2\times10^4]$",
            rf"$> {survey_threshold}$",
            rf"${scientific(growth['survey_T4_T'])}$",
        ),
        (
            r"Tip grids, screening (Sec.~\ref{sec:survey})",
            r"rate per unit time, $[500, 2000]$",
            rf"$> {scientific(end_threshold)}$",
            rf"${scientific(growth['ends_T4_T'])}$",
        ),
        (
            r"Confirmation of ranked tip-grid orbits (Sec.~\ref{sec:survey})",
            "rate per unit time, time blocks 2--4 of four nominal 5000-unit time blocks, default and tighter settings",
            rf"$> {survey_threshold}$ in every time block at both settings",
            block_range,
        ),
    ]
    return (
        r"""\begin{table}[!tbp]
\centering\small
\caption{Orbit-classification criteria using the variational tangent and Euclidean norm in
$(R,3\Mmid/\delta)$; times are middle-region Schwarzschild times.
Windows and linear-growth references use nominal endpoints; measured rates use actual elapsed times between
bounding returns. Linear growth: norm proportional to returns or time.
On the radial cuts of Sec.~\ref{sec:layerdelta}, exponents $10^{-3}$--$10^{-2}$ per return receive longer follow-up.
The regular-like test requires small absolute growth; the chaos test requires large positive growth,
leaving a range for further assessment. Finite-time contraction alone does not establish regularity.
Confirmation compares persistent growth at relative tolerance $10^{-12}$ and maximum step 0.02 (default)
with $10^{-13}$ and 0.005 (tighter); it does not require convergence of rates in individual time blocks.
"""
        + rf"In time blocks 2--4 at both settings, confirmed orbits have rates $\ge {chaotic_min}$, "
        + rf"and controls have magnitudes $\le {control_max}$."
        + r"""}
\label{tab:criteria}
\begin{tabular}{>{\raggedright}p{0.22\textwidth}>{\raggedright}p{0.27\textwidth}>{\raggedright}p{0.24\textwidth}>{\raggedright\arraybackslash}p{0.13\textwidth}}
\toprule
Use & Quantity and window & Criterion & Linear growth \\
\midrule
"""
        + "\n".join(" & ".join(row) + r" \\" for row in rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=Path, help="figure_numbers.json from make_figures_bcr.py")
    parser.add_argument("output", type=Path, help="output LaTeX table")
    parser.add_argument(
        "--checks",
        type=Path,
        required=True,
        help="checks.json from addendum/tip_sampling.py confirm (archived block rates)",
    )
    args = parser.parse_args()
    numbers = json.loads(args.numbers.read_text())
    checks = json.loads(args.checks.read_text())
    table = table_criteria(numbers, checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
