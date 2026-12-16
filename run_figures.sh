#!/usr/bin/env bash
# Figures 1-10, Tables I-II and archived tip and convergence tables, the numbers quoted with them (figure_numbers.json),
# and the other numbers quoted in the text (text_numbers.json), from results/ (run_core.sh) and
# addendum/results/ (addendum/run_addendum.sh), with a log for each script in the output directory. Reads only
# saved results, so it can be rerun at any time; the shipped figs/ was written by ./run_figures.sh figs.
#
# usage: ./run_figures.sh [OUTDIR]       (default: figs)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
OUT=${1:-figs}
TS=addendum/results/tip_sampling
mkdir -p "$OUT"
# Figures 1-8, archived collapse comparison plot, tip and refinement tables, archived convergence table, and figure_numbers.json (Fig. 4a reads addendum/results/bcr_fig6.npz; Fig. 8 and
# tip table read the tip sampling)
$PY core/make_figures_bcr.py "$OUT" --tips "$TS" > "$OUT/figures.log" 2>&1
# Criteria table, from the figure_numbers.json just written and the tip sampling's confirmed starts
$PY addendum/make_table_criteria.py "$OUT/figure_numbers.json" "$OUT/table_criteria.tex" --checks "$TS/checks.json" \
  > "$OUT/table_criteria.log" 2>&1
# Figure 9 (BCR's Fig. 5 radius/velocity projection; a short integration of its own, about 15 s)
$PY addendum/bcr_fig5.py "$OUT/fig9.pdf" > "$OUT/bcr_fig5.log" 2>&1
# Figure 10 (crossing counts before collapse under both crossing rules, from addendum/results/collapse_counts.json)
$PY addendum/make_fig_counts.py "$OUT/fig10.pdf" > "$OUT/fig_counts.log" 2>&1
# Numbers quoted in the text that figure_numbers.json does not hold, read from the saved results (no integration)
$PY addendum/make_text_numbers.py "$OUT/figure_numbers.json" "$OUT/text_numbers.json" > "$OUT/text_numbers.log" 2>&1
echo "wrote Figures 1-10, Tables I-II, archived tip and convergence tables, figure_numbers.json, and text_numbers.json to $OUT/"
