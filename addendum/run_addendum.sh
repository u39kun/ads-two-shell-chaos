#!/usr/bin/env bash
# Addendum computations: tip sampling (Figure 8, Table I, archived tip inventory), dense wedge sampling (Appendix C 4 c),
# additional cutoff sensitivity, fixed points and family arcs, the lower-precision nudge test, the long crossing
# coverage runs, selected sign-rule and independent tip checks, the crossing counts before collapse under both
# crossing rules (Figure 10) with the comparison at BCR's archived zoom energies, Figure 4a's separation data,
# Figure 5a's 400-unit fixed-radius sampling, and the symbolic derivation of the invariant measure,
# with results and logs in addendum/results/. Reads results/ from run_core.sh (long_orbits.py reads
# results/bcr_section/bcr_section.json); writes no figures or tables, which run_figures.sh draws afterwards.
# run_all.sh runs run_core.sh, this script, and run_figures.sh in that order.
# usage: ./addendum/run_addendum.sh      (from the repository root or from addendum/)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
TS=addendum/results/tip_sampling
WS=addendum/results/wedge
mkdir -p addendum/results "$TS" "$WS"
$PY core/bcr_fig7.py addendum/results/bcr_fig7_t400.json --tmax 400 > addendum/results/bcr_fig7_t400.log 2>&1
for step in geometry pilot screen confirm; do
  $PY addendum/tip_sampling.py $step --out-dir "$TS" > "$TS/$step.log" 2>&1
done
$PY addendum/wedge_sampling.py --out-dir "$WS" > "$WS/wedge_sampling.log" 2>&1
$PY addendum/critical_cutoff.py addendum/results/critical_cutoff.json > addendum/results/critical_cutoff.log 2>&1
$PY addendum/fixed_point_pairs.py results/bcr_section/layer_delta.json addendum/results/fixed_point_pairs.json \
  > addendum/results/fixed_point_pairs.log 2>&1
$PY addendum/tip_fixed_point.py addendum/results/tip_fixed_point.json > addendum/results/tip_fixed_point.log 2>&1
$PY addendum/regular_background.py addendum/results/regular_background.json > addendum/results/regular_background.log 2>&1
$PY addendum/confirm_outer_background.py addendum/results/outer_background_confirmation.json > addendum/results/outer_background_confirmation.log 2>&1
$PY addendum/family_arcs.py addendum/results/family_arcs.json > addendum/results/family_arcs.log 2>&1
$PY addendum/sign_scope.py addendum/results/sign_scope.json > addendum/results/sign_scope.log 2>&1
$PY addendum/collapse_counts.py addendum/results/collapse_counts.json > addendum/results/collapse_counts.log 2>&1
$PY addendum/collapse_zoom.py addendum/results/collapse_zoom.json > addendum/results/collapse_zoom.log 2>&1
$PY addendum/critical_logfit.py addendum/results/critical_logfit.json > addendum/results/critical_logfit.log 2>&1
$PY addendum/tip_validation.py addendum/results/tip_validation.json > addendum/results/tip_validation.log 2>&1
$PY addendum/measure_derivation.py > addendum/results/measure_derivation.log 2>&1
$PY addendum/nudge_lowprec.py addendum/results/nudge_lowprec.json --tmax 2000 --start D > addendum/results/nudge_lowprec.log 2>&1
$PY addendum/long_orbits.py results/bcr_section/bcr_section.json addendum/results/long_orbits.json > addendum/results/long_orbits.log 2>&1
$PY addendum/bcr_fig6.py addendum/results/bcr_fig6 > addendum/results/bcr_fig6.log 2>&1
tail -n 3 addendum/results/long_orbits.log
