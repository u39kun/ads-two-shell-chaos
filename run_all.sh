#!/usr/bin/env bash
# Everything, from the main pipeline to the figures, with one-way dependencies:
#   1. run_core.sh [WORKERS]       main pipeline -> results/
#   2. addendum/run_addendum.sh    addendum computations -> addendum/results/ (reads results/)
#   3. run_figures.sh OUTDIR       figures, tables, quoted numbers (reads results/ and addendum/results/)
#
# usage: ./run_all.sh [WORKERS]          (default: all cores)
#   FIGS=DIR             figures directory (default figs_rerun, so the shipped figs/ stays the reference)
#   STEPS, FORCE, SKIP_SUPERSEDED, DRY   passed to run_core.sh (see there); with DRY=1 or STEPS set, only the core
#                                        stage runs
set -uo pipefail
cd "$(dirname "$0")"
FIGS=${FIGS:-figs_rerun}
T0=$(date +%s)
./run_core.sh "$@" || { echo "run_core.sh failed; addendum and figures not run"; exit 1; }
if [ -n "${DRY:-}" ] || [ -n "${STEPS:-}" ]; then exit 0; fi
echo "[$(date +%H:%M:%S)] addendum: ./addendum/run_addendum.sh"
./addendum/run_addendum.sh || { echo "addendum failed (see addendum/results/*.log)"; exit 1; }
echo "[$(date +%H:%M:%S)] figures: ./run_figures.sh $FIGS"
./run_figures.sh "$FIGS" || { echo "figures failed (see $FIGS/*.log)"; exit 1; }
echo "all stages finished in $(( ($(date +%s) - T0) / 60 )) min"
