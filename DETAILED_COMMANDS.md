# Detailed commands

Detailed commands, result formats, and numerical methods for the paper.
For installation and the two main workflows, start with the [README](README.md).
Run commands from the repository root with the virtual environment activated.

- [Workflow details](#workflow-details)
- [Individual commands](#individual-commands)
- [Addendum calculations](#addendum-checks-tip-and-wedge-sampling-figures-4a-9-and-10-and-table-i)
- [Numerical methods](#numerical-methods)
- [Cross-machine checks](CROSS_MACHINE.md)

## Workflow details

### Ubuntu package setup

On Ubuntu 24.04, install Python 3.13 if needed:

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt install python3.13 python3.13-venv
```

### Pipeline stages

`run_all.sh` runs three stages, each reading only the outputs of the ones before it:

| Stage | Writes | Reads | Time |
|---|---|---|---|
| `run_core.sh [WORKERS]`: main pipeline | `results/` | — | about 90 minutes |
| `addendum/run_addendum.sh`: [addendum computations](#addendum-checks-tip-and-wedge-sampling-figures-4a-9-and-10-and-table-i) | `addendum/results/` | `results/` | about 21 minutes |
| `run_figures.sh OUTDIR`: figures, tables, quoted numbers | OUTDIR | `results/`, `addendum/results/` | about 30 seconds |

`run_all.sh` writes the figures to `figs_rerun/` (set `FIGS=DIR` to change), so the shipped `figs/` stays the reference. Each stage can also be run on its own. `run_core.sh` runs its steps in dependency order and saves a log next to each result. Existing results are skipped, so interrupted runs can resume. All timing estimates are for the 32-thread i9-14900K.

### Selecting steps and resuming

Optional controls for the main pipeline (choose the command you need). `run_all.sh` passes them to `run_core.sh`; with `DRY` or `STEPS` set, it runs only that stage.

```bash
# List commands without running them.
FORCE=1 DRY=1 ./run_core.sh
```

```bash
# Rerun all steps, including those with existing results.
FORCE=1 ./run_core.sh
```

```bash
# Rerun selected steps; their inputs must already exist.
# Step names are listed in run_core.sh.
FORCE=1 STEPS="section checks" ./run_core.sh
```

### Fresh runs and comparison

For a complete recomputation, follow the [README](README.md#re-run-the-calculations): rename both
`results/` and `addendum/results/`, then run `./run_all.sh 32`.

To recompute only the main pipeline, rename `results/` to preserve the existing results and their caches:

```bash
mv results results_reference
./run_core.sh 32
python core/compare_results.py results_reference results
```

The command above compares the main-pipeline results. It uses the same saved tip and regular-background
data from `addendum/results/` for both sets of figures, so those reused inputs are excluded from the
agreement counts.

If you also recomputed the addendum after renaming both results folders, include the separately calculated
tip data in the comparison:

```bash
python core/compare_results.py results_reference results \
    --ref-tips addendum/results_reference/tip_sampling \
    --new-tips addendum/results/tip_sampling
```

The comparison reports numerical and structural differences and writes figures from both sets of results to `figs_compare/`. See [Interpreting cross-machine differences](CROSS_MACHINE.md#interpreting-cross-machine-differences) for what to expect without the [reference processor settings](README.md#match-reference-results-on-avx-512-processors-xeon--zen).

## Individual commands

Use the blocks below to rerun individual figures or checks with the shipped inputs. For a full rebuild, use [the full pipeline](README.md#re-run-the-calculations); it handles all dependencies.

The shared BCR-5 parameters are defined in `core/bcr5.py`.

### Dependencies, resuming, and parallelism

- Scans save per-case files next to their output (for example `results/bcr_section/delta_scan_parts/`) and resume interrupted runs. Cached cases are reused only when all parameters match; for `core/bcr_layer_convergence.py` these include the start point and the BCR-5 shell parameters. `FORCE=1` reruns a step whose result file exists but still reuses its matching cached cases; delete the step's `*_parts/` folder to recompute every case.
- Parallel scripts use all cores by default (`core/bcr_overtaking.py`: 8; `core/bcr_benettin_long.py`: always 2); pass `--workers N` where the script accepts it.
- Some scripts read inputs from fixed paths under `results/`, so their prerequisite calculations must run first. `run_core.sh` handles this ordering.

### Figures 1–4: crossings and the example orbit

#### Figure 1: crossing types and the return map

```bash
# Two- and eight-crossing reference traces, with material radii and crossing events.
python core/bcr_crossings.py results/paper/bcr_crossings.json
```

#### Figure 2: section

Figure 2 contains the central portrait and the BCR-5 arcs; its exponent history is in Figure 3d. Panel (b) also plots the BCR-5 overtaking crossings from `bcr_overtaking.json` and the fold edges from `section_overview.json`; their commands are listed under Figures 3 and 7.

```bash
python core/bcr_section.py results/bcr_section/bcr_section.json
python core/bcr_section_checks.py results/bcr_section/bcr_section.json \
    results/bcr_section/bcr_checks.json

# Archived local curve-smoothness check, outside the manuscript.
python core/bcr_curve_smoothness.py results/bcr_section/bcr_checks.json \
    results/bcr_section/curve_smoothness.json
python core/bcr_benettin_long.py

# Variational tangent against finite-difference products (Apps. C 1 a and C 2 a).
python core/bcr_jacobian_check.py results/bcr_section/jacobian_check.json
```

#### Figure 3: chaos at the example's parameters

```bash
python core/bcr_layer_tangent.py example results/bcr_section/layer_tangent_example.json
python core/bcr_tangent_long.py results/bcr_section/bcr_section.json \
    results/bcr_section/tangent_long.json

# Overtaking crossings of the panel (a) orbits, restarted from their archived head-on points (BCR-5 plotted in Figure 2b).
python core/bcr_overtaking.py results/bcr_section/bcr_overtaking.json
```

#### Figure 4: nudged runs

Panel (a) is regenerated by an addendum script (details under "Figure 4a: BCR's Figure 6" in the [addendum](#addendum-checks-tip-and-wedge-sampling-figures-4a-9-and-10-and-table-i)):

```bash
python addendum/bcr_fig6.py addendum/results/bcr_fig6
```

Panel (b) and supporting checks:

```bash
python core/bcr_lyapunov.py results/paper/bcr_lyapunov.json --tmax 2000
python core/bcr_lyapunov.py results/paper/bcr_lyapunov_C.json --tmax 2000 --start C
```

The shipped results use relative tolerance 1e-12 and absolute tolerance 1e-14. The [addendum](#addendum-checks) repeats the nudge test at lower precision.

### Figures 5–6: the type (ii) family and delta scans

#### Figure 5: type (ii) family

The scan, fixed-radius sampling, and weighted-average calculations share the default energy grid
defined in `core/bcr_delta_scan.py`. The addendum generates the fixed-radius record for panel (a);
the main pipeline generates the section samples for panel (b) and the longer perturbation-growth
record for panel (c). The commands also retain the supporting comparisons and archived sampling runs.

```bash
python core/bcr_delta_scan.py results/bcr_section/delta_scan.json
BCR_START=C python core/bcr_delta_scan.py results/bcr_section/delta_scan_C.json

# Longer record using BCR's Fig. 7 sampling rule on the same delta grid.
python core/bcr_fig7.py results/bcr_section/bcr_fig7.json

# Archived 1,000-unit record of the same sampling, not plotted.
python core/bcr_fig7.py results/bcr_section/bcr_fig7_t1000.json --tmax 1000

# Shorter record displayed in Figure 5a, also generated by the addendum stage.
python core/bcr_fig7.py addendum/results/bcr_fig7_t400.json --tmax 400
python core/bcr_layer_tangent.py family results/bcr_section/layer_tangent_family.json --returns 4000

# Extend the family to 5e4 returns (Figure 5c; family_long_numbers).
python core/bcr_family_long.py results/bcr_section/delta_scan.json results/bcr_section/family_long.json
```

#### Figure 6: across delta

```bash
# Saddles and distances of the type (ii) orbits from the cut.
python core/bcr_layer_delta.py results/bcr_section/delta_scan.json results/bcr_section/layer_delta.json
python core/bcr_layer_tangent.py delta results/bcr_section/layer_tangent_delta.json

# Extend intermediate-exponent orbits to 2e4 returns.
python core/bcr_layer_tangent.py extend results/bcr_section/layer_tangent_extend.json --returns 20000
```

### Figures 7–8 and supporting computations

#### Figures 7–8: chaos away from the saddle

Sec. IV C.

```bash
# Whole section: edges, pointed ends, and two orbits near the small-R end.
python core/bcr_section_overview.py results/bcr_section/section_overview.json

# Survey the section at the default energies.
python core/bcr_survey.py section results/bcr_section/survey.json

# Rectangular grids at both ends (App. C 4 g).
python core/bcr_survey.py ends results/bcr_section/survey_ends.json

# Auxiliary tip-region starts and controls: rates and crossing statistics (Sec. IV C and App. C 4 g).
python core/bcr_survey_checks.py results/bcr_section/survey_checks.json

# Longer follow-up of undetected end-grid starts, outside the manuscript.
python core/bcr_ends_followup.py results/bcr_section/survey_ends.json \
    results/bcr_section/layer_delta.json results/bcr_section/ends_followup.json

# Chart and fold-regular norms, return times, and rotation numbers (chart_check_numbers).
python core/bcr_chart_check.py results/bcr_section/bcr_section.json results/bcr_section/chart_check.json

# Additional delayed-collapse computation, outside the manuscript.
python core/bcr_collapse_delay.py results/bcr_section/collapse_delay.json
```

Figure 7 also needs the [regular-background calculations](#regular-background-figure-7-and-appendix-b-2-c)
and the tip fixed-point calculation in the [addendum checks](#addendum-checks). Figure 8 uses the
[tip-sampling outputs](#tip-sampling-figure-8-and-the-archived-tip-inventory). The long crossing-coverage
runs are listed under [addendum checks](#addendum-checks).

#### Section components, collapse criterion, and boundary time

These commands check the section domain, stopping criterion, and conversion between the middle-region
and boundary clocks. The [wedge sampling](#wedge-sampling-appendix-c-4) provides the denser near-horizon check.

```bash
# Admissible section components, near-horizon starts, and survey-grid check.
python core/bcr_section_domain.py results/bcr_section/section_domain.json

# Cutoff and threshold comparisons in both clocks, outside the manuscript.
python core/bcr_collapse_criterion.py results/bcr_section/survey.json \
    results/bcr_section/collapse_criterion.json

# Boundary-time rates for the saddle layer and auxiliary tip-region starts and controls.
python core/bcr_boundary_rates.py results/bcr_section/layer_tangent_delta.json \
    results/bcr_section/boundary_rates.json
```

The saved outputs include clock-comparison diagnostics and the saddle-layer rates used in Figure 8.

#### Additional collapse comparisons (outside the manuscript)

These supplementary calculations produce the data for `figs/bcr_collapse_validation.pdf`.
They are separate from the BCR collapse comparisons used in Figure 10. The scripts describe the
stored fields and fit conventions.

Checks for incomplete samples can be run with `python -m unittest discover -s core -p "test_*.py"`.

```bash
python core/bcr_validation.py results/paper/bcr_validation.json
python core/bcr_critical.py results/paper/bcr_critical.json
```

### Refinement and archived convergence checks

#### Table II: refinement of the variational tangent

```bash
python core/bcr_tangent_refinement.py results/bcr_section/bcr_section.json \
    results/bcr_section/tangent_refinement.json
```

#### Archived convergence table

The paper uses representative values in Appendix C 2; `figs/table_convergence.tex` retains the complete setting sweep.

```bash
python core/bcr_layer_convergence.py results/bcr_section/bcr_section.json \
    results/bcr_section/layer_convergence.json

# Inflation of near-saddle exponents at small companion distances.
python core/bcr_noise_trace.py results/bcr_section/noise_trace.json
```

### Supporting checks and invariant measure

#### Second implementation

Sec. II, App. B 1 b.

```bash
python core/independent_check.py results/paper/independent_check.json
```

#### Time reversal

App. B 1 d; cited in Sec. II.

```bash
python core/bcr_reversal.py results/bcr_section/bcr_reversal.json
```

#### Weighted Birkhoff averages

Secs. III C and IV A, App. B 3.

```bash
# BCR-5, controls, tolerance variations, and type (ii) family (wba_numbers).
python core/bcr_wba.py results/bcr_section/bcr_section.json results/bcr_section/bcr_wba.json
```

#### Invariant measure

Sec. II, App. A.

```bash
python core/two_shell_measure.py results/paper/two_shell_measure.json

# Print the symbolic checks.
python core/sympy_crossing_proof.py

# Every step of Sec. II C and App. A reduced to zero symbolically; exits nonzero if any step fails.
python addendum/measure_derivation.py
```

### Superseded estimates

#### Two-orbit layer scans

App. C 2; superseded by the variational tangent.

```bash
python core/bcr_layer_scan.py results/bcr_section/bcr_section.json results/bcr_section/layer_scan.json
python core/bcr_layer_scan.py results/bcr_section/bcr_section.json results/bcr_section/layer_refine.json \
    --returns 6000 --dists 1e-4,1e-2,2e-2,3e-2,5e-2,7e-2
```

#### Finite-difference Jacobian product

App. C 2; superseded by the variational tangent.

```bash
python core/bcr_section_lyapunov.py results/bcr_section/bcr_section.json \
    results/bcr_section/bcr_ftle.json
```

These two-orbit and finite-difference calculations are retained for the Appendix C comparison.
Figures 3 and 6 use the variational tangent; `core/bcr_layer_delta.py` still supplies the saddle
locations and orbit distances.

## Addendum: checks, tip and wedge sampling, Figures 4a, 9, and 10, and Table I

`addendum/run_addendum.sh` runs after the main pipeline and saves calculations and logs in
`addendum/results/`. The figure and table commands are run afterwards by `run_figures.sh`.
See [cross-machine checks](CROSS_MACHINE.md) for which calculations have been tested on other machines.

The archived BCR data in `addendum/data/` were supplied by R. Brito and are redistributed with permission.

### Addendum checks

```bash
# Lower-precision nudge test: rtol=1e-8, atol=1e-10, max_step=0.5 (App. B 3 a).
python addendum/nudge_lowprec.py addendum/results/nudge_lowprec.json --tmax 2000 --start D
```

```bash
# Crossing coverage to t = 2e5 (App. C 4 f).
python addendum/long_orbits.py results/bcr_section/bcr_section.json addendum/results/long_orbits.json
```

```bash
# Appendix B 4's three-cutoff example: critical_cutoff.json, fixed_delta_runs.
# The accompanying critical-mass fit sweeps are supplementary.
python addendum/critical_cutoff.py addendum/results/critical_cutoff.json

# Recover and check the paired elliptic points at the cut energies (Sec. IV B).
python addendum/fixed_point_pairs.py results/bcr_section/layer_delta.json addendum/results/fixed_point_pairs.json

# Elliptic center near the small-R tip and the stored control's section winding (Appendix C 4 d).
python addendum/tip_fixed_point.py addendum/results/tip_fixed_point.json

# Check the resonant cycle and family-arc sampling (Appendix B 3 c).
python addendum/family_arcs.py addendum/results/family_arcs.json

# Additional sign-rule comparisons and critical-fit runs, outside the manuscript.
python addendum/sign_scope.py addendum/results/sign_scope.json

# Independent crossing sequences, short reversals, and twins for a tip start and its regular control (Appendix B 1 c).
python addendum/tip_validation.py addendum/results/tip_validation.json
```

These outputs record cutoff sensitivity, fixed-point and family-arc checks, comparisons of the crossing
rules, and independent-solver checks for a tip start and its control. The scripts document their settings
and output fields. The tip fixed-point check reads the saved overview and control data.

### Tip sampling: Figure 8 and the archived tip inventory

This calculation samples both pointed ends ("tips") of the section and checks selected chaotic starts
and regular controls. The script defines the energy grid, sampling, and confirmation settings.

Run `geometry` before `pilot` or `screen`; `confirm` reads the geometry and screening outputs. Use the same `--out-dir` for each step (default `addendum/results/tip_sampling`).

```bash
# Construct the grids, tips, fold bounds, and section outline.
python addendum/tip_sampling.py geometry
# Check the construction and run the pilot integrations.
python addendum/tip_sampling.py pilot
# Screen the grid and comparison starts.
python addendum/tip_sampling.py screen
# Confirm selected starts and controls, including refinement, crossing, and norm checks.
python addendum/tip_sampling.py confirm
```

Outputs in `addendum/results/tip_sampling/`:

- `geometry.json`: grid construction and admissibility checks.
- `pilot.json`: preliminary checks.
- `screen.json`: initial integration results.
- `checks.json`: confirmation runs, controls, and crossing and norm checks.

Per-run caches in `runs_parts/` allow interrupted steps to resume. After the calculations,
run `./run_figures.sh figs_rerun` to regenerate the figures and tables.

### Regular background: Figure 7 and Appendix B 2 c

```bash
# Check the inner and outer background starts.
python addendum/regular_background.py addendum/results/regular_background.json --workers 30
# Apply persistence, refinement, and fold-regular norm checks to the flagged outer starts.
python addendum/confirm_outer_background.py addendum/results/outer_background_confirmation.json --workers 6
```

The first command checks the background starts used in Figure 7. The second applies persistence,
refinement, and norm checks to the flagged outer starts. Their outputs record the section points,
rates, and classifications used by the figure generator. Run them in the order shown, then redraw
with `./run_figures.sh figs_rerun`.

### Wedge sampling: Appendix C 4

This samples head-on starts in the near-horizon wedge, classifies subsequent crossings, and records
whether each run returns to the section. The script defines the grid and integration settings.

```bash
# Sample the wedge at the default energies and refinement settings.
python addendum/wedge_sampling.py
```

The script writes compressed per-start records and a summary to `addendum/results/wedge/`.
These data support the survey-domain check; Figure 7 is generated independently of them.

### Figure 9: BCR's Figure 5 radius–velocity projection

```bash
# Figure 9 (about 15 seconds).
python addendum/bcr_fig5.py figs/fig9.pdf
```

```bash
# Optional shorter run to t = 500, not used for the paper's Figure 9.
python addendum/bcr_fig5.py figs/fig9_t500.pdf 500
```

The optional second argument sets the run length in middle-region time. The script prints the
ranges of the plotted variables; `run_figures.sh` saves this output in `bcr_fig5.log` in its output directory.

### Figure 10: changes in crossing counts before collapse

```bash
# Compare both crossing rules at the archived BCR-T2 energies.
python addendum/collapse_counts.py addendum/results/collapse_counts.json
# Compare both crossing rules at the archived zoom energies.
python addendum/collapse_zoom.py addendum/results/collapse_zoom.json
# Log-log exponent fit using the window recorded in BCR's notebook.
python addendum/critical_logfit.py addendum/results/critical_logfit.json
# Draw corrected-minus-archived count differences from the saved series.
python addendum/make_fig_counts.py figs/fig10.pdf
```

The first two commands compare the archived crossing counts with integrations under the original
and corrected crossing rules. The fit command uses the fitting window recorded in BCR's notebook.
`run_addendum.sh` runs these calculations; `run_figures.sh` draws the figure from their saved results.

The archived BCR inputs are read from `addendum/data/`. The scripts document
their output fields, time conventions, refinement checks, and fitting settings.

### Figure 4a: BCR's Figure 6

```bash
# Regenerate Figure 4a's separation data, then redraw.
python addendum/bcr_fig6.py addendum/results/bcr_fig6
./run_figures.sh figs
```

The script recomputes the Python reconstruction with the original and corrected outgoing velocity
signs. It writes the separation data to `addendum/results/bcr_fig6.npz` and diagnostics to
`addendum/results/bcr_fig6.json`. Figure 4a plots the archived data and the Python reconstruction.

The archived separation and initial-state data are in `addendum/data/`, together with saved
Mathematica replay data. The original notebook is not redistributed, so those replays cannot be
rerun from this repository; `bcr_fig6.py` reads them to recompute the comparisons. Replay settings are recorded in its output.

### Table I: orbit-classification criteria

```bash
python addendum/make_table_criteria.py figs/figure_numbers.json figs/table_criteria.tex \
    --checks addendum/results/tip_sampling/checks.json
```

`run_figures.sh` runs this after figure generation. It combines the detection thresholds and
linear-growth guides in `figure_numbers.json` with the tip-confirmation results supplied through
`--checks`, then writes the classification table.

### Numbers quoted in the text

```bash
python addendum/make_text_numbers.py figs/figure_numbers.json figs/text_numbers.json
```

`figure_numbers.json` holds the numbers quoted with the figures and tables. The text also quotes
values taken directly from `results/` and `addendum/results/`, and a few that follow from stored
values by one step of arithmetic. This script collects them in `text_numbers.json`, grouped by
where the paper quotes them, with the source files named in each group. It reads saved results
only; `run_figures.sh` runs it last. Its values depend on the addendum results, so they are
outside the cross-machine comparison.

## Numerical methods

### Solvers and tolerances

- `core/n_shells.py` is the reference solver: thin shells in AdS4, DOP853 between crossings, event-located crossings, and the Ida–Nakao crossing rule.
- `core/fastshells.py` is a compiled (Numba) drop-in used for long runs. It takes the DOP853 coefficients from SciPy's private module `scipy.integrate._ivp.dop853_coefficients`.
- Unless a script or its refinement test states otherwise, the relative tolerance is 1e-12, the maximum step is 0.02, and the absolute tolerance is 1e-2 times the relative tolerance (1e-14 at the default), multiplied by delta/0.03 in scans of the type (ii) family.
- Scripts that integrate through `n_shells.simulate` use the compiled solver by default; `SOLVER=reference` switches them to the reference solver. `core/bcr_lyapunov.py` and `core/two_shell_measure.py` always use the reference solver; `core/independent_check.py` runs both solvers explicitly. Scripts built on `core/tangent_map.py` use its own integrator.

### Independent implementation and tangent map

`core/independent_check.py` is a second implementation, written separately, that compares against both solvers (`results/paper/independent_check.json`). It shares the physical model (junction condition, transparent crossings, and the clock of the middle region) with the reference solver, as well as SciPy's DOP853 and event location on dense output. The compiled solver instead locates crossings by regula falsi on re-integrated steps.

The independent implementation differs in its variables (R and dR/dt, BCR's Eq. 14, instead of R and dR/dtau with lapse matching), potential (solved symbolically from the junction condition), and crossing rule (built from the jumps of grad R in a light-cone frame instead of the closed-form update).

`core/tangent_map.py` computes the section map together with its derivative (the variational tangent), using variational equations with complex-step right-hand-side Jacobians and saltation terms at crossings. It uses no finite differences.

The return-map entry point checks both shell potentials, all three region metric functions, and both ordinary-branch junction conditions before attempting a crossing. Starts outside this domain return the "forbidden start" status; turning-point starts are excluded from the head-on chart.
