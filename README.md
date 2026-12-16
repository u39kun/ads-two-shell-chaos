# Interacting shells in anti-de Sitter space: Poincaré section, chaos, and an invariant measure

This repository contains the code and data needed to reproduce all the numerical calculations, figures, tables, symbolic validations for analytic derivations, etc., for the paper ["Interacting shells in anti-de Sitter space: Poincaré section, chaos, and an invariant measure"](https://doi.org/10.5281/zenodo.23726357) by Yusaku Sako.

## Interactive demo

An interactive demo for regular and chaotic orbits presented in the paper is available at: [https://u39kun.github.io/ads-two-shell-chaos/demo/](https://u39kun.github.io/ads-two-shell-chaos/demo/)


## Setup

Tested on Python 3.13 on Ubuntu 24.04; package versions are pinned in `requirements.txt`.
See [additional setup instructions](DETAILED_COMMANDS.md#ubuntu-package-setup) if Python 3.13 is not installed.

Note: Python 3.12 produced the same results previously but not re-tested.

```bash
git clone https://github.com/u39kun/ads-two-shell-chaos
cd ads-two-shell-chaos
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the following commands from the repository root, with the virtual environment activated.


## Match reference results on AVX-512 processors (Xeon / Zen)

Note that the reference results from the paper are from 32-thread Intel Core i9 (AVX2). Elapsed durations in this guide are based on this processor.

On AVX-512 Intel Xeon or AMD Zen 4/5
processors, apply these settings before rerunning the calculations:

```bash
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_CLX AVX512_ICL AVX512_SPR"
export OPENBLAS_CORETYPE=Haswell
export NUMBA_CPU_NAME=haswell
export OPENBLAS_L2_SIZE=2048  # required on AMD Zen 4/5 and harmless on Intel
```

With the settings above, Xeon and EPYC processors reproduce the reference results (verified for the main pipeline `core` but should be the same for `addendum` as well).
Without these settings, AVX512 is enabled on these processors and may give slightly different numerical results due to rounding differences.
See the [cross-machine checks](CROSS_MACHINE.md) for tested environments, comparison results (including AVX2 vs AVX-512), and thread-count details.

## Rebuild figures and tables

The saved results are included. Rebuild the paper's Figures 1–10, Tables I–II, and numerical summary.
```bash
./run_figures.sh figs_rerun  # about 30 seconds
```

Outputs and logs go to `figs_rerun/`; the bundled reference figures and tables are in `figs/`.
Figure 9 includes a short integration; the other figures read saved results.

## Re-run the calculations

To recompute everything from scratch, rename both shipped results folders first. This also moves their
per-case caches aside and preserves the reference results for comparison:

```bash
mv results results_reference
mv addendum/results addendum/results_reference
./run_all.sh 32  # about 2 hours
```

This runs the main pipeline, the addendum calculations, and then figure generation. Omit `32` to use all
available cores; in case you get different results based on the number of cores, it may be due to [thread-count sensitivity](CROSS_MACHINE.md#thread-count-sensitivity).

To resume an interrupted run, run `./run_all.sh 32` again without renaming the folders. Existing
main-pipeline results are skipped, and matching per-case caches are reused. See
[detailed commands](DETAILED_COMMANDS.md#fresh-runs-and-comparison) to compare results and rerun selected steps.

## Repository layout

| Path | Contents |
|---|---|
| `core/` | Solvers, return maps, diagnostics, and figure generation |
| `addendum/` | Additional calculations and supplied BCR data |
| `results/` | Saved main-pipeline results |
| `addendum/results/` | Saved addendum results, including tip and wedge sampling |
| `figs/` | Reference figures, tables, `figure_numbers.json`, and `text_numbers.json` |
| `reruns/` | Archived cross-machine results and comparisons |
| `docs/demo/` | Standalone interactive demo; rebuild instructions in [demo/README.md](demo/README.md) |

- [Detailed commands](DETAILED_COMMANDS.md): individual commands, saved result fields, and numerical methods.
- [Cross-machine checks](CROSS_MACHINE.md): tested environments, processor settings, and comparison results.

## Citation

Use [CITATION.cff](CITATION.cff) for software citation metadata.
Version v3.0 is archived at Zenodo: [10.5281/zenodo.25273076](https://doi.org/10.5281/zenodo.25273076).
The [all-versions code DOI](https://doi.org/10.5281/zenodo.23724492) and
[paper preprint DOI](https://doi.org/10.5281/zenodo.23726357) resolve to their latest archived versions.

[MIT license](LICENSE)
