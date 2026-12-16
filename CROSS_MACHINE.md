# Cross-machine checks

Reference environment, processor settings, and recorded comparisons for the main pipeline.
For setup and full recomputation, see the [README](README.md); for individual commands and result
formats, see [detailed commands](DETAILED_COMMANDS.md).

- [Reference environment](#reference-environment)
- [Processor settings](#processor-settings)
- [Thread-count sensitivity](#thread-count-sensitivity)
- [Tested machines](#tested-machines)
- [Interpreting cross-machine differences](#interpreting-cross-machine-differences)

## Reference environment

The results in `results/` were computed with:

- Python 3.13.18 on Ubuntu 24.04.5 LTS, x86_64, on a 32-thread Intel Core i9-14900K (AVX2; `results/ENVIRONMENT.txt`).
- NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.0 (llvmlite 0.50.0), Matplotlib 3.11.2 (with fontTools 4.67.0, which sets the fonts embedded in the PDF figures), and SymPy 1.14.0, pinned in `requirements.txt`.

The main pipeline was rerun from empty results folders on AMD EPYC and Intel Xeon, with AVX2 and with AVX-512 on each. With AVX2 selected, both processors reproduced all 42 reference result files and all quoted figure and table numbers exactly. With AVX-512 enabled, the two processors produced identical numerical results to each other, differing from the i9 reference as described below. These runs used Python 3.13.18 on Ubuntu 24.04 with the pinned packages and 32 workers. They do not cover the addendum calculations. Python 3.12 was also tested on the i9.

## Processor settings

The Intel Core i9 reference uses AVX2. The tested Intel Xeon and AMD EPYC processors support AVX-512, but can be forced to use AVX2 code paths. NumPy, OpenBLAS, and Numba choose a code path at run time, and AVX-512 and AVX2 code paths can round results slightly differently.

The [processor settings in the README](README.md#match-reference-results-on-avx-512-processors-xeon--zen) select the AVX2 code paths in NumPy, OpenBLAS, and Numba for the shell session.

The OpenBLAS bundled with NumPy 2.5.3 (0.3.34) enlarges its matrix-multiply blocking on these AMD processors even when `OPENBLAS_CORETYPE` selects another kernel, which overflows a buffer in the Haswell kernel ([OpenBLAS #6021](https://github.com/OpenMathLib/OpenBLAS/issues/6021), fixed for 0.3.35). Without `OPENBLAS_L2_SIZE=2048`, `core/bcr_section_lyapunov.py` (App. C) crashes in `numpy.linalg.lstsq`; every other result file is still identical. The setting turns the enlarged blocking off and has no effect on Intel. `OPENBLAS_CORETYPE=Zen` crashes the same way; leaving OpenBLAS unrestricted avoids the crash but changes results because its AVX-512 kernels round differently.

## Thread-count sensitivity

The result of `core/bcr_wba.py` at n = 8000 also depends on the number of logical CPUs. OpenBLAS splits long dot products (above about 1e4 terms) over as many threads as there are logical CPUs, and the split changes the last bits of the sums. The i9 has 32. On a machine with a different count, the convergence digits `n_vs_2n` at n = 8000 differ in the fifth significant figure. On a machine with more than 32 logical CPUs, the following setting should remove this difference (not tested):

```bash
export OPENBLAS_NUM_THREADS=32
```

## Tested machines

| Machine | Processor | Cores / threads | Settings | Recorded test |
|---|---|---|---|---|
| Workstation | Intel Core i9-14900K (Raptor Lake), AVX2 | 24 / 32 | none | reference (`results/`) |
| Amazon EC2 c8a.8xlarge | AMD EPYC 9R45 (Zen 5), AVX-512 | 32 / 32 | AVX2 forced, AMD settings above | all 42 result files identical |
| Amazon EC2 c6i.8xlarge | Intel Xeon Platinum 8375C (Ice Lake), AVX-512 | 16 / 32 | AVX2 forced, same settings | all 42 result files identical |
| Amazon EC2 c8a.8xlarge | AMD EPYC 9R45 (Zen 5), AVX-512 | 32 / 32 | none (AVX-512) | differences described below; archived in `reruns/amd-epyc-avx512_py3.13/` |
| Amazon EC2 c6i.8xlarge | Intel Xeon Platinum 8375C (Ice Lake), AVX-512 | 16 / 32 | none (AVX-512) | all 42 result files numerically identical to the EPYC AVX-512 run |

## Interpreting cross-machine differences

The unrestricted AMD EPYC AVX-512 run is archived in `reruns/amd-epyc-avx512_py3.13/`, including its results, environment, and comparison report. Its masses, tangent norms, energy sample, and numerical settings match those of the AVX2 reference. Starting points that the pipeline computes (fixed points and saddles) agree with the reference to a relative 2e-14. The unrestricted Xeon AVX-512 run gives identical numerical results in all 42 files, so the comparison below applies to both processors.

Between the i9 AVX2 reference and either unrestricted AVX-512 run, 38 of the 42 result files differ in at least one number:

- Along regular orbits the difference stays small. The quoted variational-tangent exponents are close to zero and changed by at most 3e-6 per return, so a small absolute change can be a large relative one. Two-orbit estimates near their noise floor change more, by up to 3e-3 per return (App. C).
- Along chaotic orbits differences grow exponentially. Between these AVX2 and AVX-512 runs, individual trajectories and finite-time exponents differ; the exponents agree in typical size, and ranges and counts taken from chaotic orbits shift with them.
- The classification as chaotic or regular agrees except for one start at the threshold. All 24 above-threshold starts of the BCR-5 saddle layer (Fig. 3c), the regular starts on the same cuts, and the regular orbits at the 37 type (ii) energies keep their classification. On the saddle cuts of Fig. 6, the start 0.1 outside the saddle at delta = 0.012 gives 2.8e-3 per return on the i9 and 3.2e-3 on the EPYC, on either side of the threshold of 3e-3.
- Steps that select orbits by exponent select different sets, so their files also differ in their entries: `layer_tangent_extend.json` holds five orbits on the i9 and four on the EPYC, and `boundary_rates.json` holds 50 and 51.

The AVX2-restricted runs on EPYC and Xeon are not archived separately because their numerical results reproduce the i9 reference exactly. The Xeon AVX-512 run is not archived separately because its numerical results reproduce the archived EPYC AVX-512 run exactly. The symbolic crossing-proof log also matches the reference byte for byte in all four runs.

```bash
# Compare the archived AVX-512 rerun with the shipped results.
python core/compare_results.py results reruns/amd-epyc-avx512_py3.13/results
```
