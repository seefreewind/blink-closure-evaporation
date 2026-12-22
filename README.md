# How blink closure and the spatial distribution of evaporation shape local tear film thinning

[Release v1.1.0](https://doi.org/10.5281/zenodo.25523107) corresponds to supplementary file S1. This includes the baseline solver and data (https://doi.org/10.5281/zenodo.25483813) plus the paired simulations in results/amm. The additional experiments are supplied here separately from release 1.0.0.

## Installation and verification

The repeat study used Python 3.14.8, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2 on Apple silicon. The exact versions of the main tools are in requirements-tested.txt. The environment in pyproject.toml supports Python 3.11 or later. Use the tested versions with Python 3.14, or install the project with its dev extra for compatible packages on other platforms. BLAS implementations and thread scheduling can change accepted time grids and timings.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-tested.txt
export PYTHONPATH="$PWD/src"
export MPLCONFIGDIR="$PWD/.mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export ALE_DISTINCT_TEST_GRIDS=1
python scripts/check_archives.py
ruff check .
pytest -q
~~~

The grid switch uses 28 by 20 and 56 by 40 in live blink regression tests. The production CSV checks still read all four archived resolutions. The checks validate signed fluxes, energy, full Jacobians, admissibility, matched-grid replay, refinement and the failure cases. No wall-clock speed is a test target.

## Rebuild figures and tables

From the project root with PYTHONPATH set as above, run these commands to regenerate all seven figures and eight tables. The baseline filenames keep their original indices. In manuscript order the figure file indices are 1, 7, 2, 3, 4, 5, 6. The table file indices are 8, 1, 2, 3, 4, 5, 6, 7. The new analysis also reproduces scale.csv. It uses the reported thickness and interblink interval from Sun et al. (https://doi.org/10.1167/iovs.67.5.22) solely for illustration.

~~~sh
python scripts/build_revised_assets.py
python scripts/build_extension_tables.py
python scripts/amm_analysis.py
~~~

To repeat the new simulations, use a separate working copy and run python scripts/amm_sweep.py before amm_analysis.py. This replaces results/amm time series. The matched subdirectory uses a shorter hold for the controlled comparison. Each file name indexes horizontal mesh count and closure percentage. In hold files, peak is excess center flux and width is the standard deviation of the Gaussian. Time is measured from reopening. Supply is the cumulative signed pressure contribution to center thickness. Removed and total_removed refer to center thickness and aperture-integrated volume, respectively. Defect and mass are the corresponding signed residuals. Repeated controls are deterministic. All 95 branches reached 0.15. On both grids at 30 percent closure and peak 6, the original branches of width 1.4 and 2 stopped after 0.18 and 0.17 respectively. No values are imputed. The analysis checks timing, positivity, matched losses, the sign reversal and error bounds. Execution times and file hashes can change on recomputation.

## Repeat the additional experiments

Use a new output directory for every reproduction. The timing job is intended to run on its own. Table 6 measures complete smooth runs including setup and quadrature. Blink timing excludes the phase condition estimates. The warm-up has index 0 and is excluded.

~~~sh
python scripts/run_temporal.py 96 2 --out replication
python scripts/run_temporal.py 96 4 --out replication
python scripts/run_temporal.py 96 8 --out replication
python scripts/run_temporal.py 192 2 --out replication
python scripts/run_comparison.py --out replication
python scripts/run_extra_checks.py --out replication
python scripts/run_surface.py --nx 30 --out replication
python scripts/run_surface.py --nx 60 --out replication
python scripts/run_timing.py --out replication
~~~

- time_N_D uses maximum step 0.015 divided by D, the original phase endpoints and the archived grid parameters. The signed liquid error is mass plus cumulative removal minus initial mass. The recorded residual is its absolute value.
- comparisons.json includes the full accepted history and terminal status per arm. Three switches independently turn on lumping, entropy mobility and positivity control. A stalled run has no reported endpoint. A negative completed step remains visible.
- curvature.json and weak_interval.json hold the second energy test and weak interval coupling. Use these files for the additional numerical checks in Section 5. The older unscaled interval driver now selects its historical solver explicitly. Replaying the archived reference grid uses results/gate2/refined.csv and rejections.csv.
- surface files record concentration extrema and the full film work budget. Raw denotes the uncorrected work discrepancy. Defect includes the algebraic residual and secant corrections. The strong pilot record describes the incomplete trial. The two subsequently tested couplings are exploratory. The 0.05 runs extrapolate the linear tension law outside its positive range.
- timing.json contains the runtime environment and all warm-up and measured samples. A run on another machine should be compared by numerical diagnostics, not elapsed seconds.

The archived stages are immutable reference data. To reconstruct them from scratch, use an empty results tree in a separate working copy and run scripts/run_gate1.py, run_gate2.py, run_gate3a.py, run_gate3b.py, run_gate3c.py and run_gate3c_ext.py in that order. Historical drivers write results in place. Preserve the distributed archive separately. For all numerical comparisons inspect the accepted times and tolerances along with the extrema.

## Licensing and citation

The software is licensed under the MIT License. The numerical data and associated outputs in results/ are licensed separately under Creative Commons Attribution 4.0 International (CC BY 4.0). See [LICENSE](LICENSE) and [DATA-LICENSE.md](DATA-LICENSE.md). Cite the archived release and its creators listed in CITATION.cff.
