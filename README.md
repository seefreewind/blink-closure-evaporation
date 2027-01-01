# Vapor diffusion and replenishment after a blink

[Release v1.3.0](https://doi.org/10.5281/zenodo.25860528) includes the computational project distributed as Supplement S2. It adds quasi-steady vapor diffusion, thickness feedback, 51 simulated trajectories and conductance scans. Center matching was unavailable at the largest gas depth over the sampled range. The model is not clinically calibrated. Install as below before running the commands. The last command audits the results and rebuilds Figure 3.

~~~sh
(cd results/vapor && shasum -a 256 -c manifest.sha256)
python scripts/vapor.py 48 6 1 90
python scripts/vapor.py 48 6 1 30
python scripts/vapor.py 48 12 1 90
python scripts/vapor.py 48 6 2 90
python scripts/vapor.py 96 6 1 90
python scripts/check_depth.py 48 12
python scripts/check_depth.py 96 12
python scripts/vapor_asset.py
~~~

The manuscript uses figure indices 1, 7, 8 and table indices 8, 9, 10. Other benchmark assets appear in S3. Output numbers below refer to the original release.

# How blink closure and the spatial distribution of evaporation shape local tear film thinning

[Release v1.2.0](https://doi.org/10.5281/zenodo.25525098) provides the prescribed-flux baseline. It extends [v1.1.0](https://doi.org/10.5281/zenodo.25523107) with matched-step comparisons, weaker evaporation, fast lid motion and a reversible exchange law. The original sealed failures are retained. The baseline solver and data are available at https://doi.org/10.5281/zenodo.25483813.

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

From the project root with PYTHONPATH set as above, run these commands to regenerate the original seven figures and ten tables. The baseline filenames keep their original indices. In manuscript order the figure file indices are 1, 7, 2, 3, 4, 5, 6. The table file indices are 8, 9, 1, 2, 3, 4, 5, 6, 7, 10. The new analysis also reproduces scale.csv. It uses the reported thickness and interblink interval from Sun et al. (https://doi.org/10.1167/iovs.67.5.22) solely for illustration.

~~~sh
python scripts/build_revised_assets.py
python scripts/build_extension_tables.py
python scripts/amm_analysis.py
python scripts/amm_audit.py
python scripts/audit_fast.py
~~~

To repeat the new simulations, use a separate working copy and run python scripts/amm_sweep.py before amm_analysis.py. This replaces results/amm time series. The matched subdirectory uses a shorter hold for the controlled comparison. Each file name indexes horizontal mesh count and closure percentage. In hold files, peak is excess center flux and width is the standard deviation of the Gaussian. Time is measured from reopening. Supply is the cumulative signed pressure contribution to center thickness. Removed and total_removed refer to center thickness and aperture-integrated volume, respectively. Defect and mass are the corresponding signed residuals. Repeated controls are deterministic. All 95 branches reached 0.15. On both grids at 30 percent closure and peak 6, the original branches of width 1.4 and 2 stopped after 0.18 and 0.17 respectively. No values are imputed. The analysis checks timing, positivity, matched losses, the sign reversal and error bounds. Execution times and file hashes can change on recomputation.

## Repeat the additional experiments

Use a new output directory for every reproduction. The timing job is intended to run on its own. Table 8 measures complete smooth runs including setup and quadrature. Blink timing excludes the phase condition estimates. The warm-up has index 0 and is excluded.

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

## Refinement and forcing tests in v1.2.0

Verify the supplied outputs before replacing them in a working copy.

~~~sh
(cd results/refinement && shasum -a 256 -c manifest.sha256)
python scripts/amm_audit.py
~~~

To rerun the extensions in that copy, execute the following commands from the reproduction root with the environment specified above.

~~~sh
python scripts/amm_refine.py
python scripts/amm_clock.py
python scripts/amm_contrast.py
python scripts/amm_audit.py
~~~

The run files index horizontal grid size, closure percent and reciprocal step. Supply in these files is the signed contribution for one step. Local budget is the old center thickness minus that step's prescribed loss. Failed attempts retain the attempted target, local budget and exception, with no imputed state. The 96-grid comparisons at step 0.01 use the original matched files, with a separate rerun of two early stops. The audit prints changes relative to uniform supply and compensation fractions in file order (narrow, two fixed-peak widths, two integrated-loss widths). It generates paper/revised/tables/tab9_refinement.tex.

The contrast runs use the original lid schedule. They assign a warm-region background of 11.3 nm/s and a cold/warm flux ratio of 76/27 (https://doi.org/10.1167/iovs.65.10.15). The background is a cross-study assumption. For times through 0.15, convert center loss to nm/s by multiplying by 3282 and dividing by elapsed time times 30.5. The clock files instead use reported motion durations (https://doi.org/10.1007/s00417-007-0611-8) and an assumed 0.03 s pause. A moving-stage step underflow leaves one diagnostic row. A failed hold has an exception in status. No extrapolation follows a failure. These are sensitivity tests, with no individual human data or clinical validation.

## Fast motion with exchange

The original failed clock files remain in results/refinement. Run python scripts/audit_fast.py to check the exchange trajectories and regenerate manuscript Table 10. Motion mass is checked independently against the original area times the fractional aperture loss times the specified exchange thickness. Positive net_export means cumulative loss to the lids. Exchange is zero during the hold. The original sealed solver defaults are unchanged.

To reproduce results/fast in a clean working copy, arguments are horizontal mesh count, closure percent, wetting coefficient, step divisor, optional arithmetic mobility flag and optional exchange thickness in hundredths of an interior thickness unit. A filename ending in .txt reports a motion failure. Hold rejection rows contain the last accepted state with the attempted step and an exception. The sealed fine 30 percent adaptive diagnostic ends after the two failed uniform controls. The five localized branches were not evaluated in that diagnostic. Arithmetic mobility and altered wetting are exploratory controls only.

~~~sh
(cd results/fast && shasum -a 256 -c manifest.sha256)
for n in 48 96; do
  for pct in 30 90; do
    for level in 1 2; do
      python scripts/amm_fast.py "$n" "$pct" 1 "$level" 0 100
    done
  done
  python scripts/amm_fast.py "$n" 90 1 1 0 50
  python scripts/amm_fast.py "$n" 90 1 1 1
  python scripts/amm_fast.py "$n" 90 -1 1
  python scripts/amm_fast.py "$n" 30 1 1
done
python scripts/amm_fast.py 48 30 -1 1
python scripts/amm_fast.py 48 30 1 2
python scripts/amm_fast.py 48 90 0 1
python scripts/amm_fast.py 48 90 1 2
python scripts/audit_fast.py
~~~

No human flux data were fitted. The prescribed reservoir is a boundary sensitivity experiment, separate from the sealed benchmark. Time-step retries change the accepted grid. A failed run does not establish physical rupture.
