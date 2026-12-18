# Whitebark pine regeneration and white pine blister rust

Code and processed inputs for reproducing the numerical results in *Why can whitebark pine regeneration decline sharply while healthy trees remain abundant? A seasonal, nonlocal age-structured model of white pine blister rust*.

All analyses run offline from the processed environmental layers, survey tables, and patch-level inputs in `data/`, with outputs written to `output/`. Data provenance and upstream reconstruction steps are documented in [DATA_SOURCES.md](DATA_SOURCES.md). Code in this archive is released under the MIT License ([LICENSE](LICENSE)); third-party field and climate datasets remain subject to their original providers' terms.

## Quick start

Unpack the archive and run from the directory containing `run.py` using a 64-bit Python environment (tested with Python 3.14.5 on Windows and the package versions pinned in `requirements.txt`). The `verify` command uses only the Python standard library.

```sh
python run.py verify
python -m pip install -r requirements.txt
python run.py quick
python run.py figures
```

- `verify` checks all archived files against `SHA256SUMS`. Run it before editing any text file, as changing line endings or formatting will change file hashes.
- `quick` verifies the patch grid, coordinate indexing, initial states, dispersal kernels, and seasonal bounds; recomputes single-patch thresholds, fold points, a 40-year single-patch integration, the survey offset, the detection exponent, and PRCCs from the archived 500-sample LHS runs; checks map patch counts against saved trajectories; and rebuilds Table 3 from the saved scenario outputs.
- `figures` runs the same checks and plots Figures 2–10 (Figure 1 is a schematic diagram drawn directly in LaTeX).

Each command prints `PASS` on completion and raises an exception on any numerical mismatch. Summary outputs are saved to `output/summary.json`, `output/table03.csv`, and figure-specific CSV files. Default comparison tolerances are `rtol=2e-6` and `atol=1e-8`, with a few looser tolerances noted directly in `src/pipeline.py`. The generated PNG figures are diagnostic plots (with survey points drawn at patch centroids) intended to confirm the numerical patterns rather than duplicate journal typesetting.

## Recomputing individual tasks

Individual simulations can be rerun via `python run.py TASK` (for example, `python run.py host --threads 4`). The `--threads` flag sets the CPU thread count for PyTorch in the spatial simulations; single-patch runs use NumPy. Run one task at a time inside a given extracted directory.

| Task | Description | Main output in `output/` |
|---|---|---|
| `convergence` | Uniform (24, 48, 96 steps/yr) and hybrid (24 steps/yr) 40-year single-patch comparison | `convergence.json` |
| `spectrum24` | Network reproduction operators and positive disease-free periodic solution (24 phases) | `spectrum24.json`, `orbit.npz` |
| `spectrum48` | Same network spectral calculation at 48 phases | `spectrum48.json` |
| `baseline` | Coupled spatial simulation from 2013 to 2050, including fields for Figure 9 | `baseline.npz`, `checkpoint.npz` |
| `calibration` | Five six-year simulations and weighted binomial negative log-likelihoods | `calibration.json` |
| `host` | Disease-free host expansion from observed stands over years 0–160 (Figure 5) | `disease_free.npz` |
| `spread` | Infection-seeding experiment starting in 2021 for 18 years (Figure 8) | `spread.npz` |
| `relay` | Sixteen 600-year single-patch runs and three nonbaseline 38-year spatial runs (Figure 4), combined with the archived spatial baseline | `relay.json` |
| `sensitivity` | 500 Latin hypercube simulations and spatial kernel perturbations (Figure 10a) | `lhs.npz`, `sensitivity.json` |
| `management` | Baseline rebuild and end-of-2024 state, followed by 17 spatial scenarios, control reproduction numbers, and three delayed-start runs (Figure 10b–d, Table 3) | `management.json`, `table03.csv` |

Running `python run.py all` executes `figures` followed by all long tasks (skipping duplicate `quick` and `baseline` runs, since `management` rebuilds the baseline). Expect several hours of CPU time, several GB of RAM, and at least 1 GB of free disk space. Long tasks initialize from the archived grid and 24-phase orbit in `data/` and verify their outputs against `reference/`, while `spectrum24` independently checks the rebuilt orbit against `data/orbit.npz`. The `figures` command always plots from `reference/`.

## Numerical notes

- Baseline parameters are loaded from `data/parameters.json`. The hybrid solver uses a 1/24-year time step, fine age bins up to 40 yr, annual bins from 40 to 800 yr, and an analytic tail closure. Internal states use `float64`, while selected annual map snapshots are stored in `float32`.
- The active network comprises 7,104 patches (6,920 transmission-capable and 184 transmission-free). On the 24-phase grid, fixed power iteration (40 steps for T0, 45 for R0) yields T0 = 0.743567, R0 = 64.6646, and the necessary relative-fecundity bound 0.134487. The reported orbit residual tracks convergence of the nonlinear fixed-point iteration.
- Control reproduction numbers and kernel-sensitivity checks use adjacent-phase averaging and 50 power iterations, giving a no-control value of 64.6867 (both discretizations round to 64.7). In `management.json`, `local_mask_count` and `local_mask_pct` report only spatially localized masks, whereas `table03.csv` reports total treated coverage including network-wide interventions.
- The five calibration runs evaluate local likelihood sensitivity around the baseline reference pair (the first entry) rather than performing a joint maximum-likelihood optimization. `quick` checks the baseline NLL from the archived `float32` annual fields, whereas `calibration` uses double-precision solver output.
- Field data are split temporally into 594 calibration visits (2013–2018) and 472 validation visits (2019–2024), sharing 158 repeat sites. Figure 6 plots the last visit per site within each period using protocol-specific predictions. Figure 7 uses all validation visits, combining FIA and GRYN estimates by inverse-variance weighting on the logit scale against tree-weighted reference-scale predictions (five-zone RMSE = 9.2877 percentage points).
- In Figure 5, 968 patches are seeded from observed live stands (922 of which exceed the 1,000 trees/km² display threshold at year 0), expanding to 4,091 patches by year 160; the sixth panel shows the periodic mean of the disease-free solution. Figure 8 seeds 212 infected patches (204 meeting the 12-tree detection cutoff in 2021, rising to 2,456 in 2039). Figure 9 tracks the model-based regeneration indicator Theta(C) >= 0.5 along the coupled baseline simulation, falling from 3,208 to 1,235 patches over 2021–2039.
