# Data sources and archive contents

This archive provides processed environmental layers, aggregated survey tables, and numerical reference outputs. Raw third-party downloads, observer metadata, and original plot identifiers are omitted; users reusing underlying datasets should cite and follow the terms of the original providers.

## Source datasets

- **USDA Forest Service, Forest Inventory and Analysis (FIA).** [FIA DataMart](https://research.fs.usda.gov/products/dataandtools/fia-datamart), PLOT and TREE tables for Idaho, Montana, and Wyoming. Plots with status 1 or 2 are joined via `PLOT.CN = TREE.PLT_CN`. Rust prevalence counts use 2013–2024 measurements of live whitebark pine (species code 101, `STATUSCD = 1`, diameter >= 5 in) in Idaho and Montana, counting blister rust (damage code 26000) once per tree if recorded in any of the three damage-agent fields. Published FIA coordinates are fuzzed by the agency.
- **Greater Yellowstone Network (GRYN), National Park Service.** Volk, A. R., Shanahan, E. K., Legg, K. L., and Daley, R. (2026). *Interagency whitebark pine monitoring in the Greater Yellowstone Ecosystem: 2004–2025 — data package (PUBLIC).* [DOI: 10.57830/2317820](https://doi.org/10.57830/2317820). Live whitebark pine records from 2013–2024 with explicit yes/no blister-rust status are aggregated by transect and survey year and assigned to public PLSS first-division centroids. In model comparisons, the 20-year age threshold defines the modeled observable stand stratum matching field survey diameter limits.
- **Occurrence records.** Whitebark pine records from [GBIF](https://www.gbif.org/) and [iNaturalist](https://www.inaturalist.org/) were used to build the host suitability layer and initial occupied patch set; two 2017–2021 iNaturalist rust observations also enter the candidate seed patches for the Figure 8 spread experiment (excluded from calibration and validation likelihoods). Only aggregated patch indices are redistributed here, and fresh queries to live databases may differ slightly over time.
- **PRISM Group, Oregon State University.** [1991–2020 climate normals](https://prism.oregonstate.edu/normals/) at 30-arcsec resolution (accessed 15 November 2026), used to derive dimensionless suitability surfaces without redistributing the underlying climate grids.
- **U.S. Geological Survey, 3D Elevation Program (3DEP).** [USGS 3DEP](https://www.usgs.gov/3d-elevation-program) elevation raster downloaded via The National Map elevation service (`elevation.nationalmap.gov`) on the 0.01° study grid (650 × 900) and used to derive elevation (`dem`), slope, and topographic position index (`tpi`).
- **Administrative boundaries.** Public U.S. state boundary polygons for Idaho, Montana, and Wyoming (`PublicaMundi/MappingAPI` `us-states.json`, derived from U.S. Census Bureau boundaries), used to clip `in_study_mask` and draw state outlines on the manuscript maps.

## Files in `data/`

All NumPy arrays store plain numeric or Boolean dtypes and load with `numpy.load(..., allow_pickle=False)`. Active patches are indexed from 0 in row-major order (north to south, west to east) across 43–49° N, 117.5–108.5° W (negative longitudes). Records falling outside this bounding box are dropped during host-seed indexing.

| File | Description |
|---|---|
| `surfaces.npz` | Four 600 × 900 grids at 0.01° resolution: subalpine candidate mask, host suitability `qh`, pathogen climatic hazard `qz`, and composite disease suitability `qe`. |
| `network.npz` | Coarse 120 × 180 grids, masks (`active_mask`, `core_mask` for transmission-capable patches, `refugia_mask` for transmission-free patches), cell centers, subpixel counts, and 7,104-element patch vectors. |
| `sampling.npz` | Coordinates for Figure 2: 811 FIA plot centroids and 134 GRYN transect centroids rounded to 0.05° patch centers, plus 5,000 subalpine background cell centers. |
| `visits.csv` | 1,066 calibration and validation visits with survey program (`src`), local `site_id`, `year`, geographic `zone`, patch index `pidx`, trees examined (`m`), infected trees (`y`), detection indicator (`y_det`), `is_fia`, inverse design-effect weight (`deff_wt`, 1/2.5 or 1/6), and `offset_sample` (Idaho/Montana calibration visits in Z5). |
| `inventory.csv` | Active-patch FIA host inventory grouped by published coordinate, storing latest `MEASYEAR`, `pidx`, and cumulative presence indicators for any whitebark pine and live whitebark pine (used for Figure 5). |
| `occurrences.npz` | Unique patch index arrays for 2013–2021 host presence (`host`, `transects`) and supplementary rust seed patches (`rust`). |
| `spatial_adjustment.npy` | 7,104-element Gaussian-kernel spatial adjustment (55 km bandwidth, prior weight 8, weighted by tree counts times `deff_wt`) added to the refitted 2013–2016 prior logit. Because visit coordinates are withheld from `visits.csv`, this vector is precomputed; `survey.initial_component(..., adjustment=True)` reproduces it when raw `lat`/`lon` columns are supplied. |
| `parameters.json` | Scalar baseline parameters and seasonal phases (time and age in years, phases as fractions of one year, dispersal scales `u_*` in km²). |
| `orbit.npz` | Precomputed 24-phase disease-free periodic solution (`bJ_star`, `S_star`, `Nc_star`, `B_star`) and quadrature weights (`W_J`, `W_A`, `W_phi`, `W_inf_tensor`), reproducible via `python run.py spectrum24`. |

## Optional upstream suitability reconstruction

Subalpine candidate cells require elevation >= 1,200 m, annual precipitation >= 340 mm, and mean July temperature <= 20.5 °C within the study domain. Aggregating 5 × 5 fine cells into 0.05° patches requires at least 3 candidate cells and mean `qh` >= 0.10 (averaged over candidate cells); patches with mean `qz` < 0.25 are assigned `qe = 0`. Planar distances use a 46° reference latitude.

With external aligned climate rasters and raw host occurrence CSV files available locally, the suitability layers can be reconstructed and verified against `data/surfaces.npz` and `data/sampling.npz` via:

```sh
python -B src/environment.py aligned_features.npz host_records.csv
```

The input archive must provide 650 × 900 grids at 0.01° spanning 43–49.5° N and 117.5–108.5° W with keys `in_study_mask`, `dem`, `slope`, `tpi`, `ppt_ann`, `ppt_07`, `ppt_08`, `ppt_09`, `tmean_ann`, `tmean_07`, `tmin_01`, `vpdmax_09`, `tmean_AS` (Aug–Sep mean temperature), and `seasonality` (July mean minus January minimum temperature), in standard metric units (°C, mm, m, hPa). The host CSV must contain `decimalLatitude` and `decimalLongitude` in original record order. The script thins occurrences on a 0.1° grid, samples 5,000 background cells (seed 42), and blends a spline-logistic model with the biophysical score.

## Files in `reference/`

- `thresholds.json` and `convergence.json`: reference values for dispersal kernels, seasonal bounds, spectral thresholds, phase refinement, and 40-year single-patch convergence (`_quad` keys denote numerical age quadrature with the analytic tail term).
- `calibration.json` and `baseline.npz`: the five calibration candidate pairs with weighted losses and 2018 mean prevalence, plus annual 2013–2050 fields for all 7,104 patches (`snap_prev_i_a20` stores modeled infectious prevalence for ages >= 20 yr).
- `stands.npz` and `spread.npz`: the 161-year disease-free trajectory (`t = 0..160`), periodic mean density, six coupled snapshots for 2021–2039, and the 19-year spread forecast initialized in 2021 (densities in trees/km²; prevalence and regeneration response as fractions).
- `relay.json` and `lhs.npz` / `sensitivity.json`: 600-year single-patch scans and network relay trajectories (Figure 4), together with the 500 × 11 Latin hypercube multipliers (seed 2026, range 0.8–1.2), simulation outputs, PRCCs, and kernel sensitivity values (Figure 10a).
- `management.json`: end-of-2024 summary, annual outcomes for scenarios S0–S5b, roguing and buffer sweeps, and three 10-year delayed-start simulations beginning in 2035 (percentage fields end in `_pct`).
