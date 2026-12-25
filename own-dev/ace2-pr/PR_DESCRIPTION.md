# Add HiRO-ACEv2 and ACE2.5-ERA5: stochastic ACE2 models, HiROv2 downscaler, data sources, and coupling example

## Summary

This PR adds the two components of [HiRO-ACEv2](https://huggingface.co/allenai/HiRO-ACEv2)
(`allenai/HiRO-ACEv2` on Hugging Face), the three released
[ACE2.5-ERA5](https://huggingface.co/allenai/ACE2.5-ERA5) checkpoints, and a coupled
example that runs HiRO-ACEv2 together.

- **Shared stochastic base** (`earth2studio/models/px/stochastic.py`): `StochasticACE2Base`
  subclasses `ACE2ERA5` and holds the reproducible-noise logic that used to live in
  `ACE2SXSHiELD`:
  - `set_rng`, with per-step seeds derived from the rollout seed (`_indexed_seed`);
  - `_fork_global_rng`, which seeds torch, CUDA, numpy and Python RNGs for one call;
  - the rollout seed and step index kept in the state, so a rollout can be replayed.
- **`ACE2SXSHiELD`** (`earth2studio/models/px/ace2s_xshield.py`): prognostic wrapper for
  ACE2S-X-SHiELD, a stochastic 1-degree atmosphere emulator trained on a coarsened GFDL
  X-SHiELD simulation. It steps every 6 hours. It is now a thin subclass of
  `StochasticACE2Base` that adds the default package (`hf://allenai/HiRO-ACEv2`) and default
  sources.
- **ACE2.5-ERA5** (`earth2studio/models/px/ace2p5.py`): `ACE2p5ERA5Base` plus three concrete
  models that share the stochastic base:
  - `ACE2p5ERA5`: `ace2.5-era5.tar`, 1° daily, 24 h step;
  - `ACE2p5ERA5_6H`: `ace2.5-era5-6h.tar`, 1° 6-hourly, 6 h step;
  - `ACE2p5ERA5_4Deg`: `ace2.5-era5-4deg.tar`, 4° daily, 24 h step, on the new
    `gaussian-4deg` grid.

  The default package is `hf://allenai/ACE2.5-ERA5`. `ACE2.py` now reads its grid from a
  class attribute (`_GRID`), so the 4° model can change it.
- **`ACE2p5ERA5Data`** (`earth2studio/data/ace2_5.py`): reads the ACE2.5-ERA5 reference
  Zarr stores from `hf://buckets/allenai/ACE2.5-ERA5-reference-data` with `xr.open_zarr`.
  Stores: `1deg-daily`, `1deg-6hourly`, `4deg-daily`. Initial conditions and forcing both come
  from the same store, so there is no `mode` argument.
- **Grid** (`earth2studio/grids/__init__.py`): `gaussian-4deg`, 45x90, Gaussian latitudes and
  longitudes at 2° offset with a 4° step.
- **Lexicon** (`earth2studio/lexicon/ace.py`, `base.py`):
  - `ewss` -> `eastward_surface_stress`, `nsss` -> `northward_surface_stress`;
  - `*_mean` outputs (`sp_mean`, `t2m_mean`, `q2m_mean`, `u10m_mean`, `v10m_mean`,
    `wind10m_mean`, `skt_mean`), each with an `E2STUDIO_VOCAB` description.
- **HiROv2** (`earth2studio/models/dx/hirov2.py`): diagnostic downscaler, a mixture of
  two diffusion experts. It maps coarse precipitation, 10 m winds and sea-level pressure
  on a 1-degree grid to a 32x finer grid (about 3 km) for one region, with
  `number_of_samples` ensemble members. The region is a slice of the `gaussian-f90` grid
  (`lat_extent` / `lon_extent`). Patches are tiled with overlap and averaged. Static
  topography fields in the checkpoint are sliced per patch. `use_apex_gn` is disabled
  (fme's own fallback), so `apex` is not required.
- **`ACE2SXSHiELDData`** (`earth2studio/data/ace2.py`): data source for the published
  X-SHiELD initial conditions (2014, 2023) and forcing (2014-2023). The files use Julian
  `cftime` labels, so the data source maps them to `datetime64` before selecting.
- **Lexicon additions for HiRO** (`msl` -> `PRMSL`, HiROv2 input; `frzp` ->
  `total_frozen_precipitation_rate`, an ACE2S-X-SHiELD output that was not mapped).
- **Example** `examples/03_downscaling/05_hiro_acev2.py`: couples ACE2S-X-SHiELD to HiROv2
  with `CoupledRunner` and a `NearestRegridder`, runs one 6-hour step from 2014-01-01 and
  writes each model's output to its own store.
- Exports, docs (`models_px.md`, `models_dx.md`, `install_options.yml`), conformance
  registration, and the CHANGELOG entry.

## Dependencies

- **No new extras and no new PyPI packages.** All models use the existing `ace2` extra.
- **Changed:** the `ace2` extra's `fme` git pin moves to ace tag `v2026.10.0`
  (`8935f50b630f7aaf68702fbb61c154159f28678a`). The ACE2.5 6-hourly and 4° checkpoints do not
  load on `v2026.8.1` (`89cf37e`), which this branch had pinned before. The earlier pin
  `e211cad` (fme 2026.1.1) cannot load ACE2S-X-SHiELD. The `[tool.uv.sources]` entry for
  `fme` is kept, limited to the `ace2` extra, and `samudrace` is unchanged (`fme==2026.4.0`).
- **Changed:** the `huggingface-hub` minimum moves from `>=0.27.0` to `>=1.6.0`. I bisected the
  floor: `hf://buckets/` paths list correctly from 1.6.0 upward and fail with "repository not
  found" on 1.5.0 and earlier.
- **`uv.lock`:** the diff covers the `fme` pin change, the `huggingface-hub` specifier, and a
  new `zarrs` 0.2.3 package entry. Locking was done with `uv add --no-sync` and a
  Python 3.12 interpreter; the default-interpreter resolution issue is listed under Known issues.

## Testing

### CI parity checks (pinned tool versions from `.pre-commit-config.yaml`)

- `black` 26.10.1 (`make format`): all 14 changed or new Python files unchanged.
- `ruff` 0.17.1, `pyupgrade --py310-plus`, trailing-whitespace, end-of-file and debug-statement
  hooks, `name-tests-test`: clean on changed files.
- `mypy` 2.4.0 with the hook's `--ignore-missing-imports --scripts-are-modules` on the hook's
  file scope (246 files, excluding `earth2studio/models/nn` and other excluded paths): no issues.
- `interrogate` 1.7.0 (docstring coverage): 100% on `earth2studio`.
- `test/_license/header_check.py`: all 655 files have valid headers.
- `markdownlint-cli` 0.49.1 on `CHANGELOG.md` and `docs/modules/models_px.md`: no findings.
- `uv lock --check`: lock is up to date.
- Docs: `docs/generate_api.py`, `generate_catalog.py`, `generate_install_options.py`,
  `generate_scorecard.py`, `generate_gallery.py` run cleanly. `zensical build --clean` finished,
  with the two existing warnings (`specs/E2S-06_MODEL_CONTRACT_SPEC.md` and a griffe note in
  `dlesym_v0_isccp_era5.py`), neither from this PR. The ACE2.5 API pages rendered.
- CI test wiring: `tox.ini`'s `test-px-models-conflicts` ACE2 block only ran `test_ace2.py`.
  This PR adds `test_ace2s_xshield.py`, `test_ace2p5.py`, `test/models/dx/test_hirov2.py` and
  `test/data/test_ace2_5.py` to that block, so the ACE2.5 and HiRO tests run in CI.

### Suites mirrored from CI (GPU node, fme `v2026.10.0`)

- Base suite (`test/io`, `test/run`, `test/utils/test_coords.py`, `test/utils/test_imports.py`,
  `test/models/test_auto_models.py`, `test/models/test_batch.py`,
  `test/models/test_conformance.py`, `test/models/test_model_conformance.py`,
  `test/models/test_coordinate_signatures.py`, `test/models/test_xarray_execution.py`):
  1182 passed, 63 skipped.
- `test/models/px` (non-package): 240 passed, 14 skipped, 13 errors. All 13 errors are in
  `test_samudrace.py`, which imports `fme.core.mask_provider` (fme 2026.4.0 only). Samudrace
  conflicts with the `ace2` extra and has no tox environment, so it cannot run in this env.
  This PR does not change samudrace's fme pin.

### GPU (H100, Slurm interactive partition, fme `v2026.10.0`)

Ran on a GPU node from the interactive partition.

- `test/models/px/test_ace2p5.py --package`: **24 passed**. Covers all three ACE2.5-ERA5
  checkpoints: metadata, default sources, checkpoint resolution, replay ignoring later
  `set_rng`, conformance, and a real-checkpoint initialise-and-step with finite output.
- Broad regression with `--package --slow`: **711 passed, 3 skipped**. Covers
  `test/models/px/test_ace2.py` (including `test_ace2era5_package`),
  `test/models/px/test_ace2s_xshield.py`, `test/models/px/test_ace2p5.py`,
  `test/models/dx/test_hirov2.py`, `test/data/test_ace2_era5.py`, `test/data/test_ace2_5.py`
  (including live reads from the ACE2.5 reference bucket), `test/grids`, `test/lexicon`, and
  `test/models/test_model_conformance.py`.
- ACE2.5-ERA5 notebook `own-dev/ace2p5_era5_48h.ipynb` (local, not in this PR): executed on a
  GPU node. One initial time (2023-01-01), 48 h at 6-hourly steps, three members, plotted
  precipitation and 10 m winds at +48 h.

### CPU

- `test/models/px/test_ace2p5.py` and `test/data/test_ace2_5.py` (offline, synthetic Zarr
  store): 31 passed.
- The same set of ACE2/HiRO/data/grid/conformance tests (excluding CUDA-only parameters):
  378 passed, 23 skipped.
- `pytest -m live --slow test/data/test_ace2_5.py`: 3 passed (bucket reads for the three
  stores).

### Earlier HiRO results (fme `v2026.8.1`, before this PR moved the pin)

These were measured before the pin moved to `v2026.10.0`. The regression above shows the HiRO
and ACE2 tests pass on the new pin, but the HiRO example and the ACE2-ERA5 numerics below were
not re-measured.

- `test/models/px/test_ace2.py`: 8 passed on GPU, including `test_ace2era5_package`.
- `test/models/px/test_ace2s_xshield.py`: 4 passed on GPU.
- Real HiROv2 checkpoint: loads in about 2.5 s and gives finite output with the expected
  coordinates (512x544 fine grid for a 16x17 coarse region). Block means are close to the
  constant input for `msl` and `v10m`; this is a sanity check, not a physical validation.
- `examples/03_downscaling/05_hiro_acev2.py`: ran end to end on GPU (one 6-hour step, output
  `(time, lead_time, sample, lat, lon) = (1, 1, 1, 512, 544)`).
- A local notebook (not in this PR) ran the coupled pair for 48 hours from 2014-01-01 with three
  HiROv2 members over the Pacific Northwest.

### ACE2-ERA5 data download

`pytest -m live test/data/test_ace2_era5.py` on the login node, with `fme` 2026.8.1: 12 passed,
3 deselected. Covers forcing fetches (2001), initial-condition fetches (2001 and 2020), cache
on/off (1979), and the CO2 override.

### ACE2-ERA5 numerics (`conserve_dry_air`)

The packaged ACE2-ERA5 checkpoint stores `conserve_dry_air: true` on its atmosphere corrector.
fme 2026.8.1 still implements that flag, but the reference changed: 2026.1.1 corrects each step
against the previous state, and 2026.8.1 pins the global-mean dry-air mass to the initial
condition, carrying that reference in `CorrectorState`.

Compared on an H100, same wrapper, checkpoint, 2020-01-01 initial condition and forcing. fme
2026.1.1 (torch 2.5.1) against fme 2026.8.1 (torch 2.15). Largest absolute difference is surface
pressure: max 4.6 Pa after one 6-hour step (mean 0.45 Pa), max 18.8 Pa after the second step
(mean 0.71 Pa). These numbers are for 2026.8.1, not the current `v2026.10.0` pin.

## Known issues and review notes

- **ACE2-ERA5 numbers move.** Surface pressure shifts by a few pascals after one step and by about
  20 Pa after two (measured against 2026.1.1, see above). The current `v2026.10.0` pin has not been
  compared to 2026.8.1 for ACE2-ERA5; re-validate results that depend on exact ACE2-ERA5 values.
- **ACE2.5 `mode` argument dropped.** `ACE2p5ERA5Data` reads one store for both initial conditions
  and forcing. A separate mode would be needed only if the two should come from different stores.
- **ACE2.5 outputs have not been validated physically.** The tests check finite output, lead
  times, and seeded reproducibility. Compare against published ACE2.5 evaluations before relying on
  the numbers.
- **`uv.lock` resolution on Python 3.14.** A fresh `uv lock` on the default interpreter fails with a
  torch conflict in the `all` extra: `cbottle` requires `earth2grid==2025.11.1+torch215` (torch 2.15),
  while `weathermesh-5c` requires torch below 2.14. This predates this PR; the `fme` change only
  makes it visible. Maintainers may need to relax the `all` extra or pin `earth2grid` differently.
- **Constant-field validation only for HiROv2.** Output calibration (for example, precipitation units
  and amplitude) should be checked against real coarse fields.
- **Scope of the HiRO example.** It runs one 6-hour step. It is not a multi-day forecast.
- **Duplicate RNG helpers in HiROv2.** `earth2studio/models/dx/hirov2.py` still has its own
  `_fork_global_rng`/`set_rng`. It can move to the shared helper in `stochastic.py` in a follow-up.

## Suggested title

`[E2S 1.0] Add HiRO-ACEv2 and ACE2.5-ERA5: stochastic ACE2 models, HiROv2, and a coupling example`
