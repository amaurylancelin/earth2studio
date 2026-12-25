# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Score physical consistency during a rollout and keep only the score series.

The 48 initial conditions and the seed match the FCN3 2025 scorecard. Forecast
fields are not stored. One restart frame per initial condition is overwritten
each step and removed when that initial condition finishes.
"""

from __future__ import annotations

import os

os.environ.setdefault("EARTH2STUDIO_ARRAY_BACKEND", "numpy")

import argparse
import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from loguru import logger

from earth2studio.data import ARCO_ERA5, fetch_data
from earth2studio.grids import infer_grid
from earth2studio.models.dx import DerivedSurfacePressure
from earth2studio.run._fields import map_field
from earth2studio.statistics import (
    balance_rmse,
    energy_integrand,
    hydrostatic_column,
    pressure_integral,
    spatial_mean,
    zonal_wind_max,
)
from earth2studio.statistics.physics import GRAVITY

ROOT = Path(
    "/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/"
    "users/alancelin/other-devs/physmetrics/campaign"
)
SEED = 42
START_TIMES = [
    f"2025-{month:02d}-{day:02d} {hour:02d}:00:00"
    for month in range(1, 13)
    for day, hour in ((1, 0), (8, 6), (15, 12), (22, 18))
]
CAMPAIGNS = {
    "14d": {
        "nsteps": 56,
        "members": 16,
        "models": ("wn2", "aurora", "fcn3", "atlas"),
    },
    "4mo": {
        "nsteps": 480,
        "members": 1,
        "models": ("wn2", "aurora", "fcn3", "atlas", "sfno"),
    },
}


def main() -> None:
    """Score one model, or rebuild the campaign HTML from scores already on disk."""
    args = _parse()
    campaign = CAMPAIGNS[args.campaign]
    if args.html_only:
        from report_page import write_page

        write_page(ROOT / args.campaign, args.campaign)
        return
    if args.complete_check:
        done = _campaign_complete(
            args.campaign,
            args.model,
            args.shard_index,
            args.shard_count,
        )
        raise SystemExit(0 if done else 1)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("This rollout needs a CUDA device.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nsteps = args.nsteps if args.nsteps is not None else int(campaign["nsteps"])
    members = args.members if args.members is not None else int(campaign["members"])
    times = START_TIMES[:1] if args.smoke else list(START_TIMES)
    if args.shard_count > 1:
        times = [
            stamp
            for index, stamp in enumerate(times)
            if index % args.shard_count == args.shard_index
        ]
    if args.ic:
        times = [args.ic]
    if args.smoke:
        nsteps = min(nsteps, 2)
        members = min(members, 2)
    out = ROOT / args.campaign / args.model
    out.mkdir(parents=True, exist_ok=True)
    shard = (
        f", shard {args.shard_index}/{args.shard_count}"
        if args.shard_count > 1
        else ""
    )
    logger.info(
        f"{args.model} {args.campaign}: {len(times)} ICs, {members} members, {nsteps} steps{shard}"
    )
    model = _load(args.model, device)
    model.eval()
    source = ARCO_ERA5(cache=True, verbose=False)
    def publish() -> None:
        try:
            import importlib

            import report_page

            # A long job keeps this process alive. Reload so an edit of the
            # page template is picked up on the next refresh.
            importlib.reload(report_page)
            report_page.write_page(ROOT / args.campaign, args.campaign)
        except Exception as exc:  # noqa: BLE001 - a page refresh must not stop the rollout
            logger.warning(f"HTML refresh failed: {exc}")

    batch = args.member_batch or members
    for index, init in enumerate(times):
        stamp = out / _stamp(init)
        if batch >= members:
            _roll_init(
                model,
                source,
                init,
                nsteps,
                members,
                SEED + index * 10007,
                stamp,
            )
        else:
            parts = []
            for start in range(0, members, batch):
                count = min(batch, members - start)
                part = stamp.with_name(f"{stamp.name}.m{start}")
                parts.append(part)
                _roll_init(
                    model,
                    source,
                    init,
                    nsteps,
                    count,
                    SEED + index * 10007 + start,
                    part,
                )
            _merge_members(stamp, parts)
        publish()
    try:
        write_page(ROOT / args.campaign, args.campaign)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Final HTML refresh failed: {exc}")


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", choices=tuple(CAMPAIGNS), required=True)
    parser.add_argument("--model", choices=("wn2", "aurora", "fcn3", "atlas", "sfno"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument(
        "--complete-check",
        action="store_true",
        help="Exit 0 when every initial condition for this model is finished.",
    )
    parser.add_argument("--nsteps", type=int, default=None)
    parser.add_argument("--members", type=int, default=None)
    parser.add_argument(
        "--member-batch",
        type=int,
        default=None,
        help="Members per forward pass. Smaller batches avoid running out of GPU memory.",
    )
    parser.add_argument("--ic", default=None)
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Take initial conditions whose list index equals index mod shard-count.",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="Split the 48 scorecard ICs across independent GPU workers.",
    )
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if not args.html_only and args.model is None:
        parser.error("--model is required")
    if args.complete_check and args.model is None:
        parser.error("--model is required")
    if args.shard_count < 1:
        parser.error("--shard-count must be at least 1")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must satisfy 0 <= index < shard-count")
    return args


def _load(name: str, device: torch.device) -> torch.nn.Module:
    if name == "fcn3":
        from earth2studio.models.px import FCN3

        model = FCN3.load_model(FCN3.load_default_package())
    elif name == "aurora":
        from earth2studio.models.px import Aurora1p5Ensemble_6h

        model = Aurora1p5Ensemble_6h.load_model(
            Aurora1p5Ensemble_6h.load_default_package()
        )
    elif name == "wn2":
        from earth2studio.models.px import WeatherNext2Cyclones

        model = WeatherNext2Cyclones.load_model(
            WeatherNext2Cyclones.load_default_package(),
            track_cyclones=False,
        )
    elif name == "atlas":
        from earth2studio.models.px import AtlasCRPS

        model = AtlasCRPS.load_model(AtlasCRPS.load_default_package())
    elif name == "sfno":
        from earth2studio.models.px import SFNO

        model = SFNO.load_model(SFNO.load_default_package())
    else:
        raise KeyError(name)
    return model.to(device)


def _merge_members(stem: Path, parts: list[Path]) -> None:
    stores = [np.load(Path(str(part) + ".npz"), allow_pickle=True) for part in parts]
    count = min(int(store["lead_hours"].shape[0]) for store in stores)
    failed = [store for store in stores if bool(store["failed"])]
    arrays: dict[str, np.ndarray] = {
        "lead_hours": np.asarray(stores[0]["lead_hours"][:count], dtype=np.float64),
        "failed": np.asarray(bool(failed)),
        "failed_lead": np.asarray(
            min(float(store["failed_lead"]) for store in failed) if failed else np.nan
        ),
    }
    if "layers" in stores[0].files:
        arrays["layers"] = stores[0]["layers"]
    for key in stores[0].files:
        if not (key.startswith("model_") or key.startswith("era_")):
            continue
        chunks = [np.asarray(store[key][:count]) for store in stores if key in store.files]
        arrays[key] = chunks[0] if key.startswith("era_") else np.concatenate(chunks, axis=1)
    _dump(Path(str(stem) + ".npz"), _saved_from_arrays(arrays))


def _saved_from_arrays(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    saved = _empty_scores()
    saved["lead_hours"] = arrays["lead_hours"]
    saved["failed"] = arrays["failed"]
    saved["failed_lead"] = arrays["failed_lead"]
    if "layers" in arrays:
        saved["layers"] = arrays["layers"]
    for key, value in arrays.items():
        if key.startswith("model_") or key.startswith("era_"):
            saved["series"][key] = [value[index] for index in range(value.shape[0])]
    return saved


def _stamp(init: str) -> str:
    return init.replace("-", "").replace(":", "").replace(" ", "T")


def _campaign_complete(
    campaign: str,
    model: str,
    shard_index: int = 0,
    shard_count: int = 1,
) -> bool:
    spec = CAMPAIGNS[campaign]
    out = ROOT / campaign / model
    nsteps = int(spec["nsteps"])
    members = int(spec["members"])
    times = list(START_TIMES)
    if shard_count > 1:
        times = [
            stamp
            for index, stamp in enumerate(times)
            if index % shard_count == shard_index
        ]
    for init in times:
        stem = out / _stamp(init)
        if stem.with_suffix(".restart.pt").exists() or any(
            stem.parent.glob(f"{stem.name}.m*")
        ):
            return False
        score_path = stem.with_suffix(".npz")
        if not score_path.exists():
            return False
        if not _scores_file_complete(score_path, nsteps, members):
            return False
    return True


def _scores_file_complete(path: Path, nsteps: int, members: int) -> bool:
    """Lightweight completion check without loading full metric series."""
    with np.load(path, allow_pickle=True) as payload:
        failed = bool(payload["failed"])
        hours = np.asarray(payload["lead_hours"])
        if failed:
            return True
        if hours.size < nsteps + 1:
            return False
        model_keys = [key for key in payload.files if key.startswith("model_")]
        if not model_keys:
            return True
        sample = np.asarray(payload[model_keys[0]])
        if sample.ndim < 2:
            return True
        stored = int(sample.shape[1])
        return stored in (0, members)


def _model_device(model: torch.nn.Module) -> torch.device:
    buffer = getattr(model, "device_buffer", None)
    if isinstance(buffer, torch.Tensor):
        return buffer.device
    return next(model.parameters()).device


def _tensors_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_tensors_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_tensors_to_device(item, device) for item in value]
    latents = getattr(value, "latents", None)
    if latents is not None:
        value.latents = _tensors_to_device(latents, device)
    return value


def _roll_init(
    model: Any,
    source: ARCO_ERA5,
    init: str,
    nsteps: int,
    members: int,
    seed: int,
    stem: Path,
    on_step: Any = None,
) -> None:
    score_path = Path(str(stem) + ".npz")
    restart_path = Path(str(stem) + ".restart.pt")
    saved = _load_scores(score_path)
    if saved is not None and _stored_members(saved) not in (0, members):
        logger.info(f"{stem.name} was scored with a different member count; starting over")
        score_path.unlink(missing_ok=True)
        restart_path.unlink(missing_ok=True)
        saved = None
    if saved is not None and _finished(saved, nsteps):
        logger.success(f"{stem.name} already has {nsteps} steps")
        return
    if hasattr(model, "set_rng"):
        model.set_rng(seed)
    if saved is not None and bool(saved["failed"]):
        logger.info(f"{stem.name} already failed at lead {saved['failed_lead'].item()}")
        return
    diagnostic = _pressure_diagnostic(source, model, init)
    if saved is not None and restart_path.exists():
        payload = torch.load(restart_path, map_location="cpu", weights_only=False)
        state = _tensors_to_device(payload["state"], _model_device(model))
        forecast, state = model.step(payload["forecast"], state)
        next_lead = int(saved["lead_hours"].size)
        logger.info(f"Resume {stem.name} at step {next_lead}")
    else:
        initial = _initial(model, source, init, members)
        saved = _empty_scores()
        _record(diagnostic, source, model, init, _analysis(initial), saved, lead=0)
        _dump(score_path, saved)
        if nsteps == 0 or bool(saved["failed"]):
            return
        forecast, state = model.initialize(initial)
        next_lead = 1
    while next_lead <= nsteps:
        _record(diagnostic, source, model, init, forecast, saved, lead=next_lead)
        _dump(score_path, saved)
        _dump_restart(restart_path, forecast, state)
        logger.info(f"{stem.name} lead {next_lead}/{nsteps}")
        if on_step is not None and next_lead % 12 == 0:
            on_step()
        if next_lead % 24 == 0:
            gc.collect()
        if bool(saved["failed"]) or next_lead == nsteps:
            break
        forecast, state = model.step(forecast, state)
        next_lead += 1
    restart_path.unlink(missing_ok=True)


def _initial(model: Any, source: ARCO_ERA5, init: str, members: int) -> xr.DataArray:
    signature = model.input_coords()
    fetched = fetch_data(
        source,
        time=np.array([np.datetime64(init)]),
        variable=np.asarray(signature.coords["variable"].values, dtype=object),
        lead_time=np.asarray(signature.lead_time.values),
        device="cpu",
        target_grid=infer_grid(signature),
    )
    field = map_field(fetched, signature)
    if "batch" not in field.dims:
        field = field.expand_dims(batch=[0])
    if members > 1:
        field = xr.concat([field.isel(batch=0)] * members, dim="batch")
        field = field.assign_coords(batch=np.arange(members))
    return field.transpose(
        "batch",
        *[dim for dim in signature.dims if dim != "batch" and dim in field.dims],
    )


def _record(
    diagnostic: Any,
    source: ARCO_ERA5,
    model: Any,
    init: str,
    forecast: xr.DataArray,
    saved: dict[str, Any],
    lead: int,
) -> None:
    frame = _frame(forecast)
    hours = float(lead * 6)
    if not _finite(frame):
        saved["failed"] = np.array(True)
        saved["failed_lead"] = np.array(hours)
        logger.warning(f"Non-finite state at lead {hours} h")
        return
    valid = np.datetime64(init) + np.timedelta64(int(hours), "h")
    model_scores = _score(frame, diagnostic)
    era = _era_frame(source, model, frame, valid)
    era_scores = _score(era, diagnostic) if era is not None else {}
    saved["lead_hours"] = np.append(saved["lead_hours"], hours)
    _append_pair(saved, model_scores, era_scores, "ensemble" in frame.dims)
    saved["failed"] = np.array(False)


def _analysis(forecast: xr.DataArray) -> xr.DataArray:
    from earth2studio.models.px.utils import initial_condition

    return initial_condition(forecast)


def _frame(forecast: xr.DataArray) -> xr.DataArray:
    frame = forecast.isel(time=0) if "time" in forecast.dims else forecast
    if "lead_time" in frame.dims:
        frame = frame.isel(lead_time=-1, drop=True)
    if "batch" in frame.dims:
        frame = frame.rename(batch="ensemble")
    return frame


def _finite(frame: xr.DataArray) -> bool:
    names = [
        str(name)
        for name in frame.coords["variable"].values
        if _scored_name(str(name))
    ]
    checked = frame.sel(variable=np.array(names, dtype=object)) if names else frame
    values, _ = checked.e2s.to_torch()
    if bool(torch.isfinite(values).all()):
        return True
    if "variable" in checked.dims:
        for name in names or [str(item) for item in checked.coords["variable"].values]:
            sample, _ = checked.sel(variable=name).e2s.to_torch()
            if not bool(torch.isfinite(sample).all()):
                logger.warning(f"{name} is non-finite")
    return False


def _scored_name(name: str) -> bool:
    if name in {"sp", "msl", "tcwv", "u50"}:
        return True
    return len(name) > 1 and name[0] in "uvztq" and name[1:].isdigit()


def _era_frame(
    source: ARCO_ERA5, model: Any, frame: xr.DataArray, valid: np.datetime64
) -> xr.DataArray | None:
    names = [
        str(name) for name in frame.coords["variable"].values if _scored_name(str(name))
    ]
    if not names:
        return None
    try:
        fetched = fetch_data(
            source,
            time=np.array([valid]),
            variable=np.array(names, dtype=object),
            lead_time=np.array([np.timedelta64(0, "h")]),
            device="cpu",
            target_grid=infer_grid(model.input_coords()),
        )
    except Exception as exc:  # noqa: BLE001 - a missing ERA5 name omits that time
        logger.warning(f"ERA5 fetch failed at {valid}: {exc}")
        return None
    fetched = fetched.isel(time=0, lead_time=0, drop=True)
    return map_field(
        fetched,
        {
            "lat": np.asarray(frame.lat.values),
            "lon": np.asarray(frame.lon.values),
            "variable": np.array(names, dtype=object),
        },
    )


def _pressure_diagnostic(source: ARCO_ERA5, model: Any, init: str) -> Any:
    signature = model.input_coords()
    names = {str(name) for name in signature.coords["variable"].values}
    if "sp" in names:
        return "sp"
    levels = sorted(
        int(name[1:])
        for name in names
        if name.startswith("z") and name[1:].isdigit() and f"t{name[1:]}" in names
    )
    if "msl" not in names or len(levels) < 2:
        return None
    grid = infer_grid(signature)
    raw = fetch_data(
        source,
        time=np.array([np.datetime64(init)]),
        variable=np.array(["z"]),
        lead_time=np.array([np.timedelta64(0, "h")]),
        device="cpu",
        target_grid=grid,
    )
    raw = raw.isel(time=0, lead_time=0, drop=True)
    if "variable" in raw.dims:
        raw = raw.isel(variable=0, drop=True)
    return DerivedSurfacePressure(
        levels,
        torch.as_tensor(np.asarray(raw.values), dtype=torch.float32),
        {"lat": np.asarray(raw.lat.values), "lon": np.asarray(raw.lon.values)},
    )


def _score(frame: xr.DataArray, diagnostic: Any) -> dict[str, np.ndarray]:
    names = {str(name) for name in frame.coords["variable"].values}
    scored: dict[str, np.ndarray] = {}
    pressure = _surface_pressure(frame, names, diagnostic)
    if pressure is not None and "tcwv" in names:
        vapor = frame.sel(variable="tcwv", drop=True)
        scored["dry_mass"] = _values(spatial_mean()(pressure / GRAVITY - vapor))
        scored["water"] = _values(spatial_mean()(vapor))
        try:
            column = pressure_integral("e")(energy_integrand(frame), pressure)
            scored["energy"] = _values(spatial_mean()(column / GRAVITY))
        except ValueError:
            pass
    if {"u500", "v500", "z500"} <= names:
        scored["geostrophic_500"] = _values(balance_rmse("geostrophic", 500)(frame))
    if {"z500", "z850", "t500", "t850"} <= names:
        scored["hydrostatic_500_850"] = _values(
            balance_rmse("hydrostatic", 500, 850)(frame)
        )
    if "u50" in names:
        scored["u50_jet"] = _values(zonal_wind_max()(frame))
    try:
        column_score = hydrostatic_column()(frame)
        square = column_score.sel(component="mean_square")
        tropical = column_score.sel(component="tropical_mean")
        scored["hydrostatic_mean_square"] = _values(square)
        scored["hydrostatic_tropical"] = _values(tropical)
        scored["layers"] = np.asarray(square.coords["layer"].values, dtype=object)
        mean_square = square.e2s.to_torch()[0].to(torch.float64)
        scored["column_d"] = _values_tensor(torch.sqrt(mean_square.mean(dim=-1)))
    except ValueError:
        pass
    return scored


def _surface_pressure(
    frame: xr.DataArray, names: set[str], diagnostic: Any
) -> xr.DataArray | None:
    if "sp" in names:
        return frame.sel(variable="sp", drop=True)
    if not isinstance(diagnostic, DerivedSurfacePressure):
        return None
    renamed = (
        frame.rename(ensemble="batch")
        if "ensemble" in frame.dims
        else frame.expand_dims(batch=[0])
    )
    pressure = diagnostic(map_field(renamed, diagnostic.input_coords()))
    pressure = pressure.isel(variable=0, drop=True)
    if "ensemble" in frame.dims:
        return pressure.rename(batch="ensemble")
    return pressure.isel(batch=0, drop=True)


def _values(array: xr.DataArray) -> np.ndarray:
    values, _ = array.e2s.to_torch()
    return values.detach().cpu().numpy()


def _values_tensor(values: torch.Tensor) -> np.ndarray:
    return values.detach().cpu().numpy()


def _empty_scores() -> dict[str, Any]:
    return {
        "lead_hours": np.array([], dtype=np.float64),
        "failed": np.array(False),
        "failed_lead": np.array(np.nan),
        "series": {},
    }


def _append_pair(
    saved: dict[str, Any],
    model_scores: dict[str, np.ndarray],
    era_scores: dict[str, np.ndarray],
    ensemble: bool,
) -> None:
    series: dict[str, list[np.ndarray]] = saved["series"]
    for key, value in model_scores.items():
        if key == "layers":
            saved["layers"] = value
            continue
        array = np.asarray(value)
        if key in era_scores:
            reference = np.asarray(era_scores[key])
        else:
            reference = np.full(array.shape[1:] if ensemble else array.shape, np.nan)
        series.setdefault(f"model_{key}", []).append(array)
        series.setdefault(f"era_{key}", []).append(reference)


def _load_scores(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = np.load(path, allow_pickle=True)
    series = {
        key: [payload[key][index] for index in range(payload[key].shape[0])]
        for key in payload.files
        if key.startswith("model_") or key.startswith("era_")
    }
    saved = {
        "lead_hours": np.asarray(payload["lead_hours"], dtype=np.float64),
        "failed": np.array(bool(payload["failed"])),
        "failed_lead": np.array(payload["failed_lead"], dtype=np.float64),
        "series": series,
    }
    if "layers" in payload.files:
        saved["layers"] = payload["layers"]
    return saved


def _stored_members(saved: dict[str, Any]) -> int:
    for steps in saved["series"].values():
        array = np.asarray(steps[0])
        if array.ndim >= 1:
            return int(array.shape[0])
    return 0


def _finished(saved: dict[str, Any], nsteps: int) -> bool:
    hours = saved["lead_hours"]
    if bool(saved["failed"]):
        return True
    return hours.size >= nsteps + 1


def _dump(path: Path, saved: dict[str, Any]) -> None:
    arrays: dict[str, np.ndarray] = {
        "lead_hours": np.asarray(saved["lead_hours"], dtype=np.float64),
        "failed": np.asarray(saved["failed"]),
        "failed_lead": np.asarray(saved["failed_lead"], dtype=np.float64),
    }
    if "layers" in saved:
        arrays["layers"] = np.asarray(saved["layers"], dtype=object)
    for key, steps in saved["series"].items():
        arrays[key] = np.stack(steps, axis=0)
    temporary = path.parent / f"{path.name}.writing.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _dump_restart(path: Path, forecast: xr.DataArray, state: Any) -> None:
    temporary = path.parent / f"{path.name}.writing"
    torch.save(
        {"forecast": forecast, "state": state}, temporary, pickle_protocol=4
    )
    temporary.replace(path)


if __name__ == "__main__":
    main()
