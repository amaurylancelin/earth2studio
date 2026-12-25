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

"""Roll out one unperturbed FCN3 member and store physmetrics channels.

The store keeps ``msl``, ``tcwv`` and ``u,v,t,q,z`` on FCN3's pressure levels.
FCN3 does not bind level-2 component state, so a sidecar next to the Earth2Studio
checkpoint holds the full field and noise state that a restart needs. Re-running
this script continues a partial store from that sidecar.
"""

from __future__ import annotations

import os

# GPU forecasts are copied back to NumPy. This environment has no CuPy, and the
# rollout only needs the host arrays that the zarr store writes.
os.environ.setdefault("EARTH2STUDIO_ARRAY_BACKEND", "numpy")

import argparse
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from loguru import logger

from earth2studio.data import ARCO_ERA5, fetch_data
from earth2studio.io import ZarrBackend
from earth2studio.models.px import FCN3
from earth2studio.models.px.utils import initial_condition
from earth2studio.run._fields import _io_template, map_field
from earth2studio.utils.checkpoint import Checkpoint
from earth2studio.utils.time import to_time_array

LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
DEFAULT_OUTPUT = Path(
    "/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/"
    "users/alancelin/other-devs/physmetrics/fcn3_20240101_60d.zarr"
)


def main() -> None:
    """Load FCN3, fetch the ARCO ERA5 initial condition, and write the zarr store."""
    args = _parse()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit(
            "FCN3 rollout needs a CUDA device. Submit it with Slurm, or pass --allow-cpu."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = args.output
    checkpoint_dir = args.checkpoint or Path(str(output) + ".checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output: {output}")
    logger.info(f"Checkpoint: {checkpoint_dir}")
    logger.info(f"Device: {device}")
    init = to_time_array([args.init])
    sidecar = checkpoint_dir / "fcn3_rollout.pt"
    if _complete(sidecar, output, args.nsteps, str(init[0])):
        logger.success(f"Store already has {args.nsteps + 1} frames at {output}")
        return

    package = FCN3.load_default_package()
    model = FCN3.load_model(package).to(device)
    model.set_rng(args.seed)
    model.eval()
    keep = _keep(model.variables)
    output_coords: OrderedDict[str, np.ndarray] = OrderedDict(
        {"variable": np.array(keep, dtype=object)}
    )
    checkpoint = Checkpoint(
        name=output.name,
        path=checkpoint_dir,
        level=2,
        device=device,
    )
    _rollout(
        model,
        output,
        output_coords,
        init,
        args.nsteps,
        sidecar,
        checkpoint,
        device,
    )


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--nsteps", type=int, default=240)
    parser.add_argument("--init", default="2024-01-01T00:00:00")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.nsteps < 1:
        parser.error("--nsteps must be at least 1")
    return args


def _keep(model_variables: np.ndarray) -> list[str]:
    names = ["msl", "tcwv"]
    names.extend(
        f"{prefix}{level}" for prefix in ("u", "v", "t", "q", "z") for level in LEVELS
    )
    available = {str(name) for name in model_variables}
    missing = [name for name in names if name not in available]
    if missing:
        raise RuntimeError(f"FCN3 package is missing channels: {missing}")
    return names


def _rollout(
    model: Any,
    output: Path,
    output_coords: OrderedDict[str, np.ndarray],
    init: np.ndarray,
    nsteps: int,
    sidecar: Path,
    checkpoint: Checkpoint,
    device: torch.device,
) -> None:
    signature = model.output_coords(model.input_coords())
    template = _io_template(
        signature,
        nsteps,
        leading={"time": np.asarray(init)},
        output_coords=output_coords,
    )
    io = ZarrBackend(str(output))
    io.add_array(template)
    target = nsteps + 1
    saved = _load(sidecar, nsteps, str(init[0]), device) if sidecar.exists() else None
    if saved is not None and not _store_has_frame(output, saved[3]):
        logger.warning("Sidecar is ahead of the zarr store; starting over")
        saved = None
    with checkpoint as session:
        if saved is None:
            logger.info(f"Fetching ARCO ERA5 initial condition at {init[0]}")
            fetched = _initial_condition(model, init)
            ic = initial_condition(fetched)
            if isinstance(ic, tuple):
                raise TypeError("FCN3 initial condition must be a single field")
            _write(io, session, ic, output_coords)
            field: xr.DataArray = fetched
            phase = "ic"
            state: dict[str, Any] | None = None
            frames = 1
            _save(sidecar, field, phase, state, frames, nsteps, str(init[0]))
        else:
            field, phase, state, frames = saved
            logger.info(f"Resuming after {frames} written frames")
        while frames <= nsteps:
            field, phase, state = _advance(model, field, phase, state)
            _write(io, session, field, output_coords)
            frames += 1
            _save(sidecar, field, phase, state, frames, nsteps, str(init[0]))
            logger.info(f"Wrote frame {frames}/{target}")
    io.flush()
    logger.success(f"Store has {target} frames at {output}")


def _initial_condition(model: Any, init: np.ndarray) -> xr.DataArray:
    coords = model.input_coords()
    fetched = fetch_data(
        ARCO_ERA5(),
        time=init,
        variable=np.asarray(coords.coords["variable"].values),
        lead_time=np.asarray(coords.coords["lead_time"].values),
        device="cpu",
    )
    return map_field(fetched, coords)


def _complete(sidecar: Path, output: Path, nsteps: int, init: str) -> bool:
    if not sidecar.exists():
        return False
    payload = torch.load(sidecar, map_location="cpu", weights_only=False)
    frames = int(payload.get("frames", 0))
    if payload.get("nsteps") != nsteps or payload.get("init") != init:
        return False
    return frames >= nsteps + 1 and _store_has_frame(output, frames)


def _store_has_frame(output: Path, frames: int) -> bool:
    if frames < 1 or not output.exists():
        return False
    store = xr.open_zarr(output, consolidated=False)
    try:
        if "msl" not in store:
            return False
        point = {dim: 0 for dim in store["msl"].dims if dim != "lead_time"}
        sample = store["msl"].isel(point)
        if "lead_time" not in sample.dims or sample.sizes["lead_time"] < frames:
            return False
        value = sample.isel(lead_time=frames - 1).values
    finally:
        store.close()
    return bool(np.isfinite(np.asarray(value)).all())


def _advance(
    model: Any,
    field: xr.DataArray,
    phase: str,
    state: dict[str, Any] | None,
) -> tuple[xr.DataArray, str, dict[str, Any]]:
    if phase == "ic":
        forecast, new_state = model.initialize(field)  # type: ignore[operator]
        return forecast, "forecast", new_state
    if state is None:
        raise RuntimeError("A forecast restart needs the saved FCN3 noise state")
    forecast, new_state = model.step(field, state)  # type: ignore[operator]
    return forecast, "forecast", new_state


def _write(
    io: ZarrBackend,
    session: Any,
    field: xr.DataArray,
    output_coords: OrderedDict[str, np.ndarray],
) -> None:
    stored = map_field(field, output_coords)
    io.write(stored)
    lead = stored.coords["lead_time"].values.reshape(-1)[-1]
    session.write(lead_time=str(np.timedelta64(lead, "ns")))


def _save(
    path: Path,
    field: xr.DataArray,
    phase: str,
    state: dict[str, Any] | None,
    frames: int,
    nsteps: int,
    init: str,
) -> None:
    numpy_field = field.e2s.as_numpy()
    payload = {
        "values": np.asarray(numpy_field.values),
        "dims": list(numpy_field.dims),
        "coords": {
            str(name): np.asarray(coord.values)
            for name, coord in numpy_field.coords.items()
            if coord.ndim <= 1
        },
        "attrs": _freeze(dict(numpy_field.attrs)),
        "phase": phase,
        "state": None if state is None else _to_cpu(state),
        "frames": frames,
        "nsteps": nsteps,
        "init": init,
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load(
    path: Path, nsteps: int, init: str, device: torch.device
) -> tuple[xr.DataArray, str, dict[str, Any] | None, int] | None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("nsteps") != nsteps or payload.get("init") != init:
        logger.warning("Sidecar does not match this init or step count; starting over")
        return None
    field = xr.DataArray(
        payload["values"],
        dims=payload["dims"],
        coords=payload["coords"],
        attrs=payload["attrs"],
    )
    state = payload["state"]
    if state is not None:
        state = _to_device(state, device)
    return field, str(payload["phase"]), state, int(payload["frames"])


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _freeze(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, list):
        return [_freeze(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


if __name__ == "__main__":
    main()
