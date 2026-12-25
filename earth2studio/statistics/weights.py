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

from typing import TypeVar

import numpy as np
import torch

T = TypeVar("T", np.ndarray, torch.Tensor)

EARTH_RADIUS = 6.371e6


def lat_weight(lat: T) -> T:
    """
    Compute the cosine-based latitude weighting for a given tensor
    representing latitude coordinates. The latitude coordinates
    are assumed to be in degrees.

    Uses the formula weights = cos(lat * pi / 180.0)

    Parameters
    ----------
    lat: Union[np.ndarray, torch.Tensor]
        Array of latitude values, in degrees. Should be in the range [-90, 90].

    Returns
    -------
    weights: Union[np.ndarray, torch.Tensor]
        Array of latitude weights, formally defined above.

    """
    lib = np if isinstance(lat, np.ndarray) else torch
    weights = lib.cos(lat * lib.pi / 180.0)
    # prevent rounding to a small NEGATIVE number in float32
    weights = lib.clip(weights, 0.0, None) if lib is np else weights.clamp(min=0.0)
    return weights / weights.mean()


def _as_numpy(values: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def _like(
    reference: np.ndarray | torch.Tensor, values: np.ndarray
) -> np.ndarray | torch.Tensor:
    if isinstance(reference, torch.Tensor):
        return torch.as_tensor(values, device=reference.device, dtype=torch.float64)
    return values


def _lat_edges(lat: np.ndarray) -> np.ndarray:
    if lat.size < 2:
        raise ValueError("lat must contain at least two points")
    delta = np.diff(lat)
    if not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError("lat must be strictly monotonic")
    edges: np.ndarray = np.empty(lat.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (lat[:-1] + lat[1:])
    edges[0] = lat[0] - (edges[1] - lat[0])
    edges[-1] = lat[-1] + (lat[-1] - edges[-2])
    return np.clip(edges, -90.0, 90.0)


def _lon_widths(lon: np.ndarray) -> np.ndarray:
    if lon.size < 2:
        raise ValueError("lon must contain at least two points")
    delta = np.diff(lon)
    if not np.all(delta > 0):
        raise ValueError("lon must be strictly increasing in degrees")
    typical = float(np.median(delta))
    closing = (lon[0] + 360.0) - lon[-1]
    if typical > 0.0 and abs(closing - typical) <= 0.25 * typical + 1e-6:
        return np.concatenate([delta, [closing]])
    edges: np.ndarray = np.empty(lon.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (lon[:-1] + lon[1:])
    edges[0] = lon[0] - (edges[1] - lon[0])
    edges[-1] = lon[-1] + (lon[-1] - edges[-2])
    return np.diff(edges)


def cell_area(
    lat: T,
    lon: T,
    radius: float = EARTH_RADIUS,
) -> T:
    """Surface area of each cell on a rectilinear latitude-longitude grid.

    Cell edges are the midpoints between coordinates. Latitude edges are
    clipped to ±90°, so a row centered on a pole does not extend past it.
    A longitude axis that closes a full circle (the gap from the last point
    back to the first matches the grid spacing) is treated as periodic.

    Parameters
    ----------
    lat : np.ndarray | torch.Tensor
        Latitude in degrees, shape ``(nlat,)``. Strictly monotonic.
    lon : np.ndarray | torch.Tensor
        Longitude in degrees, shape ``(nlon,)``. Strictly increasing.
    radius : float, optional
        Sphere radius in metres, by default Earth's mean radius.

    Returns
    -------
    np.ndarray | torch.Tensor
        Cell area in square metres, shape ``(nlat, nlon)``, float64.
    """
    lat_np = np.asarray(_as_numpy(lat), dtype=np.float64)
    lon_np = np.asarray(_as_numpy(lon), dtype=np.float64)
    if lat_np.ndim != 1 or lon_np.ndim != 1:
        raise ValueError("lat and lon must be one-dimensional")
    edges = _lat_edges(lat_np)
    height = np.abs(np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1])))
    width = np.deg2rad(_lon_widths(lon_np))
    area = (radius**2) * height[:, None] * width[None, :]
    return _like(lat, area)  # type: ignore[return-value]
