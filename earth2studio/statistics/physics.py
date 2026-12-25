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

"""Physical-consistency statistics on one atmospheric snapshot.

Each statistic reduces latitude and longitude (and the variable dimension,
when it consumes a column or a balance relation) and keeps time and lead
time. A drift is the slope of that series. A steady-state value is its mean
after spin-up. Neither reduction lives in these classes, so a score store can
keep one value per lead time.

Budgets and spectra do not take a reference field and do not regrid. Compute
them on each dataset's own grid, then subtract the stored series. Spectra are
compared only up to the shorter wavenumber axis. Balance residuals are
pointwise, so both fields must already share a grid; :class:`paired_difference`
subtracts those residuals.

Pressure integrals use named pressure levels such as ``t500`` (hPa). Hybrid
sigma columns, with ``a`` and ``b`` coefficients as in ACE2, are not
integrated here: interpolate those fields onto pressure levels first.

References
----------
- PhysMetrics.Weather, Kasteleyn et al., https://arxiv.org/abs/2606.10642
- HADRIAN, Wang et al., https://arxiv.org/abs/2611.38793
"""

from __future__ import annotations

import re
import warnings
from collections import OrderedDict
from typing import Any, Literal

import numpy as np
import torch
import xarray as xr

from earth2studio.statistics.utils import (
    _align_xy,
    _output_signature,
    _spatial_dims_to_end,
)
from earth2studio.statistics.weights import EARTH_RADIUS, cell_area
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.type import CoordinateSystem

try:
    from torch_harmonics import RealSHT  # type: ignore[import-not-found, import-untyped]
    from torch_harmonics.truncation import (  # type: ignore[import-not-found, import-untyped]
        truncate_sht,
    )
except ImportError:
    OptionalDependencyFailure("perturbation")
    RealSHT = None
    truncate_sht = None

GRAVITY = 9.80665
EARTH_OMEGA = 7.2921e-5
GAS_CONSTANT_DRY = 287.05
SPECIFIC_HEAT_DRY = 1004.64
LATENT_HEAT_VAPOR = 2.501e6
VIRTUAL_TEMPERATURE_COEFFICIENT = 0.6078

_LEVEL = re.compile(r"(\d+(?:\.\d+)?)$")
_Grid = Literal["equiangular", "legendre-gauss"]
_Balance = Literal["geostrophic", "hydrostatic"]


def _names(x: xr.DataArray) -> list[str]:
    if "variable" not in x.coords:
        raise KeyError("variable")
    return [str(name) for name in np.asarray(x.coords["variable"].values)]


def _family(
    x: xr.DataArray, prefix: str, levels_hpa: tuple[float, ...] | None
) -> list[tuple[float, str, str]]:
    found: list[tuple[float, str, str]] = []
    pattern = re.compile(rf"{re.escape(prefix)}(\d+(?:\.\d+)?)")
    for name in _names(x):
        match = pattern.fullmatch(name)
        if match is None:
            continue
        level = float(match.group(1))
        if levels_hpa is not None and not any(
            np.isclose(level, item) for item in levels_hpa
        ):
            continue
        found.append((level, name, match.group(1)))
    found.sort()
    if not found:
        raise ValueError(f"No {prefix!r} pressure-level variables in {_names(x)}")
    return found


def _level_token(level: float) -> str:
    if float(level).is_integer():
        return str(int(level))
    return str(level)


def _sel(x: xr.DataArray, name: str) -> xr.DataArray:
    if name not in _names(x):
        raise KeyError(name)
    return x.sel(variable=name)


def _maybe(x: xr.DataArray, name: str) -> xr.DataArray | None:
    if name not in _names(x):
        return None
    return x.sel(variable=name)


def _integrate(
    values: torch.Tensor, pressure_pa: torch.Tensor, surface_pa: torch.Tensor | None
) -> torch.Tensor:
    if surface_pa is None:
        if values.shape[-1] < 2:
            raise ValueError(
                "A pressure integral without surface pressure needs two levels"
            )
        thickness = pressure_pa[1:] - pressure_pa[:-1]
        return (0.5 * (values[..., :-1] + values[..., 1:]) * thickness).sum(dim=-1)
    total = values[..., 0] * pressure_pa[0]
    if values.shape[-1] > 1:
        upper = pressure_pa[:-1]
        lower = pressure_pa[1:]
        surface = surface_pa.unsqueeze(-1)
        thickness = (
            torch.minimum(lower, surface) - torch.minimum(upper, surface)
        ).clamp(min=0)
        total = total + (0.5 * (values[..., :-1] + values[..., 1:]) * thickness).sum(
            dim=-1
        )
        total = total + values[..., -1] * (surface_pa - pressure_pa[-1]).clamp(min=0)
    else:
        total = total + values[..., 0] * (surface_pa - pressure_pa[0]).clamp(min=0)
    return total


def _surface_tensor(
    surface: xr.DataArray,
    dims: tuple[str, ...],
    variable_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if "variable" in surface.dims:
        if surface.sizes["variable"] != 1:
            raise ValueError("surface pressure must be a single field")
        surface = surface.isel(variable=0, drop=True)
    order = [dim for index, dim in enumerate(dims) if index != variable_dim]
    extra = [dim for dim in surface.dims if dim not in order]
    if extra:
        raise ValueError(f"surface pressure has unexpected dimensions {extra}")
    present = [dim for dim in order if dim in surface.dims]
    surface = surface.transpose(*present)
    tensor, _ = surface.e2s.to_torch()
    tensor = tensor.to(device=device, dtype=torch.float64)
    shape: list[int] = []
    cursor = 0
    for dim in order:
        if dim in present:
            shape.append(int(tensor.shape[cursor]))
            cursor += 1
        else:
            shape.append(1)
    return tensor.reshape(shape)


def _lat_lon(x: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    if "lat" not in x.coords or "lon" not in x.coords:
        raise KeyError("lat and lon coordinates are required")
    lat = np.asarray(x.coords["lat"].values, dtype=np.float64)
    lon = np.asarray(x.coords["lon"].values, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("lat and lon must be one-dimensional rectilinear axes")
    return lat, lon


def _move_spatial(x: xr.DataArray) -> tuple[torch.Tensor, xr.DataArray]:
    ordered = _spatial_dims_to_end(x, ("lat", "lon"))
    tensor, _ = ordered.e2s.to_torch()
    return tensor, ordered


def _sht_grid(x: xr.DataArray, override: str | None) -> str:
    if override is not None:
        return override
    grid_id = str(x.attrs.get("earth2studio_grid_id", ""))
    if "gaussian" in grid_id:
        return "legendre-gauss"
    lat, _ = _lat_lon(x)
    nodes = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(lat.size)[0]))
    if np.allclose(np.sort(lat), np.sort(nodes), atol=1e-3):
        return "legendre-gauss"
    return "equiangular"


def _lon_step(lon_rad: torch.Tensor) -> torch.Tensor | None:
    if lon_rad.numel() < 2:
        return None
    delta = torch.diff(lon_rad)
    step = delta[0]
    if not torch.allclose(delta, step):
        return None
    closing = (lon_rad[0] + 2.0 * torch.pi) - lon_rad[-1]
    if not torch.isclose(closing, step, rtol=0.0, atol=float(step.abs()) * 0.25 + 1e-8):
        return None
    return step


class spatial_mean:
    """Area-weighted mean over latitude and longitude.

    Weights are spherical cell areas from :func:`earth2studio.statistics.weights.cell_area`,
    not a cosine of latitude. A constant field is unchanged. The result is a
    mean density, not a global sum: relative drift does not depend on that choice.

    Parameters
    ----------
    radius : float, optional
        Sphere radius in metres passed to the cell-area weights, by default
        Earth's mean radius.
    """

    def __init__(self, radius: float = EARTH_RADIUS) -> None:
        self.radius = radius
        self._reduction_dimensions = ["lat", "lon"]

    def __str__(self) -> str:
        return "lat_lon_spatial_mean"

    @property
    def reduction_dimensions(self) -> list[str]:
        return list(self._reduction_dimensions)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed statistic, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the statistic output
        """
        return _output_signature(input_coords, self._reduction_dimensions)

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Area-weighted mean of ``x`` over ``lat`` and ``lon``.

        Parameters
        ----------
        x : xr.DataArray
            Field with one-dimensional ``lat`` and ``lon`` coordinates.

        Returns
        -------
        xr.DataArray
            Mean with ``lat`` and ``lon`` removed.
        """
        lat, lon = _lat_lon(x)
        ordered = _spatial_dims_to_end(x, ("lat", "lon"))
        values, _ = ordered.e2s.to_torch()
        weights = torch.as_tensor(
            np.asarray(cell_area(lat, lon, radius=self.radius), dtype=np.float64),
            device=values.device,
            dtype=torch.float64,
        )
        weighted = values.to(torch.float64) * weights
        total = weighted.sum(dim=(-2, -1))
        mean = total / weights.sum()
        return from_torch(mean.to(dtype=values.dtype), self.output_coords(x))


class pressure_integral:
    """Trapezoidal integral of one variable family through pressure.

    Variable names are a prefix plus a level in hPa, for example ``q500``.
    With a surface pressure, the column runs from 0 hPa down to ``ps``: the
    uppermost level is extended to the top of the atmosphere, layers below
    the surface have zero thickness, and the lowest level is extended down to
    ``ps``. Without a surface pressure, only the layers between the selected
    levels are integrated.

    The result is :math:`\\int X\\,dp` in ``X`` times pascals, with ``lat`` and
    ``lon`` kept. Divide by :data:`GRAVITY` for a column density. Hybrid sigma
    columns are not supported.

    Parameters
    ----------
    prefix : str
        Variable-name prefix, such as ``"q"`` or ``"t"``.
    levels_hpa : sequence of float, optional
        Levels to keep. By default every name matching ``prefix``.
    surface_pressure : str, optional
        Name of a surface-pressure variable, in pascals, stored on ``x``.
        A caller can instead pass a surface-pressure array to :meth:`__call__`.
    """

    def __init__(
        self,
        prefix: str,
        levels_hpa: list[float] | tuple[float, ...] | None = None,
        surface_pressure: str | None = None,
    ) -> None:
        self.prefix = prefix
        self.levels_hpa = None if levels_hpa is None else tuple(levels_hpa)
        self.surface_pressure = surface_pressure
        self._reduction_dimensions = ["variable"]

    def __str__(self) -> str:
        return f"{self.prefix}_pressure_integral"

    @property
    def reduction_dimensions(self) -> list[str]:
        return list(self._reduction_dimensions)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed statistic, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the statistic output
        """
        return _output_signature(input_coords, self._reduction_dimensions)

    def __call__(
        self,
        x: xr.DataArray,
        surface_pressure: xr.DataArray | None = None,
    ) -> xr.DataArray:
        """Integrate the selected levels of ``x``.

        Parameters
        ----------
        x : xr.DataArray
            Field with a ``variable`` dimension of pressure-level names.
        surface_pressure : xr.DataArray, optional
            Surface pressure in pascals, aligned with ``x``. Overrides a name
            passed to the constructor. By default None.

        Returns
        -------
        xr.DataArray
            Column integral with the ``variable`` dimension removed.
        """
        found = _family(x, self.prefix, self.levels_hpa)
        names = [name for _, name, _ in found]
        variable_dim = list(x.dims).index("variable")
        values, _ = x.e2s.to_torch()
        index = [_names(x).index(name) for name in names]
        selector = torch.tensor(index, device=values.device)
        column = values.index_select(variable_dim, selector).movedim(variable_dim, -1)
        column = column.to(torch.float64)
        pressure = torch.tensor(
            [level * 100.0 for level, _, _ in found],
            device=column.device,
            dtype=torch.float64,
        )
        surface = surface_pressure
        if surface is None and self.surface_pressure is not None:
            surface = _sel(x, self.surface_pressure)
        surface_tensor = None
        if surface is not None:
            surface_tensor = _surface_tensor(
                surface, tuple(x.dims), variable_dim, column.device
            )
        integrated = _integrate(column, pressure, surface_tensor)
        return from_torch(integrated.to(dtype=values.dtype), self.output_coords(x))


def energy_integrand(x: xr.DataArray) -> xr.DataArray:
    """Moist static plus kinetic energy at each shared pressure level.

    For every level present in ``t``, ``q``, ``u`` and ``v``,

    .. math::

        c_p T + L_v q + \\tfrac{1}{2}(u^2 + v^2).

    Surface geopotential is omitted. It is constant in time, so it does not
    change a drift or an anomaly against a reference that uses the same
    orography. Output variables are named ``e{level}`` and can be passed to
    :class:`pressure_integral`.

    Parameters
    ----------
    x : xr.DataArray
        Field containing ``t``, ``q``, ``u`` and ``v`` on pressure levels.

    Returns
    -------
    xr.DataArray
        Energy per unit mass, in J/kg, one variable per level.
    """
    temperature = _family(x, "t", None)
    shared = [
        (level, token)
        for level, _, token in temperature
        if f"q{token}" in _names(x)
        and f"u{token}" in _names(x)
        and f"v{token}" in _names(x)
    ]
    if not shared:
        raise ValueError("energy_integrand needs t, q, u and v on the same levels")
    variable_dim = list(x.dims).index("variable")
    parts: list[torch.Tensor] = []
    labels: list[str] = []
    for _, token in shared:
        temperature_t, _ = _sel(x, f"t{token}").e2s.to_torch()
        humidity_t, _ = _sel(x, f"q{token}").e2s.to_torch()
        zonal_t, _ = _sel(x, f"u{token}").e2s.to_torch()
        meridional_t, _ = _sel(x, f"v{token}").e2s.to_torch()
        parts.append(
            SPECIFIC_HEAT_DRY * temperature_t
            + LATENT_HEAT_VAPOR * humidity_t
            + 0.5 * (zonal_t.square() + meridional_t.square())
        )
        labels.append(f"e{token}")
    stacked = torch.stack(parts, dim=variable_dim)
    coords: OrderedDict[str, np.ndarray] = OrderedDict()
    for dim in x.dims:
        if dim == "variable":
            coords[dim] = np.array(labels, dtype=object)
        else:
            coords[dim] = np.asarray(x.coords[dim].values)
    return from_torch(stacked, coords, attrs=dict(x.attrs))


@check_optional_dependencies()
class spherical_spectrum:
    """Spherical-harmonic power spectrum of a scalar field, or of a sum of fields.

    Uses :class:`torch_harmonics.RealSHT`. The grid is ``legendre-gauss`` when
    the array's ``earth2studio_grid_id`` contains ``gaussian`` or the latitudes
    match Gauss nodes (ACE2's ``gaussian-f90``), and ``equiangular`` otherwise.
    Latitude is oriented north to south before the transform. Power at degree
    ``l`` is the sum of squared coefficients over the zonal wavenumber.

    Pass ``variables=["u500", "v500"]`` and ``scale=0.5`` for kinetic energy.
    The transform is an optional dependency provided by the ``perturbation`` or
    ``fcn3`` extra. It is not part of the ``statistics`` extra.

    Parameters
    ----------
    variables : list[str], optional
        Names to select and sum. By default every variable is transformed
        separately when a ``variable`` dimension exists, otherwise the whole
        array is transformed.
    grid : {"equiangular", "legendre-gauss"}, optional
        Quadrature grid. By default inferred from the array.
    scale : float, optional
        Factor applied after summing variables, by default 1.
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        grid: _Grid | None = None,
        scale: float = 1.0,
    ) -> None:
        if RealSHT is None or truncate_sht is None:
            raise ImportError("torch-harmonics is required for spherical_spectrum")
        self.variables = variables
        self.grid = grid
        self.scale = scale
        self._sht: Any = None
        self._sht_key: tuple[Any, ...] | None = None

    def __str__(self) -> str:
        return "spherical_spectrum"

    @property
    def reduction_dimensions(self) -> list[str]:
        removed = ["lat", "lon"]
        if self.variables is not None:
            removed.append("variable")
        return removed

    def _lmax(self, nlat: int, nlon: int, grid: str) -> int:
        truncate = truncate_sht
        if truncate is None:
            raise ImportError("torch-harmonics is required for spherical_spectrum")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Default SHT truncation changed", category=UserWarning
            )
            lmax, _ = truncate(nlat, nlon, grid=grid)
        return int(lmax)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed statistic, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the statistic output, with a ``wavenumber`` dimension
        """
        grid = _sht_grid(input_coords, self.grid)
        lmax = self._lmax(
            int(input_coords.sizes["lat"]), int(input_coords.sizes["lon"]), grid
        )
        return _output_signature(
            input_coords,
            self.reduction_dimensions,
            add={"wavenumber": np.arange(lmax)},
        )

    def _module(self, sample: torch.Tensor, grid: str) -> Any:
        transform = RealSHT
        if transform is None:
            raise ImportError("torch-harmonics is required for spherical_spectrum")
        key = (
            sample.shape[-2],
            sample.shape[-1],
            grid,
            sample.device.type,
            sample.device.index,
        )
        if self._sht is None or key != self._sht_key:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Default SHT truncation changed",
                    category=UserWarning,
                )
                module = transform(sample.shape[-2], sample.shape[-1], grid=grid)
            self._sht = module.to(device=sample.device, dtype=torch.float32)
            self._sht_key = key
        return self._sht

    def _power(self, field: xr.DataArray) -> torch.Tensor:
        lat, _ = _lat_lon(field)
        values, _ = _move_spatial(field)
        if lat[0] < lat[-1]:
            values = values.flip(dims=(-2,))
        transformed = self._module(values, _sht_grid(field, self.grid))(
            values.to(torch.float32)
        )
        return transformed.abs().square().sum(dim=-1)

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Power spectrum of ``x``.

        Parameters
        ----------
        x : xr.DataArray
            Scalar field on a regular or Gaussian latitude-longitude grid.
            ``lat`` and ``lon`` must be the spatial dimensions.

        Returns
        -------
        xr.DataArray
            Power by total wavenumber. ``lat`` and ``lon`` are removed.
        """
        if self.variables is None:
            if "variable" in x.dims:
                spectra = [self._power(_sel(x, name)) for name in _names(x)]
                power = torch.stack(spectra, dim=list(x.dims).index("variable"))
            else:
                power = self._power(x)
            power = power * self.scale
        else:
            total = None
            for name in self.variables:
                spectrum = self._power(_sel(x, name))
                total = spectrum if total is None else total + spectrum
            if total is None:
                raise ValueError("variables must name at least one field")
            power = total * self.scale
        reference, _ = x.e2s.to_torch()
        return from_torch(power.to(dtype=reference.dtype), self.output_coords(x))


class balance_rmse:
    """Area-weighted RMSE of a geostrophic or hydrostatic residual.

    Geostrophic balance uses ``u``, ``v`` and geopotential ``z`` (m2 s-2) at
    one level. The equatorial belt ``|lat| < 10`` and the poles
    ``|lat| >= 89.9`` are excluded. Hydrostatic balance uses geopotential,
    temperature and, when it is present, specific humidity at two levels. The
    residual is the hypsometric relation with virtual temperature
    :math:`T(1 + 0.6078 q)`, as in PhysMetrics.Weather (Kasteleyn et al.,
    https://arxiv.org/abs/2606.10642).

    Both residuals are properties of a single state. Compare a forecast with
    a reference through :class:`paired_difference` after putting them on one grid.

    Parameters
    ----------
    kind : {"geostrophic", "hydrostatic"}, optional
        Balance to evaluate, by default ``"geostrophic"``.
    level : float, optional
        Geostrophic level, or the upper hydrostatic level, in hPa, by default 500.
    lower_level : float, optional
        Lower hydrostatic level in hPa, by default 850.
    radius : float, optional
        Earth radius in metres, by default Earth's mean radius.
    """

    def __init__(
        self,
        kind: _Balance = "geostrophic",
        level: float = 500.0,
        lower_level: float = 850.0,
        radius: float = EARTH_RADIUS,
    ) -> None:
        if kind not in ("geostrophic", "hydrostatic"):
            raise ValueError("kind must be 'geostrophic' or 'hydrostatic'")
        self.kind = kind
        self.level = level
        self.lower_level = lower_level
        self.radius = radius
        self._reduction_dimensions = ["lat", "lon", "variable"]

    def __str__(self) -> str:
        return f"{self.kind}_balance_rmse"

    @property
    def reduction_dimensions(self) -> list[str]:
        return list(self._reduction_dimensions)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed statistic, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the statistic output
        """
        return _output_signature(input_coords, self._reduction_dimensions)

    def _rmse(
        self,
        residual: torch.Tensor,
        lat: np.ndarray,
        lon: np.ndarray,
        mask: np.ndarray | None,
    ) -> torch.Tensor:
        weights = np.asarray(cell_area(lat, lon, radius=self.radius), dtype=np.float64)
        if mask is not None:
            weights = weights * mask.astype(np.float64)[:, None]
        weight = torch.as_tensor(weights, device=residual.device, dtype=torch.float64)
        denominator = weight.sum()
        if float(denominator) == 0.0:
            raise ValueError("Balance weights sum to zero")
        square = residual.to(torch.float64).square() * weight
        return torch.sqrt(square.sum(dim=(-2, -1)) / denominator)

    def _geostrophic(self, x: xr.DataArray) -> torch.Tensor:
        token = _level_token(self.level)
        zonal, _ = _move_spatial(_sel(x, f"u{token}"))
        meridional, _ = _move_spatial(_sel(x, f"v{token}"))
        height, _ = _move_spatial(_sel(x, f"z{token}"))
        lat, lon = _lat_lon(x)
        lat_rad = torch.as_tensor(
            np.deg2rad(lat), device=height.device, dtype=torch.float64
        )
        lon_rad = torch.as_tensor(
            np.deg2rad(lon), device=height.device, dtype=torch.float64
        )
        geopotential = height.to(torch.float64)
        dlat = torch.gradient(geopotential, spacing=(lat_rad,), dim=-2)[0]
        step = _lon_step(lon_rad)
        if step is None:
            dlon = torch.gradient(geopotential, spacing=(lon_rad,), dim=-1)[0]
        else:
            dlon = (
                torch.roll(geopotential, -1, -1) - torch.roll(geopotential, 1, -1)
            ) / (2.0 * step)
        coriolis = (2.0 * EARTH_OMEGA * torch.sin(lat_rad)).view(
            *([1] * (geopotential.ndim - 2)), lat_rad.numel(), 1
        )
        cosine = torch.cos(lat_rad).clamp(min=1e-4).view_as(coriolis)
        zonal_geo = -dlat / (coriolis * self.radius)
        meridional_geo = dlon / (coriolis * self.radius * cosine)
        residual = torch.sqrt(
            (zonal.to(torch.float64) - zonal_geo).square()
            + (meridional.to(torch.float64) - meridional_geo).square()
        )
        valid = (np.abs(lat) >= 10.0) & (np.abs(lat) < 89.9)
        mask = torch.as_tensor(valid, device=residual.device).view(
            *([1] * (residual.ndim - 2)), valid.size, 1
        )
        residual = torch.where(mask, residual, torch.zeros_like(residual))
        return self._rmse(residual, lat, lon, valid)

    def _hydrostatic(self, x: xr.DataArray) -> torch.Tensor:
        upper = _level_token(self.level)
        lower = _level_token(self.lower_level)
        height_upper, _ = _move_spatial(_sel(x, f"z{upper}"))
        height_lower, _ = _move_spatial(_sel(x, f"z{lower}"))
        temperature_upper, _ = _move_spatial(_sel(x, f"t{upper}"))
        temperature_lower, _ = _move_spatial(_sel(x, f"t{lower}"))
        humidity_upper = _maybe(x, f"q{upper}")
        humidity_lower = _maybe(x, f"q{lower}")
        if humidity_upper is None or humidity_lower is None:
            virtual_upper = temperature_upper.to(torch.float64)
            virtual_lower = temperature_lower.to(torch.float64)
        else:
            upper_q, _ = _move_spatial(humidity_upper)
            lower_q, _ = _move_spatial(humidity_lower)
            factor = VIRTUAL_TEMPERATURE_COEFFICIENT
            virtual_upper = temperature_upper.to(torch.float64) * (
                1.0 + factor * upper_q.to(torch.float64)
            )
            virtual_lower = temperature_lower.to(torch.float64) * (
                1.0 + factor * lower_q.to(torch.float64)
            )
        virtual = 0.5 * (virtual_upper + virtual_lower)
        ratio = float(self.lower_level) / float(self.level)
        thickness = GAS_CONSTANT_DRY * virtual * float(np.log(ratio))
        residual = (
            height_upper.to(torch.float64) - height_lower.to(torch.float64) - thickness
        ).abs()
        lat, lon = _lat_lon(x)
        return self._rmse(residual, lat, lon, None)

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Area-weighted RMSE of the requested balance residual.

        Parameters
        ----------
        x : xr.DataArray
            State containing the variables the chosen balance needs.

        Returns
        -------
        xr.DataArray
            Residual RMSE with ``lat``, ``lon`` and ``variable`` removed.
            Geostrophic units are m/s. Hydrostatic units are m2/s2.
        """
        residual = (
            self._geostrophic(x) if self.kind == "geostrophic" else self._hydrostatic(x)
        )
        reference, _ = x.e2s.to_torch()
        return from_torch(residual.to(dtype=reference.dtype), self.output_coords(x))


def _pressure_pairs(x: xr.DataArray) -> list[tuple[float, float]]:
    heights = {level for level, _, _ in _family(x, "z", None)}
    temperatures = {level for level, _, _ in _family(x, "t", None)}
    shared = sorted(heights & temperatures)
    if len(shared) < 2:
        raise ValueError("hydrostatic_column needs z and t on at least two levels")
    return list(zip(shared, shared[1:]))


def _layer_label(upper: float, lower: float) -> str:
    return f"{_level_token(upper)}-{_level_token(lower)}"


def _virtual_temperature(x: xr.DataArray, level: float) -> torch.Tensor:
    token = _level_token(level)
    temperature, _ = _move_spatial(_sel(x, f"t{token}"))
    humidity = _maybe(x, f"q{token}")
    if humidity is None:
        return temperature.to(torch.float64)
    humidity_t, _ = _move_spatial(humidity)
    return temperature.to(torch.float64) * (
        1.0 + VIRTUAL_TEMPERATURE_COEFFICIENT * humidity_t.to(torch.float64)
    )


def _hydrostatic_residual(
    x: xr.DataArray, upper: float, lower: float
) -> tuple[torch.Tensor, np.ndarray]:
    upper_z, _ = _move_spatial(_sel(x, f"z{_level_token(upper)}"))
    lower_z, _ = _move_spatial(_sel(x, f"z{_level_token(lower)}"))
    virtual = 0.5 * (_virtual_temperature(x, upper) + _virtual_temperature(x, lower))
    thickness = GAS_CONSTANT_DRY * virtual * float(np.log(lower / upper))
    residual = thickness - (upper_z.to(torch.float64) - lower_z.to(torch.float64))
    lat, _ = _lat_lon(x)
    return residual, lat


class hydrostatic_column:
    """Unweighted hydrostatic residual of every adjacent pressure layer.

    Levels are the names shared by ``z`` and ``t``, whatever those names are.
    Specific humidity is included on a layer only when both bounds have ``q``.
    The residual of a layer is

    .. math::

        r = \\frac{R_d}{2}(T_{v,\\mathrm{upper}} + T_{v,\\mathrm{lower}})
        \\ln\\frac{p_\\mathrm{lower}}{p_\\mathrm{upper}}
        - (\\Phi_\\mathrm{upper} - \\Phi_\\mathrm{lower}),

    the discrete hypsometric imbalance of HADRIAN (Wang et al.,
    https://arxiv.org/abs/2611.38793). Positive ``r`` means the geopotential
    thickness is too thin. Hybrid sigma columns are not supported: interpolate
    them onto pressure levels first.

    The result has a ``layer`` coordinate (``50-100``, ``100-150``, ...) and a
    ``component`` coordinate. ``mean_square`` is the unweighted mean of ``r²``
    over every grid point. ``tropical_mean`` is the unweighted mean of ``r``
    over ``|lat| <= lat_limit``. :math:`D` is the square root of the mean of
    ``mean_square`` over layers. A layer's share of :math:`D^2` is its
    ``mean_square`` divided by the sum over layers.

    Parameters
    ----------
    lat_limit : float, optional
        Half-width of the tropical band in degrees, by default 20.
    """

    def __init__(self, lat_limit: float = 20.0) -> None:
        if lat_limit <= 0.0 or lat_limit > 90.0:
            raise ValueError("lat_limit must lie in (0, 90]")
        self.lat_limit = lat_limit
        self._reduction_dimensions = ["lat", "lon", "variable"]

    def __str__(self) -> str:
        return "hydrostatic_column"

    @property
    def reduction_dimensions(self) -> list[str]:
        return list(self._reduction_dimensions)

    def _labels(self, x: xr.DataArray) -> list[str]:
        return [_layer_label(upper, lower) for upper, lower in _pressure_pairs(x)]

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed statistic, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the statistic output, with ``layer`` and
            ``component`` dimensions
        """
        return _output_signature(
            input_coords,
            self._reduction_dimensions,
            add={
                "layer": np.array(self._labels(input_coords), dtype=object),
                "component": np.array(["mean_square", "tropical_mean"], dtype=object),
            },
        )

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Hydrostatic residual summary of each adjacent layer in ``x``.

        Parameters
        ----------
        x : xr.DataArray
            State with ``z`` and ``t`` on at least two common pressure levels.

        Returns
        -------
        xr.DataArray
            ``mean_square`` and ``tropical_mean`` for each layer. Units of the
            mean square are m4 s-4. Units of the tropical mean are m2 s-2.
        """
        squares: list[torch.Tensor] = []
        tropics: list[torch.Tensor] = []
        latitude: np.ndarray | None = None
        for upper, lower in _pressure_pairs(x):
            residual, latitude = _hydrostatic_residual(x, upper, lower)
            squares.append(residual.square().mean(dim=(-2, -1)))
            band = np.abs(latitude) <= self.lat_limit
            if not bool(band.any()):
                raise ValueError("Latitude band contains no rows")
            mask = torch.as_tensor(band, device=residual.device)
            tropics.append(residual[..., mask, :].mean(dim=(-2, -1)))
        values = torch.stack(
            (torch.stack(squares, dim=-1), torch.stack(tropics, dim=-1)),
            dim=-1,
        )
        reference, _ = x.e2s.to_torch()
        return from_torch(values.to(dtype=reference.dtype), self.output_coords(x))


class zonal_wind_max:
    """Maximum of the zonal-mean zonal wind inside a latitude band.

    The level is a pressure in hPa read from ``u{level}``. A state that does
    not contain that name raises. The default, 50 hPa inside 20 degrees of
    the equator, is the tropical stratospheric jet monitored by HADRIAN.

    Parameters
    ----------
    level : float, optional
        Pressure level in hPa, by default 50.
    lat_limit : float, optional
        Half-width of the latitude band in degrees, by default 20.
    """

    def __init__(self, level: float = 50.0, lat_limit: float = 20.0) -> None:
        if lat_limit <= 0.0 or lat_limit > 90.0:
            raise ValueError("lat_limit must lie in (0, 90]")
        self.level = level
        self.lat_limit = lat_limit
        self._reduction_dimensions = ["lat", "lon", "variable"]

    def __str__(self) -> str:
        return f"u{_level_token(self.level)}_zonal_max"

    @property
    def reduction_dimensions(self) -> list[str]:
        return list(self._reduction_dimensions)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed statistic, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the statistic output
        """
        token = _level_token(self.level)
        if f"u{token}" not in _names(input_coords):
            raise KeyError(f"u{token}")
        return _output_signature(input_coords, self._reduction_dimensions)

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Maximum zonal-mean zonal wind inside the latitude band.

        Parameters
        ----------
        x : xr.DataArray
            State containing ``u`` at :attr:`level`.

        Returns
        -------
        xr.DataArray
            Maximum in m/s, with ``lat``, ``lon`` and ``variable`` removed.
        """
        token = _level_token(self.level)
        wind = _sel(x, f"u{token}")
        lat, _ = _lat_lon(wind)
        values, _ = _move_spatial(wind)
        band = np.abs(lat) <= self.lat_limit
        if not bool(band.any()):
            raise ValueError("Latitude band contains no rows")
        mask = torch.as_tensor(band, device=values.device)
        zonal = values.to(torch.float64)[..., mask, :].mean(dim=-1)
        maximum = zonal.max(dim=-1).values
        reference, _ = x.e2s.to_torch()
        return from_torch(maximum.to(dtype=reference.dtype), self.output_coords(x))


class ensemble_error:
    """Member mean and standard error of an already reduced score.

    The ensemble dimension is replaced by ``member_stat`` with entries
    ``mean`` and ``sem``. The standard error is the unbiased member standard
    deviation divided by ``sqrt(n)``. At least two members are required.
    Score a single reference field once, subtract it from each member, then
    apply this reduction to put error bars on an anomaly.

    Parameters
    ----------
    ensemble_dimension : str, optional
        Dimension that indexes members, by default ``"ensemble"``.
    """

    def __init__(self, ensemble_dimension: str = "ensemble") -> None:
        self.ensemble_dimension = ensemble_dimension

    def __str__(self) -> str:
        return f"{self.ensemble_dimension}_ensemble_error"

    @property
    def reduction_dimensions(self) -> list[str]:
        return [self.ensemble_dimension]

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed statistic, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the statistic output, with a ``member_stat``
            dimension
        """
        return _output_signature(
            input_coords,
            [self.ensemble_dimension],
            add={"member_stat": np.array(["mean", "sem"], dtype=object)},
        )

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Mean and standard error along the ensemble dimension.

        Parameters
        ----------
        x : xr.DataArray
            Score with an ensemble dimension of length at least 2.

        Returns
        -------
        xr.DataArray
            ``mean`` and ``sem`` in a ``member_stat`` dimension.
        """
        if self.ensemble_dimension not in x.dims:
            raise KeyError(self.ensemble_dimension)
        count = int(x.sizes[self.ensemble_dimension])
        if count < 2:
            raise ValueError("ensemble_error needs at least two members")
        axis = list(x.dims).index(self.ensemble_dimension)
        values, _ = x.e2s.to_torch()
        values = values.to(torch.float64)
        mean = values.mean(dim=axis)
        sem = values.std(dim=axis, unbiased=True) / float(np.sqrt(count))
        stacked = torch.stack((mean, sem), dim=-1)
        reference_dtype = x.e2s.to_torch()[0].dtype
        return from_torch(stacked.to(dtype=reference_dtype), self.output_coords(x))


class paired_difference:
    """Difference of one statistic on a forecast and a reference.

    ``y`` must share the coordinates of ``x`` aside from ``ensemble_dimension``
    when that argument is set. The wrapped statistic keeps the ensemble
    dimension, and the reference score is broadcast across it. Budgets and
    spectra of two different grids should be subtracted after each has been
    reduced, not through this class.

    Parameters
    ----------
    statistic : object
        Callable statistic with ``reduction_dimensions``, ``output_coords`` and
        ``__call__(x)``.
    ensemble_dimension : str, optional
        Dimension present on ``x`` and absent from ``y``, by default None.
    """

    def __init__(self, statistic: Any, ensemble_dimension: str | None = None) -> None:
        self.statistic = statistic
        self.ensemble_dimension = ensemble_dimension

    def __str__(self) -> str:
        return f"{self.statistic}_difference"

    @property
    def reduction_dimensions(self) -> list[str]:
        return list(self.statistic.reduction_dimensions)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed metric, corresponding to the given input coordinates.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the metric output
        """
        return self.statistic.output_coords(input_coords)

    def __call__(self, x: xr.DataArray, y: xr.DataArray) -> xr.DataArray:
        """Subtract the statistic of ``y`` from the statistic of ``x``.

        Parameters
        ----------
        x : xr.DataArray
            Forecast or prediction.
        y : xr.DataArray
            Reference on the same grid.

        Returns
        -------
        xr.DataArray
            ``statistic(x) - statistic(y)``.
        """
        y = _align_xy(x, y, self.ensemble_dimension)
        forecast = self.statistic(x)
        reference = self.statistic(y)
        forecast_t, _ = forecast.e2s.to_torch()
        reference_t, _ = reference.e2s.to_torch()
        if (
            self.ensemble_dimension is not None
            and self.ensemble_dimension in forecast.dims
            and self.ensemble_dimension not in reference.dims
        ):
            axis = list(forecast.dims).index(self.ensemble_dimension)
            reference_t = reference_t.unsqueeze(axis)
        return from_torch(forecast_t - reference_t, forecast)
