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

from collections import OrderedDict

import numpy as np
import pytest
import torch

from earth2studio.statistics import (
    balance_rmse,
    ensemble_error,
    hydrostatic_column,
    paired_difference,
    pressure_integral,
    spatial_mean,
    zonal_wind_max,
)
from earth2studio.statistics.physics import (
    EARTH_OMEGA,
    EARTH_RADIUS,
    GAS_CONSTANT_DRY,
    GRAVITY,
    SPECIFIC_HEAT_DRY,
    energy_integrand,
)
from earth2studio.statistics.weights import cell_area
from earth2studio.utils.coords import handshake_coords
from earth2studio.utils.cupy import from_torch


def _to_np(array):
    return array.e2s.to_torch()[0].detach().cpu().numpy()


def _check_output_coords(stat, x, y) -> None:
    signature = stat.output_coords(x)
    assert signature.dims == y.dims
    assert signature.shape == y.shape
    for dim in y.dims:
        handshake_coords(signature, y, dim)


def test_cell_area_covers_the_sphere() -> None:
    lat = np.linspace(90.0, -90.0, 181)
    lon = np.arange(0.0, 360.0, 1.0)
    area = cell_area(lat, lon)
    sphere = 4.0 * np.pi * EARTH_RADIUS**2
    assert area.shape == (181, 360)
    assert area.dtype == np.float64
    assert abs(area.sum() - sphere) / sphere < 1e-12
    equator = int(np.argmin(np.abs(lat)))
    assert area[0].sum() < area[equator].sum()
    assert np.allclose(
        cell_area(torch.as_tensor(lat), torch.as_tensor(lon)).sum(), sphere
    )


def test_spatial_mean_of_a_constant() -> None:
    lat = np.linspace(90.0, -90.0, 19)
    lon = np.arange(0.0, 360.0, 20.0)
    values = torch.full((19, lon.size), 3.5)
    field = from_torch(values, OrderedDict(lat=lat, lon=lon))
    statistic = spatial_mean()
    out = statistic(field)
    assert str(statistic) == "lat_lon_spatial_mean"
    assert out.dims == ()
    assert abs(float(_to_np(out)) - 3.5) < 1e-5
    _check_output_coords(statistic, field, out)


def test_pressure_integral_matches_analytic_column_mass() -> None:
    lat = np.linspace(90.0, -90.0, 5)
    lon = np.arange(0.0, 360.0, 90.0)
    humidity = 0.01
    surface = 1.0e5
    levels = torch.full((2, lat.size, lon.size), humidity)
    field = from_torch(
        levels,
        OrderedDict(variable=np.array(["q500", "q1000"]), lat=lat, lon=lon),
    )
    surface_pressure = from_torch(
        torch.full((lat.size, lon.size), surface), OrderedDict(lat=lat, lon=lon)
    )
    column = pressure_integral("q")(field, surface_pressure)
    mass = spatial_mean()(column) / GRAVITY
    analytic = humidity * surface / GRAVITY
    assert abs(float(_to_np(mass)) - analytic) / analytic < 1e-5

    one_level = from_torch(
        torch.full((1, lat.size, lon.size), humidity),
        OrderedDict(variable=np.array(["q1000"]), lat=lat, lon=lon),
    )
    one_column = pressure_integral("q")(one_level, surface_pressure)
    one_mass = spatial_mean()(one_column) / GRAVITY
    assert abs(float(_to_np(one_mass)) - analytic) / analytic < 1e-5
    _check_output_coords(pressure_integral("q"), field, column)


def test_geostrophic_balance_of_a_constructed_wind() -> None:
    lat = np.linspace(90.0, -90.0, 181)
    lon = np.linspace(0.0, 360.0, 360, endpoint=False)
    amplitude = 1.0e4
    phi = np.deg2rad(lat)
    geopotential = torch.as_tensor(amplitude * np.cos(phi), dtype=torch.float64)
    geopotential = geopotential[:, None].expand(lat.size, lon.size).clone()
    zonal = torch.full(
        (lat.size, lon.size),
        amplitude / (2.0 * EARTH_OMEGA * EARTH_RADIUS),
        dtype=torch.float64,
    )
    meridional = torch.zeros_like(zonal)
    field = from_torch(
        torch.stack((zonal, meridional, geopotential)),
        OrderedDict(variable=np.array(["u500", "v500", "z500"]), lat=lat, lon=lon),
    )
    statistic = balance_rmse("geostrophic", level=500)
    out = statistic(field)
    assert float(_to_np(out)) < 1e-2
    _check_output_coords(statistic, field, out)

    other = from_torch(
        torch.stack((zonal + 2.0, meridional, geopotential)),
        OrderedDict(variable=np.array(["u500", "v500", "z500"]), lat=lat, lon=lon),
    )
    excess = paired_difference(statistic)(other, field)
    assert abs(float(_to_np(excess)) - 2.0) < 1e-2


def test_hydrostatic_balance_of_a_constructed_thickness() -> None:
    lat = np.linspace(90.0, -90.0, 7)
    lon = np.arange(0.0, 360.0, 60.0)
    temperature = 280.0
    humidity = 0.01
    virtual = temperature * (1.0 + 0.6078 * humidity)
    thickness = GAS_CONSTANT_DRY * virtual * np.log(850.0 / 500.0)
    shape = (lat.size, lon.size)
    z850 = torch.full(shape, 1.4e4)
    z500 = z850 + thickness
    field = from_torch(
        torch.stack(
            (
                z500,
                z850,
                torch.full(shape, temperature),
                torch.full(shape, temperature),
                torch.full(shape, humidity),
                torch.full(shape, humidity),
            )
        ),
        OrderedDict(
            variable=np.array(["z500", "z850", "t500", "t850", "q500", "q850"]),
            lat=lat,
            lon=lon,
        ),
    )
    out = balance_rmse("hydrostatic")(field)
    assert float(_to_np(out)) < 1e-3


def test_energy_column_of_a_dry_resting_atmosphere() -> None:
    lat = np.linspace(90.0, -90.0, 5)
    lon = np.arange(0.0, 360.0, 90.0)
    temperature = 300.0
    surface = 1.0e5
    names = np.array(["t1000", "q1000", "u1000", "v1000"])
    data = torch.zeros((4, lat.size, lon.size))
    data[0] = temperature
    field = from_torch(data, OrderedDict(variable=names, lat=lat, lon=lon))
    surface_pressure = from_torch(
        torch.full((lat.size, lon.size), surface), OrderedDict(lat=lat, lon=lon)
    )
    column = pressure_integral("e")(energy_integrand(field), surface_pressure)
    mean = spatial_mean()(column)
    analytic = SPECIFIC_HEAT_DRY * temperature * surface
    assert abs(float(_to_np(mean)) - analytic) / analytic < 1e-5


def test_spherical_spectrum_peaks_at_one_degree() -> None:
    pytest.importorskip("torch_harmonics")
    from torch_harmonics import InverseRealSHT

    from earth2studio.statistics import spherical_spectrum

    nlat, nlon = 32, 64
    inverse = InverseRealSHT(nlat, nlon, lmax=(nlat + 1) // 2, grid="equiangular")
    coeffs = torch.zeros(inverse.lmax, inverse.mmax, dtype=torch.complex64)
    coeffs[4, 1] = 1
    lat = np.linspace(90.0, -90.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    field = from_torch(inverse(coeffs), OrderedDict(lat=lat, lon=lon))
    statistic = spherical_spectrum()
    out = statistic(field)
    power = _to_np(out)
    assert int(power.argmax()) == 4
    assert power[4] / power.sum() > 0.99
    _check_output_coords(statistic, field, out)

    flipped = from_torch(
        torch.flip(inverse(coeffs), dims=(0,)),
        OrderedDict(lat=lat[::-1].copy(), lon=lon),
    )
    flipped_power = _to_np(statistic(flipped))
    assert int(flipped_power.argmax()) == 4


def _balanced_column(
    levels: list[float], lat: np.ndarray, lon: np.ndarray, shift_top: float = 0.0
):
    temperature = 280.0
    geopotential = [0.0] * len(levels)
    geopotential[-1] = 1.0e4
    for index in range(len(levels) - 2, -1, -1):
        thickness = (
            GAS_CONSTANT_DRY * temperature * np.log(levels[index + 1] / levels[index])
        )
        geopotential[index] = geopotential[index + 1] + thickness
    geopotential[0] -= shift_top
    names: list[str] = []
    planes: list[torch.Tensor] = []
    shape = (lat.size, lon.size)
    for level, height in zip(levels, geopotential):
        token = str(int(level))
        names.extend([f"z{token}", f"t{token}"])
        planes.append(torch.full(shape, height, dtype=torch.float64))
        planes.append(torch.full(shape, temperature, dtype=torch.float64))
    return from_torch(
        torch.stack(planes),
        OrderedDict(variable=np.array(names), lat=lat, lon=lon),
    )


def test_hydrostatic_column_localises_a_planted_residual() -> None:
    lat = np.linspace(90.0, -90.0, 19)
    lon = np.arange(0.0, 360.0, 30.0)
    shift = 100.0
    field = _balanced_column([200.0, 500.0, 850.0], lat, lon, shift_top=shift)
    statistic = hydrostatic_column()
    out = statistic(field)
    square = _to_np(out.sel(component="mean_square"))
    tropical = _to_np(out.sel(component="tropical_mean"))
    assert list(out.coords["layer"].values) == ["200-500", "500-850"]
    assert square[0] == pytest.approx(shift**2, rel=1e-5)
    assert square[1] == pytest.approx(0.0, abs=1e-4)
    assert tropical[0] == pytest.approx(shift, rel=1e-5)
    assert tropical[1] == pytest.approx(0.0, abs=1e-4)
    share = square / square.sum()
    assert share[0] == pytest.approx(1.0)
    column = float(np.sqrt(square.mean()))
    assert column == pytest.approx(shift / np.sqrt(2.0), rel=1e-5)
    _check_output_coords(statistic, field, out)

    one_layer = _balanced_column([500.0, 850.0], lat, lon)
    single = hydrostatic_column()(one_layer)
    assert list(single.coords["layer"].values) == ["500-850"]
    assert float(np.squeeze(_to_np(single.sel(component="mean_square")))) < 1e-4


def test_zonal_wind_max_reads_the_requested_level() -> None:
    lat = np.linspace(90.0, -90.0, 19)
    lon = np.arange(0.0, 360.0, 45.0)
    wind = torch.as_tensor(np.abs(lat), dtype=torch.float64)[:, None].expand(
        lat.size, lon.size
    )
    field = from_torch(
        wind[None].clone(),
        OrderedDict(variable=np.array(["u500"]), lat=lat, lon=lon),
    )
    with pytest.raises(KeyError):
        zonal_wind_max()(field)
    statistic = zonal_wind_max(level=500)
    out = statistic(field)
    assert float(_to_np(out)) == pytest.approx(20.0, abs=1.0)
    _check_output_coords(statistic, field, out)


def test_ensemble_error_matches_the_member_standard_error() -> None:
    members = torch.tensor([1.0, 2.0, 3.0, 4.0])
    score = from_torch(members, OrderedDict(ensemble=np.arange(4)))
    statistic = ensemble_error()
    out = statistic(score)
    values = _to_np(out)
    assert values[0] == pytest.approx(2.5)
    assert values[1] == pytest.approx(np.sqrt(5.0 / 3.0) / 2.0)
    _check_output_coords(statistic, score, out)

    lat = np.linspace(90.0, -90.0, 5)
    lon = np.arange(0.0, 360.0, 90.0)
    forecast = from_torch(
        torch.tensor([1.0, 3.0])[:, None, None].expand(2, lat.size, lon.size).clone(),
        OrderedDict(ensemble=np.array([0, 1]), lat=lat, lon=lon),
    )
    reference = from_torch(
        torch.zeros(lat.size, lon.size), OrderedDict(lat=lat, lon=lon)
    )
    excess = paired_difference(spatial_mean(), ensemble_dimension="ensemble")(
        forecast, reference
    )
    assert _to_np(excess) == pytest.approx([1.0, 3.0], abs=1e-5)
