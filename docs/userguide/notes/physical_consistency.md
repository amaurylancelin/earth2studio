# Physical consistency

These statistics measure whether one atmospheric state satisfies global budgets
and the large-scale balance relations, without a forecast score. They follow
PhysMetrics.Weather (Kasteleyn et al., 2026) and add the column hydrostatic
residual used by HADRIAN (Wang et al., 2026) to see a long rollout leave
balance before it fails.

Each statistic reduces latitude and longitude, and the variable dimension when
it consumes a column or a balance relation. Time and lead time stay. A drift
is the slope of that series against lead time. A steady-state value is the
mean of the series after spin-up. Neither reduction is a separate class, so a
score store can keep one value per lead time and a report can draw both.

## Grids

Budgets and spectra do not take a reference field and do not regrid. Compute
each on its own grid, then subtract the stored series. Spectra are compared
only up to the shorter wavenumber axis.

Balance residuals are pointwise. The forecast and the reference have to share
a grid before :class:`~earth2studio.statistics.paired_difference` subtracts
them. A column residual is a property of one state: evaluate it on each
dataset's own levels, then subtract the series. The number 157 m2 s-2 is the
HADRIAN threshold for FourCastNet 3's thirteen levels. It is not a parameter
of these classes, because a finer or coarser set of levels changes the
residual of a balanced column.

Pressure names such as ``t500`` carry the level in hPa. Hybrid sigma columns
are not integrated here. Interpolate them onto pressure levels first.

## Scores

| Statistic | What one snapshot returns |
| --- | --- |
| :func:`~earth2studio.statistics.weights.cell_area` | Spherical cell area from coordinate midpoints. Cosine latitude weights are wrong on a Gaussian grid, so budgets use this. |
| :class:`~earth2studio.statistics.spatial_mean` | Area-weighted mean over latitude and longitude. A constant field is unchanged. |
| :class:`~earth2studio.statistics.pressure_integral` | Trapezoidal integral over the levels of one name prefix. With a surface pressure, underground layers have zero thickness. Divide by ``g`` for a column density. |
| :func:`~earth2studio.statistics.energy_integrand` | ``c_p T + L_v q + ½(u² + v²)`` on every level shared by ``t``, ``q``, ``u`` and ``v``. Surface geopotential is omitted because it does not change with time. |
| :class:`~earth2studio.statistics.spherical_spectrum` | Power by total wavenumber from ``torch_harmonics``. ``variables=["u500", "v500"]`` and ``scale=0.5`` is kinetic energy at 500 hPa. |
| :class:`~earth2studio.statistics.balance_rmse` | Area-weighted RMSE of the geostrophic residual at one level, or of the hydrostatic residual between two levels. |
| :class:`~earth2studio.statistics.hydrostatic_column` | Unweighted mean square and signed tropical mean of the hydrostatic residual on every adjacent layer the state actually has. |
| :class:`~earth2studio.statistics.zonal_wind_max` | Maximum of the zonal-mean zonal wind inside a latitude band, at one named level. |
| :class:`~earth2studio.statistics.ensemble_error` | Member mean and standard error of a score that still has an ensemble dimension. |
| :class:`~earth2studio.statistics.paired_difference` | ``statistic(x) - statistic(y)`` on a shared grid. |

Dry mass of a state that has mean sea-level pressure and total column water is
``spatial_mean(ps / g - tcwv)``, with ``ps`` derived from mean sea-level
pressure and orography when the model does not predict surface pressure.
Water is ``spatial_mean(tcwv)``. Total energy is ``spatial_mean`` of
``pressure_integral("e")(energy_integrand(x), ps) / g``. A state that lacks
one of those names simply does not have that budget.

:class:`~earth2studio.statistics.balance_rmse` with ``kind="geostrophic"``
uses ``u``, ``v`` and geopotential ``z`` at one level (500 hPa by default) and
drops the belt ``|lat| < 10`` and the poles. ``kind="hydrostatic"`` uses the
two levels 500 and 850 hPa by default and virtual temperature
``T (1 + 0.6078 q)`` when both levels have ``q``.

## Column residual

:class:`~earth2studio.statistics.hydrostatic_column` is the addition relative
to PhysMetrics.Weather. The 500–850 hPa residual can stay quiet while the
column above it does not. HADRIAN finds that, for FourCastNet 3, the
imbalance that precedes a failed rollout is largest in the tropical 50–100 hPa
layer.

Levels are whatever ``z`` and ``t`` names the array contains, sorted by
pressure. A model with two shared levels produces one layer. A model with
thirteen produces twelve. Specific humidity enters a layer only when both
bounds have ``q``. The residual of the layer between an upper and a lower
level is

```math
r = \frac{R_d}{2}(T_{v,\mathrm{upper}} + T_{v,\mathrm{lower}})
\ln\frac{p_\mathrm{lower}}{p_\mathrm{upper}}
- (\Phi_\mathrm{upper} - \Phi_\mathrm{lower}).
```

Positive ``r`` means the geopotential thickness is too thin. The result has a
``layer`` coordinate labelled by the bounds (``50-100``) and a ``component``
coordinate:

- ``mean_square`` is the unweighted mean of ``r²`` over the grid.
- ``tropical_mean`` is the unweighted mean of ``r`` over ``|lat| <= 20``
  (the half-width is an argument).

``D`` is the square root of the mean of ``mean_square`` over layers. A layer's
share of ``D²`` is its ``mean_square`` divided by the sum. Both are reductions
of the stored array, so they exist for any set of levels. The 50–100 hPa
series is the ``50-100`` entry when those two levels are present.

:class:`~earth2studio.statistics.zonal_wind_max` reads ``u`` at one level,
takes the zonal mean, and returns the maximum inside the same tropical band.
The default level is 50 hPa. A missing name raises, and a caller that does not
have that level passes another one or skips the score.

## Several members

The snapshot statistics keep an ensemble dimension, because they only remove
latitude, longitude, and, when they read a column, variable. Pass
``ensemble_dimension`` to :class:`~earth2studio.statistics.paired_difference`
when the reference has no member axis: the reference score is broadcast across
members. :class:`~earth2studio.statistics.ensemble_error` then replaces that
axis with ``member_stat`` entries ``mean`` and ``sem``, the unbiased member
standard deviation divided by ``sqrt(n)``. Two members are required. A single
member is already the score.

## References

- Kasteleyn et al., PhysMetrics.Weather: an evaluation framework for physical
  consistency in ML weather models, https://arxiv.org/abs/2606.10642
- Wang et al., Training-free hydrostatic adjustment and limiters allow stable
  multi-year rollouts of AI weather models, https://arxiv.org/abs/2611.38793
