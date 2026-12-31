"""USSA76 tabular densities and independent hydrostatic integrations."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from thegeodesy import u
from thegeodesy.earth import ussa76_density, ussa76_pressure

_DENSITY = u.kg / u.m**3


def test_geopotential_table():
    # US Standard Atmosphere 1976, Table I, geopotential (H) rows on
    # pp. 50, 58, 60, 62, 64 and 66. Using geometric Z would move the
    # last point by over a kilometre. Densities have five significant digits.
    height = [-5, 11, 15, 20, 25, 32, 40, 47, 50, 51, 60, 71, 80, 84.5] * u.km
    expected = [
        1.9305,
        0.36392,
        0.19367,
        0.088035,
        0.039466,
        0.013225,
        0.0038510,
        0.0014275,
        0.00097752,
        0.00086160,
        0.00028832,
        0.000064211,
        0.000015701,
        0.0000073914,
    ]

    density = ussa76_density(height)

    assert density.units == _DENSITY
    # Half of the last printed place in each row.
    places = np.floor(np.log10(expected)) - 4
    assert np.all(abs(density.magnitude - expected) <= 0.5 * 10**places)


def _hydrostatic_state(height, start=0, pressure=101325):
    # Integrate d log(p) / dH = -g0 M0 / (R* T_M) by numerical quadrature.
    # Interpolate the temperature profile between knots instead of using
    # the layer pressure formulae. The final knot follows Table 4's -2 K/km.
    knots = [-5000, 0, 11000, 20000, 32000, 47000, 51000, 71000, 84852]
    temperatures = [
        320.65,
        288.15,
        216.65,
        216.65,
        228.65,
        270.65,
        270.65,
        214.65,
        186.946,
    ]
    gas_constant = 8314.32 / 28.9644

    def temperature(h):
        return np.interp(h, knots, temperatures)

    integral, error = quad(
        lambda h: 9.80665 / (gas_constant * temperature(h)),
        start,
        height,
        points=[h for h in knots if start < h < height],
    )
    assert error < 2e-13
    pressure *= math.exp(-integral)
    return pressure, pressure / (gas_constant * temperature(height))


def _hydrostatic_density(height, start=0, pressure=101325):
    return _hydrostatic_state(height, start, pressure)[1]


@pytest.mark.parametrize(
    "base, previous, pressure_below, pressure_above",
    [
        (11000, 0, 101325, 22632),
        (20000, 11000, 22632, 5474.8),
        (32000, 20000, 5474.8, 868.01),
        (47000, 32000, 868.01, 110.90),
        (51000, 47000, 110.90, 66.938),
        (71000, 51000, 66.938, 3.9564),
    ],
)
def test_boundary_layers(base, previous, pressure_below, pressure_above):
    heights = [base - 0.01, base, base + 0.01]
    smooth = ussa76_density(heights * u.m)
    tabulated = ussa76_density(heights * u.m, tabulated_pressure=True)

    # The lower layer owns the boundary even when printed pressures
    # differ. Resolve each jump, allowing for quadrature and round-off.
    expected = [
        _hydrostatic_density(heights[0], previous, pressure_below),
        _hydrostatic_density(base, previous, pressure_below),
        _hydrostatic_density(heights[2], base, pressure_above),
    ]
    assert_allclose(tabulated.magnitude, expected, rtol=3e-14)
    pressure, continuous = np.array([_hydrostatic_state(h) for h in heights]).T
    result = ussa76_pressure(heights * u.m)
    assert_allclose(result.pressure.magnitude, pressure, rtol=3e-14)
    assert_allclose(
        result.height_derivative.magnitude, -9.80665 * continuous, rtol=3e-14
    )
    assert np.all(np.diff(result.pressure.magnitude) < 0)
    assert_allclose(smooth.magnitude, continuous, rtol=3e-14)
    assert np.all(np.diff(smooth.magnitude) < 0)


@pytest.mark.parametrize("tabulated", [False, True])
def test_shape_units_and_top(tabulated):
    heights = np.array([[-5000, 0, 11000], [25000, 80000, 84852]])
    grid = ussa76_density(heights / 1000 * u.km, tabulated_pressure=tabulated)
    scalar = ussa76_density(84852 * u.m, tabulated_pressure=tabulated)

    assert grid.shape == (2, 3)
    assert scalar.shape == ()
    assert scalar.units == grid.units == _DENSITY
    assert_array_equal(grid.magnitude[-1, -1], scalar.magnitude)
    vector = ussa76_density(heights.ravel() * u.m, tabulated_pressure=tabulated)
    assert_array_equal(grid.magnitude.ravel(), vector.magnitude)
    start = (71000, 3.9564) if tabulated else ()
    expected = _hydrostatic_density(84852, *start)
    assert_allclose(scalar.magnitude, expected, rtol=3e-14)


@pytest.mark.parametrize(
    "height",
    [
        np.nextafter(-5000.0, -np.inf),
        np.nextafter(84852.0, np.inf),
        np.nan,
        np.inf,
        1j,
    ],
)
def test_bad_element_invalidates_whole_array(height):
    with pytest.raises(ValueError):
        ussa76_density([0, height] * u.m)


def test_invalid_inputs():
    with pytest.raises(TypeError):
        ussa76_density(0)
    with pytest.raises(ValueError):
        ussa76_density(1 * u.s)
    with pytest.raises(ValueError):
        ussa76_density(u.Quantity(np.ma.array([0, 1], mask=[0, 1]), u.m))
    with pytest.raises(ValueError):
        ussa76_density(u.Quantity(np.array([True]), u.m))
    with pytest.raises(TypeError):
        ussa76_density(0 * u.m, tabulated_pressure="no")


def test_ussa76_pressure_at_layer_bases():
    # Carmichael, PressureValues 1.2 (1996), ratios to sea level printed
    # to 13 decimal places. The final row uses 71 + 13.852 km.
    # https://www.pdas.com/atmospressure.html
    heights = [11, 20, 32, 47, 51, 71, 84.852] * u.km
    ratios = [
        0.2233611050922,
        0.0540329501078,
        0.0085666783593,
        0.0010945601338,
        0.0006606353133,
        0.0000390468337,
        0.0000036850095,
    ]

    pressure = ussa76_pressure(heights).pressure

    assert_allclose(pressure.magnitude / 101325, ratios, atol=5e-14, rtol=0)


def test_ussa76_pressure_and_derivative():
    # Include the endpoints, both isothermal layers and a repeated height.
    heights = [84852, 15000, -5000, 25000, 50000, 40000, 60000, 80000, 15000]
    pressure, density = np.array([_hydrostatic_state(h) for h in heights]).T

    result = ussa76_pressure(heights * u.m)

    # As at the layer boundaries, allow for quadrature and round-off.
    assert_allclose(result.pressure.magnitude, pressure, rtol=3e-14)
    assert_allclose(result.height_derivative.magnitude, -9.80665 * density, rtol=3e-14)
