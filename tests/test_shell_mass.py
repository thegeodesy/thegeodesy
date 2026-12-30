"""Synthetic spherical shells with analytic integrals in SI units."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.conventions import constants
from thegeodesy.gravity import ShellMass, mass_correction, shell_mass

_DENSITY = u.kg / u.m**3


@pytest.mark.parametrize("inner", [6_378_000, 6_380_000])
@pytest.mark.parametrize("intervals", [256, 1024])
def test_uniform_shell(inner, intervals):
    thickness = 10_000
    radii = np.linspace(inner, inner + thickness, intervals + 1)

    result = shell_mass(radii * u.m, 1000 * u.g / u.m**3)
    correction = mass_correction(
        result.mass, evaluation_radius=inner * u.m, gravitational_constant=constants.G
    )

    # Difference of sphere volumes for unit density. For r² the trapezoidal
    # excess is exactly thickness³ / (6 n²) before multiplying by 4π.
    volume = 4 * math.pi * ((inner + thickness) ** 3 - inner**3) / 3
    excess = 4 * math.pi * thickness**3 / (6 * intervals**2)
    assert isinstance(result, ShellMass)
    assert result.samples == intervals + 1
    assert result.mass.shape == result.coarse_mass.shape == ()
    assert result.mass.units == result.coarse_mass.units == u.kg
    assert correction.units == u.m / u.s**2 and correction.shape == ()
    # A few rounding errors in multiplication and pairwise summation.
    assert_allclose(result.mass.magnitude, volume + excess, rtol=2e-15)
    assert_allclose(result.coarse_mass.magnitude, volume + 4 * excess, rtol=2e-15)
    expected = constants.G.magnitude * (volume + excess) / inner**2
    assert_allclose(correction.magnitude, expected, rtol=2e-15)


def test_linear_density_refinement():
    # The profile falls from 1 kg/m³ to zero over 10 km.
    inner, depth = 6_380_000, 10_000
    x = np.linspace(0, 1, 33)
    radius = inner + depth * x
    rho = 1 - x

    coarse = shell_mass(radius[::2] * u.m, rho[::2] * _DENSITY)
    fine = shell_mass(radius / 1000 * u.km, rho * _DENSITY)

    # Integrate (1-x)(1+qx)² from 0 to 1, with q the fractional depth.
    q = depth / inner
    scale = 4 * math.pi * depth * inner**2
    expected = 1 / 2 + q / 3 + q**2 / 12
    coarse_error = expected - coarse.mass.magnitude / scale
    fine_error = expected - fine.mass.magnitude / scale
    assert 0 < fine_error < coarse_error
    assert fine.coarse_mass == coarse.mass
    # The cubic's error quarters exactly. Allow a few rounding errors in
    # the normalised masses before subtraction and multiplication by four.
    assert_allclose(4 * fine_error, coarse_error, rtol=0, atol=2e-15)


def test_irregular_grid_keeps_the_last_interval():
    # Only the sample at 3 m contributes. Its weight is half the
    # distance between its neighbours (1 and 7 m, then 0 and 7 m).
    result = shell_mass([0, 1, 3, 7] * u.m, [1, 0, -2, 0] * _DENSITY)

    scale = 4 * math.pi * (-2) * 3**2
    assert_allclose(result.mass.magnitude, 3 * scale, rtol=1e-15)
    assert_allclose(result.coarse_mass.magnitude, 3.5 * scale, rtol=1e-15)

    vacuum = shell_mass([1, 2] * u.km, 0 * _DENSITY)
    assert vacuum.mass == 0 * u.kg
    assert vacuum.coarse_mass is None


def test_mass_correction_sign_and_explicit_parameters():
    # A synthetic G in cgs units distinguishes the supplied value from
    # the conventional constant. Doubling the radius quarters the result.
    result = mass_correction(
        -2000 * u.g,
        evaluation_radius=[[1, 2], [4, 8]] * u.km,
        gravitational_constant=1 * u.cm**3 / (u.g * u.s**2),
    )

    assert result.units == u.m / u.s**2
    assert_allclose(
        result.magnitude, [[-2e-9, -5e-10], [-1.25e-10, -3.125e-11]], rtol=1e-15
    )


@pytest.mark.parametrize(
    "radii",
    [1, [], [1], [[1, 2]], [-1, 1], [1, 1], [1, 3, 2], [1, np.inf]],
)
def test_invalid_radii(radii):
    with pytest.raises(ValueError):
        shell_mass(radii * u.m, 1 * _DENSITY)


@pytest.mark.parametrize(
    "density", [1 * u.Pa, [1] * _DENSITY, [[1, 1]] * _DENSITY, [1, np.nan] * _DENSITY]
)
def test_invalid_density(density):
    with pytest.raises(ValueError):
        shell_mass([1, 2] * u.m, density)


def test_unit_requirements():
    with pytest.raises(TypeError):
        shell_mass([1, 2], 1 * _DENSITY)
    with pytest.raises(TypeError):
        shell_mass([1, 2] * u.m, [1, 2])
    with pytest.raises(ValueError):
        shell_mass([1, 2] * u.s, 1 * _DENSITY)


@pytest.mark.parametrize(
    ("parameter", "invalid"),
    [
        ("mass", 1 * u.m),
        ("mass", [1, 2] * u.kg),
        ("evaluation_radius", [1, 0] * u.m),
        ("evaluation_radius", -1 * u.km),
        ("evaluation_radius", 1 * u.s),
        ("gravitational_constant", -constants.G),
        ("gravitational_constant", 1 * u.m**3 / u.s**2),
        ("gravitational_constant", np.ones(2) * constants.G),
    ],
)
def test_invalid_correction(parameter, invalid):
    arguments = dict(
        mass=1 * u.kg,
        evaluation_radius=1 * u.m,
        gravitational_constant=constants.G,
    )
    arguments[parameter] = invalid

    with pytest.raises(ValueError):
        mass_correction(**arguments)


def test_underflow_cannot_silently_erase_a_mass_or_correction():
    # Both final values are representable, but squaring r or forming
    # G times the mass first would underflow to zero in binary64.
    with pytest.raises(FloatingPointError):
        shell_mass([1e-165, 2e-165] * u.m, 1e260 * _DENSITY)
    with pytest.raises(FloatingPointError):
        mass_correction(
            1e-190 * u.kg,
            evaluation_radius=1e-140 * u.m,
            gravitational_constant=1e-190 * u.m**3 / (u.kg * u.s**2),
        )
