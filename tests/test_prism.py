"""Independent volume integration and exterior limits of a finite prism."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.gravity import prism_field

BOUNDS = np.array([-10.0, 20.0, 1.0, 41.0, -8.0, 42.0])
DENSITY = 2670 * u.kg / u.m**3


def integrate(bounds, site, density=2670.0, order=16):
    """Integrate Newton's kernel and its first two Cartesian derivatives."""
    nodes, w = np.polynomial.legendre.leggauss(order)
    lo, hi = bounds[::2], bounds[1::2]
    half = (hi - lo) / 2
    xyz = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1)
    offset = (lo + half - site + xyz * half).reshape(-1, 3)
    r = np.linalg.norm(offset, axis=1)
    mass = density * half.prod() * np.einsum("i,j,k->ijk", w, w, w).ravel()
    potential = 6.67430e-11 * mass / r
    g = (potential / r**2) @ offset
    h = 3 * (offset.T * (potential / r**4)) @ offset - np.eye(3) * sum(potential / r**2)
    return potential.sum(), g, h


@pytest.mark.parametrize(
    "site",
    [
        [-70, -65, -90],
        [70, 65, 90],
        [5, -40, 12],
        [5, 21, 90],
        [20, 41, 90],
        [20, 41, -54],
        [-10, 1, 90],
        [100, 21, 17],
        [230, -125, 90],
        [245, -180, 290],
        [6000, 4000, -9000],
    ],
)
def test_newton_integral(site):
    expected = integrate(BOUNDS, site, order=24)
    lower = integrate(BOUNDS, site, order=16)
    f = prism_field(BOUNDS * u.m, np.array(site) * u.m, density=DENSITY)
    for q, v, control in zip(f, expected, lower, strict=True):
        # Bound the absolute error of near-zero components by reference
        # to the largest component at this site.
        scale = np.max(abs(v))
        np.testing.assert_allclose(v, control, rtol=2e-11, atol=scale * 1e-12)
        np.testing.assert_allclose(q.magnitude, v, rtol=2e-11, atol=scale * 1e-12)
    assert abs(f.invariants[0].magnitude) < 2e-12 * np.max(abs(f.hessian.magnitude))


def test_shapes_sign_and_limits():
    pts = np.array([[[5, 21, -90], [5, 21, 90]], [[20, 41, 90], [20 + 1e-10, 41, 90]]])
    f = prism_field(BOUNDS * 100 * u.cm, pts * u.m, density=-2.67 * u.g / u.cm**3)
    assert f.potential.shape == (2, 2)
    assert f.acceleration.shape == (2, 2, 3)
    assert f.hessian.shape == (2, 2, 3, 3)
    assert np.all(f.potential.magnitude < 0)
    assert f.acceleration[0, 1, 2].magnitude > 0
    for q in f:
        np.testing.assert_allclose(q.magnitude[1, 0], q.magnitude[1, 1], rtol=5e-11)
    for pos in ([0, 10, 1], [20, 41, 42], [5, 11, -8]):
        with pytest.raises(ValueError, match="within"):
            prism_field(BOUNDS * u.m, pos * u.m, density=DENSITY)
    with pytest.raises(ValueError, match="increasing"):
        prism_field(BOUNDS[::-1] * u.m, pts * u.m, density=DENSITY)


@pytest.mark.parametrize("x", [1251, 3995, 4005])
def test_slender_prism_across_switch(x):
    bounds = np.array([-500.0, 500.0, -1.0, 1.0, -0.5, 0.5])
    point = np.array([x, 0, 0])
    f = prism_field(bounds * u.m, point * u.m, density=DENSITY)
    for q, expected in zip(f, integrate(bounds, point, order=24), strict=True):
        np.testing.assert_allclose(
            q.magnitude, expected, rtol=1e-12, atol=1e-14 * np.max(abs(expected))
        )
    np.testing.assert_array_equal(f.acceleration.magnitude[1:], 0)


def test_gravitational_constant_choice():
    # Use sites on both sides of the switch to volume integration.
    sites = [[-70, -65, -90], [6000, 4000, -9000]] * u.m
    unit = u.m**3 / (u.kg * u.s**2)
    args = (BOUNDS * u.m, sites)
    default = prism_field(*args, density=DENSITY)
    codata = prism_field(
        *args, density=DENSITY, gravitational_constant=6.67430e-11 * unit
    )
    earlier = prism_field(
        *args,
        density=DENSITY,
        gravitational_constant=6.67428e-8 * u.cm**3 / (u.g * u.s**2),
    )
    for actual, explicit, other in zip(default, codata, earlier, strict=True):
        np.testing.assert_array_equal(actual.magnitude, explicit.magnitude)
        # Only the unit conversion and final scale differ.
        np.testing.assert_allclose(
            other.magnitude, actual.magnitude * (6.67428 / 6.67430), rtol=2e-15
        )


@pytest.mark.parametrize(
    "value", [1 * u.kg, -1 * u.m**3 / (u.kg * u.s**2), [1] * u.m**3 / (u.kg * u.s**2)]
)
def test_invalid_gravitational_constant(value):
    with pytest.raises(ValueError):
        prism_field(
            BOUNDS * u.m,
            [5, 21, 90] * u.m,
            density=DENSITY,
            gravitational_constant=value,
        )
