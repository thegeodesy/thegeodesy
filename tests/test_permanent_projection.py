"""Synthetic WGS84 controls at zero longitude and ellipsoidal height.

Allow 16 binary64 epsilons at field scale for conversion, trigonometry
and projection (3e-15 m²/s² and 2e-21 m/s²). Positive gravity is inward.
"""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.earth.permanent import (
    permanent_tide_amplitude,
    permanent_tide_projection,
    tide_corrections,
)
from thegeodesy.geometry import geodetic_to_geocentric
from thegeodesy.gravity import WGS84
from thegeodesy.referencing import Epoch

A = 6378137
R = 6378136.3
POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
BASIS = dict(normalisation="4pi", reference_radius=A * u.m)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_dated_projection(order):
    t = np.repeat(order, 4)
    epochs = Epoch(2451545, t * 36525, scale="tt")
    normal = np.tile([0, 45, -90, 45], 2) * u.deg
    site = geodetic_to_geocentric(normal, 0 * u.deg, 0 * u.m, ellipsoid=WGS84.surface)
    amplitude = permanent_tide_amplitude(epochs, **BASIS)
    primary = np.choose(t, [-2.9166, -2.9175])
    expected = 2 * primary * (A / R) ** 2 / (3 * np.sqrt(5))
    np.testing.assert_allclose(amplitude.m_as(POT), expected, rtol=0, atol=3e-15)

    args = (site.latitude, site.radius)
    direct = permanent_tide_projection(
        *args, normal_latitude=normal, amplitude=amplitude
    )
    # WGS 84 (NGA.STND.0036_1.0.0), prime vertical section without ERFA.
    # Differentiate A(2z²-x²-y²)/(3R²) and dot with the inward normal.
    s, c = np.sin(normal.m_as(u.rad)), np.cos(normal.m_as(u.rad))
    q = (1 - 1 / 298.257223563) ** 2
    n = A / np.sqrt(c * c + q * s * s)
    x, z = n * c, n * q * s
    inward = 2 * primary * (x * c - 2 * z * s) / (3 * R**2)
    np.testing.assert_allclose(direct.m_as(ACC), inward, rtol=0, atol=2e-21)

    other = dict(normalisation="schmidt", reference_radius=6300 * u.km)
    converted = permanent_tide_amplitude(epochs, **other)
    same = permanent_tide_projection(
        *args, normal_latitude=normal, amplitude=converted, **other
    )
    np.testing.assert_allclose(same.m_as(ACC), inward, rtol=0, atol=2e-21)
    radial = permanent_tide_projection(*args, amplitude=amplitude)
    assert abs((direct - radial).m_as(ACC)[1]) > 1e-9
    static = permanent_tide_projection(*args, normal_latitude=normal)
    assert np.all(abs((direct - static).m_as(ACC)) > 1e-15)

    for i, coefficient in enumerate(expected):
        correction = tide_corrections(
            site.latitude[i],
            site.radius[i],
            normal_latitude=normal[i],
            amplitude=float(coefficient) * POT,
            source="mean-tide",
            target="zero-tide",
            gravity=10 * ACC,
            h2=0.6,
            k2=0.3,
            l2=0.08,
        )
        assert abs(correction.gravity.m_as(ACC) + direct[i].m_as(ACC)) < 2e-21

    params = dict(
        normal_latitude=normal,
        amplitude=amplitude,
        source="tide-free",
        gravity=10 * ACC,
        h2=0.6,
        k2=0.3,
        l2=0.08,
    )
    mean = tide_corrections(*args, target="mean-tide", **params)
    zero = tide_corrections(*args, target="zero-tide", **params)
    np.testing.assert_allclose(
        (mean.gravity - direct).m_as(ACC), zero.gravity.m_as(ACC), rtol=0, atol=2e-21
    )
    for key in ("deformation_potential", "north", "radial"):
        np.testing.assert_array_equal(
            getattr(mean, key).magnitude, getattr(zero, key).magnitude
        )


def test_invalid_projection():
    tt = Epoch(2451545, scale="tt")
    for invalid in (
        Epoch(2451545, scale="tai"),
        Epoch([[2451545]], scale="tt"),
        2451545,
    ):
        with pytest.raises((TypeError, ValueError)):
            permanent_tide_amplitude(invalid, **BASIS)
    for options in (
        dict(normalisation="unknown"),
        dict(reference_radius=0 * u.m),
        dict(reference_radius=np.nan * u.m),
        dict(reference_radius=[1] * u.m),
    ):
        with pytest.raises(ValueError):
            permanent_tide_amplitude(tt, **(BASIS | options))
    for invalid in (
        dict(amplitude=[1, 2, 3] * POT),
        dict(normal_latitude=91 * u.deg),
        dict(amplitude=np.inf * POT),
        dict(amplitude=1 * u.m),
    ):
        with pytest.raises((TypeError, ValueError)):
            permanent_tide_projection([0, 45] * u.deg, A * u.m, **invalid)
