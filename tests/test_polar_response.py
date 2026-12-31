"""Synthetic radial accelerations and local sensitivities, without dated data."""

import erfa
import numpy as np
import pint
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.earth.polar import polar_response

ACC = u.m / u.s**2
SITE = dict(
    latitude=34 * u.degree,
    longitude=27 * u.degree,
    xp=0.31 * u.arcsec,
    yp=-0.17 * u.arcsec,
    rotation_rate=7e-5 * u.rad / u.s,
    radius=6000 * u.km,
    elastic_factor=1.1,
)


def test_axes():
    # At 45 degrees the axial coefficient is f * omega² * radius.
    # Allow a few ulps for trigonometry, including the quadrature zeros.
    result = polar_response(
        **(
            SITE
            | dict(
                latitude=[45, 45, -45, 0, 90, -90, 45, 45, 45] * u.degree,
                longitude=[0, 90, 0, 0, 0, 0, 90, 0, 180] * u.degree,
                xp=[1, 0, 1, 1, 1, 1, 1, 0, 1] * u.microradian,
                yp=[0, 1, 0, 0, 0, 0, 0, 1, 0] * u.microradian,
            )
        )
    )
    assert_allclose(
        result.effect.m_as(u.nm / u.s**2),
        [32.34, -32.34, -32.34, 0, 0, 0, 0, 0, -32.34],
        rtol=2e-15,
        atol=1e-14,
    )


def test_rotated_spin_axis():
    # ERFA pom00 transforms the intermediate z axis to terrestrial axes.
    # Odd part cancels the unperturbed field and quadratic terms. For
    # microradian tilts, subtraction amplifies roundoff by about 10^6.
    phi, lam = np.deg2rad([34, 27])
    radial = np.array(
        [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
    )
    x, y = np.deg2rad([0.31, -0.17]) / 3600

    def downward(sign):
        spin = 7e-5 * erfa.pom00(sign * x, sign * y, 0.0)[:, 2]
        return radial @ np.cross(spin, np.cross(spin, 6e6 * radial))

    expected = 1.1 * (downward(1) - downward(-1)) / 2
    assert_allclose(polar_response(**SITE).effect.m_as(ACC), expected, rtol=2e-9)


def test_reference():
    ref = SITE["xp"], SITE["yp"]
    result = polar_response(**SITE, reference=ref)
    assert result.effect.magnitude == 0
    assert result.d_xp == -result.d_reference_xp
    assert result.d_yp == -result.d_reference_yp
    assert polar_response(**SITE).d_reference_xp is None
    for sign in (1, -1):
        moved = SITE | dict(xp=ref[0] + sign * 0.02 * u.arcsec)
        change = polar_response(**moved, reference=ref)
        assert_allclose(
            change.effect.m_as(ACC),
            (sign * 0.02 * u.arcsec * result.d_xp).m_as(ACC),
            rtol=1e-14,
        )


@pytest.mark.parametrize("angle,length", [(u.arcsec, u.km), (u.rad, u.m)])
def test_partials(angle, length):
    data = SITE | dict(
        radius=SITE["radius"].to(length),
        reference_xp=0.04 * u.arcsec,
        reference_yp=0.03 * u.arcsec,
    )
    for name in ("xp", "yp", "reference_xp", "reference_yp"):
        data[name] = data[name].to(angle)

    def evaluate(**args):
        reference = args.pop("reference_xp"), args.pop("reference_yp")
        return polar_response(**args, reference=reference)

    result = evaluate(**data)
    # Steps near eps**(1/3) of each input balance quadratic truncation
    # against cancellation. Allow for smaller projected components.
    for name, value in data.items():
        step = abs(value) * 1e-5
        plus = evaluate(**(data | {name: value + step}))
        minus = evaluate(**(data | {name: value - step}))
        estimate = (plus.effect - minus.effect) / (2 * step)
        derivative = getattr(result, "d_" + name)
        assert_allclose(derivative.m_as(estimate.units), estimate.magnitude, rtol=2e-9)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(latitude=91 * u.degree),
        dict(longitude=1 * u.dimensionless),
        dict(xp=1 * u.m),
        dict(yp=None),
        dict(rotation_rate=1 * u.Hz),
        dict(radius=-1 * u.m),
        dict(radius=1 * u.s),
        dict(elastic_factor=1 * u.rad),
        dict(elastic_factor="2 rad"),
        dict(reference=(0 * u.rad,)),
        dict(reference=(0 * u.rad, np.nan * u.rad)),
        dict(xp=[] * u.rad),
        dict(xp=[0, np.nan] * u.arcsec),
        dict(yp=u.Quantity(np.ma.array([0, 1], mask=[False, True]), u.arcsec)),
        dict(xp=[0, 1] * u.rad, yp=[[1], [2]] * u.rad),
    ],
)
def test_invalid_inputs(invalid):
    with pytest.raises((ValueError, TypeError)):
        polar_response(**(SITE | invalid))


def test_foreign_elastic_factor():
    registry = pint.UnitRegistry()
    with pytest.raises((TypeError, ValueError)):
        polar_response(**(SITE | dict(elastic_factor=registry.Quantity(2, "rad"))))
    scaled = polar_response(**(SITE | dict(elastic_factor=110 * registry.percent)))
    assert scaled.effect == polar_response(**SITE).effect


@pytest.mark.filterwarnings("error")
def test_invalid_factor_components():
    foreign = pint.UnitRegistry()
    objects = np.empty(2, dtype=object)
    objects[0], objects[1] = 1, 2 * u.rad
    masked = np.ma.array([1, 2], mask=[False, True])
    for factor in (
        2 * u.rad,
        [2 * u.rad],
        [(1, 2 * foreign.rad)],
        [np.array([1, 2]) * u.degree],
        objects,
        [objects],
        [masked],
        [u.Quantity(masked, u.dimensionless)],
        [[1, np.ma.masked]],
        [1, True],
        [1, np.array(False)],
        [1, None],
        [1, 2j],
    ):
        with pytest.raises((TypeError, ValueError)):
            polar_response(**(SITE | dict(elastic_factor=factor)))


@pytest.mark.filterwarnings("error")
def test_unitless_factor_components():
    expected = polar_response(**SITE).effect.magnitude
    for factor in (
        [[1.1, 1.1]],
        [[1.1, 1.1 * u.dimensionless]],
        u.Quantity([[110, 110]], u.percent),
    ):
        result = polar_response(**(SITE | dict(elastic_factor=factor)))
        np.testing.assert_array_equal(result.effect.magnitude, [[expected, expected]])


@pytest.mark.filterwarnings("error")
def test_raw_factor_magnitudes():
    foreign = pint.UnitRegistry()
    for registry in (foreign, u):
        for unit in ("percent", "dimensionless"):
            for raw in (
                np.array([True]),
                np.array(False),
                np.array([1, True], dtype=object),
                np.ma.array([10, 20], mask=[False, True]),
                np.array([1j]),
                np.array([np.nan]),
                np.array([np.inf]),
            ):
                quantity = registry.Quantity(raw, unit)
                for factor in (quantity, [quantity], [[quantity]]):
                    with pytest.raises((TypeError, ValueError)):
                        polar_response(**(SITE | dict(elastic_factor=factor)))

    for factor in ([[1, True]], [(1.0, np.bool_(False))], np.array([1, True], object)):
        with pytest.raises((TypeError, ValueError)):
            polar_response(**(SITE | dict(elastic_factor=factor)))

    valid = [[foreign.Quantity(110, "percent"), 1.1 * u.dimensionless]]
    expected = polar_response(**SITE).effect.magnitude
    for factor in (valid, [u.Quantity(np.array([110, 110]), "percent")]):
        result = polar_response(**(SITE | dict(elastic_factor=factor)))
        np.testing.assert_array_equal(result.effect.magnitude, [[expected, expected]])
