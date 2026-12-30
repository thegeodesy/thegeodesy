"""Controls for subtracting the normal field in a model's harmonic basis."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import (
    GRS80,
    LevelEllipsoid,
    harmonic_field,
    normal_zonals,
    subtract_normal_zonals,
)
from thegeodesy.numerics import Harmonics, harmonic_index

GM = u.m**3 / u.s**2
PARAMETERS = dict(gm=GRS80.gm, reference_radius=GRS80.a)


def test_grs80_on_a_different_scale():
    # Doubling GM and halving R multiplies the reference monopole by
    # 1/2 and its quadrupole by 2. J2 is a defining GRS80 constant.
    parameters = dict(gm=797201 * u.km**3 / u.s**2, reference_radius=3189.0685 * u.km)
    result = normal_zonals(3, **parameters)
    expected = np.zeros(10)
    expected[0] = 0.5
    expected[3] = -2 * 0.00108263 / np.sqrt(5)

    # Allow rounding of the kilometre conversion and normalisation.
    np.testing.assert_allclose(result.cosine, expected, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(result.sine, 0)
    residual = subtract_normal_zonals(result, **parameters)
    np.testing.assert_array_equal(residual.cosine, 0)


def test_exact_cancellation_with_a_nonbinary_radius_ratio():
    gm = 3986004.415e8 * GM
    radius = 6378136.3 * u.m
    scale = (GRS80.gm / gm).magnitude
    ratio = (GRS80.a / radius).magnitude
    model = np.zeros((2, 11, 11))
    model[0, 0, 0] = scale
    for n in range(2, 11, 2):
        model[0, n, 0] = -scale * ratio**n * GRS80.zonal(n) / np.sqrt(2 * n + 1)

    residual = subtract_normal_zonals(
        Harmonics.from_arrays(model), gm=gm, reference_radius=radius
    )
    np.testing.assert_array_equal(residual.cosine, 0)


@pytest.mark.parametrize("degree", [0, 1, 2, 9, 10, 12])
def test_matching_terms_cancel_exactly(degree):
    values = np.zeros((2, degree + 1, degree + 1))
    values[0, 0, 0] = 1
    for n in range(2, degree + 1, 2):
        values[0, n, 0] = -GRS80.zonal(n) / np.sqrt(2 * n + 1)
    model = Harmonics.from_arrays(values)

    result = subtract_normal_zonals(model, **PARAMETERS)

    assert result.degree == degree
    np.testing.assert_array_equal(result.cosine, 0)
    np.testing.assert_array_equal(result.sine, 0)
    np.testing.assert_array_equal(model.arrays(), values)


@pytest.mark.parametrize("direction", [-1, 1])
def test_neighbouring_gravitational_parameters(direction):
    mass = GRS80.gm.m_as(GM)
    delta = direction * np.spacing(mass)
    gm = (mass + delta) * GM
    residual = subtract_normal_zonals(
        Harmonics([1], [0]), gm=gm, reference_radius=GRS80.a
    )

    # Dividing the two GMs first loses part of the one-spacing difference.
    assert residual.cosine[0] == delta / gm.magnitude


def test_interval_distinguishes_an_absent_monopole_from_an_explicit_zero():
    model = Harmonics([0, 2, 3], [0, 0, -7])
    full = subtract_normal_zonals(model, **PARAMETERS)
    high = subtract_normal_zonals(model, min_degree=1, **PARAMETERS)

    np.testing.assert_array_equal(full.cosine, [-1, 2, 3])
    np.testing.assert_array_equal(high.cosine, model.cosine)
    np.testing.assert_array_equal(full.sine, model.sine)


def test_subtract_only_selected_zonals():
    # An odd lower bound and an inclusive upper bound both matter.
    model = np.zeros((2, 15, 15))
    model[0, 0, 0] = 1.25
    model[0, 2, 0] = -1e-4
    model[0, 11, 0] = 3e-8
    model[:, 12, 3] = [2e-12, -5e-12]
    model[0, 14, 0] = -2e-16
    source = Harmonics.from_arrays(model)
    high = normal_zonals(12, min_degree=11, **PARAMETERS)
    residual = subtract_normal_zonals(
        source, min_degree=11, max_degree=12, **PARAMETERS
    )

    expected = model.copy()
    expected[0, 12, 0] = GRS80.zonal(12) / 5
    np.testing.assert_array_equal(residual.arrays(), expected)
    assert np.count_nonzero(high.cosine) == 1
    assert high.cosine[harmonic_index(12, 0)] == -expected[0, 12, 0]
    np.testing.assert_array_equal(source.arrays(), model)


def _static_field(flattening):
    surface = Ellipsoid("Synthetic", "Test", 8 * u.m, flattening)
    return LevelEllipsoid(surface, 12 * GM, 0 * u.rad / u.s)


def test_nonrotating_polar_potential_and_acceleration():
    # Without rotation, J(2k) = (-1)^(k+1) e^(2k)/(2k+1). Since P_n(1)=1
    # the potential on the polar axis sums to GM/E atan(E/r), E = ae.
    field = _static_field(0.2)
    scales = dict(gm=24 * GM, reference_radius=5 * u.m)
    model = normal_zonals(30, field=field, **scales)
    result = harmonic_field(model, 90 * u.deg, 0 * u.deg, 16 * u.m, **scales)

    # E = 4.8 m. The first omitted term is below 6e-19 relative for
    # potential and 2e-17 for acceleration. Allow for synthesis rounding.
    expected = 12 / 4.8 * np.arctan(4.8 / 16)
    np.testing.assert_allclose(
        result.potential.m_as(u.m**2 / u.s**2), expected, rtol=5e-15, atol=0
    )
    np.testing.assert_allclose(
        result.outward.m_as(u.m / u.s**2), -12 / (16**2 + 4.8**2), rtol=5e-15, atol=0
    )


def test_large_radial_power_and_vanishing_zonal():
    # At f=1/32 and a/R=4, (ae/R)^2 is exactly 63/64. Separately,
    # 4^600 overflows and J600 underflows to zero in binary64.
    field = _static_field(1 / 32)
    result = normal_zonals(
        600, min_degree=600, gm=field.gm, reference_radius=2 * u.m, field=field
    )
    expected = (63 / 64) ** 300 / (601 * np.sqrt(1201))

    # Allow a few ulps for the nonrotating J2 and the normalisation.
    np.testing.assert_allclose(
        result.cosine[harmonic_index(600, 0)], expected, rtol=2e-15, atol=0
    )


def test_spherical_limit_and_nonunit_monopole():
    sphere = _static_field(0)
    result = subtract_normal_zonals(
        Harmonics([0.75, 0, 0, 0.5, 0, 0], np.zeros(6)),
        gm=24 * GM,
        reference_radius=4 * u.m,
        field=sphere,
    )
    np.testing.assert_array_equal(result.cosine, [0.25, 0, 0, 0.5, 0, 0])


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        (dict(degree=True), TypeError),
        (dict(degree=2191), ValueError),
        (dict(min_degree=-1), ValueError),
        (dict(min_degree=3), ValueError),
        (dict(field=GRS80.surface), TypeError),
        (dict(gm=1), TypeError),
        (dict(gm=0 * GM), ValueError),
        (dict(gm=np.nan * GM), ValueError),
        (dict(gm=GRS80.gm / u.rad), ValueError),
        (dict(reference_radius=1 * u.s), ValueError),
        (dict(reference_radius=[1] * u.m), ValueError),
        (dict(reference_radius=-1 * u.m), ValueError),
    ],
)
def test_invalid_basis(kwargs, exception):
    with pytest.raises(exception):
        normal_zonals(**(dict(degree=2) | PARAMETERS | kwargs))


def test_invalid_series_or_interval():
    with pytest.raises(TypeError):
        subtract_normal_zonals([1], **PARAMETERS)
    with pytest.raises(ValueError, match="interval"):
        subtract_normal_zonals(Harmonics([1], [0]), max_degree=1, **PARAMETERS)
    with pytest.raises(FloatingPointError):
        normal_zonals(100, gm=GRS80.gm, reference_radius=1 * u.m)
