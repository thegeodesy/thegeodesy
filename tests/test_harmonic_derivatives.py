import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.gravity import (
    harmonic_field,
    harmonic_observables,
    harmonic_tensor,
    spherical_frame,
)
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics

R = 6400000.0
GM = 4.096e14 * u.m**3 / u.s**2
MODEL = Harmonics([1], [0])
FIELD = Harmonics([1, 0.01, 0.02, 0.04, -0.03, 0.012], [0, 0, 0.01, 0, 0.017, -0.01])
KW = dict(gm=GM, reference_radius=R * u.m, omega=7.0e-5 * u.rad / u.s)
ACCEL = u.m / u.s**2


def angles(p):
    x, y, z = p.T
    h = np.hypot(x, y)
    return np.arctan2(z, h) * u.rad, np.arctan2(y, x) * u.rad, np.hypot(h, z) * u.m


def acceleration(p):
    lat, lon, r = angles(p)
    field = harmonic_field(FIELD, lat, lon, r, **KW)
    local = np.column_stack([x.m_as(ACCEL) for x in field[1:]])
    return np.einsum("nji,nj->ni", spherical_frame(lat, lon), local)


def test_hessian_in_cartesian_frame():
    p = R * np.array([[0, 0, 1], [0, 0, -1.1], [0.6, 0.8, 0.25], [1, 0, 0]])
    lat, lon, r = angles(p)
    frame = spherical_frame(lat, lon)
    local = harmonic_tensor(FIELD, lat, lon, r, block_size=2, **KW).m_as(u.s**-2)
    tensor = frame.swapaxes(-1, -2) @ local @ frame
    # 30 m balances coordinate rounding with O((h/r)^2) truncation.
    expected = np.stack(
        [(acceleration(p + d) - acceleration(p - d)) / 60 for d in 30 * np.eye(3)],
        axis=-1,
    )
    np.testing.assert_allclose(tensor, expected, atol=8e-16, rtol=0)
    np.testing.assert_allclose(
        tensor.trace(axis1=1, axis2=2), 2 * (7e-5) ** 2, atol=4e-21, rtol=0
    )


def test_monopole_and_shared_errors():
    tensor = harmonic_tensor(
        MODEL, 0 * u.deg, 0 * u.deg, R * u.m, gm=GM, reference_radius=R * u.m
    )
    np.testing.assert_allclose(
        tensor.m_as(u.s**-2), 10 / R * np.diag([2, -1, -1]), rtol=2e-15
    )
    xyz = Quantity(
        np.array([R, 0, 0, R, 0, 0]) * u.m,
        uncertainty=[1, 0, 0, 2, 0, 0],
        name="position",
    )
    gm = Quantity(GM, uncertainty=GM * 1.0e-8)
    scale = Quantity(0.0, uncertainty=1.0e-9)
    f = harmonic_observables(
        MODEL, xyz, gm=gm, reference_radius=R * u.m, coefficient_modes=[(MODEL, scale)]
    )
    # Both mass and scale are common. Position errors are independent.
    delta = f.inward[1] - f.inward[0]
    assert delta.uncertainty.std.m_as(ACCEL) == pytest.approx(
        20 / R * np.sqrt(5), rel=1e-14
    )
    expected = (10e-8) ** 2 + (10e-9) ** 2
    assert f.x.covariance(f.inward).m_as(ACCEL**2)[0, 1] == pytest.approx(
        -expected, rel=1e-14, abs=0
    )


def test_signed_coordinate_slopes_including_radial_frame_change():
    p = R * np.array([0.56, 0.73, -0.42])
    direction = np.array([0.7, -0.2, 0.52])
    error = Quantity(0 * u.m, uncertainty=1.0)
    xyz = Quantity.exact(p * u.m) + error * direction
    f = harmonic_observables(FIELD, xyz, **KW)
    samples = [
        harmonic_observables(FIELD, (p + step * direction) * u.m, **KW)
        for step in [-25, 25]
    ]
    for q, minus, plus in zip(f, *samples, strict=True):
        target = (plus.nominal - minus.nominal).magnitude / 50
        actual = q.covariance(error).magnitude.ravel()
        np.testing.assert_allclose(actual, target, rtol=3e-9, atol=2e-16)


def test_signed_coefficient_modes_and_unknowns():
    q = Quantity(0.0, name="scale")
    xyz = [R, 0, 0] * u.m
    common = harmonic_observables(MODEL, xyz, coefficient_modes=[(MODEL, q)], **KW)
    assert common.inward.uncertainty.missing == ("scale",)
    cancelled = harmonic_observables(
        MODEL, xyz, coefficient_modes=[(MODEL, q), (MODEL, -q)], **KW
    )
    assert not cancelled.inward.uncertainty.missing
    with pytest.raises(ValueError):
        harmonic_observables(
            MODEL, xyz, coefficient_modes=[(MODEL, Quantity(1.0))], **KW
        )
    with pytest.raises(ValueError):
        harmonic_observables(MODEL, [0, 0, 0] * u.m, **KW)


@pytest.mark.parametrize("point", [[0, R, 0], [0, 0, -R], [0, -R, 0]])
def test_exact_transverse_error_at_axes(point):
    cross = Quantity(0 * u.m, name="transverse")
    sites = Quantity.exact(point * u.m) + cross * np.array([1.0, 0.0, 0.0])
    f = harmonic_observables(MODEL, sites, **KW)
    assert f.x.nominal.magnitude[0] == 0.0
    assert f.x.uncertainty.missing == ("transverse",)
    for q in (f.potential, f.inward, f.magnitude, f.y, f.z):
        assert not q.uncertainty.missing


def test_tiny_genuine_response_is_preserved():
    cross = Quantity(0 * u.m, name="transverse")
    sites = Quantity.exact([1e-12, R, 0] * u.m) + cross * np.array([1.0, 0.0, 0.0])
    f = harmonic_observables(MODEL, sites, **KW)
    assert f.potential.uncertainty.missing == ("transverse",)


def test_pole_with_signed_zero_coordinates():
    a = harmonic_observables(FIELD, [0.0, 0.0, R] * u.m, **KW)
    b = harmonic_observables(FIELD, [-0.0, -0.0, R] * u.m, **KW)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.nominal.magnitude, y.nominal.magnitude)


def test_common_fractional_gm_and_series_error_cancel():
    q = Quantity(0.0, name="scale")
    mass = (1 + q) * GM
    result = harmonic_observables(
        FIELD,
        [7200000, 0, 0] * u.m,
        gm=mass,
        reference_radius=R * u.m,
        coefficient_modes=[(FIELD, -q)],
    )
    for channel in result:
        assert not channel.uncertainty.missing
    assert mass.uncertainty.missing == ("scale",)
