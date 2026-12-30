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


@pytest.mark.parametrize("degree", [0, 2])
@pytest.mark.parametrize(
    "fields", [("potential",), ("inward",), ("inward", "potential")]
)
def test_selected_zonal_gradients(degree, fields):
    # Pole, P2 node and a southern site at different orbital heights.
    directions = np.array([[0, 0, 1], [1, 1, 1], [3, 4, -2]], dtype=float)
    e = directions / np.linalg.norm(directions, axis=1)[:, None]
    r = R + np.array([0, 1250, 450000])
    points = r[:, None] * e
    zonal = Harmonics([0, 0, 0, -0.001, 0, 0], np.zeros(6))
    model = MODEL if degree == 0 else zonal

    # Fully normalised P20 = sqrt(5) P2(t), t = z/r.
    # For V = A r^-k P(t), inward = k V/r. Differentiating each
    # radial power uses r grad(t) = z_hat - t e, even at a node.
    t = e[:, 2]
    k = degree + 1
    scale = GM.magnitude / r * (R / r) ** degree
    polynomial = np.ones_like(t)
    angular = np.zeros_like(e)
    if degree == 2:
        scale *= -0.001 * np.sqrt(5)
        polynomial = (3 * t**2 - 1) / 2
        angular = 3 * t[:, None] * ([0, 0, 1] - t[:, None] * e)

    for axis in np.eye(3):
        offset = Quantity(0 * u.m, uncertainty=1)
        xyz = Quantity.exact(points.ravel() * u.m) + offset * np.tile(axis, len(r))
        result = harmonic_observables(
            model,
            xyz.to(u.km),
            gm=GM.to(u.km**3 / u.s**2),
            reference_radius=6400 * u.km,
            fields=fields,
            block_size=2,
        )
        for name, power, factor in (
            ("potential", k, scale),
            ("inward", k + 1, k * scale / r),
        ):
            value = getattr(result, name)
            if name not in fields:
                assert value is None
                continue
            slope = factor / r * ((angular - power * polynomial[:, None] * e) @ axis)
            # Compare in units of the radial scale to allow round-off
            # at zeros. A few dozen operations include angle conversion.
            np.testing.assert_allclose(
                value.nominal.magnitude / factor, polynomial, atol=2e-14, rtol=0
            )
            signed = value.covariance(offset).magnitude.ravel()
            np.testing.assert_allclose((signed - slope) * r / factor, 0, atol=3e-14)


def test_zero_field_and_signed_modes():
    zero = Harmonics([0], [0])
    sites = [R, 0, 0, 0, 0, R] * u.m
    error = Quantity(0.0, uncertainty=1)
    result = harmonic_observables(
        zero,
        sites,
        gm=GM,
        reference_radius=R * u.m,
        fields=["potential", "inward"],
        coefficient_modes=iter([(MODEL, -error)]),
    )
    assert result[2:] == (None,) * 4
    for value, expected in ((result.potential, -10 * R), (result.inward, -10)):
        np.testing.assert_array_equal(value.nominal.magnitude, 0)
        np.testing.assert_allclose(
            value.covariance(error).magnitude, expected, rtol=2e-15
        )

    # Rotation accelerates only the equatorial site.
    for fields in (None, ("magnitude",)):
        with pytest.raises(ValueError, match="magnitude"):
            harmonic_observables(zero, sites, fields=fields, **KW)
    rotating = harmonic_observables(zero, sites, fields=("inward",), **KW)
    np.testing.assert_allclose(
        rotating.inward.nominal.magnitude, [-R * (7e-5) ** 2, 0], rtol=2e-15
    )


def test_zero_acceleration_with_a_nonzero_position_response():
    # In SI units at the equator, GM = omega = r = 1 gives
    # inward = 1/r² - r = 0, but its derivative is -2/r³ - 1 = -3.
    sites = Quantity([1, 0, 0] * u.m, uncertainty=[1, 0, 0])
    options = dict(
        gm=1 * u.m**3 / u.s**2, reference_radius=1 * u.m, omega=1 * u.rad / u.s
    )
    result = harmonic_observables(
        MODEL, sites, fields=("potential", "inward"), **options
    )

    np.testing.assert_array_equal(result.inward.nominal.m_as(ACCEL), [0])
    np.testing.assert_array_equal(result.potential.uncertainty.std.magnitude, [0])
    np.testing.assert_array_equal(
        result.inward.covariance(sites).m_as(ACCEL * u.m), [[-3, 0, 0]]
    )
    with pytest.raises(ValueError, match="magnitude"):
        harmonic_observables(MODEL, sites, **options)


def test_selection_and_default(monkeypatch):
    xyz = Quantity([R, 0, 0] * u.m, uncertainty=[1, 0, 0])
    full = harmonic_observables(MODEL, xyz, **KW)
    assert full._fields == ("potential", "inward", "magnitude", "x", "y", "z")
    assert all(isinstance(item, Quantity) for item in full)

    def unexpected(*args, **kwargs):
        pytest.fail("Unnecessary tensor evaluation")

    monkeypatch.setattr("thegeodesy.gravity._observations.harmonic_tensor", unexpected)
    selected = harmonic_observables(MODEL, xyz, fields=("potential",), **KW)
    assert selected[1:] == (None,) * 5
    assert not (selected.potential - full.potential).uncertainty.std.magnitude.any()
    harmonic_observables(MODEL, xyz.nominal, fields=("inward",), **KW)


def test_reordered_selection_keeps_cartesian_axes_and_signed_responses():
    sites = Quantity([4500, -3300, 3600] * u.km, uncertainty=0.01)
    full = harmonic_observables(FIELD, sites, **KW)
    names = ("z", "magnitude", "x")
    selected = harmonic_observables(FIELD, sites, fields=names, **KW)

    for key, value, reference in zip(full._fields, selected, full, strict=True):
        if key not in names:
            assert value is None
            continue
        np.testing.assert_array_equal(
            value.nominal.m_as(ACCEL), reference.nominal.m_as(ACCEL)
        )
        np.testing.assert_array_equal(
            value.covariance(sites).m_as(ACCEL * u.km),
            reference.covariance(sites).m_as(ACCEL * u.km),
        )


@pytest.mark.parametrize(
    "fields", [(), ["inward", "inward"], ["radial"], "x", [1], {}, 1]
)
def test_invalid_fields(fields):
    with pytest.raises((TypeError, ValueError)):
        harmonic_observables(MODEL, [R, 0, 0] * u.m, fields=fields, **KW)


@pytest.mark.parametrize(
    "fields", [("potential",), ("inward",), ("potential", "inward")]
)
def test_selected_common_sources(fields):
    scale = Quantity(0.0, name="scale")
    sites = [R, 0, 0, 0, 0, R] * u.m
    options = dict(KW, gm=(1 + scale) * GM, fields=fields)
    shared = harmonic_observables(MODEL, sites, **options)
    cancelled = harmonic_observables(
        MODEL, sites, coefficient_modes=[(MODEL, -scale)], **options
    )
    for name in fields:
        value = getattr(shared, name)
        assert value.uncertainty.missing == ("scale",)
        # Rotation differs between sites but is independent of GM.
        assert not (value[0] - value[1]).uncertainty.missing
        assert not getattr(cancelled, name).uncertainty.missing
