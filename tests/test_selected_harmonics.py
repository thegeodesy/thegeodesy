"""Degree factors for selected physical quantities, without a full Hessian."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.gravity import (
    disturbing_functionals,
    evaluate_harmonics,
    harmonic_field,
    harmonic_tensor,
)
from thegeodesy.numerics import Harmonics

ACC = u.m / u.s**2
POT = u.m**2 / u.s**2


def test_selected_radial_and_vector():
    # V = GM/r + GM*a*z/r**3. Rotation adds omega²(x²+y²)/2.
    model = Harmonics([1, 0.25 / np.sqrt(3), 0], [0, 0, 0])
    phi = np.array([0, 0.4, np.pi / 2, -np.pi / 2, 0.4])
    r = np.array([2.0, 2.01, 1.75, 3.0, 2.010000001])
    kw = dict(
        gm=20 * u.m**3 / u.s**2, reference_radius=2 * u.m, omega=0.1 * u.rad / u.s
    )
    v0 = 20 / r
    v1 = 10 * np.sin(phi) / r**2
    cos = np.cos(phi)
    v = v0 + v1 + 0.005 * r * r * cos * cos
    out = -(v0 + 2 * v1) / r + 0.01 * r * cos * cos
    north = 10 * cos / r**3 - 0.01 * r * cos * np.sin(phi)
    rr = (2 * v0 + 6 * v1) / r**2 + 0.01 * cos * cos
    for block in (1, 2, 64):
        result = harmonic_field(
            model,
            phi * u.rad,
            0.3 * u.rad,
            r * u.m,
            quantities=("potential", "vector", "radial_second"),
            block_size=block,
            **kw,
        )
        # Small sums at degree one, allow a few dozen rounding units.
        for value, expected, unit in [
            (result.potential, v, POT),
            (result.outward, out, ACC),
            (result.north, north, ACC),
            (result.east, 0, ACC),
            (result.radial_second, rr, u.s**-2),
        ]:
            assert_allclose(value.m_as(unit), expected, atol=3e-14, rtol=2e-15)
        tensor = harmonic_tensor(model, phi * u.rad, 0.3 * u.rad, r * u.m, **kw)
        assert_allclose(
            result.radial_second.m_as(u.s**-2),
            tensor.m_as(u.s**-2)[..., 0, 0],
            rtol=2e-15,
        )
    for quantity in ("potential", "vector", "radial_second"):
        result = evaluate_harmonics(
            model, phi * u.rad, 0.3 * u.rad, r * u.m, quantities=(quantity,), **kw
        )
        assert (result.field.potential is not None) == (quantity == "potential")
        assert (result.field.outward is not None) == (quantity == "vector")
        assert (result.field.radial_second is not None) == (quantity == "radial_second")
        if quantity == "vector":
            assert result.cartesian.shape == (5, 3)
        else:
            with pytest.raises(ValueError, match="Vector"):
                _ = result.cartesian


def test_selection_and_masks():
    model = Harmonics([1], [0])
    kw = dict(gm=20 * u.m**3 / u.s**2, reference_radius=2 * u.m)
    for quantities in ((), ("invalid",), "vector", ("vector", "vector")):
        with pytest.raises(ValueError):
            harmonic_field(
                model, 0 * u.rad, 0 * u.rad, 2 * u.m, quantities=quantities, **kw
            )
    for names in ({"vector"}, {"vector": 0}, iter(["vector"]), (1,)):
        with pytest.raises(TypeError, match="sequence"):
            harmonic_field(model, 0 * u.rad, 0 * u.rad, 2 * u.m, quantities=names, **kw)
    with pytest.raises(ValueError, match="unmasked"):
        evaluate_harmonics(
            model,
            u.Quantity(np.ma.array([0, 1], mask=[0, 1]), u.rad),
            0 * u.rad,
            2 * u.m,
            quantities=("radial_second",),
            **kw,
        )


def test_mixed_orders_broadcast_and_legacy():
    model = Harmonics([1, -0.1, 0.2, 0.3, -0.4, 0.5], [0, 0, 0.1, 0, 0.3, -0.2])
    kw = dict(
        gm=20 * u.m**3 / u.s**2, reference_radius=2 * u.m, omega=0.1 * u.rad / u.s
    )
    # Longitude meridians at the pole also exercise the signed horizontal vector.
    phi = np.array([0.3, np.pi / 2, -np.pi / 2])[:, None] * u.rad
    lam = np.array([0.2, 0.8])[None, :] * u.rad
    default = evaluate_harmonics(model, phi, lam, 2 * u.m, **kw)
    selected = evaluate_harmonics(
        model,
        phi,
        lam,
        2 * u.m,
        quantities=("potential", "vector", "radial_second"),
        block_size=1,
        **kw,
    )
    for exp, act in zip(default.field, selected.field[:4], strict=True):
        assert_allclose(act.magnitude, exp.magnitude, rtol=3e-15, atol=3e-14)
    assert_allclose(
        selected.cartesian.m_as(ACC),
        default.cartesian.m_as(ACC),
        rtol=3e-15,
        atol=3e-14,
    )
    tensor = harmonic_tensor(
        model, default.latitude, default.longitude, default.radius, **kw
    )
    assert_allclose(
        selected.field.radial_second.m_as(u.s**-2),
        tensor.m_as(u.s**-2)[..., 0, 0],
        rtol=3e-15,
        atol=3e-14,
    )


def test_functionals_require_potential_and_vector():
    def field(names):
        return harmonic_field(
            Harmonics([1], [0]),
            0 * u.rad,
            0 * u.rad,
            2 * u.m,
            gm=20 * u.m**3 / u.s**2,
            reference_radius=2 * u.m,
            quantities=names,
        )

    kw = dict(
        radius=2 * u.m,
        normal_gravity=10 * ACC,
        tilt=0 * u.rad,
        potential_offset=0 * POT,
    )
    result = disturbing_functionals(field(("potential", "vector")), **kw)
    assert result == disturbing_functionals(field(None), **kw)
    for name in ("potential", "vector", "radial_second"):
        with pytest.raises(ValueError, match="potential and vector"):
            disturbing_functionals(field((name,)), **kw)
