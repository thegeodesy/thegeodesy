"""Magnitude differences at explicit same-frame points."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import GRS80, LevelEllipsoid, evaluate_harmonics
from thegeodesy.numerics import Harmonics

ACC = u.m / u.s**2


def test_shifted_sphere_with_horizontal_gradient():
    # At equator lambda=0, the y dipole has only an east derivative.
    ref = LevelEllipsoid(
        Ellipsoid("sphere", "test", 2 * u.m, 0), 20 * u.m**3 / u.s**2, 0 * u.rad / u.s
    )
    r = np.array([2.0, 3.0, 2.0])
    ev = evaluate_harmonics(
        Harmonics([1, 0, 0], [0, 0, 1 / np.sqrt(3)]),
        0 * u.rad,
        0 * u.rad,
        r * u.m,
        gm=ref.gm,
        reference_radius=ref.a,
    )
    g = np.hypot(20 / r**2, 40 / r**3)
    same = ref.compare_gravity(ev)
    # Analytic terms are of order 1 to 10 m/s², allow binary64 rounding.
    assert_allclose(same.difference.m_as(ACC), g - 20 / r**2, atol=1e-14, rtol=0)
    shifted = ref.compare_gravity(ev, reference_point=(0 * u.rad, 1 * u.rad, 4 * u.m))
    assert shifted.reference is ref
    assert_allclose(shifted.difference.m_as(ACC), g - 20 / 16, atol=1e-14, rtol=0)
    assert_allclose(shifted.observation[2].m_as(u.m), r)
    assert_allclose(shifted.comparison_point[2].m_as(u.m), 4)
    with pytest.raises(ValueError, match="shape"):
        ref.compare_gravity(ev, reference_point=(0 * u.rad, 0 * u.rad, [2, 3] * u.m))
    with pytest.raises(ValueError, match="positive"):
        ref.compare_gravity(ev, reference_point=(0 * u.rad, 0 * u.rad, 0 * u.m))


def test_rotating_oblate_equator_poles_and_shift():
    ref = GRS80
    phi = np.array([0.0, np.pi / 2, -np.pi / 2])
    r = np.array([ref.a.m_as(u.m), ref.b.m_as(u.m), ref.b.m_as(u.m)])
    ev = evaluate_harmonics(
        Harmonics([1], [0]),
        phi * u.rad,
        0.2 * u.rad,
        r * u.m,
        gm=ref.gm,
        reference_radius=ref.a,
        omega=ref.omega,
    )
    # Independent spherical monopole plus centrifugal magnitude at axes.
    expected = ref.gm.m_as(u.m**3 / u.s**2) / r**2
    expected[0] -= ref.omega.m_as(u.rad / u.s) ** 2 * r[0]
    surface = np.array(
        [
            ref.equatorial_gravity.m_as(ACC),
            ref.polar_gravity.m_as(ACC),
            ref.polar_gravity.m_as(ACC),
        ]
    )
    result = ref.compare_gravity(ev)
    assert_allclose(result.difference.m_as(ACC), expected - surface, rtol=0, atol=3e-14)
    # A signed shift below the polar surface. The sphere-like monopole
    # part changes, and the confocal potential has zero transverse term.
    axis = r[1] - 100
    shifted = ref.compare_gravity(
        ev, reference_point=(90 * u.deg, 0 * u.rad, axis * u.m)
    )
    from thegeodesy.gravity import normal_field

    assert_allclose(
        shifted.normal_gravity.m_as(ACC),
        normal_field(90 * u.deg, axis * u.m, field=ref).gravity.m_as(ACC),
    )
    with pytest.raises(ValueError, match="rotation"):
        ref.compare_gravity(
            evaluate_harmonics(
                Harmonics([1], [0]),
                0 * u.rad,
                0 * u.rad,
                ref.a,
                gm=ref.gm,
                reference_radius=ref.a,
            )
        )


def test_selected_vector_and_equivalent_rotation_units():
    ref = LevelEllipsoid(GRS80.surface, GRS80.gm, 7.1e-5 * u.rad / u.s)

    def evaluate(omega, name="vector"):
        return evaluate_harmonics(
            Harmonics([1], [0]),
            0 * u.rad,
            0 * u.rad,
            ref.a,
            gm=ref.gm,
            reference_radius=ref.a,
            omega=omega,
            quantities=(name,),
        )

    converted = ref.compare_gravity(evaluate(ref.omega.to(u.deg / u.day)))
    original = ref.compare_gravity(evaluate(ref.omega))
    assert_allclose(
        converted.difference.m_as(ACC),
        original.difference.m_as(ACC),
        rtol=0,
        atol=3e-14,
    )
    with pytest.raises(ValueError, match="rotation"):
        ref.compare_gravity(evaluate(ref.omega * (1 + 1e-10)))
    with pytest.raises(ValueError, match="vector"):
        ref.compare_gravity(evaluate(ref.omega, "potential"))
