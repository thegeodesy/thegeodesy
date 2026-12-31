"""Signed finite angles against explicit Cartesian constructions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.gravity import finite_deflection

ACC = u.m / u.s**2


@pytest.mark.parametrize("pole", [-1, 1])
@pytest.mark.parametrize("lam", [0.0, np.pi / 2])
def test_polar_meridians(pole, lam):
    up = np.array([0.0, 0.0, pole])
    north = -pole * np.array([np.cos(lam), np.sin(lam), 0.0])
    east = np.array([-np.sin(lam), np.cos(lam), 0.0])
    for theta, in_plane in [(1e-14, north), (-0.2, north), (0.4, east), (-1e-10, east)]:
        tilt = np.cos(theta) * up + np.sin(theta) * in_plane
        got = finite_deflection(
            -tilt * ACC, -up * ACC, pole * np.pi / 2 * u.rad, lam * u.rad
        )
        assert_allclose(got.angle.m_as(u.rad), abs(theta), rtol=3e-15, atol=2e-16)
        expected = (theta, 0.0) if in_plane is north else (0.0, theta)
        assert_allclose(
            [got.north.m_as(u.rad), got.east.m_as(u.rad)],
            expected,
            rtol=3e-15,
            atol=2e-16,
        )


def test_opposition_null_and_projection_singularity():
    ref = np.array([-1.0, 0, 0]) * ACC
    result = finite_deflection([1, 0, 0] * ACC, ref, 0 * u.rad, 0 * u.rad)
    assert_allclose([v.m_as(u.rad) for v in result], np.pi, rtol=0, atol=0)
    transverse = finite_deflection([0, -1, 0] * ACC, ref, 0 * u.rad, 0 * u.rad)
    assert np.isnan(transverse.north.m_as(u.rad))
    assert_allclose(transverse.east.m_as(u.rad), np.pi / 2)
    with pytest.raises(ValueError, match="null"):
        finite_deflection([0, 0, 0] * ACC, ref, 0 * u.rad, 0 * u.rad)


def test_small_signed_directional_change_and_scaling():
    # At the equator with longitude zero, reference upward is +x.
    vectors = np.array([[-1.0, -1e-12, 2e-12], [-1.0, 1e-12, -2e-12]])
    got = finite_deflection(
        vectors * 1e300 * ACC, [-1e-300, 0, 0] * ACC, 0 * u.rad, 0 * u.rad
    )
    assert_allclose(got.north.m_as(u.rad), [-2e-12, 2e-12], rtol=3e-15, atol=0)
    assert_allclose(got.east.m_as(u.rad), [1e-12, -1e-12], rtol=3e-15, atol=0)
    assert_allclose(got.angle.m_as(u.rad), np.hypot(1e-12, 2e-12), rtol=3e-15)


def test_projection_cancellation_and_resolved_small_component():
    # At any latitude, a purely eastward vector has no meridian projection.
    phi, lam = 0.43, 0.71
    east = np.array([-np.sin(lam), np.cos(lam), 0.0])
    ref = [-1, 0, 0] * ACC
    d = finite_deflection(-east * ACC, ref, phi * u.rad, lam * u.rad)
    assert np.isnan(d.north.m_as(u.rad))
    assert np.isfinite(d.angle.m_as(u.rad))
    # At the Cartesian axes the tiny radial projection has no cancellation.
    d = finite_deflection([-1e-20, -1, 0] * ACC, ref, 0 * u.rad, 0 * u.rad)
    assert d.north.m_as(u.rad) == 0


def test_signed_branch_and_angular_factor():
    ref = [-1, 0, 0] * ACC
    # This small offset from opposition rounds to the branch cut.
    d = finite_deflection([1, 0, 1e-20] * ACC, ref, 0 * u.rad, 0 * u.rad)
    assert -np.pi < d.north.m_as(u.rad) <= np.pi
    with pytest.raises(ValueError, match="angular"):
        finite_deflection(ref / u.rad, ref, 0 * u.rad, 0 * u.rad)
