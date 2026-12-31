"""Closed-form exterior solid harmonics, differentiated in Cartesian axes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.gravity import harmonic_field, harmonic_tensor, spherical_frame
from thegeodesy.numerics import Harmonics

R = 6e6
GM = 3.6e14
KW = dict(gm=GM * u.m**3 / u.s**2, reference_radius=R * u.m)
EPS = 128 * np.finfo(float).eps


def reference(t, n, kind):
    # V=(GM/R) Q(t) / |t|^(2n+1), t=Cartesian metres/R.
    # The gradient and Hessian are the product rule, not spherical recurrence.
    x, y, z = t
    if kind == "mono":
        q, d, h = 1.0, np.zeros(3), np.zeros((3, 3))
    elif kind == "axial":
        q, d, h = z, np.array([0.0, 0.0, 1.0]), np.zeros((3, 3))
    elif kind == "off":
        q, d, h = x + 2 * y, np.array([1.0, 2.0, 0.0]), np.zeros((3, 3))
    else:
        q, d, h = (
            x * y,
            np.array([y, x, 0.0]),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        )
    p = 2 * n + 1
    r = np.linalg.norm(t)
    v = q / r**p
    grad = d / r**p - p * q * t / r ** (p + 2)
    tensor = (
        h / r**p
        - p * (np.outer(d, t) + np.outer(t, d) + q * np.eye(3)) / r ** (p + 2)
        + p * (p + 2) * q * np.outer(t, t) / r ** (p + 4)
    )
    return v, grad, tensor


def basis(phi, lon):
    s, c = np.sin(phi), np.cos(phi)
    if abs(phi) == np.pi / 2:
        c = 0.0
    sl, cl = np.sin(lon), np.cos(lon)
    return np.array([[c * cl, c * sl, s], [-s * cl, -s * sl, c], [-sl, cl, 0]])


def compare(actual, expected):
    print("scaled max abs error", np.max(np.abs(actual - expected)))
    assert_allclose(actual, expected, rtol=0, atol=EPS)


@pytest.mark.parametrize("kind,n", [("mono", 0), ("axial", 1), ("off", 1), ("xy", 2)])
def test_independent_cartesian(kind, n):
    c, s = np.zeros((2, (n + 1) * (n + 2) // 2))
    if kind == "mono":
        c[0] = 1
    elif kind == "axial":
        c[1] = 1 / np.sqrt(3)
    elif kind == "off":
        c[2], s[2] = 1 / np.sqrt(3), 2 / np.sqrt(3)
    else:
        s[5] = 1 / np.sqrt(15)
    f = Harmonics(c, s)
    for phi, lon, r in [
        (0.0, 0.7, 1.2),
        (0.5, -0.4, 1.4),
        (-0.8, 2.1, 1.1),
        (np.pi / 2, 0.2, 1.3),
        (np.pi / 2, 1.4, 1.3),
        (-np.pi / 2, 0.2, 1.3),
        (-np.pi / 2, 1.4, 1.3),
    ]:
        b = basis(phi, lon)
        p = b[0] * r
        v, d, h = reference(p, n, kind)
        coords = (phi * u.rad, lon * u.rad, r * R * u.m)
        compare(spherical_frame(*coords[:2]), b)
        got = harmonic_field(f, *coords, **KW)
        local = np.array([q.m_as(u.m / u.s**2) for q in got[1:]]) / (GM / R**2)
        tensor = harmonic_tensor(f, *coords, **KW).m_as(u.s**-2) / (GM / R**3)
        compare(got.potential.m_as(u.m**2 / u.s**2) / (GM / R), v)
        compare(local, b @ d)
        compare(b.T @ local, d)
        compare(tensor, b @ h @ b.T)
        compare(b.T @ tensor @ b, h)
        compare(np.trace(tensor), 0.0)
        compare(-local[0], (n + 1) * v / r)
        if kind == "mono":
            assert local[0] < 0 and -local[0] > 0


def test_origin_rejected():
    with pytest.raises(ValueError):
        harmonic_field(Harmonics([1], [0]), 0 * u.rad, 0 * u.rad, 0 * u.m, **KW)
    with pytest.raises(ValueError):
        harmonic_tensor(Harmonics([1], [0]), 0 * u.rad, 0 * u.rad, 0 * u.m, **KW)
