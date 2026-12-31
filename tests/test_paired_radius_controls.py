"""Paired site/radius ordering and geodetic versus radial directions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import (
    evaluate_harmonics,
    harmonic_field,
    sample_harmonics,
    spherical_frame,
)
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

R = 6e6
GM = 3.6e14
KW = dict(gm=GM * u.m**3 / u.s**2, reference_radius=R * u.m)
POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
FIELD = Harmonics([1, 0.1 / np.sqrt(3), 0.2 / np.sqrt(3)], [0, 0, -0.3 / np.sqrt(3)])
D = np.array([0.2, -0.3, 0.1])
EPS = 128 * np.finfo(float).eps


def reference(xyz):
    # Monopole plus dipole GM*R (D.x)/r^3, body-fixed SI.
    t = xyz / R
    r = np.linalg.norm(t, axis=-1)
    q = t @ D
    potential = 1 / r + q / r**3
    grad = (
        -t / r[..., None] ** 3
        + D / r[..., None] ** 3
        - 3 * q[..., None] * t / r[..., None] ** 5
    )
    return potential * GM / R, grad * GM / R**2


def xyz(phi, lam, r):
    c = np.cos(phi)
    return np.stack(
        [r * c * np.cos(lam), r * c * np.sin(lam), r * np.sin(phi)], axis=-1
    )


def compare(actual, expected, unit_scale):
    print("scaled max abs error", np.max(np.abs(actual - expected)) / unit_scale)
    assert_allclose(actual / unit_scale, expected / unit_scale, rtol=0, atol=EPS)


def test_paired_radii_repetition_and_reverse():
    p = np.array([0.2, 0.2, 0.2, 0.2, -0.5, 0.2])
    longitudes = np.array([0.4, 0.4, 0.4, 0.4, np.pi, -np.pi])
    r = np.array([R, R + 1e-5, 1.6 * R, R, R * 0.99, R])
    assert r[1] != r[0]
    for selection in [np.arange(len(r)), np.arange(len(r))[::-1]]:
        phi, lam, rad = p[selection], longitudes[selection], r[selection]
        v, g = reference(xyz(phi, lam, rad))
        got = evaluate_harmonics(
            FIELD, phi * u.rad, lam * u.rad, rad * u.m, block_size=2, **KW
        )
        compare(got.field.potential.m_as(POT), v, GM / R)
        compare(got.cartesian.m_as(ACC), g, GM / R**2)
    a = evaluate_harmonics(FIELD, 0.2 * u.rad, [np.pi, -np.pi] * u.rad, R * u.m, **KW)
    compare(a.cartesian.m_as(ACC)[0], a.cartesian.m_as(ACC)[1], GM / R**2)


def test_broadcast_and_invalid_shapes():
    p, longitudes, r = np.broadcast_arrays(
        np.array([[0.2], [-0.5]]), np.array([0.1, 0.4, -0.7]), np.array([[R], [2 * R]])
    )
    v, g = reference(xyz(p, longitudes, r))
    f = evaluate_harmonics(
        FIELD,
        [[0.2], [-0.5]] * u.rad,
        [0.1, 0.4, -0.7] * u.rad,
        [[R], [2 * R]] * u.m,
        **KW,
    )
    assert f.field.potential.shape == (2, 3)
    compare(f.field.potential.m_as(POT), v, GM / R)
    compare(f.cartesian.m_as(ACC), g, GM / R**2)
    for fn in [evaluate_harmonics, harmonic_field]:
        with pytest.raises(ValueError):
            fn(FIELD, [] * u.rad, 0 * u.rad, R * u.m, **KW)
        with pytest.raises(ValueError):
            fn(FIELD, [0, 1] * u.rad, [0, 1, 2] * u.rad, R * u.m, **KW)


def test_labelled_negative_height_and_distinct_normals():
    ellipsoid = Ellipsoid("oblate", "test", R * u.m, 0.01)
    epoch = Epoch(2451545, scale="tt")
    specs = [
        ("zeta", 0.6, 0.3, -250.0),
        ("alpha", -0.4, -np.pi, 2000.0),
        ("repeat", 0.6, 0.3, -250.0),
    ]
    sites = {}
    points = []
    normals = []
    for label, phi, lam, h in specs:
        e2 = 0.01 * (2 - 0.01)
        n = R / np.sqrt(1 - e2 * np.sin(phi) ** 2)
        radial_xy = (n + h) * np.cos(phi)
        independent = np.array(
            [
                radial_xy * np.cos(lam),
                radial_xy * np.sin(lam),
                (n * (1 - e2) + h) * np.sin(phi),
            ]
        )
        position = Position.from_geodetic(
            phi * u.rad,
            lam * u.rad,
            h * u.m,
            ellipsoid=ellipsoid,
            frame="FIXED",
            epoch=epoch,
        )
        compare(position.xyz.nominal.m_as(u.m), independent, R)
        sites[label] = Site(label, position)
        points.append(independent)
        normals.append(
            [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
        )
    points, normals = np.asarray(points), np.asarray(normals)
    radial = points / np.linalg.norm(points, axis=1)[:, None]
    assert np.max(np.abs(radial - normals)) > 1e-3
    v, grad = reference(points)
    fs = FieldSites(sites)
    result = sample_harmonics(FIELD, fs, body="test", **KW)
    assert tuple(result.inward.ids) == tuple(sites)
    compare(result.field.samples.rows.values.nominal.m_as(POT), v, GM / R)
    inward = -np.sum(grad * radial, axis=1)
    normal_inward = -np.sum(grad * normals, axis=1)
    compare(result.inward.values.nominal.m_as(ACC), inward, GM / R**2)
    assert np.max(np.abs(inward - normal_inward)) > 1e-4
    spherical = sites["zeta"].position.spherical
    phi, lam = (q.nominal for q in spherical[:2])
    compare(spherical_frame(phi, lam)[0], radial[0], 1.0)
