"""Check interoperability of fields, sparse reductions and scientific records."""

import numpy as np

from thegeodesy import u
from thegeodesy.analysis import ObservationOperator, ObservationRow
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import load_record, save_record
from thegeodesy.fields import FieldSites, combine, rotate
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import centrifugal, monopole, radial_gravity, sample_harmonics
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval


def test_repeated_sites_and_reduction_replay(tmp_path):
    t = Epoch(2451545, scale="tt")
    e = Ellipsoid("sphere", "test", 6000 * u.km, 0)
    offset = Quantity([0, 0, 0] * u.m, uncertainty=[0.1, 0.2, 0.3])
    pier = offset + [6e6, 0, 0] * u.m

    def station(xyz, when):
        return Site("pier", Position(xyz, e, "F", when))

    points = FieldSites(
        {
            "late": station(pier, t + Interval(1)),
            "pole": Site("pole", Position([0, 0, 6000] * u.km, e, "F", t)),
            "early": station(pier, t),
        }
    )
    gm = Quantity(3.6e14 * u.m**3 / u.s**2, uncertainty=1e6)
    rate = 1e-4 * u.rad / u.s
    f = combine(
        monopole(points, gm, body="test"), centrifugal(points, rate, body="test")
    )
    series = sample_harmonics(
        Harmonics([1], [0]),
        points,
        body="test",
        gm=gm,
        reference_radius=6000 * u.km,
        omega=rate,
        block_size=1,
    )
    direct = radial_gravity(f)
    # At the equator and poles radial and magnitude agree. The
    # equatorial centrifugal contribution reduces gravity by 0.06 m/s².
    op = ObservationOperator(
        points.ids,
        {
            "repeat": ObservationRow("difference", ("early", "late"), (-1, 1)),
            "pole-rise": ObservationRow("difference", ("early", "pole"), (-1, 1)),
            "mean": ObservationRow.mean({"late": 0.25, "early": 0.75}),
        },
    )
    first = op.apply(direct.inward)
    second = op.apply(series.magnitude)
    path = tmp_path / "gravity"
    save_record(path, dict(direct=first, series=second, gm=gm))
    record = load_record(path)
    x, y = record["direct"].values, record["series"].values
    assert record["direct"].ids == record["series"].ids == tuple(op.rows)
    for q in (x, y):
        np.testing.assert_allclose(
            q.nominal.m_as(u.m / u.s**2), [0, 0.06, 9.94], rtol=0, atol=5e-15
        )
    assert x[0].uncertainty.std.magnitude == 0
    np.testing.assert_allclose((x - y).uncertainty.std.magnitude, 0, rtol=0, atol=1e-20)
    np.testing.assert_allclose(
        x.covariance(record["gm"]).magnitude, [0, 0, 1 / 36], rtol=3e-15, atol=1e-17
    )
    # Change from body axes to east, north, up at this meridian.
    enu = rotate(
        series.field.gradient, [[0, 1, 0], [0, 0, 1], [1, 0, 0]], frame="equatorial ENU"
    )
    np.testing.assert_allclose(
        enu.components[2].values[0].nominal.magnitude, -9.94, rtol=2e-15
    )


def test_sparse_mean_and_difference_retain_large_source_basis():
    n = 32768
    ids = tuple(map(str, range(n)))
    q = Quantity(np.arange(n) * u.mm, uncertainty=2)
    datum = Quantity(0 * u.mm)
    op = ObservationOperator(
        ids,
        {
            "mean": ObservationRow.mean(dict.fromkeys(ids, 1 / n)),
            "span": ObservationRow("difference", (ids[0], ids[-1]), (-1, 1)),
        },
    )
    assert op.matrix.nnz == n + 2
    y = op.apply(ObservationVector(ids, q + datum)).values
    assert sorted((a.shape, a.nnz) for a in y.responses.values()) == [
        ((2, 1), 1),
        ((2, n), n + 2),
    ]
    np.testing.assert_array_equal(y.nominal.magnitude, [(n - 1) / 2, n - 1])
    assert y[0].uncertainty.missing
    np.testing.assert_allclose(
        (y[0] - datum).uncertainty.std.magnitude, 2 / np.sqrt(n), rtol=2e-15
    )
    np.testing.assert_allclose(y[1].uncertainty.std.magnitude, np.sqrt(8), rtol=2e-15)


def test_local_gravity_and_curvature_away_from_the_equator():
    # Two 3-4-5 triangles give exact rational directions. Rows are east,
    # north and up. Latitude is geocentric on this synthetic sphere.
    radius = 5e6
    sphere = Ellipsoid("sphere", "test", radius * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    sites = FieldSites(
        {
            key: Site(key, Position(xyz * u.km, sphere, "F", epoch))
            for key, xyz in (("B", [1800, 2400, 4000]), ("A", [-3200, 2400, -3000]))
        }
    )
    axes = (
        np.array(
            [
                [[-20, 15, 0], [-12, -16, 15], [9, 12, 20]],
                [[-15, -20, 0], [-12, 9, 20], [-16, 12, -15]],
            ]
        )
        / 25
    )
    sine = np.array([0.8, -0.6])
    cosine = np.array([0.6, 0.8])
    gm = 2.5e14 * u.m**3 / u.s**2
    speed, sigma = 1e-4, 1e-6
    omega = Quantity(speed * u.rad / u.s, uncertainty=sigma)

    field = combine(
        monopole(sites, gm, body="test"), centrifugal(sites, omega, body="test")
    )
    local = field.in_frame(axes, frame="ENU")
    body = local.in_frame(axes.swapaxes(1, 2), frame=sites.frame)
    inward = radial_gravity(body).inward
    harmonics = sample_harmonics(
        Harmonics([1], [0]),
        sites,
        body="test",
        gm=gm,
        reference_radius=radius * u.m,
        omega=omega.nominal,
    )

    # GM/r² = 10 m/s². Centrifugal acceleration points away from the
    # rotation axis. Its north component changes sign across the equator.
    north = -(speed**2) * radius * sine * cosine
    down = 10 - speed**2 * radius * cosine**2
    east_q, north_q, up_q = (v.values for v in local.gradient.components)
    assert inward.ids == harmonics.magnitude.ids == ("B", "A")
    # About ten binary64 spacings at 10 m/s² cover the two basis changes.
    for q, expected in (
        (east_q, 0),
        (north_q, north),
        (up_q, -down),
        (inward.values, down),
        (harmonics.magnitude.values, np.hypot(down, north)),
    ):
        np.testing.assert_allclose(
            q.nominal.m_as(u.m / u.s**2), expected, atol=2e-14, rtol=0
        )

    # The point mass has two transverse curvatures -GM/r³ and one radial
    # curvature 2GM/r³. The spin axis in ENU is (0, cos φ, sin φ).
    spin = np.column_stack((np.zeros(2), cosine, sine))
    expected = np.diag([-1, -1, 2]) * (10 / radius) + speed**2 * (
        np.eye(3) - spin[:, :, None] * spin[:, None, :]
    )
    parts = [v.values for v in local.hessian.components]
    actual = np.column_stack([q.nominal.m_as(u.s**-2) for q in parts]).reshape(2, 3, 3)
    # 1e-20 s⁻² allows round-off in nine products at the 4e-6 s⁻² scale.
    np.testing.assert_allclose(actual, expected, atol=1e-20, rtol=0)
    np.testing.assert_allclose(
        np.trace(actual, axis1=1, axis2=2), 2 * speed**2, atol=2e-20, rtol=0
    )

    # dH_nu/dω = -2ω sin φ cos φ. Its covariance with the single speed
    # measurement includes the signed response and the variance of ω.
    np.testing.assert_allclose(
        parts[5].covariance(omega).m_as(u.rad / u.s**3),
        -2 * speed * sine * cosine * sigma**2,
        rtol=4e-15,
        atol=0,
    )
