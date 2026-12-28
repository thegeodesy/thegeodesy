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
