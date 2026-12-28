"""The observation axis and the two grid axes are distinct."""

import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.data.spatial import LocatedObservations
from thegeodesy.geometry import (
    DirectedEndpoints,
    Ellipsoid,
    Line,
    Site,
    geodetic_cells,
    paired_sites,
)
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

REF = dict(
    ellipsoid=Ellipsoid("sphere", "Earth", 6371 * u.km, 0),
    frame="test",
    epoch=Epoch(2451545, scale="tt"),
)


def test_paired_repeated_sites_and_directed_path():
    heights = Quantity([1, 2, 1] * u.m, uncertainty=[0.1, 0.2, 0.3])
    a, b, again = paired_sites(
        ["pier", "bank", "pier"], [0, 30, 0] * u.deg, [0, 10, 0] * u.deg, heights, **REF
    )
    assert a.id == again.id
    assert_array_equal(
        a.position.xyz.nominal.magnitude, again.position.xyz.nominal.magnitude
    )
    path = Line([a, b, again])
    endpoints = DirectedEndpoints(b, a)
    ids = ("tie", "line", "reading")
    v = ObservationVector(ids, heights, [False, True, False])
    support = {"line": path, "reading": again, "tie": endpoints}
    rows = LocatedObservations(v, support)
    support.clear()
    selected = rows.take(["reading", "line", "tie"], require_all=True).active

    assert tuple(selected.support) == ("reading", "tie")
    assert selected.support["tie"].start is b and selected.support["tie"].end is a
    assert rows.support["line"].vertices == (a, b, again)
    p = selected.support["reading"].position
    # The repeated site retains its own vertical response in the original basis.
    assert_allclose(p.xyz[0].covariance(heights).m_as(u.m**2), [0, 0, 0.09], rtol=1e-15)
    assert_allclose(
        selected.observations.values.covariance(heights).m_as(u.m**2),
        [[0, 0, 0.09], [0.01, 0, 0]],
        rtol=1e-15,
    )


def test_rectangular_cells_keep_bounds_after_reordering_and_masking():
    cells = tuple(
        geodetic_cells(
            [-10, 0, 10] * u.deg, [170, 175, 185, 190] * u.deg, 5 * u.m, **REF
        )
    )
    assert len(cells) == 6
    ids = tuple("abcdef")
    rows = LocatedObservations(
        ObservationVector(
            ids, Quantity.exact(np.arange(6) * u.m), [False] * 5 + [True]
        ),
        dict(zip(ids, cells, strict=True)),
    )
    selected = rows.take(["f", "b", "d"])
    assert selected.observations.mask == (True, False, False)
    assert_allclose(np.rad2deg(selected.support["b"].longitudes), [175, 185])
    assert_allclose(np.rad2deg(selected.support["d"].latitudes), [0, 10])
    assert selected.active.observations.ids == ("b", "d")
    assert_array_equal(selected.active.observations.values.nominal.magnitude, [1, 3])


def test_reject_ambiguous_alignment_or_reference():
    with pytest.raises(ValueError):
        paired_sites(["s", "t"], [0, 10] * u.deg, [20] * u.deg, [10, 20] * u.m, **REF)
    a, b = paired_sites(
        ["s", "t"], [0, 10] * u.deg, [20, 30] * u.deg, [10, 20] * u.m, **REF
    )
    (other,) = paired_sites(
        ["t"], [10] * u.deg, [30] * u.deg, [20] * u.m, **(REF | {"frame": "other"})
    )
    with pytest.raises(ValueError):
        DirectedEndpoints(a, other)
    with pytest.raises(ValueError):
        Line([b])
    with pytest.raises(TypeError):
        Site("s", [0, 1, 2])
    v = ObservationVector(["obs"], Quantity.exact([2] * u.m))
    for support in ({"wrong": a}, {"obs": a, "extra": b}, {"obs": None}):
        with pytest.raises((TypeError, ValueError)):
            LocatedObservations(v, support)
    for edges in ([170, -170], [0, 0], [0, 361], [1, np.nan]):
        with pytest.raises(ValueError):
            list(geodetic_cells([-5, 5] * u.deg, edges * u.deg, 0 * u.m, **REF))


@pytest.mark.parametrize("first", ["geometry", "data.spatial", "referencing"])
def test_import_order_in_fresh_interpreter(first):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import thegeodesy.{first}\nfrom thegeodesy.data.spatial import LocatedObservations\nfrom thegeodesy.geometry import Position\nfrom thegeodesy.referencing import Epoch",
        ],
        check=True,
    )


def test_masked_grid_boundaries():
    edges = u.Quantity(np.ma.array([0, 1], mask=[True, False]), u.deg)
    with pytest.raises(ValueError):
        list(geodetic_cells(edges, [0, 10] * u.deg, 0 * u.m, **REF))


def test_full_turn_and_invalid_cell_height():
    lat, lon = [-5, 5] * u.deg, [2, 362] * u.deg
    (cell,) = geodetic_cells(lat, lon, 0 * u.m, **REF)
    assert_allclose(np.rad2deg(cell.longitudes), [2, 362], rtol=5e-16)
    with pytest.raises(ValueError, match="Height"):
        list(geodetic_cells(lat, lon, -6371 * u.km, **REF))
