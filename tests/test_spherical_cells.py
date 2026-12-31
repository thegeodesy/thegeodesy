"""Analytical fractions of a unit sphere on synthetic ordered grids."""

from itertools import pairwise

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, GridCell, SphericalCells
from thegeodesy.referencing import Epoch

ORDER = dict(latitude_order="northward", longitude_order="eastward")
# Allow conversion, midpoints, trigonometry and a short binary64 reduction
# on the scale of a full sphere. Compare individual small areas relatively.
TOL = 16 * np.finfo(float).eps


@pytest.mark.parametrize("seam", ["periodic", "repeated"])
@pytest.mark.parametrize("registration", ["centre", "node"])
def test_sphere_and_hemispheres(registration, seam):
    lat = [-60, 0, 60] if registration == "centre" else [-90, 30, 90]
    lon = [-180, -90, 0, 90] + ([180] if seam == "repeated" else [])
    cells = SphericalCells(
        lat * u.deg, lon * u.deg, registration=registration, seam=seam, **ORDER
    )
    area = cells.area_fractions()

    assert cells.shape == (3, len(lon))
    assert area.shape == (3, 4)
    assert np.all(area > 0)
    assert_allclose(area.sum(), 1, atol=TOL, rtol=0)
    assert_allclose(area[:, :2].sum(), 0.5, atol=TOL, rtol=0)
    assert_array_equal(cells.area_fractions(slice(1, 3)), area[1:])
    assert_allclose(
        np.rad2deg(cells.longitude_bounds[0]), [-225, -135], rtol=TOL, atol=0
    )
    expected = [-90, -30, 30, 90] if registration == "centre" else [-90, -30, 60, 90]
    assert_allclose(
        np.rad2deg(cells.latitude_bounds),
        list(pairwise(expected)),
        rtol=TOL,
        atol=0,
    )


def test_cap_and_tiny_polar_ring():
    # The cap above 30 degrees has height R/2 and area pi R². Its
    # northernmost strip has height 1 - cos(h) = h²/2 + O(h^4) on
    # a unit sphere. Choose a binary h with relative remainder < 1e-17.
    h = 2.0**-28
    pole = np.pi / 2
    cells = SphericalCells(
        [np.pi / 6, pole - 2 * h, pole] * u.rad,
        [0] * u.deg,
        registration="node",
        seam="periodic",
        **ORDER,
    )

    area = cells.area_fractions()
    assert_allclose(area.sum(), 0.25, rtol=TOL, atol=0)
    assert_allclose(area[-1, 0], h**2 / 4, rtol=TOL, atol=0)


def test_regional_cells_across_antimeridian_and_spherical_support():
    lat, lon = [0, 30] * u.deg, [170, 190] * u.deg
    cells = SphericalCells(
        lat, lon.to(u.rad), registration="node", seam="open", **ORDER
    )
    sphere = Ellipsoid("sphere", "test", 10 * u.m, 0)
    ref = dict(frame="test", epoch=Epoch(2451545, scale="tt"))
    cell = GridCell(lat, lon, 2 * u.m, ellipsoid=sphere, **ref)

    # One eighteenth of the longitude circle and one quarter of the height.
    assert_allclose(cells.area_fractions().sum(), 1 / 72, rtol=TOL, atol=0)
    assert_allclose(cell.spherical_area_fraction, 1 / 72, rtol=TOL, atol=0)
    oblate = Ellipsoid("oblate", "test", 10 * u.m, 0.01)
    with pytest.raises(ValueError, match="sphere"):
        _ = GridCell(lat, lon, 0 * u.m, ellipsoid=oblate, **ref).spherical_area_fraction


def test_full_turn_in_degrees_and_radians():
    # Pole nodes bound half cells, including when the input is float32.
    lat = u.Quantity(np.array([-90, 0, 90], np.float32), u.deg)
    lon = [2, 92, 182, 272, 362] * u.deg
    grid = SphericalCells(lat, lon, registration="node", seam="repeated", **ORDER)
    radians = SphericalCells(
        [-np.pi / 2, 0, np.pi / 2] * u.rad,
        lon.to(u.rad),
        registration="node",
        seam="repeated",
        **ORDER,
    )
    assert_array_equal(grid.area_fractions(), radians.area_fractions())
    assert_allclose(grid.area_fractions().sum(), 1, atol=TOL, rtol=0)


def test_irregular_periodic_nodes_and_axis_reversal():
    lat, lon = [0, 30, 90] * u.deg, [-180, -120, 0] * u.deg
    cells = SphericalCells(lat, lon, registration="node", seam="periodic", **ORDER)
    reverse = SphericalCells(
        lat[::-1].to(u.rad),
        lon[::-1],
        registration="node",
        latitude_order="southward",
        longitude_order="westward",
        seam="periodic",
    )

    # Half of each neighbouring gap, including the 180 degree seam gap.
    area = cells.area_fractions()
    assert_allclose(area.sum(axis=0), np.array([120, 90, 150]) / 720, rtol=TOL)
    assert_array_equal(reverse.latitude_bounds, cells.latitude_bounds[::-1])
    assert_array_equal(reverse.longitude_bounds, cells.longitude_bounds[::-1])
    assert_array_equal(reverse.area_fractions(), area[::-1, ::-1])


def test_centre_and_node_outer_limits_and_input_independence():
    latitude = [-45, 45] * u.deg
    longitude = [1, 3] * u.deg
    centres, nodes = (
        SphericalCells(latitude, longitude, registration=kind, seam="open", **ORDER)
        for kind in ("centre", "node")
    )
    latitude[:] = 0 * u.deg
    longitude[:] = 0 * u.deg

    assert_allclose(centres.area_fractions().sum(), 4 / 360, rtol=TOL)
    assert_allclose(nodes.area_fractions().sum(), np.sqrt(0.5) * 2 / 360, rtol=TOL)
    with pytest.raises(ValueError):
        nodes.latitude_bounds[0, 0] = 0


@pytest.mark.parametrize(
    "change",
    [
        dict(registration="unknown"),
        dict(latitude_order="southward"),
        dict(longitude_order="westward"),
        dict(seam="unknown"),
        dict(seam=np.array(["periodic"])),
        dict(registration=np.array(["centre"])),
        dict(latitude_order=np.array(["northward"])),
        # At this offset even a full turn cannot be resolved to 1e-12 rad.
        dict(longitude=[1e10] * u.deg),
        dict(seam="repeated"),
        dict(latitude=[-45, 45]),
        dict(latitude=[-45, 45] * u.m),
        dict(latitude=[0, 1] * u.dimensionless),
        dict(latitude=[0] * u.deg),
        dict(latitude=[-91, 0] * u.deg),
        dict(latitude=[-90, 0] * u.deg),
        dict(latitude=[-45, -45] * u.deg),
        dict(latitude=[[0, 1]] * u.deg),
        dict(latitude=[-45, 0, 46] * u.deg),
        dict(latitude=u.Quantity(np.ma.array([-45, 45], mask=[0, 1]), u.deg)),
        dict(longitude=[] * u.rad),
        dict(longitude=[0, 1j] * u.rad),
        dict(longitude=[0, np.inf] * u.rad),
        dict(longitude=[0, np.nan] * u.rad),
        dict(longitude=[170, -170] * u.deg),
        dict(longitude=[0, 360] * u.deg),
        dict(longitude=[0, 361] * u.deg),
        dict(longitude=[0, 170] * u.deg),
        dict(longitude=[0, 200] * u.deg, seam="open"),
        dict(longitude=[0, 180, 360] * u.deg, seam="open", registration="node"),
    ],
)
def test_invalid_grid(change):
    options = dict(
        latitude=[-45, 45] * u.deg,
        longitude=[0, 180] * u.deg,
        registration="centre",
        seam="periodic",
        **ORDER,
    )
    with pytest.raises((ValueError, TypeError)):
        SphericalCells(**(options | change))


@pytest.mark.parametrize("step, order", [(1, "eastward"), (-1, "westward")])
def test_repeated_spacing_at_turn_tolerance(step, order):
    def make(x, registration):
        return SphericalCells(
            [-45, 45] * u.deg,
            x[::step] * u.rad,
            registration=registration,
            latitude_order="northward",
            longitude_order=order,
            seam="repeated",
        )

    grid = make([0, np.pi, 2 * np.pi + 7.5e-13], "centre")
    assert_allclose(grid.area_fractions(), 0.25, atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="Distinct longitudes"):
        make([0, 5e-13, np.pi, 2 * np.pi], "node")


def test_open_half_steps_must_be_resolvable():
    h = 3 / 256

    def make(x):
        return SphericalCells(
            [-45, 45] * u.deg,
            [x, x + h] * u.rad,
            registration="centre",
            seam="open",
            **ORDER,
        )

    grid = make(0.0)
    assert_array_equal(np.diff(grid.longitude_bounds, axis=1), h)
    assert_allclose(
        grid.area_fractions().sum(axis=0), h / (2 * np.pi), rtol=TOL, atol=0
    )
    with pytest.raises(ValueError, match="half steps"):
        make(float(3 * 2**43))
