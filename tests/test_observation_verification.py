"""Independent point response and sparse row-selection controls."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid, Position
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing import Epoch


def test_correlated_northern_and_southern_coordinates():
    # Independently intersect the ellipsoid with a specified surface normal.
    major, minor = 6400000, 6380000
    axes = np.array([major, major, minor], dtype=float)
    ellipsoid = Ellipsoid("oblate", "test", major * u.m, (major - minor) / major)

    def cartesian(phi, lam, height):
        normal = np.array(
            [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
        )
        return axes**2 * normal / np.linalg.norm(axes * normal) + height * normal

    source = Source("survey", True)
    # Columns are joint perturbations in radians, radians and metres.
    design = np.array([[2e-7, -4e-7], [-3e-7, 1e-7], [0.25, 0.5]])
    for nominal in (np.array([0.9, -2.7, 50]), np.array([-0.4, 1.1, -100])):
        coords = [
            Quantity.from_responses(value * unit, {source: [row]})
            for value, unit, row in zip(
                nominal, (u.rad, u.rad, u.m), design, strict=True
            )
        ]
        result = Position.from_geodetic(
            *coords, ellipsoid=ellipsoid, frame="test", epoch=Epoch(2451545, scale="tt")
        )
        # A centred difference over 16 standard perturbations balances
        # binary64 coordinate rounding and second-order truncation.
        estimate = np.column_stack(
            [
                (cartesian(*(nominal + 16 * d)) - cartesian(*(nominal - 16 * d))) / 32
                for d in design.T
            ]
        )
        xyz = result.xyz
        assert_allclose(xyz.responses[source].toarray(), estimate, rtol=0, atol=4e-10)
        assert_allclose(
            xyz.covariance(xyz).m_as(u.m**2), estimate @ estimate.T, rtol=0, atol=3e-9
        )


def test_large_sparse_selection_retains_independent_columns():
    # A dense covariance here would take 20 GB. Check the two sparse
    # factors directly, then form covariance only for a small subset.
    count = 50000
    error = Quantity(0 * u.mm, uncertainty=0.5)
    data = Quantity(np.arange(count) * u.mm, uncertainty=2) + error
    rows = ObservationVector((str(i) for i in range(count)), data)
    positions = np.arange(count - 1, -1, -3)
    selected = rows.take(str(i) for i in positions)
    independent, common = selected.values.responses.values()
    assert independent.shape == (len(positions), count)
    assert independent.nnz == common.nnz == len(positions)
    assert_array_equal(independent.indices, positions)
    assert_array_equal(independent.data, np.full(len(positions), 2))
    assert_array_equal(common.data, np.full(len(positions), 0.5))
    subset = selected.values[:4]
    assert_array_equal(subset.covariance(subset).m_as(u.mm**2), np.eye(4) * 4 + 0.25)
