"""Independent controls for planar kernels on synthetic Cartesian rectangles."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import planar_kernel


def _values(x, y, cell=None):
    return (
        planar_kernel(x, y, cell=cell),
        *planar_kernel(x, y, kernel="gradient", cell=cell),
        planar_kernel(x, y, kernel="inverse_cube", cell=cell),
    )


def _quadrature(x, y, cell, order):
    """Average point formulae directly, with no boundary reduction."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    east = x + nodes * cell[0] / 2
    north = y + nodes[:, None] * cell[1] / 2
    radius = np.sqrt(east**2 + north**2)
    cube = radius**-3
    return np.array(
        [
            weights @ values @ weights / 4
            for values in (1 / radius, -east * cube, -north * cube, cube)
        ]
    )


def test_point_source_derivatives_and_mixed_units():
    x = magnitude_in(300 * u.cm, u.m)
    y = magnitude_in(-0.004 * u.km, u.m)

    result = _values(x, y)

    # A 3-4-5 triangle gives both signs and distinguishes the axis order.
    assert all(np.shape(value) == () for value in result)
    np.testing.assert_allclose(result, [1 / 5, -3 / 125, 4 / 125, 1 / 125], rtol=1e-15)


@pytest.mark.parametrize("centres", [[0, -100], [250, -425]])
def test_rectangles_against_area_quadrature(centres):
    x = magnitude_in(np.array(centres)[:, None] * u.cm, u.m)
    y = magnitude_in([0.002, -0.003, 0.004] * u.km, u.m)
    cell = magnitude_in([2000, 1000] * u.mm, u.m)

    actual = np.array(_values(x, y, cell))

    assert actual.shape == (4, 2, 3)
    for i, j in np.ndindex(2, 3):
        centre = x[i, 0], y[j]
        reference = _quadrature(*centre, (2, 1), 32)
        lower = _quadrature(*centre, (2, 1), 20)
        # Check quadrature convergence first. Allow rounding in the sums
        # and a small absolute error for a symmetry zero in m^-2.
        np.testing.assert_allclose(lower, reference, rtol=2e-14, atol=1e-16)
        np.testing.assert_allclose(actual[:, i, j], reference, rtol=2e-14, atol=1e-16)
        np.testing.assert_allclose(actual[:, i, j], _values(*centre, cell), rtol=2e-15)


@pytest.mark.parametrize("cell", [None, (2, 1)])
def test_reflection_and_axis_interchange(cell):
    x = np.array([3, 2, 4, 3])
    y = np.array([2, 0, 0.25, 0.5])
    mirror = np.array([1, -1, 1, 1])[:, None]
    result = np.array(_values(x, y, cell))

    np.testing.assert_array_equal(_values(-x, y, cell), mirror * result)
    np.testing.assert_array_equal(_values(x, -y, cell), mirror[[0, 2, 1, 3]] * result)
    swapped = _values(y, x, None if cell is None else cell[::-1])
    np.testing.assert_allclose(swapped, result[[0, 2, 1, 3]], rtol=2e-15)
    assert result[2, 1] == 0


def test_centre_edge_and_corner_have_finite_inverse_distance():
    # Integrate in polar coordinates over a quadrant [0,a] x [0,b].
    # The radial limit switches at atan(b/a). Symmetry gives the means
    # on [-1,1]^2, [-1,1] x [0,2] and [0,2]^2 respectively.
    expected = [
        2 * np.arcsinh(1),
        np.arcsinh(2) / 2 + np.arcsinh(0.5),
        np.arcsinh(1),
    ]

    actual = planar_kernel([0, 0, 1], [0, 1, 1], cell=(2, 2))

    np.testing.assert_allclose(actual, expected, rtol=3e-15)


@pytest.mark.parametrize("scale", [1.0, 2.0**-280, 2.0**280])
def test_small_distant_rectangle(scale):
    # The relative difference from the point value is quadratic in
    # side/r (at most 4e-10). Only float64 rounding remains at this tolerance.
    widths = np.array([1e-9, 2e-9]) * scale
    expected = [
        1 / (5 * scale),
        -3 / (125 * scale**2),
        -4 / (125 * scale**2),
        1 / (125 * scale**3),
    ]

    actual = _values(3 * scale, 4 * scale, widths)

    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=0)


def test_long_thin_strip_against_line_integral():
    # Its two long edges have nearly equal logarithmic integrals.
    # At y = 1 m the omitted width correction is O((1e-11 / 1)^2).
    half = 50_000
    radius = np.hypot(half, 1)
    expected = [np.arcsinh(half) / half, 0, -1 / radius, 1 / radius]

    actual = _values(0, 1, cell=(2 * half, 1e-11))

    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=0)


def test_near_contact_against_symmetric_limits():
    # For [a,b] x [-1,1], integrate over y, then over x. The x
    # derivative grows logarithmically and the inverse cube as 1/a.
    a = 2.0**-40
    b = a + 2
    expected_x = (np.arcsinh(1 / b) - np.arcsinh(1 / a)) / 2
    expected_cube = (np.hypot(a, 1) / a - np.hypot(b, 1) / b) / 2

    _, gx, gy, cube = _values(1 + a, 0, cell=(2, 2))

    assert gy == 0
    np.testing.assert_allclose([gx, cube], [expected_x, expected_cube], rtol=3e-15)


@pytest.mark.parametrize("kernel", ["gradient", "inverse_cube"])
def test_touching_or_containing_origin(kernel):
    for x, y in [(0, 0), (1, 0), (0, -1), (-1, 1)]:
        with pytest.raises(ValueError, match="origin"):
            planar_kernel(x, y, kernel=kernel, cell=(2, 2))

    # A centimetre-to-metre conversion can round the edge outwards.
    x = magnitude_in(35 * u.cm, u.m)
    with pytest.raises(ValueError, match="origin"):
        planar_kernel([3, x], 0, kernel=kernel, cell=(0.7, 1))


@pytest.mark.parametrize("kernel", ["inverse_distance", "gradient", "inverse_cube"])
def test_coincident_point_and_invalid_cells(kernel):
    with pytest.raises(ValueError, match="origin"):
        planar_kernel([1, 0], [2, 0], kernel=kernel)

    for cell in [(1,), (2, 1, 1), (1, 0), (-1, 1), (1, np.nan), (np.inf, 1)]:
        with pytest.raises(ValueError):
            planar_kernel(3, 4, kernel=kernel, cell=cell)

    with pytest.raises(ValueError, match="resolve"):
        planar_kernel(3, 4, kernel=kernel, cell=(1e-20, 1))


def test_invalid_inputs():
    for invalid in [True, 1j, 1 * u.km, np.ma.array([2], mask=True)]:
        with pytest.raises(TypeError):
            planar_kernel(invalid, 1)
    with pytest.raises(TypeError):
        planar_kernel(3, 4, cell=[2, 1] * u.cm)
    for invalid in [np.nan, np.inf]:
        with pytest.raises(ValueError, match="finite"):
            planar_kernel(3, invalid)
    with pytest.raises(ValueError, match="kernel"):
        planar_kernel(3, 4, kernel="other")


def test_unrepresentable_results_and_extreme_aspect_ratio():
    for y in (1e-150, 1e150):
        with pytest.raises(FloatingPointError):
            planar_kernel(0, y, kernel="inverse_cube")

    # Underflow in a squared clearance must not silently zero the gradient.
    with pytest.raises(FloatingPointError):
        planar_kernel(0, 1e-200, kernel="gradient", cell=(2, 1e-200))
