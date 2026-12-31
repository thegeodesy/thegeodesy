"""Synthetic horizontal sheets, with a straight shoreline along north."""

import decimal

import numpy as np
import pytest
from scipy.integrate import quad

from thegeodesy import u
from thegeodesy.gravity.near_field import polygon_attraction

SQUARE = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
G = 1 * u.m**3 / u.kg / u.s**2
# Allow round-off in four triangles and subtraction of two boundaries.
REL = 3e-14


def sheet(points, height=1, holes=(), load=1):
    return polygon_attraction(
        points * u.m,
        load * u.kg / u.m**2,
        height=height * u.m,
        gravitational_constant=G,
        holes=[p * u.m for p in holes],
    ).m_as(u.m / u.s**2)


def rectangle(x, y, h):
    # Double primitive of h/(x²+y²+h²)^(3/2), zero on either axis.
    return np.arctan2(x * y, h * np.sqrt(x * x + y * y + h * h))


def test_orientation_and_hole():
    expected = 4 * (rectangle(2, 2, 1) - rectangle(1, 1, 1))
    for exterior in (2 * SQUARE, 2 * SQUARE[::-1]):
        for hole in (SQUARE, SQUARE[::-1]):
            assert sheet(exterior, holes=[hole]) == pytest.approx(
                expected, rel=REL, abs=0
            )
    closed = np.vstack((SQUARE, SQUARE[0]))
    assert sheet(closed, load=-1) == pytest.approx(-2 * np.pi / 3, rel=REL, abs=0)


@pytest.mark.parametrize("shift", [-0.1, 0, 0.1])
def test_shoreline(shift):
    west = SQUARE * [0.5, 1] + [shift - 0.5, 0]
    east = SQUARE * [0.5, 1] + [shift + 0.5, 0]
    reference = 2 * (rectangle(shift, 1, 1) - rectangle(shift - 1, 1, 1))
    assert sheet(west) == pytest.approx(reference, rel=REL, abs=0)
    assert sheet(west) == pytest.approx(sheet(east - [2 * shift, 0]), rel=REL, abs=0)
    assert sheet(west) + sheet(east) == pytest.approx(
        sheet(SQUARE + np.array([shift, 0])), rel=REL, abs=0
    )


@pytest.mark.parametrize("offset", [0, 1e-12, -1e-12])
def test_vertex(offset):
    h = 1e-6
    points = (SQUARE + 1) / 2 + [offset, 0]
    expected = rectangle(1 + offset, 1, h) - rectangle(offset, 1, h)
    assert sheet(points, h) == pytest.approx(expected, rel=REL, abs=0)


@pytest.mark.parametrize("h", [0.2, 100])
def test_inscribed_disk(h):
    expected = 2 * np.pi / (np.hypot(h, 1) * (np.hypot(h, 1) + h))
    errors = []
    for n in (32, 128, 512):
        t = np.arange(n) * 2 * np.pi / n
        errors.append(1 - sheet(np.column_stack((np.cos(t), np.sin(t))), h) / expected)
    # Relative area deficit bounds the error for a decreasing kernel.
    assert 0 < errors[2] < errors[1] / 10 < errors[0] / 100
    assert errors[-1] < 2 * np.pi**2 / (3 * 512**2)


def test_replacement():
    old = sheet(SQUARE)
    new = sheet(2 * SQUARE)
    other = 0.75
    original = other + old

    def replace(local, weight):
        return original - old + (1 - weight) * old + weight * local

    assert replace(new, 0) == pytest.approx(original, rel=REL)
    assert replace(new, 1) == pytest.approx(other + new, rel=REL)
    assert replace(old, 0.37) == pytest.approx(original, rel=REL)


def test_invalid_polygon():
    for height in (0, -1, np.nan):
        with pytest.raises(ValueError):
            sheet(SQUARE, height)
    for points in (
        [[1, 1], [2, 2]],
        [[0, 0], [1, 1], [2, 2]],
        [[0, 1], [0, 1], [2, 0]],
    ):
        with pytest.raises(ValueError):
            sheet(points)


def test_distant_square():
    points = 50000 + 0.1 * SQUARE
    # Bound the integral using the extreme kernel values and represented area.
    area = np.prod(points[2] - points[0])
    lower = area / (2 * 50000.1**2 + 1) ** 1.5
    upper = area / (2 * 49999.9**2 + 1) ** 1.5
    for boundary in (points, points[::-1]):
        assert lower <= sheet(boundary) <= upper


def test_thin_strip_and_notch():
    h = 1e-9
    top = 1.000001
    strip = np.array([[-5, 1], [5, 1], [5, top], [-5, top]])

    # Integrate along east analytically, then north by quadrature.
    def band(y):
        d = y * y + h * h
        return 10 * h / (d * np.sqrt(25 + d))

    expected = quad(band, 1, top, epsabs=1e-28)[0]
    assert sheet(strip, h) == pytest.approx(expected, rel=REL, abs=0)
    assert sheet(strip[::-1], h) <= 2.000000002e-15
    mid = 1.0000005
    elbow = np.array([[-5, 1], [5, 1], [5, mid], [0, mid], [0, top], [-5, top]])
    expected -= quad(band, mid, top, epsabs=1e-28)[0] / 2
    for points in (elbow, elbow[::-1]):
        assert sheet(8 * points, 8 * h, load=-3) == pytest.approx(
            -3 * expected, rel=REL, abs=0
        )


def test_close_to_plane_inside_hole():
    h = 1e-17
    # Four corner primitives, expressed as complements to π/2.
    expected = 4 * (
        np.arctan(h * np.sqrt(2 + h * h)) - np.arctan(h * np.sqrt(8 + h * h) / 4)
    )
    for hole in (SQUARE, SQUARE[::-1]):
        assert sheet(2 * SQUARE, h, [hole]) == pytest.approx(expected, rel=REL, abs=0)


@pytest.mark.parametrize("density", [1, -1, 1e150])
def test_scaled_distant_sheet(density):
    # At this height h/d³ differs from 1/h² by less than 4e-340 relatively.
    result = polygon_attraction(
        SQUARE * u.m,
        density * u.kg / u.m**2,
        height=1e170 * u.m,
        gravitational_constant=1e200 * G,
    )
    assert result.m_as(u.m / u.s**2) == pytest.approx(
        density * 4e-140, rel=1e-12, abs=0
    )


def test_unrepresentable_attraction():
    with pytest.raises(FloatingPointError):
        sheet(SQUARE, height=1e170)
    assert sheet(SQUARE, height=1e170, load=0) == 0


@pytest.mark.parametrize(
    ("scale", "height"), [(1e170, 1e-170), (1e288, 1e-288), (1e300, 1e-300)]
)
@pytest.mark.parametrize("direction", [1, -1])
def test_scaled_square_frame(scale, height, direction):
    # For half-width x the complementary corner angle is
    # atan((h/x) sqrt(2 + (h/x)²)). Its linear term suffices here:
    # relative corrections are O((h/x)²), below 1e-679.
    outer = 2 * scale * SQUARE[::direction]
    hole = scale * SQUARE[::-direction]
    result = polygon_attraction(
        outer * u.m,
        scale * u.kg / u.m**2,
        height=height * u.m,
        holes=[hole * u.m],
        gravitational_constant=scale * G,
    )
    assert result.m_as(u.m / u.s**2) == pytest.approx(
        2 * np.sqrt(2) * (scale * height), rel=REL, abs=0
    )
    assert sheet(outer, height) == pytest.approx(2 * np.pi, rel=REL, abs=0)


def test_unresolved_phase(monkeypatch):
    from decimal import Decimal, getcontext

    from thegeodesy.gravity import _polygon

    def residual(boundaries, h):
        return Decimal(1), -Decimal(1).scaleb(-getcontext().prec)

    monkeypatch.setattr(_polygon, "_phase", residual)
    with pytest.raises(FloatingPointError, match="did not converge"):
        sheet(SQUARE)


@pytest.mark.parametrize("rounding", [decimal.ROUND_UP, decimal.ROUND_FLOOR])
def test_decimal_context_isolation(rounding):
    def values():
        return (
            sheet(SQUARE),
            sheet(2 * SQUARE, holes=[SQUARE]),
            sheet(2 * SQUARE, height=1e-17, holes=[SQUARE]),
        )

    expected = values()
    assert expected[0] == pytest.approx(2 * np.pi / 3, rel=REL, abs=0)
    with decimal.localcontext() as caller:
        caller.prec = 3
        caller.rounding = rounding
        caller.Emin, caller.Emax = -2, 2
        caller.traps[decimal.Inexact] = caller.traps[decimal.Rounded] = True
        caller.clear_flags()
        caller.flags[decimal.DivisionByZero] = True
        before = repr(caller)
        assert values() == expected
        assert decimal.getcontext() is caller
        assert repr(caller) == before
