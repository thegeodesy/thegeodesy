"""Independent controls for station response and tidal argument conventions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.celestial import fes_arguments, tidal_arguments
from thegeodesy.earth import expand_admittance, synthesise_constituents


def test_signed_height_and_anchor_offsets():
    # Equal frequencies in separate bands must never share a response.
    names = ["X", "A", "B", "Y", "C", "Z"]
    c = np.array([2 + 1j, 0, 3j]) * u.uGal
    expanded = expand_admittance(
        c,
        anchors=["C", "B", "A"],
        offsets=[-1, 0, 2],
        lines=names,
        bands=[0, 0, 0, 1, 1, 1],
        frequencies=[2, 1, 3, 2, 1, 0],
        heights=np.array([-4, -2, 1, -2, 4, 8]) * u.mm,
        rules={0: ("linear", 2), 1: ("linear", 1)},
    )
    assert expanded.units == u.uGal
    assert_array_equal(expanded.magnitude, [3j, -3j, 0, 0.5 - 1j, 1 - 2j, -2 + 4j])
    signal = synthesise_constituents(
        expanded, np.ones(6), waves=names, phasor_waves=names
    )
    assert signal.magnitude == -0.5


def test_cubic_uneven_knots_and_flat_ends():
    # A quadratic is reproduced exactly in real arithmetic by this choice
    # of endpoint derivatives. Allow rounding in the tridiagonal solve.
    x = np.array([1, 3, 4, 9, 0, 2, 3.75, 7, 11.0])
    names = list("ABCDEFGHI")

    def curve(t):
        return t**2 - 3 * t + 1j * (t - 2) ** 2

    for scale in (u.m, u.mm):
        result = expand_admittance(
            curve(x[[3, 0, 2, 1]]) * u.mm,
            lines=names,
            anchors=list("DACB"),
            frequencies=x,
            heights=np.ones(9) * scale,
            bands=[1] * 9,
            rules={1: ("cubic", 0)},
            offsets=[0] * 4,
        )
        assert_allclose(result.magnitude, curve(x.clip(1, 9)), rtol=5e-15, atol=5e-15)
        assert_array_equal(result.magnitude[[4, 8]], curve(x[[0, 3]]))


def test_lunar_node_and_solar_perigee():
    t = np.array([51544.5, 88069.5])
    angles = tidal_arguments(t - 0.001, t)
    assert angles.shape == (2, 6)
    # Direct evaluation of the ASTRO5 polynomials at T=0 and T=1.
    assert_allclose(
        np.rad2deg(angles[:, 4:]),
        [
            [-125.04452, 282.94],
            [-((-1809.091741 + 0.0020708 + 0.00000222222) % 360), 284.6592],
        ],
        atol=6e-13,
        rtol=0,
    )
    with pytest.raises(ValueError, match="shape"):
        tidal_arguments(t, t[0])


def test_bare_arguments_reconstruct_greenwich_phases():
    ut1 = np.array([[58000.0, 60000.125], [51544.5, 58000.0]])
    tt = ut1 + 0.0008
    tau, moon, sun, perigee, _, _ = np.moveaxis(tidal_arguments(ut1, tt), -1, 0)
    q1 = tau - 2 * moon + perigee - np.pi / 2
    expected = fes_arguments(ut1, tt, waves=["Q1", "K1", "M2", "MM", "SSA"])
    raw = np.stack(
        [q1, tau + moon + np.pi / 2, 2 * tau, moon - perigee, 2 * sun], axis=-1
    )
    # Independent angle reductions can differ by a few ulps of the
    # unreduced lunar longitude, of order 2000 rad at these epochs.
    assert_allclose(
        np.exp(1j * raw), np.exp(1j * expected.greenwich), atol=2e-12, rtol=0
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(lines=["A", "A"]),
        dict(anchors=["A", "A"]),
        dict(anchors=["A", "X"]),
        dict(heights=np.array([0.0, 1.0]) * u.m),
        dict(heights=np.ones(2) * u.s),
        dict(heights=np.array([1, 1j]) * u.m),
        dict(heights=np.array([1, np.nan]) * u.m),
        dict(frequencies=[1, 1]),
        dict(frequencies=[1, np.inf]),
        dict(frequencies=[1, 2] * u.Hz),
        dict(bands=[1, 2]),
        dict(bands=[1, 1], rules={1: ("cubic", 1)}),
        dict(rules={1: ("other", 0)}),
        dict(offsets=[0, 0.5]),
        dict(coefficients=np.array([np.nan, 2]) * u.m),
        dict(coefficients=np.ones(2)),
        dict(
            anchors=["A"],
            offsets=[0],
            bands=[1, 2],
            rules={1: ("linear", 1), 2: ("linear", 0)},
            coefficients=np.ones(1) * u.m,
        ),
    ],
)
def test_invalid_catalogue(change):
    kwargs = dict(
        coefficients=np.ones(2) * u.mm,
        lines=["A", "B"],
        anchors=["A", "B"],
        frequencies=[1, 2],
        heights=np.ones(2) * u.m,
        bands=[1, 1],
        offsets=[1, -1],
        rules={1: ("linear", 1)},
    )
    with pytest.raises((ValueError, TypeError)):
        expand_admittance(**(kwargs | change))


def test_tiny_admittance_cannot_silently_erase_a_line():
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        expand_admittance(
            np.array([1e-250]) * u.mm,
            lines=["A", "B"],
            anchors=["A"],
            heights=np.full(2, 1e100) * u.m,
            frequencies=[1, 2],
            bands=[0, 0],
            offsets=[0],
            rules={0: ("linear", 0)},
        )
