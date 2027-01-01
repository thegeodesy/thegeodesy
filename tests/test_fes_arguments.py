"""Station tide phase, time-scale and nodal convention checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.celestial import fes_arguments
from thegeodesy.earth import synthesise_constituents

WAVES = tuple("MF S2 O1 N2 MM K1 P1 SSA K2 Q1 M2".split())


def test_reference_epoch():
    args = fes_arguments(43000.75, 43000.751, waves=WAVES)
    # Independent decimal expansion of the fundamental angles (degrees).
    # Allow 2e-12 rad for reduction of angles of order 100,000 degrees.
    expected = np.deg2rad(
        np.array(
            [
                -75.01568407281209,
                180,
                34.35830832232754,
                62.75770640954913,
                -249.05677383770615,
                -220.65737575048456,
                40.657375750484555,
                -81.31475150096911,
                -261.3147515009691,
                283.4150821600337,
                173.70093257184297,
            ]
        )
        % 360
    )
    assert args.waves == WAVES
    assert_allclose(args.greenwich, expected, atol=2e-12, rtol=0)
    # pyTMD 3.1.0 FES reference at the same TT. Smaller node polynomial
    # and rounded reference values allow 3e-14 for both nodal quantities.
    phase = [
        0.304075177470264,
        0,
        -0.140773224797520,
        0.022528727875224,
        0,
        0.106823465567404,
        0,
        0,
        0.198760066377320,
        -0.140773224797520,
        0.022528727875224,
    ]
    factor = [
        0.713505171689764,
        1,
        0.857418842106566,
        1.030002329791592,
        1.103516332551328,
        0.912808653077783,
        1,
        1,
        0.796827042952008,
        0.857418842106566,
        1.030002329791592,
    ]
    assert_allclose(args.phase, phase, atol=3e-14, rtol=0)
    assert_allclose(args.factor, factor, atol=3e-14, rtol=0)
    lag = np.linspace(-1, 1, len(WAVES))
    value = synthesise_constituents(
        np.exp(-1j * lag) * u.mm, args.phasors, waves=WAVES, phasor_waves=args.waves
    )
    assert_allclose(
        value.magnitude,
        np.sum(factor * np.cos(expected + phase - lag)),
        rtol=0,
        atol=2e-12 * sum(factor),
    )


def test_separate_clocks():
    # Deliberately hold TT fixed to isolate the Greenwich rotation.
    args = fes_arguments([51544.375, 51544.5], [51544.5] * 2, waves=WAVES)
    species = np.array([0, 2, 1, 2, 0, 1, 1, 0, 2, 1, 2])
    assert_allclose(
        args.phasors[1] / args.phasors[0],
        np.exp(1j * species * np.pi / 4),
        atol=5e-15,
        rtol=0,
    )
    moved = fes_arguments(51544.5, 51545.5, waves=WAVES)
    assert moved.phasors[1] == args.phasors[1, 1]
    assert abs(moved.phasors[0] - args.phasors[1, 0]) > 0.3


def test_leap_second_and_reordered_epochs():
    # Synthetic smooth UT1 with UT1-UTC = -0.4 s just before the
    # December 2016 leap and +0.6 s after it. TT-UTC becomes 69.184 s.
    seconds = np.array([[0, -2], [-1, 0]])
    ut1 = 57754 + (seconds + 0.6) / 86400
    tt = 57754 + (seconds + 69.184) / 86400
    z = fes_arguments(ut1, tt, waves=WAVES).phasors
    assert z.shape == (2, 2, len(WAVES))
    np.testing.assert_array_equal(z[0, 0], z[1, 1])
    # Two rounded MJDs can differ by one MJD spacing from the true step.
    s2 = z[..., 1].ravel()[1:]
    steps = np.angle(s2[1:] / s2[:-1]) * 86400 / (4 * np.pi)
    assert_allclose(steps, 1, atol=1e-6, rtol=0)
    scalar = fes_arguments(ut1[1, 0], tt[1, 0], waves=WAVES[::-1])
    assert_allclose(scalar.phasors, z[1, 0, ::-1], rtol=0, atol=5e-15)


@pytest.mark.parametrize("names", [(), ("M2", "M2"), ("m2",), ("Z0",), "M2"])
def test_invalid_names(names):
    with pytest.raises((TypeError, ValueError)):
        fes_arguments(60000, 60000.001, waves=names)


@pytest.mark.parametrize(
    "bad", [None, True, np.nan, np.inf, 2451545, 1j, 60000 * u.day, np.ma.masked]
)
def test_invalid_dates(bad):
    with pytest.raises((TypeError, ValueError)):
        fes_arguments([60000, bad], [60000, 60001], waves=WAVES)
    with pytest.raises((TypeError, ValueError)):
        fes_arguments(60000, bad, waves=WAVES)


def test_no_implicit_broadcasting():
    with pytest.raises(ValueError, match="shape"):
        fes_arguments([60000, 60001], 60000.001, waves=WAVES)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_low_precision_dates(dtype):
    with pytest.raises(TypeError, match="precision"):
        fes_arguments(60000, dtype(60000), waves=WAVES)


def test_mask_on_array_subclass():
    class MaskedDates(np.ndarray):
        mask = True

    with pytest.raises(TypeError, match="unmasked"):
        fes_arguments(np.array([60000]).view(MaskedDates), [60000], waves=WAVES)
