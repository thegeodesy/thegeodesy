"""IERS TN 36 station displacement, including time and tide conventions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.data import IERSTable
from thegeodesy.earth import SolidEarthDisplacement, iers2010_displacement
from thegeodesy.referencing import EarthOrientation, Epoch, RotationTime

_CONVENTIONS = dict(frame="ITRS", tide_system="tide-free", already_applied=False)


def _example(**changes):
    # Fixed XYZ from the 2009 DEHANTTIDEINEL example in IERS v1.3.0.
    # Synthetic UT1-UTC = -0.125 s. These vectors test the formula,
    # independently of whether they represent the sky on that date.
    inputs = dict(
        **_CONVENTIONS,
        station=[4075578.385, 931852.890, 4801570.154] * u.m,
        epochs=Epoch.from_iso("2009-04-13", scale="utc"),
        ut1=RotationTime(2454934.5, -0.125 / 86400, 66.309),
        sun=[137859926952.015, 54228127881.435, 23509422341.696] * u.m,
        moon=[-179996231.920342, -312468450.131567, -169288918.59216] * u.m,
    )
    return iers2010_displacement(**(inputs | changes))


def test_signed_terms_and_total():
    # Step 1 from the compiled IERS routine, isolating degrees 2 and 3
    # by reversing both body vectors and removing ST1 corrections.
    # Step 2 independently summed from the printed Delaunay columns of
    # Tables 7.3a,b with Eqs. 5.32, 5.43 and 7.12-13. The v1.3.0
    # executable uses a different Step 2 and total.
    expected = {
        "degree2": [0.072132777194314, 0.061674474946463, 0.049408109217446],
        "degree3": [0.000133298844958, -0.000097840210929, 0.000177006468907],
        "latitude": [0.000236719034512, 0.000518161145045, -0.000301488241230],
        "out_of_phase_diurnal": [
            -0.000283633782849,
            0.000112534266643,
            -0.000247118693094,
        ],
        "out_of_phase_semidiurnal": [
            -0.000280133563901,
            0.000029395236568,
            -0.000060516796858,
        ],
        "diurnal": [0.005148003121089, 0.000821951182802, 0.006071233618451],
        "long_period": [-0.000062282882738, -0.000014240551596, 0.000140790985506],
        "total": [0.077024747965386, 0.063044436014996, 0.055188016559128],
    }
    result = _example()
    assert isinstance(result, SolidEarthDisplacement)
    assert "TN 36" in result.edition
    assert result.ephemeris == "supplied"
    for name, reference in expected.items():
        term = getattr(result, name)
        assert term.units == u.m
        assert term.shape == (3,)
        # 1 pm allows for rounding the printed angle polynomials and
        # for cancellation when separating degrees by subtraction.
        assert_allclose(term.magnitude, reference, rtol=0, atol=1e-12)


def test_aligned_bodies_and_degree_parity():
    # P2(±1) = 1, P3(±1) = ±1 and both tangential projections vanish.
    # This also tests that the latitude factor uses geocentric latitude
    # and that the powers involve the conventional radius, not site height.
    axis = np.array([0.6, 0, -0.8])
    radius = 6378136.6
    solar = 332946.0482 * radius**4 / (150e9) ** 3
    lunar = 0.0123000371 * radius**4 / (380e6) ** 3
    h2 = 0.6078 - 0.0006 * (3 * 0.8**2 - 1) / 2

    for sign in (-1, 1):
        result = _example(
            station=axis * 6366 * u.km,
            sun=sign * axis * 150e6 * u.km,
            moon=-sign * axis * 380000 * u.km,
        )
        even = h2 * (solar + lunar) * axis
        odd = sign * 0.292 * radius * (solar / 150e9 - lunar / 380e6) * axis
        # A few tens of binary64 ulps on each degree's characteristic scale.
        assert_allclose(result.degree2.magnitude, even, rtol=0, atol=2e-15)
        assert_allclose(result.degree3.magnitude, odd, rtol=0, atol=2e-17)


def test_only_diurnal_frequency_term_uses_ut1_with_fixed_vectors():
    baseline = _example()
    later = _example(ut1=RotationTime(2454934.5, 0.375 / 86400, 65.809))
    assert_array_equal(later.long_period.magnitude, baseline.long_period.magnitude)
    delta = (later.diurnal - baseline.diurnal).magnitude
    assert np.linalg.norm(delta) > 1e-8
    # Allow for subtraction from the much larger full displacement.
    assert_allclose((later.total - baseline.total).magnitude, delta, rtol=0, atol=1e-16)


def _grids():
    # Synthetic records across the 2016 leap second with continuous UT1-TAI.
    flags = ["B"] * 3
    data = IERSTable(
        "IERS B",
        "test",
        "0" * 64,
        [57753, 57754, 57755],
        [0.12] * 3,
        [0.22] * 3,
        [-0.4, 0.6, 0.6],
        flags,
        flags,
    )
    return EarthOrientation(data), EarthOrientation(data, component="pole")


def test_terrestrial_ephemeris_replay_across_leap_second():
    ut1, pole = _grids()
    dates = ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01"]
    utc = Epoch.from_iso(dates, scale="utc")
    stations = np.array([[6378, 0, 0], [0.00001, 0, -6357]])[:, None, :] * u.km

    result = iers2010_displacement(
        stations, utc, ut1=ut1, pole=pole, ephemeris="erfa", **_CONVENTIONS
    )
    assert result.total.shape == (2, 3, 3)
    assert result.ut1 is ut1 and result.pole is pole and result.ephemeris == "erfa"
    assert_allclose(result.rotation.tt_minus_ut1, 68.584, rtol=0, atol=2e-14)
    for i, station in enumerate(stations[:, 0]):
        for j, date in enumerate(dates):
            tt = Epoch.from_iso(date, scale="utc").to_scale("tt")
            rotation = RotationTime(tt.jd1, tt.jd2 - 68.584 / 86400, 68.584)
            explicit = iers2010_displacement(
                station,
                tt,
                ut1=rotation,
                sun=result.sun[j].to("km"),
                moon=result.moon[j],
                **_CONVENTIONS,
            )
            # Scalar and array sums may differ by a few ulps.
            assert_allclose(
                explicit.total.magnitude,
                result.total.magnitude[i, j],
                rtol=0,
                atol=2e-15,
            )


@pytest.mark.parametrize("dt", [-300.0, 300.0])
@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
def test_offset_endpoint_in_seconds(dt, dtype):
    dt = dtype(dt)
    tt = Epoch(2451545, 0.05, scale="tt")

    def rotation(offset):
        return RotationTime(2451545, 0.05 - float(offset) / 86400, offset)

    _example(epochs=tt, ut1=rotation(dt))
    with pytest.raises(ValueError, match="UT1"):
        _example(epochs=tt, ut1=rotation(np.nextafter(dt, dt * 2)))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"already_applied": True}, "already_applied"),
        ({"already_applied": None}, "already_applied"),
        ({"tide_system": None}, "tide_system"),
        ({"tide_system": "mean-tide"}, "tide-free"),
        ({"tide_system": "zero-tide"}, "tide-free"),
        ({"frame": "GCRS"}, "ITRS"),
        ({"station": [0, 0, 6357] * u.km}, "poles"),
        ({"station": [6378, 0, 0] * u.s}, "convert"),
        ({"station": [np.nan, 0, 0] * u.m}, "finite"),
        (
            {"station": u.Quantity(np.ma.array([6378, 0, 0], mask=[0, 1, 0]), u.km)},
            "masked",
        ),
        ({"sun": [1.45e10, 0, 0] * u.m}, "Sun distance"),
        ({"moon": [[380000, 0, 0]] * u.km}, "per epoch"),
        ({"moon": None}, "together"),
        ({"ephemeris": "erfa"}, "mix"),
        ({"ut1": RotationTime(2454934.5, 0, 66.309)}, "UT1"),
        ({"ut1": RotationTime([2454934.5], [0], [66.184])}, "per epoch"),
        ({"epochs": Epoch.from_iso("2050-01-01", scale="tt")}, "2050"),
    ],
)
def test_invalid_inputs(changes, message):
    with pytest.raises(ValueError, match=message):
        _example(**changes)


def test_orientation_grids_required_for_automatic_positions():
    ut1, pole = _grids()
    inputs = dict(sun=None, moon=None, ephemeris="erfa")
    with pytest.raises(ValueError, match="UT1 grid"):
        _example(**inputs, pole=pole)
    with pytest.raises(ValueError, match="pole grid"):
        _example(**inputs, ut1=ut1, epochs=Epoch.from_mjd(57753, scale="utc"))
    with pytest.raises(ValueError, match="coverage"):
        _example(**inputs, ut1=ut1, pole=pole)
