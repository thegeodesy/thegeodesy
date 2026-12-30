"""Independent surface response, sign and short-line controls."""

import numpy as np
import pint
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.conventions import de440
from thegeodesy.earth import love_shida, tide_response
from thegeodesy.gravity import degree_two_tide

GM = u.m**3 / u.s**2
G = 9.8 * u.m / u.s**2
R = 6378136.3
MOON = {"moon": ([384400, 0, 0] * u.km, de440.GM_moon)}


def test_iers_displacement_numbers():
    # IERS TN 36, Table 7.2, real semidiurnal values and coefficients
    # of P2(sin phi). At the equator, 30 degrees and poles, P2 is
    # -1/2, -1/8 and 1. Allow rounding of the sines and sums.
    assert love_shida() == (0.6078, 0.0847)
    h, shida = love_shida([[0, -30, 90], [0, 30, -90]] * u.deg)
    assert_allclose(h, [[0.6081, 0.607875, 0.6072]] * 2, atol=2e-16, rtol=0)
    assert_allclose(shida, [[0.0846, 0.084675, 0.0849]] * 2, atol=3e-17, rtol=0)


def test_displacement_against_iers_vector():
    # IERS TN 36 (7.5) in Cartesian form with the station at Re.
    # Two stations, three epochs, with the Sun and Moon in different planes.
    gm = 3.986004418e14
    up = np.array([[0.6, 0, 0.8], [0, 0.8, -0.6]])[:, None, :]
    east = np.array([[0, 1, 0], [-1, 0, 0]])[:, None, :]
    north = np.cross(up, east)
    sources = {
        "moon": (np.eye(3) * 384400 * u.km, de440.GM_moon),
        "sun": ([90, 120, 0] * u.Gm, de440.GM_sun),
    }
    field = degree_two_tide(up * R * u.m, sources)
    h, shida = love_shida(np.arcsin(up[..., 2]) * u.rad)
    result = tide_response(field, gravity=gm / R**2 * u.m / u.s**2, h2=h, l2=shida)

    expected = np.zeros((2, 3, 3))
    for vector, parameter in sources.values():
        distance = np.linalg.norm(vector.m_as(u.m), axis=-1, keepdims=True)
        direction = vector.m_as(u.m) / distance
        cosine = np.sum(direction * up, axis=-1, keepdims=True)
        radial = h[..., None] * up * (3 * cosine**2 - 1) / 2
        tangent = 3 * shida[..., None] * cosine * (direction - cosine * up)
        expected += parameter.m_as(GM) / gm * R**4 / distance**3 * (radial + tangent)

    # Project the returned components back onto independent Cartesian axes.
    assert result.displacement.shape == (2, 3, 3)
    dn, de, dr = np.moveaxis(result.displacement.m_as(u.m), -1, 0)
    actual = dn[..., None] * north + de[..., None] * east + dr[..., None] * up
    # Several projections of decimetre displacements round at binary64 precision.
    assert_allclose(actual, expected, rtol=0, atol=8e-16)


@pytest.mark.parametrize("fixed", [False, True])
def test_signed_response_and_independent_factors(fixed):
    # Station on x and body direction (2, -2, 1)/3. With GM/d³=1/3,
    # radius 3 m, V = 1/2 and radial, north, east gradient = (1,2,-4)/3.
    body = ([20, -20, 10] * u.m, 9000 * GM)
    field = degree_two_tide([300, 0, 0] * u.cm, {"test": body})
    options = (
        dict(gravimetric_factor=1.1563, diminishing_factor=0.6947) if fixed else {}
    )
    delta, beta = (1.1563, 0.6947) if fixed else (1.164925, 0.68745)

    change = tide_response(field, gravity=1000 * u.Gal, **options)

    # A few dozen rounding steps on the normalised analytical values.
    assert_allclose(change.gravity.m_as(u.m / u.s**2), -delta / 3, rtol=7e-15)
    assert_allclose(
        change.deformation_potential.m_as(u.m**2 / u.s**2), 0.29525 / 2, rtol=7e-15
    )
    assert_allclose(change.geoid.m_as(u.m), 1.29525 / 20, rtol=7e-15)
    assert_allclose(change.physical_height.m_as(u.m), -beta / 20, rtol=7e-15)
    assert_allclose(
        change.displacement.m_as(u.m),
        [0.0847 / 5, -0.0847 * 2 / 5, 0.6078 / 20],
        rtol=7e-15,
    )
    tilt = change.tilt_along([0, 90, 180, 270] * u.deg)
    assert_allclose(tilt.m_as(u.rad), beta * np.array([2, -4, -2, 4]) / 30, rtol=7e-15)


def test_rigid_response_and_polar_meridian():
    # At the north pole and meridian 90° east, north points along -y
    # and east along -x. The station and body form a 3-4-5 triangle.
    body = ([300, 0, 400] * u.m, 500**3 * GM)
    field = degree_two_tide([0, 0, 1] * u.m, {"test": body})
    rigid = tide_response(
        field, gravity=10 * u.m / u.s**2, pole_longitude=90 * u.deg, h2=0, k2=0, l2=0
    )
    assert not rigid.displacement.magnitude.any()
    assert rigid.deformation_potential.magnitude == 0
    # |grad_t V|=3(3/5)(4/5) m/s². Allow projection round-off at a right angle.
    assert_allclose(rigid.tilt.m_as(u.rad), [0, -0.144], atol=2e-16, rtol=0)
    assert_allclose(rigid.gravity.m_as(u.m / u.s**2), -0.92, rtol=3e-15)
    assert rigid.physical_height == -rigid.geoid


def test_short_line_end_minus_start():
    # Great-circle endpoints, constant gravity and coefficients.
    # An oblique line exercises both horizontal components and the sign.
    up = np.array([0.6, 0, 0.8])
    north = np.array([-0.8, 0, 0.6])
    east = np.array([0, 1, 0])
    azimuth = np.deg2rad(37.0)
    tangent = north * np.cos(azimuth) + east * np.sin(azimuth)
    moon = {"moon": ([307520, -230640, 0] * u.km, de440.GM_moon)}

    def response(angle):
        direction = np.cos(angle) * up + np.sin(angle) * tangent
        return tide_response(degree_two_tide(R * direction * u.m, moon), gravity=G)

    start = response(0)
    assert np.all(start.tilt.m_as(u.rad) < 0)
    errors = []
    for length in (2000, 1000, 500):
        estimate = start.physical_height_difference(37 * u.deg, length / 1000 * u.km)
        change = response(length / R).physical_height - start.physical_height
        assert estimate.m_as(u.m) > 0 and change.m_as(u.m) > 0
        errors.append(abs((estimate - change).m_as(u.m)))
    # The neglected quadratic term quarters. Allow O(L/R) from the cubic.
    assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.002)


def test_paired_factors_and_gravity():
    field = degree_two_tide(np.eye(3) * R * u.m, MOON)
    result = tide_response(field, gravity=[9, 10, 11] * u.m / u.s**2, k2=[0, 0.2, 0.3])
    for i in range(3):
        ref = tide_response(
            degree_two_tide(np.eye(3)[i] * R * u.m, MOON),
            gravity=(9 + i) * u.m / u.s**2,
            k2=[0, 0.2, 0.3][i],
        )
        for batch, scalar in zip(result, ref, strict=True):
            assert_allclose(batch[i].m_as(scalar.units), scalar.magnitude, rtol=3e-15)


def test_factor_units():
    field = degree_two_tide([[R, 0, 0]] * u.m, MOON)
    # Convert the integer percentage in double precision before multiplying.
    fraction = u.Quantity(np.float16(61), u.percent)
    percent = tide_response(field, gravity=G, h2=fraction)
    plain = tide_response(field, gravity=G, h2=0.61)
    assert percent.displacement[0, 2] == plain.displacement[0, 2]

    other = pint.UnitRegistry()
    for bad in (1 * other.m, [1 * u.rad], [[1 * other.percent]]):
        with pytest.raises(TypeError):
            tide_response(field, gravity=G, h2=bad)
    with pytest.raises(ValueError):
        tide_response(field, gravity=G, h2=u.Quantity(np.ma.masked, u.percent))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("value", [False, np.ma.array(1, mask=True), np.array(True)])
def test_invalid_nested_factors(value):
    field = degree_two_tide(np.eye(3)[None, ...] * R * u.m, MOON)

    with pytest.raises(ValueError):
        tide_response(field, gravity=G, k2=[[0, value, 0.3]])


def test_factor_labels_are_not_unit_declarations():
    pd = pytest.importorskip("pandas")
    field = degree_two_tide(np.eye(3) * R * u.m, MOON)
    factors = pd.Series([0.5, 0.6, 0.7], index=["unit", "units", "third"])

    actual = tide_response(field, gravity=G, h2=factors)
    expected = tide_response(field, gravity=G, h2=factors.to_numpy())

    assert np.array_equal(
        actual.displacement.magnitude, expected.displacement.magnitude
    )


def test_invalid_inputs():
    with pytest.raises(ValueError):
        love_shida(91 * u.deg)
    with pytest.raises(ValueError):
        love_shida(1 * u.dimensionless)
    with pytest.raises(TypeError):
        tide_response(None, gravity=G)
    with pytest.raises(ValueError):
        tide_response(degree_two_tide([0, 0, 0] * u.m, MOON), gravity=G)
    field = degree_two_tide([R, 0, 0] * u.m, MOON)
    for bad in (0 * u.Gal, 1 * u.m, np.nan * u.Gal):
        with pytest.raises(ValueError):
            tide_response(field, gravity=bad)
    for bad in (True, np.nan, np.inf, 1 * u.deg, np.ma.array([1], mask=True), [1, 2]):
        with pytest.raises(ValueError):
            tide_response(field, gravity=G, h2=bad)
    response = tide_response(field, gravity=G)
    with pytest.raises(ValueError):
        response.tilt_along(2 * u.m)
    with pytest.raises(ValueError):
        response.physical_height_difference(30 * u.deg, -1 * u.m)
