"""Synthetic gravity controls for a thin spherical surface load."""

from collections import deque

import numpy as np
import pint
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.conventions import constants, iers2010
from thegeodesy.earth import SurfaceLoadResponse, surface_load_response

DENSITY = 1027 * u.kg / u.m**3
PARAMETERS = dict(frame="CE", density=DENSITY, gravitational_constant=iers2010.G)
H = [-0.125, -0.25, 0.125, -0.5]
K = [0, 0, -0.125, -0.25]

# Independent pole integral for a unit zonal load P_n(cos theta). With
# x = sin(theta/2), the inward attraction of a ring is 2 pi G rho P_n dx.
# Integrating P_n(1 - 2x²) from 0 to 1 gives 1, 1/3, 1/5 and 1/7.
# The surface potential divided by radius is twice this attraction.
# Its induced exterior derivative and the displacement in the background
# gradient give elastic/direct ratios 1/2, 1, -5/4 and 0 for H and K.
# Values in µGal/cm rounded from 64-digit decimal arithmetic, G = 6.67428e-11 SI.
DIRECT = [
    0.4306800295886664,
    0.1435600098628888,
    0.08613600591773328,
    0.06152571851266663,
]
ELASTIC = [0.2153400147943332, 0.1435600098628888, -0.1076700073971666, 0.0]
UNIT = u.uGal / u.cm
# Allow binary64 rounding of pi, products, division and unit conversions.
# The synthetic factors are binary fractions and cancellation is exact.
RTOL = 8 * np.finfo(float).eps


def test_rigid_sheet_and_choice_of_gravitational_constant():
    rigid = surface_load_response([0] * 4, [0] * 4, **PARAMETERS)
    other = surface_load_response(
        [0], [0], frame="CE", density=DENSITY, gravitational_constant=constants.G
    )

    assert_allclose(rigid.direct.m_as(UNIT), DIRECT, rtol=RTOL, atol=0)
    assert_array_equal(rigid.elastic.magnitude, np.zeros(4))
    # The same shell with G = 6.67430e-11 SI, including degree zero alone.
    assert_allclose(other.direct.m_as(UNIT), [0.4306813201549285], rtol=RTOL, atol=0)
    assert_array_equal(other.elastic.magnitude, [0])


def test_signed_elastic_response():
    response = surface_load_response(H, K, **PARAMETERS)

    assert isinstance(response, SurfaceLoadResponse)
    assert response.frame == "CE"
    assert response.degree.dtype.kind in "iu"
    assert_array_equal(response.degree, [0, 1, 2, 3])
    for part, expected in ((response.direct, DIRECT), (response.elastic, ELASTIC)):
        assert part.units == u.s**-2
        assert part.shape == (4,)
        assert part.magnitude.dtype == np.float64
        assert_allclose(part.m_as(UNIT), expected, rtol=RTOL, atol=0)


def test_supplied_uniform_response():
    # With these synthetic numbers the induced potential and displacement
    # each remove half of the direct attraction at degree zero.
    response = surface_load_response([0.125], [-0.25], **PARAMETERS)

    assert_array_equal(response.degree, [0])
    assert_allclose(response.elastic.m_as(UNIT), [-DIRECT[0]], rtol=RTOL, atol=0)


def test_degree_one_frame_and_opposite_heights():
    # Translating from CE to CM subtracts one from both degree-one
    # numbers (Blewitt 2003, Table 1). Their difference is invariant.
    ce = surface_load_response([0, -0.25], [0, 0], **PARAMETERS)
    cm = surface_load_response(
        [0, -1.25],
        [0, -1],
        frame="CM",
        density=DENSITY,
        gravitational_constant=iers2010.G,
    )
    assert cm.frame == "CM"
    assert_array_equal(cm.elastic.magnitude, ce.elastic.magnitude)

    heights = [3, -3] * u.cm
    effect = (ce.direct[1] + ce.elastic[1]) * heights
    assert_allclose(
        effect.m_as(u.uGal),
        [0.8613600591773328, -0.8613600591773328],
        rtol=RTOL,
        atol=0,
    )


def test_superposition_at_the_pole():
    # Each P_n is one at the pole. The combined heights [1, 2, 2] cm
    # give 31/15 and 2/3 times the 1 cm uniform direct effect.
    response = surface_load_response(H[:3], K[:3], **PARAMETERS)
    first = [1, 3, 0] * u.cm
    second = [0, -10, 20] * u.mm
    # Allow absolute round-off on a 2 µGal scale for signed sums.
    atol = 2 * RTOL
    for part, expected in (
        (response.direct, 0.8900720611499106),
        (response.elastic, 0.2871200197257776),
    ):
        together = (part * (first + second)).sum()
        separate = (part * first).sum() + (part * second).sum()
        assert_allclose(together.m_as(u.uGal), expected, rtol=0, atol=atol)
        assert_allclose(separate.m_as(u.uGal), expected, rtol=0, atol=atol)


@pytest.mark.parametrize("density, scale", [(1.027, 1), (0.5135, 0.5)])
def test_equivalent_units_and_density_scaling(density, scale):
    # Halving the mass per unit height halves both gravity effects.
    response = surface_load_response(
        [-12.5, -25, 12.5, -50] * u.percent,
        [0, 0, -12.5, -25] * u.percent,
        frame="CE",
        density=density * u.g / u.cm**3,
        gravitational_constant=6.67428e-8 * u.cm**3 / (u.g * u.s**2),
    )

    for part, expected in ((response.direct, DIRECT), (response.elastic, ELASTIC)):
        assert_allclose(part.m_as(UNIT), np.array(expected) * scale, rtol=RTOL, atol=0)


@pytest.mark.parametrize(
    "h, k",
    [
        ([], []),
        (0, 0),
        ([[0]], [[0]]),
        ([0, 1], [0]),
        ([np.nan], [0]),
        ([0], [np.inf]),
        ([1j], [0]),
        ([0], [False]),
        (np.ma.array([0], mask=True), [0]),
        ([0] * u.rad, [0]),
        ([0], [0] * u.m),
    ],
)
def test_invalid_love_numbers(h, k):
    with pytest.raises(ValueError):
        surface_load_response(h, k, **PARAMETERS)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("name", ["h_prime", "k_prime"])
@pytest.mark.parametrize(
    "values, error",
    [
        ([0.0, True], ValueError),
        ((np.bool_(False), 0), ValueError),
        ([0, np.array(True)], ValueError),
        (deque([0.0, -30 * u.deg]), TypeError),
        (deque([0 * u.percent, 1 * u.percent]), TypeError),
        ([0, np.ma.array(1, mask=True)], ValueError),
        ([0, np.ma.array(1.0, mask=True)], ValueError),
    ],
)
def test_invalid_elements_before_conversion(name, values, error):
    # Coercion could discard a mask or unit, or turn a flag into a Love number.
    inputs = dict(h_prime=[0, 0], k_prime=[0, 0])
    inputs[name] = values

    with pytest.raises(error):
        surface_load_response(**inputs, **PARAMETERS)


def test_mixed_real_sequences_and_unmasked_arrays():
    h = deque([0, np.float32(-0.25)])
    k = np.ma.array([0, 0], mask=False)

    response = surface_load_response(h, k, **PARAMETERS)

    # At degree one, k' - h' = 1/4 makes the elastic and direct effects equal.
    assert_array_equal(response.elastic.magnitude, [0, response.direct[1].magnitude])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("scalar", [float, int, np.float32, np.float64, np.int64])
def test_numeric_subclasses_cannot_hide_a_unit(scalar):
    class Percent(scalar):
        unit = u.percent

    values = [0, Percent(-30)]
    with pytest.raises(TypeError, match="complete vector"):
        surface_load_response(values, [0, 0], **PARAMETERS)
    with pytest.raises(TypeError, match="complete vector"):
        surface_load_response([0, 0], values, **PARAMETERS)


@pytest.mark.filterwarnings("error")
def test_labelled_vectors_cannot_discard_units_on_conversion():
    # A labelled array can store the unit on its data or as metadata.
    # In either case, coercing [-25] percent to [-25] changes the effect
    # by a factor of 100. The numerical kernel accepts the quantity itself.
    class Vector:
        def __init__(self, data, **attrs):
            self.data = data
            self.attrs = attrs

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self.data, dtype=dtype)

    for wrapped in (
        Vector([0, -25] * u.percent),
        Vector([0, -25], units="percent"),
        Vector([0, 90] * u.deg),
        Vector(u.Quantity(np.ma.array([0, -25], mask=[False, True]), u.percent)),
        [0, Vector(np.array(-25.0), units="degree")],
    ):
        with pytest.raises(TypeError):
            surface_load_response(wrapped, [0, 0], **PARAMETERS)
        with pytest.raises(TypeError):
            surface_load_response([0, 0], wrapped, **PARAMETERS)

    masked = Vector(np.ma.array([0, -25], mask=[False, True]))
    with pytest.raises(ValueError, match="unmasked"):
        surface_load_response(masked, [0, 0], **PARAMETERS)

    plain = surface_load_response(Vector([0, -0.25]), [0, 0], **PARAMETERS)
    percent = surface_load_response([0, -25] * u.percent, [0, 0], **PARAMETERS)
    assert_array_equal(plain.elastic.magnitude, percent.elastic.magnitude)


@pytest.mark.parametrize("frame", [None, "", "  ", " CE"])
def test_missing_or_ambiguous_frame(frame):
    with pytest.raises(ValueError, match="frame"):
        surface_load_response([0], [0], **(PARAMETERS | {"frame": frame}))


@pytest.mark.parametrize("name", ["density", "gravitational_constant", "frame"])
def test_required_conventions(name):
    parameters = PARAMETERS.copy()
    del parameters[name]
    with pytest.raises(TypeError, match=name):
        surface_load_response(H, K, **parameters)


@pytest.mark.parametrize("name", ["density", "gravitational_constant"])
def test_invalid_physical_inputs(name):
    unit = PARAMETERS[name].units
    for value in (0, -1, [1], np.nan, np.inf, 1j, np.ma.masked):
        bad = u.Quantity(value, unit)
        with pytest.raises(ValueError, match=name):
            surface_load_response(H, K, **(PARAMETERS | {name: bad}))
    with pytest.raises(ValueError, match=name):
        surface_load_response(H, K, **(PARAMETERS | {name: 1 * u.m}))
    with pytest.raises(TypeError, match=name):
        surface_load_response(H, K, **(PARAMETERS | {name: 1}))


@pytest.mark.parametrize("name", ["density", "gravitational_constant"])
@pytest.mark.parametrize("angle", [u.deg, u.rad, u.sr])
def test_angular_factors_in_physical_constants(name, angle):
    parameters = PARAMETERS | {name: PARAMETERS[name] / angle}

    with pytest.raises(ValueError, match=name):
        surface_load_response(H, K, **parameters)


def test_incompatible_registries_and_mixed_units():
    other = pint.UnitRegistry()
    for values in ([1] * other.percent, [1 * u.percent]):
        with pytest.raises(TypeError):
            surface_load_response([0], values, **PARAMETERS)


def test_overflow():
    with pytest.raises(FloatingPointError):
        surface_load_response([1e308], [0], **PARAMETERS)
