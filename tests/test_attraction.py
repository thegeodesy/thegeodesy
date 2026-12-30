"""Volume integrals and limits for attraction on either face of a layer."""

import numpy as np
import pytest
from scipy.special import roots_legendre

from thegeodesy import u
from thegeodesy.conventions import constants, iers2010
from thegeodesy.gravity import slab_attraction, spherical_cap_attraction

DENSITY = 2670 * u.kg / u.m**3
LAYER = dict(density_contrast=DENSITY, gravitational_constant=constants.G)
CAP = dict(reference_radius=6371 * u.km, arc_length=166.735 * u.km)
SCALE = 2 * np.pi * 6.67430e-11 * 2670


def test_slab_height_contrast_and_constant():
    h = np.array([[-2.0], [0.5]]) * u.km
    rho = [2.67, 0, -2.67] * u.g / u.cm**3
    slab = slab_attraction(h, density_contrast=rho, gravitational_constant=constants.G)

    assert slab.shape == (2, 3)
    assert slab.units == u.m / u.s**2
    expected = SCALE * np.array([[-2000, 0, 2000], [500, 0, -500]])
    np.testing.assert_allclose(slab.magnitude, expected, rtol=2e-15)

    current = slab_attraction(2 * u.km, **LAYER)
    earlier = slab_attraction(
        2000 * u.m, density_contrast=DENSITY, gravitational_constant=iers2010.G
    )
    assert current.shape == ()
    # Half the final quoted digit of the change, in mGal.
    difference = (earlier - current).m_as(u.mGal)
    np.testing.assert_allclose(difference, -0.000671044, rtol=0, atol=5e-10)


def _volume_integral(height, radius, arc, order):
    """Integrate Newton's law in radius and polar angle after azimuth."""
    points, weights = roots_legendre(order)
    x = (points[:, None] + 1) / 2
    y = (points[None, :] + 1) / 2
    observer = radius + height
    angle = arc / radius

    def kernel(fraction, theta):
        gap = height * fraction
        source = observer - gap
        down = gap + 2 * source * np.sin(theta / 2) ** 2
        across = source * np.sin(theta)
        return down * source**2 * np.sin(theta) / np.hypot(down, across) ** 3

    # Split the unit square into triangles meeting at the observer.
    # The Jacobian cancels the corner singularity. Squaring y resolves
    # the narrow angular scale of a thin layer.
    jacobian = abs(height) * angle * x * 2 * y
    values = kernel(x, angle * x * y**2) + kernel(x * y**2, angle * x)
    return SCALE * np.sum(weights[:, None] * weights[None, :] * jacobian * values) / 4


@pytest.mark.parametrize(
    "height,radius,arc",
    [
        (2000, 6371000, 166735),
        (2000, 3389500, 166735),
        (-500, 6371000, 166735),
        (500, 1000, 10),
        (-850, 1000, 2400),
    ],
)
def test_cap_volume(height, radius, arc):
    result = spherical_cap_attraction(
        height * u.m, reference_radius=radius * u.m, arc_length=arc * u.m, **LAYER
    )
    assert result.units == u.m / u.s**2
    assert result.shape == ()

    # Check quadrature convergence at the comparison tolerance. Allow
    # for integration error and cancellation of opposite vertical forces.
    coarse = _volume_integral(height, radius, arc, 96)
    reference = _volume_integral(height, radius, arc, 128)
    np.testing.assert_allclose(coarse, reference, rtol=2e-12)
    np.testing.assert_allclose(result.magnitude, reference, rtol=2e-12)


def test_bullard_b():
    # LaFehr (1991), Table 1, https://doi.org/10.1190/1.1443138.
    # The article does not specify numerical G. Use a three-digit
    # approximation and compare to half the table spacing in mGal.
    h = [0, 100, 1000, 2000, 2100, 4100, 4200, 5000, 6300] * u.m
    expected = [0, 0.143, 1.111, 1.516, 1.518, 0.072, -0.074, -1.497, -4.768]
    layer = dict(
        density_contrast=DENSITY, gravitational_constant=6.67e-11 * constants.G.units
    )

    cap = spherical_cap_attraction(h, **CAP, **layer)
    difference = cap - slab_attraction(h, **layer)
    np.testing.assert_allclose(difference.m_as(u.mGal), expected, rtol=0, atol=0.0005)


def test_cap_broadcast_and_equivalent_units():
    h = np.array([[2.0], [-0.5]]) * u.km
    rho = [2.67, -2.67, 0] * u.g / u.cm**3
    arc = [166735, 150000, 4000] * u.m
    radius = np.array([[6371], [3390]]) * u.km
    result = spherical_cap_attraction(
        h,
        density_contrast=rho,
        reference_radius=radius,
        arc_length=arc,
        gravitational_constant=constants.G.to(u.cm**3 / (u.g * u.s**2)),
    )
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result.magnitude[:, 2], 0)
    for i, j in np.ndindex(result.shape):
        single = spherical_cap_attraction(
            h[i, 0].to(u.m),
            reference_radius=radius[i, 0].to(u.m),
            arc_length=arc[j].to(u.km),
            **LAYER,
        )
        np.testing.assert_allclose(
            result.magnitude[i, j], [1, -1, 0][j] * single.magnitude, rtol=3e-15
        )


def test_empty_sector_and_complete_shell():
    # The shell theorem gives GM/R² on the outer face and zero inside.
    h = [-500, 0, 500] * u.m
    radius = 1000 * u.m
    for arc in (0 * u.m, np.pi * radius):
        result = spherical_cap_attraction(
            h, reference_radius=radius, arc_length=arc, **LAYER
        )
        mass = 4 * np.pi * 2670 * (1500**3 - 1000**3) / 3
        outer = 6.67430e-11 * mass / 1500**2 if arc.magnitude else 0
        np.testing.assert_allclose(result.magnitude, [0, 0, outer], rtol=3e-15)


def test_full_shell_after_unit_conversion():
    # Multiplication by pi in kilometres before conversion to metres
    # rounds one spacing above the limit computed directly in metres.
    radius = 17 * u.km
    result = spherical_cap_attraction(
        -1 * u.m, reference_radius=radius, arc_length=np.pi * radius, **LAYER
    )
    assert result.magnitude == 0


def test_almost_complete_shell_from_inside():
    # The small missing cone is centred on the antipode. To leading order,
    # integrate r²/(R+r)² radially for R=0.5 m and a=1 m. The omitted
    # terms are O(delta²) relative. Rounding pi-delta dominates the error.
    delta = 1e-8
    result = spherical_cap_attraction(
        -0.5 * u.m, reference_radius=1 * u.m, arc_length=(np.pi - delta) * u.m, **LAYER
    )
    expected = -SCALE * delta**2 / 2 * (7 / 12 - np.log(1.5))
    np.testing.assert_allclose(result.magnitude, expected, rtol=1e-7)


def test_vanishing_thickness_and_arc():
    # The one-sided limits of the angular integral at the observation
    # radius differ. Here |h|/arc < 1e-17, so only round-off remains.
    height = np.array([-1e-12, 1e-12])
    result = spherical_cap_attraction(height * u.m, **CAP, **LAYER)
    slope = SCALE * (1 + np.sign(height) * np.sin(166735 / (2 * 6371000)))
    np.testing.assert_allclose(result.magnitude, height * slope, rtol=3e-15)

    # LaFehr (1991), equation (A-1), evaluated with mpmath 1.4.1 at
    # 80 decimal digits for a one-micrometre arc. Allow 20 binary64 eps.
    narrow = spherical_cap_attraction(
        2000 * u.m, reference_radius=6371 * u.km, arc_length=1 * u.um, **LAYER
    )
    np.testing.assert_allclose(narrow.m_as(u.mGal), 1.1200390554663825e-7, rtol=4.5e-15)


def test_continuation_below_the_reference_sphere():
    # Direct substitution in LaFehr (1991), equation (A-1), with
    # mpmath 1.4.1 at 80 decimal digits. The positive case is unchanged.
    result = spherical_cap_attraction(
        [-3000, -500, 0, 2000] * u.m, negative_height="continuation", **CAP, **LAYER
    )
    expected = [-343.4858273772625, -56.80533247663892, 0, 225.45450397055362]
    np.testing.assert_allclose(result.m_as(u.mGal), expected, rtol=4.5e-15)

    # The continued expression tends to a signed shell term at zero arc.
    limit = spherical_cap_attraction(
        -500 * u.m,
        reference_radius=1000 * u.m,
        arc_length=0 * u.m,
        negative_height="continuation",
        **LAYER,
    )
    expected = 6.67430e-11 * 4 * np.pi * 2670 * (500**3 - 1000**3) / (3 * 500**2)
    np.testing.assert_allclose(limit.magnitude, expected, rtol=2e-15)


@pytest.mark.parametrize(
    "changes",
    [
        {"density_contrast": 2 * u.kg},
        {"density_contrast": np.nan * DENSITY},
        {"gravitational_constant": 0 * constants.G},
        {"gravitational_constant": [1, 2] * constants.G},
        {"gravitational_constant": 1 * u.m**3 / u.s**2},
        {"height": np.inf * u.m},
        {"height": [] * u.m},
        {"height": u.Quantity(np.ma.array([1, 2], mask=[0, 1]), u.m)},
    ],
)
def test_invalid_layer(changes):
    inputs = dict(height=2 * u.km, **LAYER) | changes
    with pytest.raises(ValueError):
        slab_attraction(**inputs)
    with pytest.raises(ValueError):
        spherical_cap_attraction(**inputs, **CAP)


@pytest.mark.parametrize(
    "changes",
    [
        {"height": -6371 * u.km},
        {"reference_radius": -1 * u.m},
        {"reference_radius": np.nan * u.m},
        {"arc_length": 1 * u.deg},
        {"arc_length": -1 * u.km},
        {"arc_length": 20016 * u.km},
        {"arc_length": [1, 2, 3] * u.km, "height": [0, 1] * u.m},
        {"negative_height": "outer"},
    ],
)
def test_invalid_sector(changes):
    inputs = dict(height=2 * u.km, **LAYER, **CAP) | changes
    with pytest.raises(ValueError):
        spherical_cap_attraction(**inputs)


def test_missing_parameters_and_units():
    with pytest.raises(TypeError, match="gravitational_constant"):
        slab_attraction(2 * u.m, density_contrast=DENSITY)
    with pytest.raises(TypeError, match="arc_length"):
        spherical_cap_attraction(2 * u.m, reference_radius=6371 * u.km, **LAYER)
    with pytest.raises(TypeError, match="registry"):
        spherical_cap_attraction(2, **CAP, **LAYER)


@pytest.mark.parametrize("height, density", [(1e300, 1e100), (1e-180, 1e-180)])
def test_overflow_and_underflow_are_reported(height, density):
    with pytest.raises(FloatingPointError):
        slab_attraction(
            height * u.m,
            density_contrast=density * u.kg / u.m**3,
            gravitational_constant=constants.G,
        )
    with pytest.raises(FloatingPointError):
        spherical_cap_attraction(
            height * u.m,
            density_contrast=density * u.kg / u.m**3,
            gravitational_constant=constants.G,
            **CAP,
        )
