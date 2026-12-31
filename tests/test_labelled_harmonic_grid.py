"""Label and dispatch checks with independent Cartesian potential controls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.fields import FieldGrid
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import evaluate_harmonics
from thegeodesy.numerics import Harmonics

E = Ellipsoid("sphere", "Earth", 2 * u.m, 0)
KW = dict(gm=4 * u.m**3 / u.s**2, reference_radius=2 * u.m)
MODEL = Harmonics([1, 0, 0.1], [0, 0, -0.2])
ALL = ("potential", "vector", "radial_second")


def _check(result):
    phi, lam = result.latitude.m_as(u.rad), result.longitude.m_as(u.rad)
    r = result.radius.m_as(u.m)
    cos = np.where(abs(phi) == np.pi / 2, 0, np.cos(phi))
    xyz = r[..., None] * np.stack(
        (cos * np.cos(lam), cos * np.sin(lam), np.sin(phi)), axis=-1
    )
    a = 8 * np.sqrt(3) * np.array([0.1, -0.2, 0])
    dip = xyz @ a
    expected = 4 / r + dip / r**3
    grad = (
        -4 * xyz / r[..., None] ** 3
        + a / r[..., None] ** 3
        - 3 * dip[..., None] * xyz / r[..., None] ** 5
    )
    assert_allclose(result.field.potential.magnitude, expected, rtol=5e-15, atol=2e-15)
    assert_allclose(result.cartesian.magnitude, grad, rtol=8e-15, atol=3e-15)
    assert_allclose(
        result.field.magnitude.magnitude,
        np.linalg.norm(grad, axis=-1),
        rtol=8e-15,
        atol=3e-15,
    )
    if hasattr(result.field, "radial_second"):
        assert_allclose(
            result.field.radial_second.magnitude,
            8 / r**3 + 6 * dip / r**5,
            rtol=8e-15,
            atol=3e-15,
        )


def test_reversed_strided_axes_labels_and_seam(monkeypatch):
    import thegeodesy.gravity._sampling as sampling

    original = sampling.evaluate_harmonic_rings
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(args[2].magnitude.copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(sampling, "evaluate_harmonic_rings", wrapped)
    phi = np.linspace(-90, 90, 9)[::-2]
    lon = np.linspace(-179.875, 180.125, 9)[::-2]
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 1] = True
    support = FieldGrid(
        phi * u.deg,
        lon * u.deg,
        np.arange(5) * u.cm,
        E,
        "F",
        row_labels=("N", "midN", "eq", "midS", "S"),
        column_labels=("e", "d", "c", "b", "a"),
        mask=mask,
    )
    result = evaluate_harmonics(MODEL, support, **KW, quantities=ALL, block_size=2)
    assert result.used_rings and len(calls) == 1
    assert result.support is support
    assert result.support.frame == "F"
    assert result.support.latitude.units == u.deg
    assert result.support.height.units == u.cm
    assert result.support.row_labels == ("N", "midN", "eq", "midS", "S")
    assert result.support.column_labels == ("e", "d", "c", "b", "a")
    assert_array_equal(result.mask, mask)
    assert_allclose(
        result.geodetic_latitude.magnitude[:, 0], np.deg2rad(phi), rtol=0, atol=1e-15
    )
    assert_allclose(result.longitude.magnitude[0], np.deg2rad(lon), rtol=0, atol=1e-15)
    assert_array_equal(
        result.field.potential.magnitude[:, 0], result.field.potential.magnitude[:, -1]
    )
    _check(result)


def test_one_spacing_height_difference_and_irregular_crop(monkeypatch):
    import thegeodesy.gravity._sampling as sampling

    def fail(*args, **kwargs):
        raise AssertionError("Not a constant aligned ring")

    monkeypatch.setattr(sampling, "evaluate_harmonic_rings", fail)
    # Exactly one representable radius spacing at r=2m.
    height = np.array([[0.0, np.spacing(2.0), 0.0]])
    support = FieldGrid([0] * u.deg, [0, 120, 240] * u.deg, height * u.m, E, "F")
    result = evaluate_harmonics(MODEL, support, **KW, quantities=ALL, block_size=1)
    assert not result.used_rings
    assert result.radius.magnitude[0, 1] == np.nextafter(2.0, np.inf)
    assert result.radius.magnitude[0, 0] == 2
    _check(result)
    # One-row unaligned crop, explicit count does not round coordinates.
    support = FieldGrid([10] * u.deg, [0.1, 30.2, 60.1] * u.deg, 0 * u.m, E, "F")
    result = evaluate_harmonics(MODEL, support, **KW, sample_count=12)
    assert not result.used_rings
    _check(result)


def test_irregular_noncontiguous_grid_and_selected_quantities():
    a = np.arange(24.0).reshape(4, 6)[::2, ::2]
    support = FieldGrid(
        a * u.deg,
        (a.T.copy().T * 3) * u.deg,
        np.flip(a, axis=1) * u.cm,
        E,
        "F",
        row_labels=("upper", "lower"),
        column_labels=("a", "b", "c"),
    )
    result = evaluate_harmonics(MODEL, support, **KW, quantities=ALL, block_size=2)
    assert not result.used_rings
    assert result.radius.shape == (2, 3)
    _check(result)
    selected = evaluate_harmonics(MODEL, support, **KW, quantities=("radial_second",))
    assert selected.field.potential is None
    assert_allclose(
        selected.field.radial_second.magnitude, result.field.radial_second.magnitude
    )
    with pytest.raises(ValueError, match="Vector"):
        _ = selected.normal_components
    with pytest.raises(ValueError, match="mask"):
        FieldGrid([1] * u.deg, [2] * u.deg, 0 * u.m, E, "F", mask=[True, False])
    with pytest.raises(ValueError, match="labels"):
        FieldGrid([1, 2] * u.deg, [2] * u.deg, 0 * u.m, E, "F", row_labels=("a", "a"))
    with pytest.raises(ValueError, match="already"):
        evaluate_harmonics(MODEL, support, 0 * u.rad, **KW)


def test_regular_grid_default_and_direct_array_compatibility():
    support = FieldGrid([10, 20] * u.deg, [0, 90, 180, 270] * u.deg, 0 * u.m, E, "F")
    result = evaluate_harmonics(MODEL, support, **KW)
    assert result.used_rings
    assert len(result.field) == 4
    direct = evaluate_harmonics(
        MODEL, result.latitude, result.longitude, result.radius, **KW
    )
    assert_allclose(
        result.field.potential.magnitude, direct.field.potential.magnitude, rtol=5e-15
    )
    _check(result)


@pytest.mark.parametrize("direction", [1, -1])
def test_almost_regular_crop_keeps_actual_longitudes(direction):
    # A phase shift well above roundoff can still be within the Fourier
    # sampler's 1e-12 rad alignment tolerance. At the equator the sine
    # dipole is exactly sqrt(3) sin(lon) times GM/r for a = r.
    lon = np.array([0.0, np.pi + 8e-13])[::direction]
    support = FieldGrid([0] * u.rad, lon * u.rad, 0 * u.m, E, "F")
    model = Harmonics([0, 0, 0], [0, 0, 1])
    result = evaluate_harmonics(model, support, sample_count=2, **KW)
    assert not result.used_rings
    assert_allclose(
        result.field.potential.magnitude[0],
        2 * np.sqrt(3) * np.sin(lon),
        rtol=0,
        atol=3e-15,
    )


def test_variable_height_geometry_is_blocked(monkeypatch):
    import thegeodesy.geometry as geometry

    original = geometry.geodetic_to_geocentric
    sizes = []

    def collect(latitude, longitude, height, **kwargs):
        sizes.append(height.size)
        return original(latitude, longitude, height, **kwargs)

    monkeypatch.setattr(geometry, "geodetic_to_geocentric", collect)
    height = np.arange(15.0).reshape(3, 5) * u.cm
    support = FieldGrid([30, 45, 60] * u.deg, np.arange(5) * 72 * u.deg, height, E, "F")
    result = evaluate_harmonics(MODEL, support, block_size=4, **KW)
    assert not result.used_rings
    assert sum(sizes) == 15 and max(sizes) <= 4
    assert_allclose(result.radius.magnitude, 2 + height.m_as(u.m), rtol=1e-15)
    _check(result)


@pytest.mark.parametrize("pole, unit", [(100, u.grad), (5400, u.arcmin)])
def test_grid_poles_in_original_units(pole, unit):
    # Converting the exact quarter turn to radians can overshoot by one ulp.
    grid = FieldGrid([pole, -pole] * unit, [0, 180] * u.deg, 0 * u.m, E, "F")
    for selection in (ALL, ("potential",)):
        result = evaluate_harmonics(MODEL, grid, **KW, quantities=selection)
        assert result.used_rings == (selection == ALL)
        assert_array_equal(result.latitude.magnitude[:, 0], [np.pi / 2, -np.pi / 2])
        assert_array_equal(result.field.potential.magnitude, np.full((2, 2), 2.0))

    with pytest.raises(ValueError, match="Latitude"):
        FieldGrid(
            [np.nextafter(float(pole), np.inf)] * unit, [0] * u.deg, 0 * u.m, E, "F"
        )


def test_grid_requires_ordered_labels_and_known_exclusions():
    args = ([0, 1] * u.deg, [0] * u.deg, 0 * u.m, E, "F")
    with pytest.raises(TypeError, match="label"):
        FieldGrid(*args, row_labels={"a", "b"})
    with pytest.raises(ValueError, match="labels"):
        FieldGrid(*args, row_labels=np.array([np.nan, np.nan]))
    with pytest.raises(ValueError, match="labels"):
        FieldGrid(*args, row_labels=("valid", None))
    with pytest.raises(ValueError, match="mask"):
        FieldGrid(*args, mask=[np.ma.array([False], mask=[True]), [True]])
