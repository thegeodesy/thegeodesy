"""Independent control points, dated frame changes and offline failure modes."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch, operations
from thegeodesy.referencing.heights import Height, VerticalReference
from thegeodesy.referencing.operations import transform

T = Epoch.from_iso("2020-01-01T00:00:00", scale="utc")


def test_published_utm_and_inverse():
    # PROJ UTM example, https://proj.org/en/stable/operations/projections/utm.html
    p = transform(12 * u.deg, 56 * u.deg, source=4326, target=32632, epoch=T)
    assert_allclose(
        [p.x.nominal.m_as(u.m), p.y.nominal.m_as(u.m)],
        [687071.44, 6210141.33],
        atol=0.005,
        rtol=0,
    )
    assert "utm" in p.operation.pipeline
    assert p.operation.version
    assert p.epoch is T and p.z is None
    back = transform(p.x, p.y, source=32632, target=4326, epoch=T)
    assert_allclose(
        [back.x.nominal.m_as(u.deg), back.y.nominal.m_as(u.deg)],
        [12, 56],
        atol=1e-12,
        rtol=0,
    )


def test_central_meridian_derivative_and_covariance():
    # Central scale times radii of curvature at the equator.
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    shift = Quantity(0 * u.rad, uncertainty=1.0e-7)
    p = transform(shift - 105 * u.deg, shift, source=4326, target=32613, epoch=T)
    expected = np.array([a, b * b / a]) * 0.9996e-7
    assert_allclose(
        [p.x.uncertainty.std.m_as(u.m), p.y.uncertainty.std.m_as(u.m)],
        expected,
        rtol=1e-8,
    )
    assert_allclose(p.x.covariance(p.y).m_as(u.m**2), np.prod(expected), rtol=1e-8)


@pytest.mark.parametrize("year", [2010, 2020])
def test_dated_frame_change(year):
    # Invert EPSG operation 7790 (EPSG database v12.029). Translation
    # rates are mm/yr and the scale rate is ppb/yr from 2010.0.
    epoch = Epoch.from_iso(f"{year}-01-01T00:00:00", scale="utc")
    dt = year - 2010
    translation = np.array([-1.6, -1.9, -2.4 + 0.1 * dt]) * 1e-3
    expected = (np.array([6378137.0, 0.0, 0.0]) - translation) / (
        1 + (0.02 - 0.03 * dt) * 1e-9
    )

    p = transform(
        6378137 * u.m, 0 * u.m, z=0 * u.m, source=7789, target=5332, epoch=epoch
    )

    assert p.operation.decimal_year == year
    assert "helmert" in p.operation.pipeline
    assert_allclose(
        [q.nominal.m_as(u.m) for q in (p.x, p.y, p.z)], expected, rtol=0, atol=3e-9
    )


def test_height_direction_and_known_radius():
    ref = VerticalReference("ellipsoidal", "EPSG:4979", "tide-free")
    h = Height(Quantity(300 * u.cm, uncertainty=1), ref)
    p = transform(0 * u.deg, 0 * u.deg, z=h, source=4979, target=4978, epoch=T)
    assert float(p.x.nominal.m_as(u.m)) == 6378140
    assert_allclose(p.x.uncertainty.std.m_as(u.cm), 1, rtol=1e-8)
    back = transform(p.x, p.y, z=p.z, source=4978, target=4979, epoch=T, tide=p.tide)
    assert back.z.reference == ref
    assert_allclose(back.z.values.nominal.m_as(u.m), 3, atol=2.0e-9, rtol=0)


@pytest.mark.parametrize(
    "z",
    [
        2 * u.m,
        Height(2 * u.m, VerticalReference("orthometric", "EPSG:4979", None)),
        Height(2 * u.m, VerticalReference("ellipsoidal", "EPSG:7912", None)),
    ],
)
def test_reject_relabelled_height(z):
    with pytest.raises(ValueError, match=r"ellipsoidal"):
        transform(0 * u.deg, 0 * u.deg, z=z, source=4979, target=4978, epoch=T)


def test_area_dimension_and_units():
    with pytest.raises(ValueError, match=r"area|unavailable"):
        transform(12 * u.deg, 56 * u.deg, source=4326, target=32613, epoch=T)
    with pytest.raises(ValueError, match=r"dimensions"):
        transform(12 * u.deg, 56 * u.deg, source=4326, target=4979, epoch=T)
    with pytest.raises(ValueError, match=r"degree|angle"):
        transform(12 * u.dimensionless, 56 * u.deg, source=4326, target=32632, epoch=T)
    with pytest.raises(ValueError, match=r"metres"):
        transform(12 * u.deg, 56 * u.deg, source=4326, target=2263, epoch=T)
    with pytest.raises(ValueError, match=r"unavailable"):
        transform(
            12 * u.deg,
            56 * u.deg,
            source=4326,
            target=32632,
            epoch=T,
            operation="wrong",
        )


def test_offline_no_substitution(monkeypatch):
    def apply():
        return transform(-105 * u.deg, 40 * u.deg, source=4267, target=4326, epoch=T)

    missing = SimpleNamespace(short_name="missing.tif", available=False)
    fallback = SimpleNamespace(area_of_use=None)
    group = SimpleNamespace(
        best_available=False,
        unavailable_operations=[SimpleNamespace(grids=[missing])],
        transformers=[fallback],
    )
    monkeypatch.setattr(operations, "TransformerGroup", lambda *args, **kwargs: group)
    with pytest.raises(ValueError, match=r"missing\.tif"):
        apply()
    group.best_available = True
    fallback.description = "one"
    group.transformers.append(SimpleNamespace(area_of_use=None, description="two"))
    with pytest.raises(ValueError, match=r"one.*two"):
        apply()
    monkeypatch.setattr(operations.network, "is_network_enabled", lambda: True)
    with pytest.raises(ValueError, match=r"network"):
        apply()


def test_unwrapped_projected_coordinates_are_required():
    with pytest.raises(ValueError, match="invertible"):
        transform(40075016 * u.m, 0 * u.m, source=3857, target=4326, epoch=T)


def test_near_centre_and_just_outside_area():
    with pytest.raises(ValueError, match="regular"):
        transform(1 * u.m, 0 * u.m, z=0 * u.m, source=4978, target=4979, epoch=T)
    with pytest.raises(ValueError, match=r"area|unavailable"):
        transform(12.00000001 * u.deg, 42 * u.deg, source=4326, target=32632, epoch=T)


@pytest.mark.parametrize("target", [4326, 32632])
def test_null_frame_change_even_inside_a_projection(target):
    with pytest.raises(ValueError, match="relabelling"):
        transform(9 * u.deg, 55 * u.deg, source=4258, target=target, epoch=T)
