"""Independent checks of ordered wet areas and complex cell integrals."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.geometry import SphericalCells
from thegeodesy.numerics import CellIntegral, integrate_cells

# Binary64 conversion, trigonometry, complex products, division and short
# reductions. Allow absolute error at the scale of the terms near zero.
TOL = 32 * np.finfo(float).eps


def _grid(latitude, longitude, seam="periodic", registration="centre"):
    return SphericalCells(
        latitude * u.deg,
        longitude * u.deg,
        registration=registration,
        latitude_order="northward" if latitude[1] > latitude[0] else "southward",
        longitude_order="eastward" if longitude[1] > longitude[0] else "westward",
        seam=seam,
    )


def _samples():
    return dict(
        values=np.array([[1 + 2j, -2 + 3j, np.nan], [np.inf, 4 - 2j, -1 - 2j]]),
        wet_fraction=np.array([[1, 0.5, 1], [0, 0.25, 0.75]]),
        mask=np.array([[False, False, True], [False, False, False]]),
        weights=np.array([[2, -1j, np.nan], [np.inf, 1 + 1j, -3]]),
    )


def test_partial_cells_and_complex_products():
    # Six equal sectors. The wet areas in units of 1/24 are 4, 2, 1, 3.
    # Their sums against values, weights and pairwise products are
    # 1+6i, -i and 29+40i respectively. Only the last sum uses both.
    cells = _grid([-45, 45], [-120, 0, 120])
    samples = _samples()
    before = {name: data.copy() for name, data in samples.items()}

    native = integrate_cells(cells, **samples)
    closed = integrate_cells(cells, **samples, remove_mean=True, block_size=1)
    plain = integrate_cells(cells, **(samples | {"weights": None}))

    assert isinstance(native, CellIntegral)
    for result in (native, closed, plain):
        assert_allclose(result.wet_area, 10 / 24, atol=TOL, rtol=0)
    assert native.removed_mean is None
    assert_allclose(plain.total, (1 + 6j) / 24, atol=TOL, rtol=0)
    assert_allclose(native.total, (29 + 40j) / 24, atol=3 * TOL, rtol=0)
    assert_allclose(closed.removed_mean, (1 + 6j) / 10, atol=TOL, rtol=0)
    assert_allclose(closed.total, (284 + 401j) / 240, atol=3 * TOL, rtol=0)
    for name, data in samples.items():
        assert_array_equal(data, before[name])


@pytest.mark.parametrize("mask_all", [False, True])
def test_zero_wet_area(mask_all):
    cells = _grid([-45, 45], [0, 180])
    args = dict(
        values=np.full(cells.shape, np.nan),
        wet_fraction=np.full(cells.shape, float(mask_all)),
        mask=np.full(cells.shape, mask_all),
    )

    assert integrate_cells(cells, **args) == CellIntegral(0j, 0.0, None)
    with pytest.raises(ValueError, match="wet area"):
        integrate_cells(cells, **args, remove_mean=True)


@pytest.mark.parametrize("block_size", [1, 3, 8])
@pytest.mark.parametrize(
    "reverse_rows, reverse_columns", [(0, 0), (1, 0), (0, 1), (1, 1)]
)
@pytest.mark.parametrize("repeat", [False, True])
def test_order_seam_blocks_and_constant_closure(
    block_size, reverse_rows, reverse_columns, repeat
):
    lat = np.linspace(-90, 90, 8)
    lon = np.array([-180, -120, -10, 15, 110])
    i, j = np.indices((lat.size, lon.size))
    values = (i - 2 * j) + 1j * (j - i)
    args = dict(
        values=values,
        wet_fraction=((3 * i + j) % 5) / 4,
        mask=(i + 2 * j) % 7 == 0,
        weights=(1 + 1j * j) / (1 + i),
    )
    # Use the original order and distinct meridians for all comparisons.
    original = _grid(lat, lon, registration="node")
    expected = integrate_cells(original, **args, remove_mean=True, block_size=8)
    if repeat:
        lon = np.append(lon, 180)
        args = {k: np.column_stack((a, a[:, 0])) for k, a in args.items()}

    rows = slice(None, None, -1 if reverse_rows else 1)
    cols = slice(None, None, -1 if reverse_columns else 1)
    cells = _grid(lat[rows], lon[cols], "repeated" if repeat else "periodic", "node")
    args = {name: a[rows, cols] for name, a in args.items()}
    result = integrate_cells(cells, **args, remove_mean=True, block_size=block_size)

    assert_allclose(result.wet_area, expected.wet_area, atol=TOL, rtol=0)
    assert_allclose(result.removed_mean, expected.removed_mean, atol=10 * TOL, rtol=0)
    assert_allclose(result.total, expected.total, atol=40 * TOL, rtol=0)

    constant = 2.75 - 1.25j
    args["values"] = np.full(cells.shape, constant)
    closed = integrate_cells(cells, **args, remove_mean=True, block_size=block_size)
    assert closed.removed_mean == constant
    assert closed.total == 0j


@pytest.mark.parametrize("name", ["values", "wet_fraction", "mask", "weights"])
def test_repeated_endpoint_must_match_even_in_last_block(name):
    cells = _grid([-45, 45], [-180, -60, 60, 180], "repeated")
    args = {k: np.column_stack((a, a[:, 0])) for k, a in _samples().items()}
    integrate_cells(cells, **args, block_size=1)
    args[name][-1, -1] = 1
    with pytest.raises(ValueError, match=name):
        integrate_cells(cells, **args, block_size=1)


@pytest.mark.parametrize("name", ["values", "wet_fraction", "mask", "weights"])
def test_wrong_shape_and_implicit_mask(name):
    cells = _grid([-45, 45], [-120, 0, 120])
    args = _samples()
    data = args[name]
    for invalid in (data.T, data[0], np.ma.array(data, mask=True)):
        args[name] = invalid
        with pytest.raises((ValueError, TypeError), match=name):
            integrate_cells(cells, **args)


@pytest.mark.parametrize("invalid", [-1e-16, 1.0000000000000002, np.inf, np.nan])
@pytest.mark.parametrize("masked", [False, True])
def test_bad_fraction_even_in_excluded_cells(invalid, masked):
    cells = _grid([-45, 45], [-120, 0, 120])
    args = _samples()
    args["wet_fraction"][0, 0] = invalid
    args["mask"][0, 0] = masked
    with pytest.raises(ValueError, match="wet_fraction"):
        integrate_cells(cells, **args)


@pytest.mark.parametrize("name", ["values", "weights"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, complex(1, np.nan)])
def test_invalid_active_sample(name, invalid):
    cells = _grid([-45, 45], [-120, 0, 120])
    args = _samples()
    args[name][-1, -1] = invalid
    with pytest.raises(ValueError, match=name):
        integrate_cells(cells, **args, block_size=1, remove_mean=True)


@pytest.mark.parametrize(
    "change",
    [
        dict(block_size=0),
        dict(block_size=-1),
        dict(block_size=True),
        dict(block_size=1.5),
        dict(remove_mean=1),
        dict(values=np.ones((2, 3)) * u.m),
        dict(weights=np.ones((2, 3), bool)),
        dict(wet_fraction=np.ones((2, 3), complex)),
        dict(mask=np.zeros((2, 3), int)),
        dict(mask=None),
    ],
)
def test_invalid_options(change):
    cells = _grid([-45, 45], [-120, 0, 120])
    with pytest.raises((TypeError, ValueError)):
        integrate_cells(cells, **(_samples() | change))


def test_area_storage_is_limited_to_requested_rows(monkeypatch):
    cells = _grid(np.arange(-89.5, 90), np.arange(360))
    area_fractions = SphericalCells.area_fractions
    heights = []

    def record(self, rows=slice(None)):
        area = area_fractions(self, rows)
        heights.append(area.shape[0])
        return area

    monkeypatch.setattr(SphericalCells, "area_fractions", record)
    result = integrate_cells(
        cells,
        np.ones(cells.shape, np.complex64),
        wet_fraction=np.ones(cells.shape, np.float32),
        mask=np.zeros(cells.shape, bool),
        block_size=7,
    )

    assert heights == [7] * 25 + [5]
    assert_allclose(result.wet_area, 1, atol=TOL, rtol=0)
    assert_allclose(result.total, 1, atol=TOL, rtol=0)


def test_relocate_seam_with_data_and_recover_unweighted_closure():
    lat = [-45, 45]
    cells = _grid(lat, [-120, 0, 120])
    args = _samples()
    moved = _grid(lat, [0, 120, 240, 360], "repeated")
    shifted = {name: a[:, [1, 2, 0, 1]] for name, a in args.items()}
    native = integrate_cells(cells, **args)
    result = integrate_cells(moved, **shifted, block_size=1)
    assert_allclose(result.total, native.total, atol=3 * TOL, rtol=0)
    assert_allclose(result.wet_area, native.wet_area, atol=TOL, rtol=0)

    shifted["weights"] = None
    closed = integrate_cells(moved, **shifted, remove_mean=True)
    assert_allclose(closed.total, 0, atol=3 * TOL, rtol=0)
    assert_allclose(closed.removed_mean, (1 + 6j) / 10, atol=TOL, rtol=0)


def test_repeated_masked_complex_sample_must_match_in_both_parts():
    cells = _grid([-45, 45], [-180, 0, 180], "repeated")
    args = _samples()
    args = {name: data[:, [2, 1, 2]] for name, data in args.items()}
    integrate_cells(cells, **args)
    args["values"][0, -1] = complex(np.nan, 1)
    with pytest.raises(ValueError, match="values"):
        integrate_cells(cells, **args)


def test_unrepresentable_wet_area_and_product():
    cells = _grid([-45, 45], [-120, 0, 120])
    with pytest.raises(FloatingPointError, match="wet area"):
        integrate_cells(
            cells,
            np.ones(cells.shape),
            wet_fraction=np.full(cells.shape, np.nextafter(0.0, 1.0)),
            mask=np.zeros(cells.shape, bool),
        )
    with pytest.raises(FloatingPointError, match="overflow"):
        integrate_cells(
            cells,
            np.full(cells.shape, 1e308),
            wet_fraction=np.ones(cells.shape),
            mask=np.zeros(cells.shape, bool),
            weights=np.full(cells.shape, 100.0),
        )


@pytest.mark.parametrize("block_size", [1, 2])
@pytest.mark.parametrize("close", [False, True])
@pytest.mark.parametrize(
    "f, v, w, expected",
    [
        (2.0**-600, 2.0**-480, 2.0**1000, 2.0**-80),
        (2.0**-1030, 1.0, 2.0**1020, 2.0**-10),
    ],
)
def test_tiny_wet_moments(f, v, w, expected, close, block_size):
    cells = SphericalCells(
        [-45, 45] * u.deg,
        [0] * u.deg,
        registration="centre",
        latitude_order="northward",
        longitude_order="eastward",
        seam="periodic",
    )
    # Opposite weights cancel the common mean. Each hemisphere has
    # measure f/2, so the difference contributes f*w*(3v-v)/2.
    result = integrate_cells(
        cells,
        np.array([[v], [3 * v]]),
        wet_fraction=np.full(cells.shape, f),
        mask=np.zeros(cells.shape, bool),
        weights=np.array([[-w], [w]]),
        remove_mean=close,
        block_size=block_size,
    )
    assert_allclose(result.wet_area, f, rtol=TOL, atol=0)
    assert_allclose(result.total, expected, rtol=TOL, atol=0)
    if close:
        assert_allclose(result.removed_mean, 2 * v, rtol=TOL, atol=0)
    else:
        assert result.removed_mean is None


@pytest.mark.parametrize("block_size", [1, 2])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("phase", [1, 1j])
@pytest.mark.parametrize("orientation", [1, -1, 1j, -1j])
@pytest.mark.parametrize("close", [False, True])
def test_independent_component_scales(block_size, swap, phase, orientation, close):
    cells = SphericalCells(
        [-45, 45] * u.deg,
        [0] * u.deg,
        registration="centre",
        latitude_order="northward",
        longitude_order="eastward",
        seam="periodic",
    )
    # Equal hemispheres cancel the large terms. For closure, reverse
    # both signs in the second row so the product stays unchanged and
    # the subtracted signal mean multiplies a zero sum of large factors.
    tiny = 2.0**-500
    large = np.full(cells.shape, phase * 2.0**1000)
    mixed = orientation * np.array([[tiny + 2j], [tiny - 2j]])
    if close:
        large[1] *= -1
        mixed[1] *= -1
    values, weights = (mixed, large) if swap else (large, mixed)
    result = integrate_cells(
        cells,
        values,
        wet_fraction=np.full(cells.shape, 2.0**-600),
        mask=np.zeros(cells.shape, bool),
        weights=weights,
        remove_mean=close,
        block_size=block_size,
    )
    expected = phase * orientation * 2.0**-100
    assert_allclose(result.total.real, expected.real, rtol=TOL, atol=0)
    assert_allclose(result.total.imag, expected.imag, rtol=TOL, atol=0)
    if close:
        assert_allclose(
            result.removed_mean, orientation * 2j if swap else 0j, rtol=TOL, atol=0
        )


@pytest.mark.parametrize("sign", [-1, 1])
def test_mixed_scales_in_both_factors(sign):
    cells = _grid([-45, 45], [0, 180])
    # Only one quarter of the sphere contributes. The cross products
    # include both an overflowing and a tiny area-scaled square.
    high, low = 2.0**800, 2.0**-500
    result = integrate_cells(
        cells,
        np.array([[complex(high, sign * low), np.nan], [np.nan, 0]]),
        wet_fraction=np.array([[2.0**-600, 0], [1, 2.0**-600]]),
        mask=np.array([[False, False], [True, False]]),
        weights=np.array([[complex(low, -sign * high), np.nan], [np.nan, high]]),
        block_size=1,
    )
    assert_allclose(result.total.real, 2.0**-301, rtol=TOL, atol=0)
    assert_allclose(result.total.imag, -sign * 2.0**998, rtol=TOL, atol=0)
    assert_allclose(result.wet_area, 2.0**-601, rtol=TOL, atol=0)
