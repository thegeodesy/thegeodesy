"""Blockwise wet areas and weighted sums of ordered spherical samples."""

from numbers import Integral
from typing import NamedTuple

import numpy as np

from ._transforms import _strips


class CellIntegral(NamedTuple):
    """A complex integral and its wet support.

    Attributes
    ----------
    total : complex
        Sum in the units of the samples times the units of the weights.
    wet_area : float
        Unmasked wet fraction of the entire sphere, independent of weights.
    removed_mean : complex or None
        Wet mean subtracted from the samples in their original units, or
        None if no mean was removed.
    """

    total: complex
    wet_area: float
    removed_mean: complex | None


def _array(name, data, shape, kinds):
    if (
        not isinstance(data, np.ndarray)
        or np.ma.isMaskedArray(data)
        or hasattr(data, "units")
        or hasattr(data, "unit")
        or data.dtype.kind not in kinds
    ):
        expected = {"b": "boolean", "fiu": "real", "fiuc": "real or complex"}
        raise TypeError(f"Supply {name} as a plain {expected[kinds]} NumPy array")
    if data.shape != shape:
        raise ValueError(f"Expected {name} with shape {shape}")
    return np.asarray(data)


def _distinct(name, data, repeated):
    if not repeated:
        return data
    first, last = data[:, 0], data[:, -1]
    # Compare components separately: complex equal_nan would equate
    # different finite parts when the other component is missing.
    if not (
        np.array_equal(first.real, last.real, equal_nan=True)
        and np.array_equal(first.imag, last.imag, equal_nan=True)
    ):
        raise ValueError(f"Repeated longitude columns disagree in {name}")
    return data[:, :-1]


def _wet_blocks(cells, values, wet_fraction, mask, weights, block_size):
    repeated = cells.seam == "repeated"
    for rows in _strips(cells.latitude_bounds, block_size):
        fraction = _distinct("wet_fraction", wet_fraction[rows], repeated)
        excluded = _distinct("mask", mask[rows], repeated)
        samples = _distinct("values", values[rows], repeated)
        factors = (
            None if weights is None else _distinct("weights", weights[rows], repeated)
        )

        if not np.all((fraction >= 0) & (fraction <= 1)):
            raise ValueError("Every wet_fraction must be finite and in [0, 1]")
        active = (fraction > 0) & ~excluded
        if not np.any(active):
            continue
        area = cells.area_fractions(rows)[active] * fraction[active].astype(
            float, copy=False
        )
        if np.any(area == 0):
            raise FloatingPointError("Positive wet area underflows float64")
        signal = samples[active].astype(complex, copy=False)
        if not np.isfinite(signal).all():
            raise ValueError("Supply finite values for every unmasked wet cell")
        if factors is not None:
            factors = factors[active].astype(complex, copy=False)
            if not np.isfinite(factors).all():
                raise ValueError("Supply finite weights for every unmasked wet cell")
        yield area, signal, factors


def _weighted_product(measure, signal, factors):
    # Each Cartesian term has its own exponent. A common scale selected
    # by the larger component can erase the smaller one before multiplication.
    area, exponent = np.frexp(measure)

    def term(sample, weight):
        x, i = np.frexp(sample)
        y, j = np.frexp(weight)
        return np.ldexp(area * x * y, exponent + i + j)

    product = np.empty_like(signal)
    product.real = term(signal.real, factors.real) - term(signal.imag, factors.imag)
    product.imag = term(signal.real, factors.imag) + term(signal.imag, factors.real)
    return product


def _wet_mean(blocks):
    rescale = False
    area = 0.0
    total = 0j
    constant = True
    first = None
    for measure, signal, _ in blocks():
        if first is None:
            first = signal[0]
        if constant:
            constant = np.all(signal == first)
        area += measure.sum()
        if not rescale:
            try:
                with np.errstate(under="raise"):
                    moment = measure * signal
            except FloatingPointError:
                # Retry only underflow. Other arithmetic errors must propagate.
                with np.errstate(under="ignore"):
                    moment = measure * signal
                rescale = True
            total += moment.sum()

    if not area:
        raise ValueError("Removing a mean requires a positive wet area")
    # Preserve exact closure for a constant even with non-binary fractions.
    if constant:
        return complex(first)
    if rescale:
        # Normalise before forming a moment too small for binary64.
        return complex(sum(((a / area) * z).sum() for a, z, _ in blocks()))
    # Complex division may form an overflowing reciprocal of a tiny area.
    return complex(total.real / area, total.imag / area)


def integrate_cells(
    cells, values, *, wet_fraction, mask, weights=None, remove_mean=False, block_size=64
):
    r"""Sum signed real or complex samples over the wet part of a sphere.

    Parameters
    ----------
    cells : thegeodesy.geometry.SphericalCells
        Ordered spherical supports. Supply plain NumPy arrays of exactly
        `cells.shape` for all grid inputs, including any repeated meridian.
    values : numpy.ndarray
        Real or complex values, constant over each wet cell, in one unit
        and phase convention. No change of sign, phase or epoch is applied.
    wet_fraction : numpy.ndarray
        Real fraction of each cell covered, finite in [0, 1] everywhere.
        A zero fraction denotes a dry cell.
    mask : numpy.ndarray
        Boolean array. True excludes the cell from both area and sum.
        Samples and weights may be non-finite only in dry or excluded cells.
        Use this explicit mask for all inputs instead of masked arrays.
    weights : numpy.ndarray, optional
        Real or complex multipliers per cell, by default one. These exclude
        the area factor and do not enter the wet mean.
    remove_mean : bool, optional
        Subtract the area-weighted wet mean before multiplication by the
        weights. Defaults to False.
    block_size : int, optional
        Maximum number of latitude rows in a block, by default 64.

    Returns
    -------
    CellIntegral
        The weighted sum, wet area as a fraction of the full sphere and
        the removed mean, if requested. An empty wet support gives zero
        area and sum when no mean is requested.

    Raises
    ------
    TypeError, ValueError
        For invalid options, shapes, fractions or active values, mismatched
        repeated columns, or a requested mean with zero wet area.
    FloatingPointError
        If a product or accumulation overflows or a positive wet area
        rounds to zero in float64.

    Notes
    -----
    With full-sphere fractions :math:`a_i`, wet fractions :math:`f_i`,
    samples :math:`z_i` and weights :math:`w_i`, sum over unmasked wet
    cells only. The area is :math:`A=\sum_i a_i f_i`. If requested, first
    compute :math:`m=\sum_i a_i f_i z_i/A`, otherwise use zero. The result
    is :math:`\sum_i a_i f_i w_i (z_i-m)` without conjugation.

    Repeated columns must match exactly in all inputs, allowing matching
    NaNs in inactive cells. Count only the first copy. The calculation
    uses float64 and complex128 with temporary storage proportional to
    the block size times the column count. Mean removal takes two passes,
    plus one if a wet moment underflows.
    Inputs are never modified.

    Examples
    --------
    A synthetic northern signal covers half of its hemisphere. The
    difference of the two hemispheres retains a signal after closure.

    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import SphericalCells
    >>> from thegeodesy.numerics import integrate_cells
    >>> cells = SphericalCells(
    ...     [-45, 45] * u.deg, [0] * u.deg, registration="centre",
    ...     latitude_order="northward", longitude_order="eastward", seam="periodic",
    ... )
    >>> result = integrate_cells(
    ...     cells, np.array([[0j], [3j]]), wet_fraction=np.array([[1.0], [0.5]]),
    ...     mask=np.zeros(cells.shape, bool), weights=np.array([[-1], [1]]),
    ...     remove_mean=True, block_size=1,
    ... )
    >>> round(result.wet_area, 12), round(result.removed_mean.imag, 12)
    (0.75, 1.0)
    >>> round(result.total.imag, 12)
    1.0
    """
    from thegeodesy.geometry import SphericalCells

    if not isinstance(cells, SphericalCells):
        raise TypeError("Supply ordered SphericalCells")
    if not isinstance(remove_mean, bool):
        raise TypeError("remove_mean must be a bool")
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, Integral)
        or block_size < 1
    ):
        raise ValueError("Supply a positive integer block_size")

    values = _array("values", values, cells.shape, "fiuc")
    wet_fraction = _array("wet_fraction", wet_fraction, cells.shape, "fiu")
    mask = _array("mask", mask, cells.shape, "b")
    if weights is not None:
        weights = _array("weights", weights, cells.shape, "fiuc")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mean = None
        if remove_mean:
            mean = _wet_mean(
                lambda: _wet_blocks(cells, values, wet_fraction, mask, None, block_size)
            )

        area = 0.0
        total = 0j
        for measure, signal, factors in _wet_blocks(
            cells, values, wet_fraction, mask, weights, block_size
        ):
            if mean is not None:
                signal -= mean
            if factors is None:
                signal *= measure
            else:
                signal = _weighted_product(measure, signal, factors)
            area += measure.sum()
            total += signal.sum()
        return CellIntegral(complex(total), float(area), mean)
