"""Physical signals from supplied station harmonics."""

import math
from collections.abc import Sequence

import numpy as np

from thegeodesy import u


def _labels(names):
    if isinstance(names, str) or not isinstance(names, Sequence):
        raise TypeError("Supply a sequence of wave names")
    labels = tuple(names)
    if not labels or any(
        not isinstance(name, str) or not name or name != name.strip() for name in labels
    ):
        raise ValueError("Supply non-empty wave names without surrounding spaces")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate wave name")
    return labels


def _numeric(array):
    if type(array) is not np.ndarray or array.dtype.kind not in "iufc":
        raise TypeError("Supply plain, unmasked numerical NumPy arrays")


def synthesise_constituents(
    coefficients, phasors, *, waves, phasor_waves, block_size=4096
):
    r"""Predict a signed physical signal from named station harmonics.

    For Greenwich phase lag L and amplitude A, supply c = A exp(-iL)
    and z = f exp(i(G + u)), with Greenwich argument G, nodal phase u
    and amplitude factor f. Angles in these exponentials are in radians.
    The result is the sum of Re(z c) over waves. A positive imaginary
    coefficient contributes a negative sine. The caller supplies all
    astronomical and time-scale information through the phasors.

    Parameters
    ----------
    coefficients : pint.Quantity of shape (m,)
        Real or complex coefficients in a common linear unit from
        thegeodesy.u. Supply explicit zeros for known zero amplitudes.
        Omit unavailable waves from both inputs.
    phasors : ndarray of shape (..., m)
        Finite real or complex dimensionless values without units.
        Leading axes index epochs in any order.
    waves, phasor_waves : sequence of str
        Unique, case-sensitive names in coefficient and phasor order
        respectively. Both must contain the same non-empty set.
    block_size : int, optional
        Positive maximum number of epochs processed together.

    Returns
    -------
    pint.Quantity
        Real signal in the coefficient unit, with the leading shape of
        phasors. A single vector gives a scalar. The sign follows the
        coefficients, e.g. downward positive for downward gravity.
        Negate that signal once to remove it from observations.

    Notes
    -----
    Inputs are evaluated in double precision. Products and partial sums
    must fit in that range. Real and imaginary products are accumulated
    together with math.fsum. For normal-range double inputs allow an
    absolute rounding error of 8 times machine epsilon times the sum of
    absolute real products (including imaginary times imaginary), even
    when the signal crosses zero. This assumes normal or
    exactly zero products and excludes input conversion and phase errors.
    Floating-point underflow and overflow raise exceptions.

    Examples
    --------
    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import synthesise_constituents
    >>> c = np.array([2, 3j]) * u.mm
    >>> z = np.array([[1j, 1], [-1j, 1]])
    >>> signal = synthesise_constituents(
    ...     c, z, waves=["O1", "M2"], phasor_waves=["M2", "O1"]
    ... )
    >>> signal.magnitude
    array([-1.,  5.])
    """
    if not isinstance(coefficients, u.Quantity):
        raise TypeError("Supply coefficients in the shared unit registry")
    if coefficients._get_non_multiplicative_units():
        raise ValueError("Supply coefficients in a linear unit")
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, (int, np.integer))
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer")
    size = int(block_size)
    names = _labels(waves)
    columns = _labels(phasor_waves)
    if set(names) != set(columns):
        raise ValueError("Coefficient and phasor wave names must match")
    m = len(names)
    values = coefficients.magnitude
    _numeric(values)
    _numeric(phasors)
    if values.shape != (m,) or phasors.shape[-1:] != (m,):
        raise ValueError("Expected one coefficient and one phasor column per wave")
    indices = {name: i for i, name in enumerate(names)}
    result = np.empty(phasors.shape[:-1], dtype=float)
    with np.errstate(under="raise", over="raise", invalid="raise"):
        c = values[[indices[name] for name in columns]].astype(complex)
        if not np.isfinite(c).all():
            raise ValueError("Coefficients must be finite")
        for start in range(0, result.size, size):
            stop = min(start + size, result.size)
            # Slice before reshaping to bound copies for strided inputs.
            z = (
                phasors.flat[start * m : stop * m]
                .reshape(-1, m)
                .astype(complex, copy=False)
            )
            if not np.isfinite(z).all():
                raise ValueError("Phasors must be finite")
            terms = np.concatenate((z.real * c.real, -z.imag * c.imag), axis=1)
            result.flat[start:stop] = [math.fsum(row) for row in terms]
    return u.Quantity(result[()] if not result.ndim else result, coefficients.units)
