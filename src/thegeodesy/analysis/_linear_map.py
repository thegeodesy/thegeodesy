"""Consistency of fixed linear reductions in signed source coordinates."""

from numbers import Real

import numpy as np
from scipy import sparse

from ._propagation import response_matrix

_EPS = np.finfo(float).eps


def _matrix(value, rows, columns):
    if isinstance(value, list | tuple):
        # Check before coercion can discard units, masks or Boolean types.
        for row in value:
            if not isinstance(row, list | tuple | np.ndarray) or any(
                isinstance(w, bool) or not isinstance(w, Real) for w in row
            ):
                raise TypeError("Expected rows of real numerical map coefficients")
    elif not (isinstance(value, np.ndarray) or sparse.issparse(value)) or (
        value.dtype.kind not in "iuf"
    ):
        raise TypeError("Expected real numerical map coefficients")
    if sparse.issparse(value):
        # COO conversion can sum duplicates in the narrow input dtype.
        value = value.astype(float, copy=False)
    return response_matrix(value, rows, columns)


def _linear_units(nominal):
    if nominal.dtype.kind not in "iuf":
        raise TypeError("Expected real numerical magnitudes")
    if (nominal - nominal).units != nominal.units:
        raise ValueError("Use linear measurement units")


def _vector(values, unit):
    # Metrology itself imports the lower-level analysis routines.
    from thegeodesy.metrology import Quantity

    if not isinstance(values, Quantity) or values.nominal.ndim != 1:
        raise TypeError("Expected a vector of measurements")
    _linear_units(values.nominal)
    return values.to(unit)


def _check_responses(matrix, inputs, outputs, stages, tolerance):
    if outputs.keys() - inputs.keys():
        raise ValueError("Unexplained uncertainty source")
    absolute = abs(matrix)
    for source, response in inputs.items():
        difference = matrix @ response
        if source in outputs:
            difference = difference - outputs[source]
        scale = absolute @ abs(response)
        for operator, effects in stages:
            if source in effects:
                scale = scale + operator @ abs(effects[source])

        # Sparse products need an explicit overflow check. Compare each
        # direction in the original source basis, including implicit zeros.
        if not np.isfinite(scale.data).all() or not np.isfinite(difference.data).all():
            raise FloatingPointError("Nonfinite response comparison")
        if np.any((abs(difference) - tolerance * scale).data > 0):
            raise ValueError(f"Inconsistent signed response for {source.name}")


def verify_linear_map(matrix, inputs, outputs, *, centres=None, intermediates=()):
    r"""Check a fixed linear reduction of measurements and signed responses.

    Parameters
    ----------
    matrix : array_like or scipy.sparse matrix of shape (m, n)
        Finite dimensionless coefficients. Columns follow the input order
        and rows follow the output order. No identifiers are inferred.
    inputs, outputs : thegeodesy.metrology.Quantity
        Ordered measurement vectors of lengths n and m in compatible
        linear units. The output unit is used for the comparison.
    centres : pint.Quantity, optional
        Exact scalar or vector of n offsets to subtract from the converted
        input values. By default no offsets are applied.
    intermediates : iterable of (matrix, Quantity), optional
        For each previously rounded intermediate vector of length k,
        supply its dimensionless map of shape (m, k) to the outputs and
        the vector in compatible units. These terms contribute only to
        the rounding allowance. Check each intermediate relation separately.

    Returns
    -------
    None
        A successful check leaves the measurements unchanged.

    Raises
    ------
    TypeError, ValueError
        For invalid matrices, measurements or units, inconsistent source
        definitions, or disagreement in values or signed responses.
    FloatingPointError
        If the comparison overflows.

    Notes
    -----
    For exact centres :math:`c` and fixed matrix :math:`A`, check
    :math:`y=A(x-c)`. The sensitivity to each source with response
    matrix :math:`S` is :math:`AS` [1]_. Check each column, including
    unresolved directions. Reversing a source preserves its covariance
    but changes its cross-covariance with another measurement. An omitted
    output response represents zero. New output sources are invalid.

    Use a componentwise summation scale [2]_. The working allowance for
    the nominal difference is

    .. math::

        32 n \epsilon \left(|A|\,|x-c|+|y|+\sum_i |B_i|\,|z_i|\right),

    where :math:`\epsilon` is binary64 machine epsilon and each
    :math:`B_i` maps an intermediate :math:`z_i` to the outputs.
    The factor 32 allows for different orders of products and sums in
    the original reduction and its replay. With centring, allow another
    :math:`4\epsilon |A|\,|v|` for each converted input or offset vector
    :math:`v`, since unit conversion rounds before subtraction. For
    responses use the same summation scale with the respective response
    matrices in place of the centred inputs and intermediates, without
    the output or conversion terms. This allowance covers floating-point
    arithmetic only.

    References
    ----------
    .. [1] JCGM (2011). Evaluation of measurement data, Supplement 2 to
       the GUM, JCGM 102:2011, section 6.2.1.3, equation (3).
       https://www.bipm.org/documents/20126/2071204/JCGM_102_2011_E.pdf#page=23
    .. [2] Higham, N. J. (1993). The Accuracy of Floating Point
       Summation. SIAM Journal on Scientific Computing 14, 783-799,
       equation (3.5). https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf#page=6

    Examples
    --------
    Check a directed difference. A shared zero cancels in the result.

    >>> from thegeodesy import u
    >>> from thegeodesy.analysis import verify_linear_map
    >>> from thegeodesy.metrology import Quantity
    >>> x = Quantity([4, 7]*u.cm, uncertainty=0.1) + Quantity(1*u.cm)
    >>> y = Quantity.stack([x[1] - x[0]]).to(u.mm)
    >>> verify_linear_map([[-1, 1]], x, y)
    >>> y.nominal.magnitude.tolist()
    [30.0]
    """
    from thegeodesy.metrology import Quantity, u
    from thegeodesy.metrology._quantity import _check_sources

    if not isinstance(outputs, Quantity):
        raise TypeError("Expected output measurements")
    unit = outputs.nominal.units
    outputs = _vector(outputs, unit)
    inputs = _vector(inputs, unit)
    x = np.asarray(inputs.nominal.magnitude, dtype=float)
    y = np.asarray(outputs.nominal.magnitude, dtype=float)
    matrix = _matrix(matrix, y.size, x.size)
    absolute = abs(matrix)
    tolerance = 32 * _EPS * x.size

    with np.errstate(over="raise", invalid="raise"):
        conversion = 0
        if centres is not None:
            if not isinstance(centres, u.Quantity):
                raise TypeError("Supply exact centres with units")
            _linear_units(centres)
            offset = Quantity.exact(centres)
            c = np.asarray(offset.to(unit).nominal.magnitude, dtype=float)
            if c.shape not in ((), x.shape):
                raise ValueError("Supply one centre or one per input")
            if inputs.original_unit != unit:
                conversion = 4 * _EPS * (absolute @ abs(x))
            if offset.original_unit != unit:
                conversion += 4 * _EPS * (absolute @ abs(np.broadcast_to(c, x.shape)))
            x = x - c

        scale = absolute @ abs(x) + abs(y)
        stages = []
        for operator, values in intermediates:
            values = _vector(values, unit)
            z = np.asarray(values.nominal.magnitude, dtype=float)
            weight = abs(_matrix(operator, y.size, z.size))
            scale += weight @ abs(z)
            stages.append((weight, values))

        error = abs(matrix @ x - y)
        limit = tolerance * scale + conversion
        if not np.isfinite(error).all() or not np.isfinite(limit).all():
            raise FloatingPointError("Nonfinite linear map comparison")
        if np.any(error > limit):
            raise ValueError("Output values disagree with the linear reduction")

        _check_sources([inputs, outputs, *(values for _, values in stages)])
        _check_responses(
            matrix,
            inputs.responses,
            outputs.responses,
            [(weight, values.responses) for weight, values in stages],
            tolerance,
        )
