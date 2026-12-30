"""Consistency of fixed linear reductions in signed source coordinates."""

from fractions import Fraction
from numbers import Integral, Real

import numpy as np
from scipy import sparse

from ._operators import ObservationOperator
from ._propagation import _ResponseOverflow, response_matrix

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
    with np.errstate(over="raise", invalid="raise"):
        return values.to(unit)


def _summation_factor(length, size):
    if length is None:
        length = size
    # NumPy counts time intervals as integers too.
    if (
        isinstance(length, bool | np.timedelta64)
        or not isinstance(length, Integral)
        or not 1 <= length <= size
    ):
        raise ValueError("Expected integer summation_length from 1 to the input size")
    return 32 * _EPS * int(length)


def _centred(values, offsets):
    """Subtract in the comparison unit before rounding large integers."""

    def exact(value):
        if isinstance(value, Integral):
            return int(value)
        return Fraction(*value.as_integer_ratio())

    residuals = np.subtract(values, offsets, dtype=float)

    # Only integers beyond the consecutive range of binary64 need a
    # fallback. An offset can be a scalar or a different value per row.
    wide = np.zeros(residuals.shape, dtype=bool)
    for operand in (values, offsets):
        if operand.dtype.kind in "iu" and operand.dtype.itemsize >= 8:
            wide |= (operand > 2**53) | (operand < -(2**53))

    if np.any(wide):
        offsets = np.broadcast_to(offsets, values.shape)
        for i in np.flatnonzero(wide):
            residuals[i] = float(exact(values[i]) - exact(offsets[i]))
    return residuals


def _observe(operator, values, unit):
    from thegeodesy.data import ObservationVector

    samples = ObservationVector(operator.ids, values)
    try:
        return operator.apply(samples).values.to(unit)
    except (OverflowError, _ResponseOverflow) as exc:
        # Neither math.fsum nor sparse products use NumPy's error handling.
        raise FloatingPointError("Nonfinite observation sum or response") from exc


def _check_responses(matrix, inputs, outputs, stages, tolerance, predicted):
    if outputs.keys() - inputs.keys():
        raise ValueError("Unexplained uncertainty source")
    absolute = abs(matrix)
    for source, response in inputs.items():
        difference = matrix @ response if predicted is None else predicted[source]
        if source in outputs:
            difference = difference - outputs[source]
        scale = absolute @ abs(response)
        for operator, effects in stages:
            if source in effects:
                scale = scale + operator @ abs(effects[source])

        # Sparse products need an explicit overflow check. Compare each
        # direction in the original source basis, including implicit zeros.
        limit = tolerance * scale
        if not np.isfinite(limit.data).all() or not np.isfinite(difference.data).all():
            raise FloatingPointError("Nonfinite response comparison")
        if np.any((abs(difference) - limit).data > 0):
            raise ValueError(f"Inconsistent signed response for {source.name}")


def verify_linear_map(
    matrix,
    inputs,
    outputs,
    *,
    centres=None,
    intermediates=(),
    summation_length=None,
    include_output=True,
    conversion_basis="original",
):
    r"""Check a fixed linear reduction of measurements and signed responses.

    Parameters
    ----------
    matrix : array_like, scipy.sparse matrix or ObservationOperator
        Finite dimensionless coefficients of shape (m, n). Columns follow
        the input order and rows follow the output order. Supply the
        observation operator itself to replay its centred means in sample
        order. The caller must align the vectors with its IDs and rows.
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
    summation_length : int, optional
        Number of terms in the longest recorded sum, from 1 to n. Defaults
        to n. The same length applies to values and signed responses.
    include_output : bool, optional
        Include the absolute output value in the nominal rounding scale
        (default True). Set to False to count only inputs and intermediates.
    conversion_basis : {'original', 'recorded'}, optional
        With centres, count an input conversion when the original unit
        (default) or the unit recorded on the supplied nominal values
        differs from the output unit. A change of display unit can leave
        the original unit intact. This choice affects only the allowance.

    Returns
    -------
    None
        A successful check leaves the measurements unchanged.

    Raises
    ------
    TypeError, ValueError
        For invalid matrices, measurements, units or rounding options,
        inconsistent source definitions, or disagreement in values or
        signed responses.
    FloatingPointError
        If the comparison overflows.

    Notes
    -----
    For exact centres :math:`c` and fixed matrix :math:`A`, check
    :math:`y=A(x-c)`. For each input response matrix :math:`S`, check
    the signed columns of :math:`AS`. For independent, standardised
    source coordinates, the covariance contribution :math:`SS^{\mathsf T}`
    propagates to :math:`(AS)(AS)^{\mathsf T}` [1]_. Reversing a column
    preserves this covariance but can change the cross-covariance with
    another measurement. For unresolved directions, :math:`S` contains
    unscaled derivatives. Propagating these assigns no variance.
    An omitted output response represents zero. New output sources are
    invalid. A rounding allowance can admit a small residual at zero.
    Check unresolved source status separately if it must match exactly.

    Without explicit centres, an observation operator evaluates values
    and responses in the supplied input unit before conversion. With
    centres, convert the inputs to the output unit before subtraction
    and row evaluation. When a reading or centre retains an integer
    magnitude beyond the consecutive range of binary64, round the
    centred difference after subtraction.

    Use the matrix of coefficients for the componentwise summation
    scale [2]_. For a sum of length :math:`p`, the nominal allowance
    before conversion terms is

    .. math::

        32 p \epsilon \left(|A|\,|x-c|+d|y|+\sum_i |B_i|\,|z_i|\right),

    where :math:`\epsilon` is binary64 machine epsilon, :math:`d` is
    one if the output is included and zero otherwise, and each
    :math:`B_i` maps an intermediate :math:`z_i` to the outputs.
    The working factor 32 allows for different orders of products and
    sums in the original reduction and its replay. With centring, allow another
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

    Check a single term selected from two synthetic measurements using
    the input magnitude alone.

    >>> verify_linear_map([[0, 1]], x, x[1:], summation_length=1, include_output=False)

    Doubling a reading doubles its sensitivity to an unresolved error.
    The standard uncertainty remains unknown.

    >>> reading = Quantity([1] * u.mm, name="drift")
    >>> doubled = 2 * reading
    >>> verify_linear_map([[2]], reading, doubled)
    >>> doubled.uncertainty.missing
    ('drift',)
    """
    from thegeodesy.metrology import Quantity, u
    from thegeodesy.metrology._quantity import _check_sources

    if not isinstance(outputs, Quantity):
        raise TypeError("Expected output measurements")
    unit = outputs.nominal.units
    outputs = _vector(outputs, unit)
    recorded = inputs
    inputs = _vector(inputs, unit)
    readings = inputs.nominal.magnitude
    x = np.asarray(readings, dtype=float)
    y = np.asarray(outputs.nominal.magnitude, dtype=float)
    observation = None
    if isinstance(matrix, ObservationOperator):
        observation = matrix
        matrix = observation.matrix
    matrix = _matrix(matrix, y.size, x.size)
    absolute = abs(matrix)

    tolerance = _summation_factor(summation_length, x.size)
    if not isinstance(include_output, bool | np.bool_):
        raise TypeError("Expected a Boolean include_output")
    if not isinstance(conversion_basis, str) or conversion_basis not in (
        "original",
        "recorded",
    ):
        raise ValueError("Expected 'original' or 'recorded' for conversion_basis")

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
            input_unit = (
                recorded.nominal.units
                if conversion_basis == "recorded"
                else inputs.original_unit
            )
            if input_unit != unit:
                conversion = 4 * _EPS * (absolute @ abs(x))
            if offset.original_unit != unit:
                conversion += 4 * _EPS * (absolute @ abs(np.broadcast_to(c, x.shape)))
            offsets = centres.magnitude if centres.units == unit else c
            x = _centred(readings, offsets)

        scale = absolute @ abs(x)
        if include_output:
            scale += abs(y)
        stages = []
        for operator, values in intermediates:
            values = _vector(values, unit)
            z = np.asarray(values.nominal.magnitude, dtype=float)
            weight = abs(_matrix(operator, y.size, z.size))
            scale += weight @ abs(z)
            stages.append((weight, values))

        if observation is None:
            predicted = matrix @ x
            responses = None
        else:
            values = recorded if centres is None else inputs.with_nominal(x * unit)
            result = _observe(observation, values, unit)
            predicted = result.nominal.magnitude
            responses = result.responses

        error = abs(predicted - y)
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
            responses,
        )
