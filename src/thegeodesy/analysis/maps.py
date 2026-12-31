"""Fixed linear maps of ordered measurements."""

from fractions import Fraction
from numbers import Real

import numpy as np
from scipy import sparse

from thegeodesy.data._observations import _ids
from thegeodesy.metrology import Quantity, propagate, u

from ._linear_map import _linear_units
from ._propagation import _real


def _check_plain(value):
    if np.ma.isMaskedArray(value) or hasattr(value, "unit") or hasattr(value, "units"):
        raise TypeError("Supply unmasked numerical coefficients without units")


def _check_scalar(value):
    _check_plain(value)
    # NumPy durations are also integers, even when their tick count is zero.
    if isinstance(value, bool | np.timedelta64 | np.datetime64) or not isinstance(
        value, Real
    ):
        raise TypeError("Expected real numerical map coefficients")


def _validate_matrix(matrix):
    """Inspect raw values before shape inference or sparse conversion."""
    _check_plain(matrix)
    if isinstance(matrix, list | tuple):
        for row in matrix:
            _check_plain(row)
            if not isinstance(row, list | tuple | np.ndarray):
                raise TypeError("Expected numerical rows")
            for value in row:
                _check_scalar(value)
    elif sparse.issparse(matrix):
        if len(matrix.shape) != 2 or min(matrix.shape) <= 0:
            raise ValueError("Supply a nonempty rectangular matrix")
        _check_storage(matrix)
        if matrix.format == "dok":
            for value in matrix.values():
                _check_scalar(value)
        else:
            if matrix.format == "lil":
                for row in matrix.data:
                    _check_plain(row)
                    for value in row:
                        _check_scalar(value)
            elif matrix.data.dtype.kind not in "iuf":
                raise TypeError("Expected real numerical sparse data")
    elif not isinstance(matrix, np.ndarray) or matrix.dtype.kind not in "iuf":
        raise TypeError("Expected real numerical map coefficients")


def _exact(value):
    if isinstance(value, np.integer):
        return Fraction(int(value))
    return Fraction(*value.as_integer_ratio())


def _indices(values, size, limit=None):
    """Check raw index buffers without trusting cached sparse flags."""
    _check_plain(values)
    if (
        not isinstance(values, np.ndarray)
        or values.shape != (size,)
        or values.dtype.kind not in "iu"
    ):
        raise ValueError("Expected an integer index vector of matching length")
    if limit is not None and (np.any(values < 0) or np.any(values >= limit)):
        raise ValueError("Sparse index outside matrix shape")


def _coordinate(value, limit):
    _check_plain(value)
    if (
        not isinstance(value, int | np.integer)
        or isinstance(value, bool | np.timedelta64)
        or not 0 <= value < limit
    ):
        raise ValueError("Invalid sparse coordinate")


def _check_storage(matrix):
    """Validate mutable sparse storage before calling any conversion code."""
    m, n = matrix.shape
    kind = matrix.format
    if kind == "dok":
        for key in matrix.keys():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("Expected a pair of sparse coordinates")
            _coordinate(key[0], m)
            _coordinate(key[1], n)
        return

    data = matrix.data
    _check_plain(data)
    if not isinstance(data, np.ndarray):
        raise TypeError("Expected a sparse data array")
    if kind == "lil":
        _check_plain(matrix.rows)
        if (
            not isinstance(matrix.rows, np.ndarray)
            or matrix.rows.shape != (m,)
            or data.shape != (m,)
        ):
            raise ValueError("Expected one index and data list per row")
        for columns, values in zip(matrix.rows, data, strict=True):
            _check_plain(columns)
            if len(columns) != len(values):
                raise ValueError("Inconsistent sparse row lengths")
            for j in columns:
                _coordinate(j, n)
        return
    if kind == "dia":
        if data.ndim != 2:
            raise ValueError("Expected a diagonal data table")
        _indices(matrix.offsets, len(data))
        if len(set(matrix.offsets)) != len(data):
            raise ValueError("Repeated diagonal offset")
        return
    if data.ndim != (3 if kind == "bsr" else 1):
        raise ValueError("Invalid sparse data dimensions")
    if kind == "coo":
        if hasattr(matrix, "coords") and len(matrix.coords) != 2:
            raise ValueError("Expected two coordinate vectors")
        _indices(matrix.row, len(data), m)
        _indices(matrix.col, len(data), n)
        return
    if kind == "bsr":
        r, c = data.shape[1:]
        if not r or not c or m % r or n % c:
            raise ValueError("Invalid sparse block dimensions")
        m, n = m // r, n // c
    elif kind == "csc":
        m, n = n, m
    elif kind != "csr":
        raise TypeError("Unsupported sparse format")
    pointers = matrix.indptr
    _indices(pointers, m + 1)
    _indices(matrix.indices, len(data), n)
    if (
        pointers[0] != 0
        or pointers[-1] != len(data)
        or np.any(pointers[1:] < pointers[:-1])
    ):
        raise ValueError("Invalid compressed sparse pointers")


def _sparse_entries(matrix):
    """Read validated entries without casting list or dictionary scalars."""
    if matrix.format == "lil":
        for i, columns in enumerate(matrix.rows):
            for j, value in zip(columns, matrix.data[i], strict=True):
                yield i, j, value
    elif matrix.format == "dok":
        for (i, j), value in matrix.items():
            yield i, j, value
    elif matrix.format == "coo":
        yield from zip(matrix.row, matrix.col, matrix.data, strict=True)
    elif matrix.format == "dia":
        for offset, diagonal in zip(matrix.offsets, matrix.data, strict=True):
            for j, value in enumerate(diagonal[: matrix.shape[1]]):
                i = j - int(offset)
                if 0 <= i < matrix.shape[0]:
                    yield i, j, value
    else:
        # Traverse raw segments so mixed index widths and cached flags
        # cannot affect conversion or combine duplicates prematurely.
        for i, start in enumerate(matrix.indptr[:-1]):
            for k in range(start, matrix.indptr[i + 1]):
                j = int(matrix.indices[k])
                value = matrix.data[k]
                if matrix.format == "bsr":
                    r, c = value.shape
                    for a, b in np.ndindex(value.shape):
                        yield i * r + a, j * c + b, value[a, b]
                elif matrix.format == "csc":
                    yield j, i, value
                else:
                    yield i, j, value


def _weight(value):
    if isinstance(value, float | np.floating) and not np.isfinite(value):
        raise ValueError("Expected finite map coefficients")
    return _exact(value)


def _exact_rows(matrix, columns):
    """Keep original scalars through validation and duplicate summation."""
    if not sparse.issparse(matrix):
        if np.shape(matrix)[1] != columns or not columns:
            raise ValueError("Expected one column per measurement")
        if isinstance(matrix, np.ndarray):
            matrix = np.asarray(matrix)
        for row in matrix:
            yield {j: _weight(w) for j, w in enumerate(row) if w}
        return

    _real(matrix)
    if matrix.dtype.kind not in "iuf":
        raise TypeError("Expected real numerical map coefficients")
    if matrix.shape[1] != columns or not columns:
        raise ValueError("Expected one column per measurement")
    rows = [{} for _ in range(matrix.shape[0])]
    for i, j, value in _sparse_entries(matrix):
        row = rows[i]
        row[j] = row.get(j, 0) + _weight(value)
    for row in rows:
        yield {j: w for j, w in row.items() if w}


def _output(value):
    rounded = float(value)
    if value and not rounded:
        raise FloatingPointError("Nonzero map output rounds to zero")
    return rounded


def _evaluate(weights, readings, centre, mean):
    if not len(weights):
        return 0.0
    if mean and np.all(readings == readings[0]):
        return _output(_exact(readings[0]))

    # Restore the exact gain even when it rounds to one. Adjusting an
    # individual coefficient can erase a significant product.
    origin = _exact(readings[0]) if centre is None else centre
    residual = sum(
        w * (_exact(x) - origin) for w, x in zip(weights, readings, strict=True)
    )
    return _output(residual + sum(weights) * origin)


def _response_row(columns, coefficients, response, mean):
    """Accumulate occupied source coordinates before rounding products."""
    entries = response[columns].tocoo()
    groups = {}
    for i, column in enumerate(entries.col):
        groups.setdefault(column, []).append(i)

    data = []
    for indices in groups.values():
        weights = [coefficients[i] for i in entries.row[indices]]
        # An implicit zero precludes a nonzero constant direction.
        complete = len(indices) == len(columns)
        data.append(_evaluate(weights, entries.data[indices], None, mean and complete))
    result = sparse.csr_matrix(
        (data, list(groups), [0, len(groups)]), shape=(1, response.shape[1])
    )
    result.eliminate_zeros()
    return result


def apply_linear_map(matrix, inputs, *, input_order, centre=None):
    """Apply signed rows to an ordered measurement vector.

    Parameters
    ----------
    matrix : array_like or scipy.sparse matrix
        Finite dimensionless real coefficients of shape (m, n). Duplicate
        sparse entries add exactly. Integer and floating-point weights
        retain their supplied precision through multiplication. Rows whose
        exact sum rounds to one in binary64 are normalised means.
    inputs : thegeodesy.metrology.Quantity
        Vector of n measurements in a common linear unit.
    input_order : iterable of str
        Unique nonempty IDs in both input and matrix column order.
        The caller aligns the unlabelled measurements with these IDs.
    centre : pint.Quantity, optional
        Exact scalar numerical origin in compatible linear units. Rows
        default to their first active reading as origin.

    Returns
    -------
    thegeodesy.metrology.Quantity
        The m results in row order and input units, with signed responses
        in the original source coordinates.

    Raises
    ------
    TypeError, ValueError
        For invalid order, shape, sparse storage, coefficients, units or measurements.
    OverflowError, FloatingPointError
        If a reading or response result overflows binary64 or a nonzero
        result rounds to zero.

    Notes
    -----
    A numerical origin c is restored after summing each row, giving
    A(x - c) + (A1)c. Apply physical offsets to inputs separately.
    Each signed response S transforms as AS. Normalised means preserve
    constant readings and responses exactly. Otherwise the supplied weights
    enter the sum unchanged. Rows summing to zero cancel common responses
    exactly. Binary64 outputs can lose small increments at large absolute levels.

    Examples
    --------
    Take the second reading minus the first and their mean.

    >>> from thegeodesy import u
    >>> from thegeodesy.analysis.maps import apply_linear_map
    >>> from thegeodesy.metrology import Quantity
    >>> x = Quantity.exact([8, 12] * u.mm)
    >>> y = apply_linear_map([[-1, 1], [.5, .5]], x,
    ...                      input_order=("start", "end"), centre=1*u.cm)
    >>> y.nominal.magnitude.tolist()
    [4.0, 10.0]
    """
    if not isinstance(inputs, Quantity) or inputs.nominal.ndim != 1:
        raise TypeError("Supply a measurement vector")
    nominal = inputs.nominal
    _linear_units(nominal)
    if len(_ids(input_order)) != nominal.size:
        raise ValueError("Declare one ID per measurement")
    if centre is not None:
        if not isinstance(centre, u.Quantity) or np.ndim(centre.magnitude):
            raise TypeError("Supply a scalar centre with units")
        if not np.isfinite(centre.magnitude):
            raise ValueError("Supply a finite centre")
        _linear_units(centre)
        # Convert the unit alone so a large origin cannot overflow.
        scale = Quantity.exact(1 * centre.units).to(nominal.units).nominal
        centre = _exact(np.asarray(centre.magnitude).item()) * _exact(
            np.asarray(scale.magnitude).item()
        )

    _validate_matrix(matrix)
    if np.ndim(matrix) != 2 or not np.shape(matrix)[0]:
        raise ValueError("Supply a nonempty rectangular matrix")
    shape = (np.shape(matrix)[0], nominal.size)
    values = []
    combined = {}
    direct = sparse.lil_matrix(shape)
    for i, row in enumerate(_exact_rows(matrix, nominal.size)):
        columns = list(row)
        weights = list(row.values())
        gain = sum(weights)
        mean = 0 < gain < 2 and float(gain) == 1
        readings = nominal.magnitude[columns]
        values.append(_evaluate(weights, readings, centre, mean))

        # Copying or reversing a response cannot overflow or erase a
        # nonzero direction. Check all other products after exact summation.
        if len(weights) == 1 and abs(weights[0]) == 1:
            direct[i, columns[0]] = float(weights[0])
        elif weights:
            combined[i] = (columns, weights, mean)

    result = propagate(values * nominal.units, (inputs, direct.tocsr()))
    if not combined:
        return result

    effects = result.responses
    for source, response in inputs.responses.items():
        rows = list(effects[source])
        for i, (columns, coefficients, mean) in combined.items():
            rows[i] = _response_row(columns, coefficients, response, mean)
        effects[source] = sparse.vstack(rows, format="csr")
    return Quantity.from_responses(result.nominal, effects)
