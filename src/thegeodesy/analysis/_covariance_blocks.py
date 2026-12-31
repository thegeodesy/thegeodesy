"""Signed source responses for small covariance blocks in mixed units."""

from collections.abc import Sequence
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from numbers import Real

import numpy as np
import pint
from pint.util import ParserHelper, to_units_container

from ._propagation import _covariance_eigh


def _linear_base(unit):
    """Keep angular powers that a dimensionality check alone would lose."""
    from thegeodesy.metrology import u

    zero = u.Quantity(0.0, unit).to_base_units()
    if zero.magnitude != 0:
        raise ValueError(
            "Use linear units for covariance, including temperature differences"
        )
    return zero.units


def _scale_power(scale, power):
    """Keep integer powers exact and evaluate fractional powers before float64."""
    if int(power) == power:
        return scale ** int(power)
    with localcontext(Context(prec=80)):
        base = Decimal(scale.numerator) / Decimal(scale.denominator)
        exponent = Fraction(str(power))
        return Fraction(base ** (Decimal(exponent.numerator) / exponent.denominator))


def _base_scale(unit):
    """Expand the shared registry's definitions without redefining any units."""
    from thegeodesy.metrology import u

    def expand(terms, path):
        scale = Fraction(1)
        for name, power in terms.items():
            definition = u._units.get(name)
            # A reference such as "cm" need not have been instantiated.
            # Resolve its prefix without adding a unit to the registry.
            prefix = Fraction(1)
            if definition is None:
                candidates = u.parse_unit_name(name)
                if len(candidates) != 1:
                    raise ValueError(f"Unresolved unit definition: {name}")
                key, root, _ = candidates[0]
                definition = u._units[root]
                if key:
                    prefix = Fraction(str(u._prefixes[key].value))
            if definition.name in path or len(path) >= 64:
                raise ValueError(f"Unresolved or recursive unit definition: {name}")
            if not definition.converter.is_multiplicative:
                raise ValueError(f"Expected a linear unit: {name}")
            if definition.is_base:
                scale *= _scale_power(prefix, power)
                continue

            # Pint has already evaluated e.g. yard / 36 in binary64.
            # Recover the declared ratio with Pint's own expression parser.
            # Generated prefixes and delta units have no source expression.
            raw = getattr(definition, "raw", None)
            if raw:
                expression = raw.split("=")[1].split(";")[0].strip()
                multiplier = Fraction(
                    ParserHelper.from_string(expression, non_int_type=Fraction).scale
                )
            else:
                multiplier = Fraction(str(definition.converter.scale))
            if not multiplier:
                raise ValueError(f"Expected a nonzero unit scale: {name}")
            reference = expand(definition.reference, path | {definition.name})
            scale *= _scale_power(prefix * multiplier * reference, power)
        return scale

    return expand(to_units_container(unit), set())


def _entry(value, product, product_scale):
    from thegeodesy.metrology import u

    if not isinstance(value, u.Quantity):
        raise TypeError(f"Supply a quantity in {product} from the shared registry")
    magnitude = value.magnitude
    # Pint stores Fractions and large integers as objects.
    if (
        value.ndim
        or np.ma.is_masked(magnitude)
        or not (
            value.dtype.kind in "fiu"
            or (
                value.dtype.kind == "O"
                and isinstance(magnitude.item(), Real)
                and not isinstance(magnitude.item(), bool)
            )
        )
    ):
        raise ValueError("Expected an unmasked real scalar covariance")

    scale = _base_scale(value.units)
    if value.units != product:
        if _linear_base(value.units) != _linear_base(product):
            raise ValueError(
                f"Expected units compatible with {product}, got {value.units}"
            )

    scalar = magnitude.item()
    if not hasattr(scalar, "as_integer_ratio"):
        scalar = float(scalar)
    base = Fraction(*scalar.as_integer_ratio()) * scale
    # Check the output boundary separately. Even extended precision
    # rounding here can change the rank of the correlation matrix.
    number = float(base / product_scale)
    if not np.isfinite(number) or (number == 0 and base):
        raise ValueError(f"Expected a finite covariance representable in {product}")
    return base


def _positive_root(matrix, scale):
    """Coupled Newton-Schulz iteration for a well-conditioned correlation."""
    # Matrix products retain weak links between strongly coupled groups.
    # Subtracting nearly equal eigenmode contributions can erase them.
    identity = np.eye(len(matrix), dtype=matrix.dtype)
    root = matrix / scale
    inverse = identity
    # The initial spectrum is in [1/64, 1]. Each residual eigenvalue
    # evolves as e²(3 + e)/4, reaching roundoff within 16 steps.
    for _ in range(16):
        residual = identity - inverse @ root
        if np.max(np.abs(residual)) <= np.finfo(matrix.dtype).eps:
            break
        update = identity + residual / 2
        root = root @ update
        inverse = update @ inverse
    return (root + root.T) * (np.sqrt(scale) / 2)


def _well_conditioned_factor(covariance, values, vectors):
    """Retain the extended-range calculation away from singularities."""
    variance = covariance.diagonal()
    # Remove even powers of two before forming products of variances.
    # Their geometric means can be finite even when the products overflow.
    powers = np.frexp(variance)[1] // 2
    scaled = np.ldexp(covariance, -np.add.outer(powers, powers))
    diagonal = scaled.diagonal()
    correlation = scaled / np.sqrt(np.outer(diagonal, diagonal))

    std = np.sqrt(variance)
    if len(values) > 2:
        symmetric = (correlation + correlation.T) / 2
        return std[:, None] * _positive_root(symmetric, values[-1])

    # Write E = R - I on the nonzero rows. For t >= 0,
    # 2 sqrt(t) = 2 + (t - 1) - ((t - 1) / (1 + sqrt(t)))².
    # Applying E on both sides of the quadratic term keeps a weakly
    # coupled row and column small even when eigenvectors lose accuracy.
    weights = 1 / (1 + np.sqrt(np.maximum(0, values)))
    # Form D E directly in row units. Halving a correlation first can
    # underflow even when the signed response is a normal float.
    divisor = std
    linear = (covariance / divisor + covariance.T / divisor) / 2
    np.fill_diagonal(linear, 0)

    # For W = D E Q diag(weights), the correction is W Wᵀ D⁻¹.
    # Keep powers of two separate until after the product and division
    # so that neither very large nor very small rows lose their scale.
    powers = np.frexp(np.max(np.abs(linear), axis=1))[1]
    modes = (np.ldexp(linear, -powers[:, None]) @ vectors) * weights
    mantissa, exponent = np.frexp(divisor)
    correction = np.ldexp(
        (modes @ modes.T) / mantissa, np.add.outer(powers, powers) - exponent
    )
    return np.diag(std) + (linear - correction) / 2


def _rotate(matrix, vectors, i, j):
    """Annihilate one symmetric pair with a stable Jacobi rotation."""
    link = matrix[i][j]
    gap = (matrix[j][j] - matrix[i][i]) / 2
    radius = (gap * gap + link * link).sqrt()
    tangent = link / (gap + radius.copy_sign(gap))
    cosine = 1 / (1 + tangent * tangent).sqrt()
    sine = cosine * tangent
    matrix[i][i] -= tangent * link
    matrix[j][j] += tangent * link
    matrix[i][j] = matrix[j][i] = Decimal(0)
    for k, row in enumerate(matrix):
        if k != i and k != j:
            x, y = row[i], row[j]
            row[i] = matrix[i][k] = cosine * x - sine * y
            row[j] = matrix[j][k] = sine * x + cosine * y
        v = vectors[k]
        x, y = v[i], v[j]
        v[i], v[j] = cosine * x - sine * y, sine * x + cosine * y


def _factor(covariance, scales):
    """Find the correlation root in base units and scale each output row once."""
    variance = covariance.diagonal()
    if np.any(variance < 0):
        raise ValueError("Expected nonnegative variances")
    exact = variance == 0
    if np.any(covariance[exact]) or np.any(covariance[:, exact]):
        raise ValueError("Zero variance requires a zero covariance row and column")
    if exact.all():
        return np.zeros(covariance.shape)

    def decimal(value):
        numerator, denominator = value.as_integer_ratio()
        return Decimal(numerator) / Decimal(denominator)

    indices = range(len(covariance))
    with localcontext(Context(prec=50)) as context:
        # Bound the smallest nonzero correlation by the smallest entry
        # divided by the largest variance. A null eigenvalue can turn an
        # error of order h into sqrt(h), so reserve twice the digits.
        entries = np.abs(covariance[covariance != 0])
        span = decimal(entries.max()).adjusted() - decimal(entries.min()).adjusted()
        context.prec = 2 * span + 50
        threshold = Decimal(1).scaleb(6 - context.prec)
        std = [decimal(v).sqrt() for v in variance]
        divisors = [value or Decimal(1) for value in std]
        matrix = [
            [decimal(covariance[i, j]) / (divisors[i] * divisors[j]) for j in indices]
            for i in indices
        ]
        # Apply the single-matrix acceptance rule at the full block size.
        # Only the validation copy is rounded to binary64.
        _, values, vectors = _covariance_eigh(np.asarray(matrix, dtype=float))
        # Use the original fast path only when rounding the coherent
        # matrix cannot obscure a small mode or underflow a product.
        limits = np.finfo(np.longdouble)
        if (
            values[0] >= values[-1] / 64
            and np.all(np.count_nonzero(covariance, axis=1) > 1)
            and decimal(entries.min()).adjusted() > limits.minexp // 4
            and decimal(entries.max()).adjusted() < limits.maxexp // 4
        ):
            base = np.array(
                [[str(decimal(x)) for x in row] for row in covariance],
                dtype=np.longdouble,
            )
            factor = _well_conditioned_factor(base, values, vectors)
            row_scales = np.array(
                [str(decimal(x)) for x in scales], dtype=np.longdouble
            )
            return factor / row_scales[:, None]

        responses = [std[i] / decimal(scales[i]) for i in indices]
        pivot = variance.argmax()
        if _rank_one(covariance, pivot):
            norm = Decimal(int(np.count_nonzero(variance))).sqrt()
            return np.array(
                [
                    [float(responses[i] * value / norm) for value in row]
                    for i, row in enumerate(matrix)
                ]
            )

        for i in indices:
            for j in range(i):
                matrix[i][j] = matrix[j][i] = (matrix[i][j] + matrix[j][i]) / 2
        vectors = [[Decimal(int(i == j)) for j in indices] for i in indices]

        # Cyclic symmetric Jacobi sweeps. Validation has already applied
        # the shared float64 acceptance rule to the full block.
        for _ in range(100):
            changed = False
            for i in indices:
                for j in range(i):
                    if abs(matrix[i][j]) > threshold:
                        _rotate(matrix, vectors, i, j)
                        changed = True
            if not changed:
                break
        else:
            raise ValueError("Correlation eigensolve did not converge")

        roots = [max(Decimal(0), matrix[k][k]).sqrt() for k in indices]
        factor = np.empty(covariance.shape)
        for i in indices:
            for j in range(i + 1):
                entry = sum(vectors[i][k] * roots[k] * vectors[j][k] for k in indices)
                factor[i, j] = float(responses[i] * entry)
                factor[j, i] = float(responses[j] * entry)
        return factor


def _rank_one(covariance, pivot):
    """Check C[i,j] C[p,p] = C[i,p] C[p,j] without rounding products."""
    row = covariance[pivot]
    return np.array_equal(covariance, covariance.T) and np.array_equal(
        covariance * row[pivot], np.outer(row, row)
    )


def covariance_factors(blocks, *, units):
    r"""Factor small covariance blocks in a common, ordered list of units.

    Parameters
    ----------
    blocks : sequence of b square matrices
        Nonempty batch of symmetric positive semidefinite matrices of
        shape (n, n). Give each entry (i, j) as a finite, real, unmasked
        scalar Pint quantity convertible to ``units[i] * units[j]``, even
        for zeros. Converted values must remain finite in float64 and
        nonzero entries must not round to zero. Use nested sequences
        for mixed units. A matrix in a single product unit may be a
        Pint quantity array.
    units : sequence of n pint.Unit
        Nonempty list of linear units from the shared registry, in the
        order of both axes of every block. Use difference units for
        temperature increments.

    Returns
    -------
    numpy.ndarray of shape (b, n, n)
        Dense float64 factors in block order. Row i gives signed responses
        in ``units[i]`` to n independent unit-standard-deviation sources.
        Columns follow the same order as the rows, including for singular
        and zero blocks. No source identities are assigned.

    Raises
    ------
    TypeError
        If units or quantities are missing or from a different registry.
    ValueError
        For invalid shapes, incompatible units, non-finite values or invalid
        covariances. Errors in a block identify its zero-based index.

    Notes
    -----
    Use this operation for fresh inputs. Reuse a stored factor unchanged
    for every path from the same source. The eigenvector basis returned
    by `covariance_factor` can differ from the basis here.

    The correlation root is computed in base units. Named units are
    expanded through their definitions before rounding. Requested units
    determine the representability check and the final row scales.

    For each block :math:`C = D R D`, let :math:`D` be diagonal with the
    standard deviations and :math:`R` the correlation matrix. A zero
    variance requires a zero row and column in :math:`C` and gives a zero
    row and column in :math:`B`. In correlation units, allow
    :math:`8n` times float64 machine epsilon times the largest absolute
    entry for asymmetry and negative eigenvalues due to roundoff. Average
    the two triangles and clamp only tolerated negative eigenvalues.

    For :math:`R = Q \Lambda Q^{\mathsf{T}}`, use the symmetric square root
    to fix the signs and ordering, :math:`B = D Q \sqrt{\Lambda} Q^{\mathsf{T}}`.
    For an exact rank-one correlation :math:`R = s s^{\mathsf{T}}`, its
    root is :math:`R / \|s\|`. Thus :math:`B B^{\mathsf{T}} = C` to roundoff.
    For a linear map :math:`J`, the signed responses :math:`J B` give
    the propagated covariance :math:`J C J^{\mathsf{T}}` [1]_.

    References
    ----------
    .. [1] JCGM (2011). Evaluation of measurement data, Supplement 2 to
       the GUM, JCGM 102:2011, section 6.2.1.3, equation (3).
       https://www.bipm.org/documents/20126/2071204/JCGM_102_2011_E.pdf#page=23

    Examples
    --------
    For synthetic velocity and acceleration along one axis, changing
    the sign of their covariance changes the variance of the velocity
    after two SI seconds at constant acceleration. The variances are
    in (m/s)².

    >>> from thegeodesy import u
    >>> from thegeodesy.analysis import covariance_factors
    >>> v, a = u.m / u.s, u.m / u.s**2
    >>> blocks = [[[4*v**2, c*v*a], [c*v*a, 9*a**2]] for c in (3, -3)]
    >>> factors = covariance_factors(blocks, units=(v, a))
    >>> responses = factors[:, 0] + 2 * factors[:, 1]
    >>> (responses**2).sum(axis=1).round(12).tolist()
    [52.0, 28.0]
    """
    # Metrology itself imports the single-matrix propagation functions.
    from thegeodesy.metrology import u

    if not isinstance(units, (Sequence, np.ndarray)) or not len(units):
        raise ValueError("Supply a nonempty sequence of ordered units")
    scales = []
    for i, unit in enumerate(units):
        if not isinstance(unit, u.Unit):
            raise TypeError(f"Expected a unit from the shared registry at index {i}")
        scales.append(_base_scale(unit))
        _linear_base(unit)
    products = [[left * right for right in units] for left in units]
    n = len(units)

    # Check shape for all Pint arrays, then validate the registry in _entry.
    containers = (Sequence, np.ndarray, pint.Quantity)

    def sized(value):
        return isinstance(value, containers) and getattr(value, "ndim", 1) != 0

    if not sized(blocks) or not len(blocks):
        raise ValueError("Supply a nonempty sequence of covariance blocks")
    factors = np.empty((len(blocks), n, n))
    for index, block in enumerate(blocks):
        try:
            if (
                not sized(block)
                or len(block) != n
                or any(not sized(row) or len(row) != n for row in block)
            ):
                raise ValueError(f"Expected shape ({n}, {n}) in the declared order")
            with np.errstate(over="raise", invalid="raise"):
                covariance = np.empty((n, n), dtype=object)
                for i, row in enumerate(block):
                    for j, entry in enumerate(row):
                        covariance[i, j] = _entry(
                            entry, products[i][j], scales[i] * scales[j]
                        )
                factors[index] = _factor(covariance, scales)
        except TypeError as exc:
            raise TypeError(f"Covariance block {index}: {exc}") from exc
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"Covariance block {index}: {exc}") from exc

    return factors
