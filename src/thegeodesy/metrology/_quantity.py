"""Sparse first-order sensitivities and covariance, in the stated units."""

from dataclasses import dataclass, field
from functools import lru_cache
from uuid import UUID, uuid4

import numpy as np
import pint
from pint.compat import upcast_type_map
from scipy import sparse

from thegeodesy.analysis import covariance_factor, cross_covariance, propagate_responses
from thegeodesy.analysis._propagation import response_matrix

from ._units import magnitude_in, u


@dataclass(frozen=True)
class Source:
    """Identify one scalar source or an ordered basis of independent errors.

    Parameters
    ----------
    name : str
        Nonempty label for reports. Equal labels do not imply shared errors.
    known : bool
        True for standardized errors, False for unresolved derivatives.
    key : UUID or tuple, optional
        Fresh UUID by default. Reuse a key only for the same ordered basis.
        A scoped key is (collection UUID, name) with an optional Boolean
        flag distinguishing two roles of the same name.

    Raises
    ------
    ValueError
        If the label, status or source identity is invalid.
    """

    name: str
    known: bool
    key: UUID | tuple = field(default_factory=uuid4)

    def __post_init__(self):
        if not (
            isinstance(self.key, UUID)
            or (
                isinstance(self.key, tuple)
                and len(self.key) in (2, 3)
                and isinstance(self.key[0], UUID)
                and isinstance(self.key[1], str)
                and self.key[1] == self.name
                and (len(self.key) == 2 or isinstance(self.key[2], bool))
            )
        ):
            raise ValueError("Invalid source identity")
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not isinstance(self.known, bool)
        ):
            raise ValueError("Invalid source definition")


def _values(value, unit):
    if isinstance(value, pint.Quantity):
        value = magnitude_in(value, unit)
    elif hasattr(value, "unit") or hasattr(value, "units"):
        raise TypeError("Use physical values from the shared registry")
    if np.iscomplexobj(value) or np.any(getattr(value, "mask", False)):
        raise ValueError("Expected unmasked real values")
    values = np.asarray(value, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite values")
    return values


@lru_cache(maxsize=256)
def _increment(unit):
    """Use delta units for the derivative of an affine scale."""
    if unit.is_compatible_with(u.K):
        return (u.Quantity(1, unit) - u.Quantity(0, unit)).units
    if u.Quantity(0, unit).to_base_units().magnitude != 0:
        raise ValueError("Convert logarithmic measurements to linear units first")
    return unit


@lru_cache(maxsize=256)
def _slope(source, target):
    if source == target:
        return 1.0
    if source.dimensionless and target.dimensionless:
        # Pint can otherwise silently add a ratio and an angle when the
        # ratio appears first. Enforce the same rule in both directions.
        if (u.Quantity(1, source).to_base_units().units == u.radian) != (
            u.Quantity(1, target).to_base_units().units == u.radian
        ):
            raise ValueError("Expected an explicit plane angle")
    return float(magnitude_in(u.Quantity(1, _increment(source)), _increment(target)))


def _check_sources(quantities):
    """Do not silently combine incompatible independently restored sources."""
    definitions = {}
    for quantity in quantities:
        for source, matrix in quantity._effects.items():
            definition = (source.name, source.known, matrix.shape[1])
            if definitions.setdefault(source.key, definition) != definition:
                raise ValueError(f"Conflicting definition for source {source.name}")


def _nominal(value):
    if not isinstance(value, u.Quantity) or value.ndim > 1 or not value.size:
        raise ValueError("Expected a scalar or nonempty vector with units")
    _increment(value.units)
    _values(value, value.units)
    return value


def propagate(nominal, *paths):
    """Propagate signed input responses through a fixed linearization.

    Parameters
    ----------
    nominal : pint.Quantity
        Scalar or vector result evaluated at the nominal inputs.
    *paths : pairs of Quantity and matrix
        Each numerical Jacobian has shape (output size, input size), in
        output units per input unit. Repeated inputs are allowed. Supply
        dense arrays or real sparse matrices in observation order.

    Returns
    -------
    Quantity
        First-order result with the original source identities. Signed
        paths from one source add before covariance is evaluated.

    Raises
    ------
    TypeError, ValueError
        For invalid dimensions, nonfinite entries or conflicting sources.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity, propagate
    >>> x = Quantity([1, 4] * u.m, uncertainty=[3, 4])
    >>> change = propagate(3 * u.m, (x, [[-1, 1]]))
    >>> float(change.uncertainty.std.magnitude)
    5.0
    """
    nominal = _nominal(nominal)
    if any(not isinstance(q, Quantity) for q, _ in paths):
        raise TypeError("Each path requires a Quantity")
    _check_sources(quantity for quantity, _ in paths)

    inputs = []
    for quantity, derivative in paths:
        if np.shape(derivative) != (nominal.size, quantity._value.size):
            raise ValueError("Invalid Jacobian shape")
        inputs.append((derivative, quantity._effects))
    effects = propagate_responses(nominal.size, *inputs)
    return Quantity._from(nominal, effects)


def _elementwise(quantity, derivative, size):
    """Map a shared scalar or corresponding vector elements to each output."""
    values = np.broadcast_to(derivative, (size,))
    if quantity._value.size == 1:
        return quantity, sparse.csr_matrix(values[:, None])
    return quantity, sparse.diags(values, format="csr")


@dataclass(frozen=True, init=False, eq=False, repr=False)
class Quantity:
    """A scalar or vector with traceable first-order standard uncertainty.

    Parameters
    ----------
    value : pint.Quantity or array_like
        Finite scalar or nonempty one-dimensional vector. Bare values are
        dimensionless. Reusing one quantity preserves its source identity.
    uncertainty : float, array_like or pint.Quantity, optional
        Nonnegative standard uncertainty in the input unit. A scalar
        broadcast over a vector specifies independent errors of equal size.
        For one common error, add a scalar quantity to the vector instead.
    covariance : array_like or pint.Quantity, optional
        Positive semidefinite covariance of shape (n, n), in the squared
        input unit. Supply either covariance or uncertainty. Omitting both
        marks the uncertainty unknown. Use `exact` for known constants.
    name : str, optional
        Label for budget reports. Identical labels on separate inputs do
        not introduce correlation.

    Raises
    ------
    ValueError
        If the input shape, units or uncertainty specification is invalid.

    Notes
    -----
    Use linear units or absolute temperatures with uncertainty in
    difference units. Convert logarithmic measurements to linear units
    before applying this model. Arithmetic with ordinary numbers or Pint quantities treats them as
    exact. Propagation uses the first-order law of covariance propagation
    (JCGM 102:2011, section 6). It conditions on the supplied measurement
    model. No probability distribution or coverage factor is assumed.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> readings = Quantity([10, 12] * u.uGal, uncertainty=1)
    >>> offset = Quantity(0 * u.uGal, name="calibration")
    >>> corrected = readings + offset
    >>> corrected.mean().uncertainty.missing
    ('calibration',)
    >>> delta = corrected[1] - corrected[0]
    >>> round(float(delta.uncertainty.std.magnitude), 6)
    1.414214
    """

    _value: u.Quantity
    _effects: dict
    _origin: "Quantity | None" = None

    def __init__(self, value, *, uncertainty=None, covariance=None, name="input"):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a nonempty source name")
        if covariance is not None and uncertainty is not None:
            raise ValueError("Specify either covariance or standard uncertainty")
        if isinstance(value, Quantity):
            if uncertainty is not None or covariance is not None:
                raise ValueError("Cannot replace an existing uncertainty model")
            object.__setattr__(self, "_value", value.nominal)
            object.__setattr__(self, "_effects", value.responses)
            object.__setattr__(self, "_origin", value._origin)
            return
        unit = getattr(value, "units", u.dimensionless)
        if not isinstance(unit, u.Unit):
            raise TypeError("Use a quantity from the shared registry")
        values = _values(value, unit)
        if values.ndim > 1 or not values.size:
            raise ValueError("Expected a scalar or a nonempty vector")

        known = uncertainty is not None or covariance is not None
        if covariance is not None:
            cov = _values(covariance, _increment(unit) ** 2)
            if cov.shape != (values.size, values.size):
                raise ValueError("Expected one covariance row and column per element")
            matrix = covariance_factor(cov)
        else:
            if isinstance(uncertainty, u.Quantity):
                if _increment(uncertainty.units) != uncertainty.units:
                    raise ValueError("Use a temperature difference for uncertainty")
                _slope(uncertainty.units, _increment(unit))
            std = _values(uncertainty if known else 1.0, _increment(unit))
            if np.any(std < 0):
                raise ValueError("Standard uncertainties must be nonnegative")
            diagonal = np.broadcast_to(std, values.shape).reshape(-1)
            matrix = sparse.diags(diagonal, format="csr")

        effects = {Source(name, known): matrix} if matrix.nnz else {}
        object.__setattr__(self, "_value", u.Quantity(values.copy(), unit))
        object.__setattr__(self, "_effects", effects)

    @classmethod
    def _from(cls, value, effects, *, origin=None):
        if not np.isfinite(value.magnitude).all() or any(
            not np.isfinite(response.data).all() for response in effects.values()
        ):
            raise ValueError(
                "Nonfinite value or sensitivity in uncertainty propagation"
            )
        obj = object.__new__(cls)
        object.__setattr__(obj, "_value", value.copy())
        object.__setattr__(obj, "_effects", effects)
        object.__setattr__(obj, "_origin", origin)
        return obj

    @property
    def responses(self):
        """Detached signed responses keyed by source in budget order.

        Each CSR matrix has one row per output in its nominal unit.
        Columns index the original source basis, including unresolved
        directions. Mutating the returned mapping or matrices is safe.
        """
        return {s: matrix.copy() for s, matrix in self._effects.items()}

    @classmethod
    def from_responses(cls, nominal, responses):
        """Construct a measurement in an explicitly identified error basis.

        Parameters
        ----------
        nominal : pint.Quantity
            Finite scalar or nonempty vector with its physical unit.
        responses : mapping of Source to matrix
            Signed responses in the nominal unit. Each dense or sparse
            matrix has one row per value and one column per independent
            source direction. Known responses include standard uncertainty.
            For unknown sources give the unscaled derivatives.

        Returns
        -------
        Quantity
            Detached measurement retaining the order and identity of
            every source. An empty mapping declares an exact value.

        Raises
        ------
        TypeError, ValueError
            For missing units, invalid matrices or repeated identities.
        """
        nominal = _nominal(nominal)
        effects = {}
        keys = set()
        for source, response in responses.items():
            if not isinstance(source, Source):
                raise TypeError("Expected a Source")
            if source.key in keys:
                raise ValueError("Duplicate uncertainty source")
            keys.add(source.key)
            matrix = response_matrix(response, nominal.size)
            effects[source] = matrix
        return cls._from(nominal, effects)

    def _with_displayed_nominal(self, value):
        """Keep an estimate evaluated in display units with its source basis."""
        if self._origin is None or value.units != self._value.units:
            raise ValueError("Expected an estimate in the converted unit")
        # Do not recover the displayed estimate by converting back.
        # For instance, 2e-14 °C and 0 °C can round to the same kelvin.
        original = self._origin.with_nominal(value)
        if u.Quantity(0.0, value.units).m_as(original.original_unit) == 0 and np.any(
            (value.magnitude != 0) & (original._value.magnitude == 0)
        ):
            raise FloatingPointError("Nonzero displayed estimate rounds to zero")
        return self._from(value, self._effects, origin=original)

    def with_nominal(self, value):
        """Replace the estimate after a fit without changing its error model.

        Parameters
        ----------
        value : pint.Quantity
            Finite replacement with the same shape and compatible units.

        Returns
        -------
        Quantity
            New estimate in the original unit with unchanged signed responses.

        Raises
        ------
        ValueError
            If the shape or physical dimension changes.
        """
        value = _nominal(value)
        _slope(value.units, self._value.units)
        value = value.to(self._value.units)
        if value.shape != self._value.shape:
            raise ValueError("Replacement must have the original shape")
        return self._from(value, self._effects)

    @classmethod
    def stack(cls, quantities):
        """Collect related scalar measurements without losing shared sources.

        Parameters
        ----------
        quantities : iterable of Quantity
            One or more scalars of compatible physical dimensions.

        Returns
        -------
        Quantity
            Vector of shape (n,) in input order and in the first scalar's
            unit. Each row retains its signed responses, including unknown
            terms, in the original source basis.

        Raises
        ------
        TypeError, ValueError
            For non-quantities, an empty sequence, nonscalar values,
            incompatible units or conflicting definitions of a source.

        Notes
        -----
        Each source has one sparse row pointer per result. For a long
        series of independent readings construct one vector quantity
        directly, with a vector of standard uncertainties.

        Examples
        --------
        >>> from thegeodesy import u
        >>> from thegeodesy.metrology import Quantity
        >>> zero = Quantity(0*u.mm, uncertainty=0.5)
        >>> values = Quantity.stack([zero + 1*u.mm, zero + 2*u.mm])
        >>> float((values[1] - values[0]).uncertainty.std.magnitude)
        0.0
        """
        items = tuple(quantities)
        if not items:
            raise ValueError("Expected at least one quantity")
        if any(not isinstance(item, cls) for item in items):
            raise TypeError("Expected measurement quantities")
        if any(item._value.ndim for item in items):
            raise ValueError("Expected scalar quantities")
        _check_sources(items)

        unit = items[0]._value.units
        rows = [item if item._value.units == unit else item.to(unit) for item in items]
        nominal = u.Quantity(np.array([row._value.magnitude for row in rows]), unit)
        # Collect only populated source blocks. Each scalar contributes
        # one row, retaining the original order within its sparse basis.
        blocks = {}
        for i, row in enumerate(rows):
            for source, matrix in row._effects.items():
                blocks.setdefault(source, []).append((i, matrix.tocsr()))
        effects = {}
        for source, parts in blocks.items():
            counts = np.zeros(len(rows) + 1, dtype=np.int64)
            for i, matrix in parts:
                counts[i + 1] = matrix.nnz
            data = np.concatenate([m.data for _, m in parts])
            indices = np.concatenate([m.indices for _, m in parts])
            effects[source] = sparse.csr_matrix(
                (data, indices, counts.cumsum()),
                shape=(len(rows), parts[0][1].shape[1]),
            )
        return cls._from(nominal, effects)

    @classmethod
    def exact(cls, value):
        """Return a constant with explicitly zero uncertainty in the given unit."""
        if isinstance(value, u.Unit):
            value = u.Quantity(1, value)
        return cls(value, uncertainty=0)

    @property
    def nominal(self):
        """An independent copy of the scalar or vector as a Pint quantity."""
        return self._value.copy()

    @property
    def original_unit(self):
        """Pint unit in which this result was formed before unit conversions.

        Converting or selecting values preserves this unit. Arithmetic
        creates a new result with its own unit. Use the original unit to
        combine signed responses before converting the result for display.
        A nominal estimate calculated in display units can lose precision
        on conversion to this basis.

        Examples
        --------
        >>> from thegeodesy import u
        >>> from thegeodesy.metrology import Quantity
        >>> g = Quantity(980500 * u.mGal).to(u.Gal)
        >>> g.original_unit == u.mGal
        True
        """
        origin = self if self._origin is None else self._origin
        return origin._value.units

    @property
    def uncertainty(self):
        """The budget of signed source responses for this result."""
        return UncertaintyBudget(self)

    def to(self, unit):
        """Change the physical unit while retaining source identities.

        Parameters
        ----------
        unit : pint.Unit or str
            Target linear or affine unit from the shared registry.

        Returns
        -------
        Quantity
            Converted nominal value with signed responses scaled by
            the conversion slope. An offset changes only the nominal.
            Temperature uncertainties use difference units.

        Raises
        ------
        TypeError, ValueError
            If the unit is foreign or incompatible.

        Examples
        --------
        >>> from thegeodesy import u
        >>> from thegeodesy.metrology import Quantity
        >>> gradient = Quantity(-308 * u.uGal / u.m, uncertainty=2)
        >>> round(float(gradient.to(u.E).uncertainty.std.magnitude), 6)
        20.0
        """
        if isinstance(unit, str):
            unit = u.Unit(unit)
        if not isinstance(unit, u.Unit):
            raise TypeError("Expected a unit from the shared registry")
        if unit == self._value.units:
            return self

        # Always convert from the original basis. Inverse scale factors
        # need not multiply to exactly one. Even a tiny residual on an
        # unknown source is meaningful and cannot be removed by tolerance.
        original = self if self._origin is None else self._origin
        if original._value.units == unit:
            return original
        factor = _slope(original._value.units, unit)
        return self._from(
            original._value.to(unit),
            {s: m * factor for s, m in original._effects.items()},
            origin=original,
        )

    def __getitem__(self, key):
        value = self._value[key]
        indices = np.atleast_1d(np.arange(self._value.size)[key])
        if value.ndim > 1 or not value.size:
            raise ValueError("Expected a scalar or nonempty vector selection")
        origin = None if self._origin is None else self._origin[key]
        return self._from(
            value, {s: m[indices] for s, m in self._effects.items()}, origin=origin
        )

    def _binary(self, other, op):
        other = other if isinstance(other, Quantity) else Quantity.exact(other)
        x, y = self._value, other._value
        if op in ("+", "-"):
            if (
                y.units != x.units
                and _increment(x.units) == x.units
                and _increment(y.units) == y.units
            ):
                other = other.to(x.units)
                y = other._value
            result = x + y if op == "+" else x - y
            dx = _slope(x.units, result.units)
            dy = _slope(y.units, result.units) * (1 if op == "+" else -1)
        elif op == "*":
            result, dx, dy = x * y, y.magnitude, x.magnitude
        else:
            if np.any(y.magnitude == 0):
                raise ZeroDivisionError("Cannot divide by a zero nominal value")
            result, dx, dy = x / y, 1 / y.magnitude, -x.magnitude / y.magnitude**2
        return propagate(
            result,
            _elementwise(self, dx, result.size),
            _elementwise(other, dy, result.size),
        )

    def __add__(self, other):
        return self._binary(other, "+")

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(other, "-")

    def __rsub__(self, other):
        return Quantity.exact(other) - self

    def __neg__(self):
        return self * -1

    def __mul__(self, other):
        return self._binary(other, "*")

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, "/")

    def __rtruediv__(self, other):
        return Quantity.exact(other) / self

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # Pint and NumPy left operands should use the same propagation
        # as Python scalars without converting the trace to an object array.
        operations = {np.add: "+", np.subtract: "-", np.multiply: "*", np.divide: "/"}
        if method != "__call__" or kwargs or ufunc not in operations:
            return NotImplemented
        left, right = inputs
        if not isinstance(left, Quantity):
            left = Quantity.exact(left)
        return left._binary(right, operations[ufunc])

    def mean(self):
        """Arithmetic mean retaining the covariance induced by shared inputs."""
        weights = np.full((1, self._value.size), 1 / self._value.size)
        return propagate(self._value.mean(), (self, sparse.csr_matrix(weights)))

    def covariance(self, other, *, known_only: bool = False):
        """Return the cross-covariance from common sources.

        Parameters
        ----------
        other : Quantity
            Second scalar or vector, with arbitrary compatible source history.
        known_only : bool, optional
            If True, return only the covariance from evaluated sources.
            The default requires all shared contributions to be known.

        Returns
        -------
        pint.Quantity
            Dense covariance in the product of both units. Axes follow
            the first and second inputs. Scalar inputs have no axis.

        Raises
        ------
        ValueError
            If a shared source with an unknown uncertainty contributes to
            both results and `known_only` is False.
        """
        if not isinstance(known_only, bool):
            raise TypeError("Expected Boolean known_only")
        _check_sources((self, other))
        left = {}
        right = {}
        for source, a in self._effects.items():
            if source not in other._effects:
                continue
            b = other._effects[source]
            if not source.known:
                if known_only:
                    continue
                # Distinct unresolved elements may have unequal variances.
                # Opposite coefficients cannot cancel between elements.
                if np.intersect1d(a.nonzero()[1], b.nonzero()[1]).size:
                    raise ValueError(f"Unknown covariance from {source.name}")
                continue
            left[source], right[source] = a, b

        out = cross_covariance(left, right, shape=(self._value.size, other._value.size))
        return out.reshape(self._value.shape + other._value.shape) * (
            _increment(self._value.units) * _increment(other._value.units)
        )


@dataclass(frozen=True)
class UncertaintyBudget:
    """Contributions to the first-order standard uncertainty of a quantity.

    Parameters
    ----------
    quantity : Quantity
        Result whose uncertainty is evaluated. Statistical errors estimated
        separately from the scatter of the data are excluded.
    """

    quantity: Quantity

    @property
    def missing(self):
        """Names of unresolved sources with nonzero response, in source order."""
        return tuple(
            s.name
            for s, m in self.quantity._effects.items()
            if not s.known and m.count_nonzero()
        )

    @property
    def known_std(self):
        """Standard uncertainty from known sources only, in the nominal unit."""
        value = self.quantity._value
        variance = np.zeros(value.size)
        for source, matrix in self.quantity._effects.items():
            if source.known:
                variance += np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
        return np.sqrt(variance).reshape(value.shape) * _increment(value.units)

    @property
    def std(self):
        """Combined standard uncertainty. Raise ValueError for an incomplete budget."""
        if self.missing:
            raise ValueError(
                f"Missing standard uncertainties: {', '.join(self.missing)}"
            )
        return self.known_std

    def contributions(self):
        """Explain a scalar result by independent source or correlated block.

        Returns
        -------
        tuple of dict
            One row per source. ``signed`` gives the effect of a positive
            one-standard-deviation input for a scalar source. ``std`` gives
            its magnitude or the joint contribution of a vector block.
            Both use the stated output unit. Missing magnitudes and signs
            without a single scalar direction are left blank.

        Raises
        ------
        ValueError
            If the quantity is a vector. Select a single element first.
        """
        if self.quantity._value.ndim:
            raise ValueError("Select a scalar for a budget table")
        rows = []
        for source, response in self.quantity._effects.items():
            missing = not source.known and bool(response.count_nonzero())
            std = np.nan if missing else np.linalg.norm(response.data)
            signed = (
                response[0, 0] if not missing and response.shape[1] == 1 else np.nan
            )
            rows.append(
                dict(
                    source=source.name,
                    unit=str(_increment(self.quantity._value.units)),
                    signed=signed,
                    std=std,
                    missing=missing,
                )
            )
        return tuple(rows)

    def table(self):
        """Return scalar contributions as a detached pandas table.

        Returns
        -------
        pandas.DataFrame
            Rows from :meth:`contributions` in source order.

        Raises
        ------
        ImportError
            If the optional pandas dependency is absent.
        ValueError
            If the measurement is a vector.
        """
        rows = self.contributions()
        import pandas as pd

        return pd.DataFrame(
            rows, columns=["source", "unit", "signed", "std", "missing"]
        )


# Tell Pint to defer mixed arithmetic to the measurement, including when
# the ordinary physical quantity is the left operand.
upcast_type_map[f"{Quantity.__module__}.{Quantity.__qualname__}"] = Quantity
