"""Components and fixed changes of orthonormal basis."""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse import diags

from thegeodesy.data import ObservationVector
from thegeodesy.metrology import QuantityState, propagate

from ._scalar import _check_rows
from ._sites import FieldSites

# Absolute allowance for products of a few binary64 orthogonal matrices.
_ROTATION_ATOL = 1e-13


def _validated(sites, components, frame, size, axes):
    if not isinstance(frame, str) or not frame or frame.strip() != frame:
        raise ValueError("Supply a component frame")
    if axes is not None and frame == sites.frame:
        raise ValueError("Return to body-fixed axes before using the site frame")
    if not isinstance(components, tuple | list) or len(components) != size:
        raise ValueError(f"Supply {size} ordered component vectors")
    for row in components:
        _check_rows(sites, row)
        if row.mask != components[0].mask:
            raise ValueError("Use one mask for all components")
    q = components[0].values.nominal
    # A component changes sign under a half turn about a perpendicular
    # axis. Affine readings therefore cannot serve as components.
    result = []
    for row in components:
        v = row.values.nominal
        if (v - v).units != v.units:
            raise ValueError("Use linear component units")
        result.append(replace(row, values=row.values.to(q.units)))
    return tuple(result)


@dataclass(frozen=True, slots=True, eq=False)
class VectorSamples:
    """Resolve vectors on three ordered, right-handed orthonormal axes.

    Parameters
    ----------
    sites : FieldSites
        Ordered evaluation sites.
    components : tuple of ObservationVector
        Three vectors of shape (n,) with matching masks and site IDs.
        Values and shared responses are converted to the first component's
        linear physical unit.
    frame : str
        Name of the component basis, possibly local to each site. This is
        independent of the coordinate frame used to locate the sites.

    Raises
    ------
    TypeError, ValueError
        For missing frame or incompatible rows, masks or units.
    """

    sites: FieldSites
    components: tuple[ObservationVector, ...]
    frame: str
    _axes: np.ndarray | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        object.__setattr__(
            self,
            "components",
            _validated(self.sites, self.components, self.frame, 3, self._axes),
        )


@dataclass(frozen=True, slots=True, eq=False)
class TensorSamples:
    """Resolve second-order tensors on one orthonormal basis per site.

    Parameters
    ----------
    sites : FieldSites
        Ordered evaluation sites.
    components : tuple of ObservationVector
        Nine vectors of shape (n,) in row-major order (xx, xy, xz,
        yx, yy, yz, zx, zy, zz). Both indices refer to the same axes.
        Rows must share site IDs and masks. Convert all components to
        the first component's linear unit. Symmetry is optional.
    frame : str
        Name of the right-handed component basis, possibly local.

    Raises
    ------
    TypeError, ValueError
        For missing frame or incompatible rows, masks or units.
    """

    sites: FieldSites
    components: tuple[ObservationVector, ...]
    frame: str
    _axes: np.ndarray | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        object.__setattr__(
            self,
            "components",
            _validated(self.sites, self.components, self.frame, 9, self._axes),
        )


def _common_axes(*samples):
    """Retain known body-relative axes when combining like components."""
    if any(sample.frame != samples[0].frame for sample in samples):
        raise ValueError("Use the same component frame")

    known = (s._axes for s in samples if s._axes is not None)
    first = lower = upper = next(known, None)
    # Compare the full spread. Pairwise agreement with the previous
    # sample would make acceptance depend on the order of addition.
    for axes in known:
        lower = np.minimum(lower, axes)
        upper = np.maximum(upper, axes)
        if np.any(upper - lower > _ROTATION_ATOL):
            raise ValueError("Conflicting axes for the same component frame")
    return first


def _rotated_axes(samples, rotation, frame):
    if frame == samples.frame:
        if np.any(rotation != np.eye(3)):
            raise ValueError("A change of axes needs a different component frame")
        return samples._axes

    if samples.frame == samples.sites.frame:
        axes = rotation
    elif samples._axes is not None:
        axes = rotation @ samples._axes
    else:
        # A caller may supply local components directly, without a known
        # relationship to body axes. The supplied transformation defines it.
        return None

    if frame == samples.sites.frame:
        if not np.allclose(axes, np.eye(3), atol=_ROTATION_ATOL, rtol=0):
            raise ValueError("Rotation does not return to the body-fixed frame")
        return None
    return np.frombuffer(axes.tobytes(), dtype=axes.dtype).reshape(axes.shape)


def _plain_matrix(value):
    # NumPy may silently strip masks and units from nested arrays.
    if hasattr(value, "units") or np.ma.isMaskedArray(value):
        raise TypeError("Supply bare, unmasked rotation coefficients")
    if isinstance(value, list | tuple):
        for item in value:
            _plain_matrix(item)


def _same_measurement(a, b):
    if a is b:
        return True
    if not np.array_equal(a.nominal.magnitude, b.nominal.magnitude):
        return False
    # Avoid squaring the responses. Tiny nonzero differences can underflow.
    return not any(np.any(e.data) for e in QuantityState.capture(a - b).effects)


def rotate(samples, matrix, *, frame):
    """Express vectors or tensors in another orthonormal basis.

    Parameters
    ----------
    samples : VectorSamples or TensorSamples
        Components in the original frame.
    matrix : array_like
        Exact dimensionless proper rotation of shape (3, 3) or (n, 3, 3)
        in site order. Each row gives a new axis in old coordinates.
        Propagation holds these axes fixed, including for local bases.
    frame : str
        Name of the target component basis. Retain the current name
        only for an identity rotation at every site. When rotating from
        body-fixed axes, the cumulative rotation must return to those
        axes before reusing the site frame name.

    Returns
    -------
    VectorSamples or TensorSamples
        Components and signed responses transformed as R v or R T Rᵀ.
        Sites, epochs, masks and units remain unchanged.

    Raises
    ------
    TypeError, ValueError
        For incompatible samples, inconsistent frames or invalid matrices,
        including reflections.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.referencing import Epoch
    >>> e = Ellipsoid("sphere","test",6*u.km,0)
    >>> p = Position([6,0,0]*u.km,e,"F",Epoch(2451545,scale="tt"))
    >>> s = FieldSites({"a": Site("pier",p)})
    >>> def speed(x):
    ...     return ObservationVector(s.ids,Quantity.exact([x]*u.m/u.s))
    >>> v = VectorSamples(s,(speed(1), speed(2), speed(3)),"XYZ")
    >>> enu = rotate(v, [[0,1,0],[0,0,1],[1,0,0]], frame="ENU")
    >>> float(enu.components[0].values.nominal.magnitude[0])
    2.0
    """
    if not isinstance(samples, VectorSamples | TensorSamples):
        raise TypeError("Expected vector or tensor samples")
    _plain_matrix(matrix)
    r = np.asarray(matrix)
    n = len(samples.sites.ids)
    if r.dtype.kind not in "iuf" or r.shape not in ((3, 3), (n, 3, 3)):
        raise ValueError("Supply one real 3 by 3 rotation or one per site")
    r = r.astype(float)
    # Allow round-off from a small number of binary64 rotations.
    if (
        not np.isfinite(r).all()
        or not np.allclose(
            r @ r.swapaxes(-1, -2), np.eye(3), atol=_ROTATION_ATOL, rtol=0
        )
        or np.any(np.linalg.det(r) < 0)
    ):
        raise ValueError("Expected proper orthogonal rotations")
    axes = _rotated_axes(samples, r, frame)
    r = np.broadcast_to(r, (n, 3, 3))
    rows = samples.components
    unit = rows[0].values.nominal.units
    x = np.column_stack([row.values.nominal.magnitude for row in rows])
    if isinstance(samples, TensorSamples):
        r = np.einsum("nik,njl->nijkl", r, r).reshape(n, 9, 9)
        # R (a I) Rᵀ = a I exactly. A round-off residual would leak an
        # unresolved common diagonal into all the mixed partials.
        if all(_same_measurement(rows[0].values, rows[k].values) for k in (4, 8)):
            r[:, :, [0, 4, 8]] = 0
            r[:, [0, 4, 8], 0] = 1
    y = np.einsum("nij,nj->ni", r, x)
    result = []
    for i, values in enumerate(y.T):
        paths = (
            (row.values, diags(r[:, i, j]))
            for j, row in enumerate(rows)
            if r[:, i, j].any()
        )
        result.append(replace(rows[i], values=propagate(values * unit, *paths)))
    return replace(samples, components=tuple(result), frame=frame, _axes=axes)
