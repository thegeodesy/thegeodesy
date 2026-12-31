"""Native labelled two-dimensional geodetic point support."""

from collections.abc import Mapping, Set
from dataclasses import dataclass

import numpy as np

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.geometry._position import _exact, _label, _latitude


def _copy_quantity(q):
    values = np.array(q.magnitude, copy=True)
    values.flags.writeable = False
    return u.Quantity(values, q.units)


def _labels(value, size):
    if value is None:
        return tuple(range(size))
    if isinstance(value, (str, bytes, Mapping, Set)) or np.ma.is_masked(value):
        raise TypeError("Supply one label per grid axis entry")
    labels = tuple(value)
    # NaN and NaT cannot identify an entry reliably by equality.
    if any(key is None or key != key for key in labels):
        raise ValueError("Missing axis labels are not supported")
    if len(labels) != size or len(set(labels)) != size:
        raise ValueError("Axis labels must be unique and match the grid shape")
    return labels


@dataclass(frozen=True, slots=True, eq=False)
class FieldGrid:
    """Label a two-dimensional geodetic point grid in a common frame.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Geodetic latitude and east longitude as two vectors defining a
        product grid, or two matching 2D coordinates for an irregular grid.
        Input units and order are retained, including repeated meridians.
    height : pint.Quantity
        Scalar, one value per row, or an array matching the grid shape.
        Heights are measured along the ellipsoidal normal.
    ellipsoid : Ellipsoid
        Reference surface used for geometry.
    frame : str
        Body-fixed frame identifier, not a coordinate transformation.
    row_labels, column_labels : sequence, optional
        Unique hashable labels in input order. Missing labels are invalid.
        Defaults to integer indices.
    mask : array_like of bool, optional
        True marks an excluded node. Like measured field rows, exclusion
        retains the nominal coordinates and values. All supplied coordinates
        must be valid and finite. Defaults to an entirely active grid.

    Raises
    ------
    TypeError, ValueError
        For incompatible units, invalid coordinates, frame, surface, labels,
        mask flags or shapes.
    """

    latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity
    ellipsoid: Ellipsoid
    frame: str
    row_labels: tuple | None = None
    column_labels: tuple | None = None
    mask: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.ellipsoid, Ellipsoid):
            raise TypeError("Specify an Ellipsoid")
        _label(self.frame)
        phi = _latitude(self.latitude)
        lam = _exact(self.longitude, u.rad)
        h = _exact(self.height, u.m)
        if phi.ndim == lam.ndim == 1 and phi.size and lam.size:
            shape = (phi.size, lam.size)
        elif phi.ndim == lam.ndim == 2 and phi.shape == lam.shape and phi.size:
            shape = phi.shape
        else:
            raise ValueError("Supply nonempty grid axes or matching 2D coordinates")
        if h.shape not in ((), (shape[0],), (shape[0], 1), shape):
            raise ValueError("Height must be scalar, per row or the grid shape")
        if isinstance(self.mask, u.Quantity):
            raise TypeError("Supply unitless boolean mask flags")
        if self.mask is None:
            mask = np.zeros(shape, dtype=bool)
        else:
            # A list may contain masked rows. Plain asarray discards the
            # missing flags before validation.
            flags = np.ma.asarray(self.mask)
            if (
                np.ma.is_masked(flags)
                or flags.dtype.kind != "b"
                or flags.shape != shape
            ):
                raise ValueError("Expected one boolean mask entry per node")
            mask = np.array(flags, copy=True)
        mask.flags.writeable = False
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "row_labels", _labels(self.row_labels, shape[0]))
        object.__setattr__(self, "column_labels", _labels(self.column_labels, shape[1]))
        for name in ("latitude", "longitude", "height"):
            object.__setattr__(self, name, _copy_quantity(getattr(self, name)))

    @property
    def shape(self):
        """Number of rows and columns, in the original axis order."""
        return self.mask.shape

    @property
    def body(self):
        """Central body of the reference ellipsoid."""
        return self.ellipsoid.body
