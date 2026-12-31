"""Ordered rectangular supports on a sphere."""

from dataclasses import dataclass

import numpy as np

from thegeodesy import u

from ._position import _exact, _latitude

_TURN = 2 * np.pi
# Match the angular tolerance for global meridians in longitude_count.
_ANGLE_TOL = 1e-12


def _area_fraction(south, north, west, east):
    # Factor the sine difference. Measure the midpoint from the nearer
    # pole so that even a cap whose bounding sines round to one survives.
    half = (north - south) / 2
    distance = np.minimum(np.pi / 2 - north, np.pi / 2 + south) + half
    return np.sin(distance) * np.sin(half) * ((east - west) / _TURN)


def _bounds(axis, order, registration, *, latitude, seam="open"):
    directions = ("northward", "southward") if latitude else ("eastward", "westward")
    name = "latitude" if latitude else "longitude"
    if not isinstance(order, str) or order not in directions:
        raise ValueError(f"Specify {name}_order as {directions[0]} or {directions[1]}")
    periodic = seam != "open"
    if axis.ndim != 1 or axis.size < (1 if seam == "periodic" else 2):
        raise ValueError(f"Supply a {name} vector with enough points to define cells")

    step = 1 if order == directions[0] else -1
    if not np.all(np.diff(axis) * step > 0):
        raise ValueError(f"Expected strictly {order} {name} samples")
    if not latitude:
        span = abs(axis[-1] - axis[0])
        if seam == "repeated":
            if abs(span - _TURN) > _ANGLE_TOL:
                raise ValueError("Repeated longitude endpoints must span one turn")
            # Either endpoint could be retained when the axis is reversed.
            spacing = np.abs(np.diff(axis))
            span = max(abs(axis[-2] - axis[0]), abs(axis[-1] - axis[1]))
            axis = axis[:-1]
        if span >= _TURN - _ANGLE_TOL:
            raise ValueError("Distinct longitudes must span less than one turn")

    x = axis[::step]
    gaps = np.diff(x)
    if periodic:
        gaps = np.append(gaps, _TURN - (x[-1] - x[0]))
    # A repeated axis already supplies every gap. Reconstructing the
    # last one would charge the entire turn discrepancy to one interval.
    if seam != "repeated":
        spacing = gaps
    if registration == "centre" and np.ptp(spacing) > _ANGLE_TOL:
        raise ValueError(f"Supply equally spaced {name} centres")

    edges = np.empty(x.size + 1)
    edges[1:-1] = (x[:-1] + x[1:]) / 2
    if periodic:
        edges[0], edges[-1] = x[0] - gaps[-1] / 2, x[-1] + gaps[-1] / 2
    elif registration == "centre":
        edges[0], edges[-1] = x[0] - gaps[0] / 2, x[-1] + gaps[-1] / 2
    else:
        edges[0], edges[-1] = x[0], x[-1]

    if not latitude and not periodic:
        # Positive widths alone cannot detect rounding a half-step to
        # either neighbouring representable longitude at a large offset.
        error = np.max(np.abs((edges[1:-1] - x[:-1]) - gaps / 2))
        if registration == "centre":
            error = max(
                error,
                abs((x[0] - edges[0]) - gaps[0] / 2),
                abs((edges[-1] - x[-1]) - gaps[-1] / 2),
            )
        if error > _ANGLE_TOL:
            raise ValueError("Cannot resolve half steps, reduce the longitude offset")

    if latitude:
        # Half-step extrapolation can overshoot an exact pole by round-off.
        if edges[0] < -np.pi / 2 - _ANGLE_TOL or edges[-1] > np.pi / 2 + _ANGLE_TOL:
            raise ValueError("Latitude cells extend beyond a pole")
        np.clip(edges, -np.pi / 2, np.pi / 2, out=edges)
    elif periodic and abs((edges[-1] - edges[0]) - _TURN) > _ANGLE_TOL:
        raise ValueError("Cannot resolve a full turn, reduce the longitude offset")
    elif edges[-1] - edges[0] > _TURN + _ANGLE_TOL:
        raise ValueError("Longitude cells span more than one turn")
    if not np.all(np.diff(edges) > 0):
        raise ValueError(f"Cannot resolve distinct {name} boundaries")
    bounds = np.column_stack((edges[:-1], edges[1:]))
    bounds.flags.writeable = False
    return bounds[::step]


@dataclass(frozen=True, slots=True, init=False, eq=False)
class SphericalCells:
    """Define spherical cells in the row and column order of a sampled grid.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Independent vectors of exact geocentric latitudes (positive north,
        within ±90°) and unwrapped east longitudes in angular units. Use
        e.g. 170° to 190° across the antimeridian. Supply at least two
        samples per axis, or one distinct meridian on a periodic grid.
    registration : {'centre', 'node'}
        Centres are equally spaced with half a step beyond each outer
        sample. Nodes may be unevenly spaced and bound the sampled domain
        at either end. In both cases interior edges bisect adjacent samples.
    latitude_order : {'northward', 'southward'}
        Required direction of successive rows.
    longitude_order : {'eastward', 'westward'}
        Required direction of successive columns.
    seam : {'open', 'periodic', 'repeated'}
        Open axes end at the regional limits above. A periodic axis covers
        one turn with distinct meridians. A repeated axis also supplies a
        copy of the first meridian one turn away in the final column.
        Both global conventions bisect the gap across the seam. Spacing
        and full turns are compared to within 1e-12 radians.

    Attributes
    ----------
    shape : tuple of int
        Input shape (latitude, longitude), including any repeated column.
    latitude_bounds, longitude_bounds : numpy.ndarray
        Read-only pairs in radians, south to north and west to east as
        for a spherical GridCell. Each distinct sample has one pair on
        its axis. The final repeated meridian has no separate cell.

    Raises
    ------
    TypeError, ValueError
        For missing units, masked or invalid angles, ambiguous conventions,
        inconsistent order or spacing, unresolved longitude half steps,
        or cells beyond a pole or one turn.

    Examples
    --------
    The two rows each occupy a hemisphere. The last column repeats the first.

    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import SphericalCells
    >>> grid = SphericalCells(
    ...     [-45, 45] * u.deg, [-180, 0, 180] * u.deg, registration="centre",
    ...     latitude_order="northward", longitude_order="eastward", seam="repeated",
    ... )
    >>> grid.shape
    (2, 3)
    >>> grid.area_fractions().round(12).tolist()
    [[0.25, 0.25], [0.25, 0.25]]
    """

    shape: tuple[int, int]
    registration: str
    latitude_order: str
    longitude_order: str
    seam: str
    latitude_bounds: np.ndarray
    longitude_bounds: np.ndarray

    def __init__(
        self,
        latitude,
        longitude,
        *,
        registration,
        latitude_order,
        longitude_order,
        seam,
    ):
        if not isinstance(registration, str) or registration not in ("centre", "node"):
            raise ValueError("Specify centre or node registration")
        if not isinstance(seam, str) or seam not in ("open", "periodic", "repeated"):
            raise ValueError("Specify an open, periodic or repeated longitude seam")
        phi, lam = _latitude(latitude), _exact(longitude, u.rad)
        lat = _bounds(phi, latitude_order, registration, latitude=True)
        lon = _bounds(lam, longitude_order, registration, latitude=False, seam=seam)

        object.__setattr__(self, "shape", (phi.size, lam.size))
        object.__setattr__(self, "registration", registration)
        object.__setattr__(self, "latitude_order", latitude_order)
        object.__setattr__(self, "longitude_order", longitude_order)
        object.__setattr__(self, "seam", seam)
        object.__setattr__(self, "latitude_bounds", lat)
        object.__setattr__(self, "longitude_bounds", lon)

    def area_fractions(self, rows=slice(None)):
        r"""Return each distinct cell's fraction of a full sphere.

        Parameters
        ----------
        rows : slice, optional
            Latitude rows to evaluate, by default all rows.

        Returns
        -------
        numpy.ndarray
            Dimensionless float64 areas in a new array of shape
            (selected rows, distinct meridians), in input order.

        Raises
        ------
        TypeError
            If the row selection is not a slice.

        Notes
        -----
        On a sphere of radius :math:`R`, the meridian and parallel
        arc elements are :math:`R\,d\phi` and :math:`R\cos\phi\,d\lambda`.
        Integrate their product in radians between the bounds and divide
        by the whole area :math:`4\pi R^2`. This gives

        .. math::

            a = \frac{(\lambda_E-\lambda_W)
                        (\sin\phi_N-\sin\phi_S)}{4\pi}.

        Factoring the sine difference into half angles avoids cancellation
        near a pole. No ellipsoidal area or time dependence is assumed.
        """
        if not isinstance(rows, slice):
            raise TypeError("Select latitude rows with a slice")
        south, north = self.latitude_bounds[rows].T
        west, east = self.longitude_bounds.T
        return _area_fraction(south[:, None], north[:, None], west, east)
