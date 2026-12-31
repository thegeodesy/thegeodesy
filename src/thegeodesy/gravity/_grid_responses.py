"""Signed forward and transpose responses on labelled geodetic grids."""

from typing import NamedTuple

import numpy as np

from thegeodesy import u
from thegeodesy.fields import FieldGrid
from thegeodesy.geometry._position import _radii
from thegeodesy.numerics import (
    AngularField,
    Harmonics,
    harmonic_size,
    synthesis_adjoint,
)
from thegeodesy.numerics._coefficients import _real

from ._harmonics import _parameters, _powers, harmonic_field
from ._level import _GM, _RATE
from ._normal import _ACCEL, _POT, _values
from ._observations import _radial_gradient
from ._sampling import evaluate_harmonics
from ._tensor import harmonic_tensor, spherical_frame


class GridFieldResponse(NamedTuple):
    """Potential, normal-frame vector, radial curvature and optional magnitude."""

    potential: u.Quantity | np.ndarray
    normal_outward: u.Quantity | np.ndarray
    normal_north: u.Quantity | np.ndarray
    east: u.Quantity | np.ndarray
    radial_second: u.Quantity | np.ndarray
    magnitude: u.Quantity | np.ndarray | None = None


class GridParameterPullback(NamedTuple):
    """Packed coefficient and original coordinate-axis cotangents."""

    coefficients: Harmonics
    latitude: np.ndarray
    longitude: np.ndarray
    height: np.ndarray


def _direction(value, original, unit, shape, axis):
    if value is None:
        return np.broadcast_to(0.0, shape)
    data = _values(value, unit)
    if data.shape != original.shape:
        raise ValueError("Direction must match the original coordinate shape")
    if data.ndim == 1:
        data = data[:, None] if axis == 0 else data[None, :]
    return np.broadcast_to(data, shape)


def _reduce(values, original, axis):
    # Transpose the exact broadcasting used by the grid support.
    if original.ndim == 0:
        return np.asarray(values.sum())
    if original.ndim == 1:
        return values.sum(axis=1 if axis == 0 else 0)
    if original.shape[1] == 1 and values.shape[1] != 1:
        return values.sum(axis=1, keepdims=True)
    return values


class HarmonicGridLinearisation:
    r"""Linearise a physical field at a fixed labelled geodetic grid.

    Parameters
    ----------
    coefficients : Harmonics
        Dimensionless canonical nominal coefficients.
    support : FieldGrid
        Exact geodetic coordinates, labelled axes, frame and exclusion mask.
    gm, reference_radius, omega, block_size
        Physical parameters and paired block size as in harmonic_field.
    magnitude : bool, optional
        Include the derivative of the acceleration norm. Default False.
        A zero norm at an active node is then invalid.

    Attributes
    ----------
    evaluation : HarmonicGridEvaluation
        Nominal field with all three physical quantities. The mask excludes
        nodes only from the differential map, not from nominal evaluation.

    Notes
    -----
    Apply a signed coefficient mode and coordinate directions with
    :meth:`apply`; :meth:`transpose` is its Euclidean transpose in SI
    numerical magnitudes, not an inverse or quadrature analysis. The normal
    vector includes both terms in d(Bg) = B H dx + dB g, where B rotates
    Cartesian vectors to outward-normal, geodetic north and east axes.
    For fixed ellipsoid, dx/d(phi, lambda, h) has columns
    (M+h) north, (N+h) cos(phi) east, and up. At a pole these are meridian
    limits; feasible latitude perturbations are one-sided. Longitude
    changes the local frame even where its position derivative vanishes.
    Radial curvature is the derivative of the scalar V_rr, not a fixed
    Cartesian third tensor component. Rotation is included in the position
    derivative but not in coefficient perturbations.

    No coefficient-by-site matrix is retained; the paired transpose uses
    bounded blocks and accumulates duplicate samples and shared axis
    coordinates. Extreme-range derivative and adjoint evaluation remains
    limited by the existing tensor and angular adjoint kernels.
    """

    def __init__(
        self,
        coefficients,
        support,
        *,
        gm,
        reference_radius,
        omega=None,
        block_size=64,
        magnitude=False,
    ):
        if not isinstance(support, FieldGrid):
            raise TypeError("Supply a FieldGrid")
        if type(magnitude) is not bool:
            raise TypeError("magnitude must be a bool")
        mass, a, rate = _parameters(
            coefficients, gm, reference_radius, omega, block_size
        )
        self._coefficients = coefficients
        self._mass, self._a, self._rate = mass, a, rate
        self._block_size = int(block_size)
        self._magnitude = magnitude
        self._options = dict(
            gm=mass * _GM, reference_radius=a * u.m, block_size=block_size
        )
        self.evaluation = evaluate_harmonics(
            coefficients,
            support,
            omega=omega,
            quantities=("potential", "vector", "radial_second"),
            **self._options,
        )
        self._active = np.flatnonzero(~support.mask.ravel())
        if magnitude and np.any(
            self.evaluation.field.magnitude.m_as(_ACCEL).flat[self._active] == 0
        ):
            raise ValueError("Acceleration magnitude is not differentiable at zero")

    def _blocks(self):
        for first in range(0, len(self._active), self._block_size):
            yield self._active[first : first + self._block_size]

    def _geometry(self, index):
        ev = self.evaluation
        phi = ev.geodetic_latitude.m_as(u.rad).flat[index]
        lat = ev.latitude.m_as(u.rad).flat[index]
        lon = ev.longitude.m_as(u.rad).flat[index]
        radius = ev.radius.m_as(u.m).flat[index]
        height = ev.height.m_as(u.m).flat[index]
        angles = lat * u.rad, lon * u.rad, radius * u.m
        spherical = spherical_frame(*angles[:2])
        normal = spherical_frame(phi * u.rad, lon * u.rad)
        rotation = normal @ spherical.swapaxes(-1, -2)
        local = np.column_stack([v.m_as(_ACCEL).flat[index] for v in ev.field[1:4]])
        gravity = np.einsum("nji,nj->ni", spherical, local)
        projected = np.einsum("nij,nj->ni", normal, gravity)
        direction = None
        if self._magnitude:
            direction = projected / np.hypot.reduce(projected, axis=-1)[:, None]
        return (
            phi,
            lat,
            lon,
            radius,
            height,
            angles,
            spherical,
            normal,
            rotation,
            gravity,
            projected,
            direction,
        )

    def _coordinate_rows(self, geometry):
        (
            phi,
            lat,
            lon,
            radius,
            height,
            angles,
            spherical,
            normal,
            _,
            gravity,
            projected,
            direction,
        ) = geometry
        m, n = _radii(self.evaluation.support.ellipsoid, phi)
        cos = np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
        sin = np.sin(phi)
        dx = np.stack(
            (
                (m + height)[:, None] * normal[:, 1],
                ((n + height) * cos)[:, None] * normal[:, 2],
                normal[:, 0],
            ),
            axis=-1,
        )
        tensor = harmonic_tensor(
            self._coefficients, *angles, omega=self._rate * _RATE, **self._options
        ).m_as(u.s**-2)
        cart = spherical.swapaxes(-1, -2) @ tensor @ spherical
        vector = normal @ cart @ dx
        # Derivative of the rotating normal-frame axes, at fixed Cartesian g.
        up, north, east = projected.T
        vector[:, :, 0] += np.column_stack((north, -up, np.zeros_like(up)))
        vector[:, :, 1] += np.column_stack(
            (cos * east, -sin * east, -cos * up + sin * north)
        )
        rg = _radial_gradient(
            self._coefficients, lat, lon, radius, self._mass, self._a, self._block_size
        )
        c = np.where(abs(lat) == np.pi / 2, 0.0, np.cos(lat))
        rg[:, 1] -= 2 * self._rate**2 * np.sin(lat) * c / radius
        rr_cart = np.einsum("nji,nj->ni", spherical, rg)
        pot = np.einsum("ni,nij->nj", gravity, dx)
        rr = np.einsum("ni,nij->nj", rr_cart, dx)
        rows = np.concatenate((pot[:, None, :], vector, rr[:, None, :]), axis=1)
        if direction is not None:
            rows = np.concatenate(
                (rows, np.einsum("ni,nij->nj", direction, vector)[:, None, :]), axis=1
            )
        return rows

    def apply(
        self, coefficient_mode=None, *, latitude=None, longitude=None, height=None
    ):
        """Return signed field perturbations in the labelled grid shape.

        Parameters
        ----------
        coefficient_mode : Harmonics, optional
            Canonical coefficient direction of degree at most the nominal
            degree. None means zero.
        latitude, longitude, height : pint.Quantity, optional
            Directions with the original support coordinate shapes, in
            angular or length units. Omit for zero. One latitude-axis
            perturbation affects its complete row, one longitude-axis
            perturbation affects its complete column, and a shared height
            affects all its broadcast nodes.

        Returns
        -------
        GridFieldResponse
            Potential (m²/s²), normal outward/north/east (m/s²), radial
            second (s⁻²), and optional magnitude (m/s²). The excluded
            nodes are zero linear responses; the nominal mask is available
            in evaluation.support.

        Raises
        ------
        FloatingPointError
            If the field response overflows or becomes non-finite.

        Examples
        --------
        >>> from thegeodesy.geometry import Ellipsoid
        >>> grid = FieldGrid([0]*u.deg, [0]*u.deg, 0*u.m,
        ...                  Ellipsoid("sphere","Earth",2*u.m,0), "F")
        >>> lin = HarmonicGridLinearisation(Harmonics([1],[0]), grid,
        ...                                 gm=4*u.m**3/u.s**2,
        ...                                 reference_radius=2*u.m)
        >>> lin.apply(height=1*u.m).potential.magnitude.tolist()
        [[-1.0]]
        """
        if coefficient_mode is not None and (
            not isinstance(coefficient_mode, Harmonics)
            or coefficient_mode.degree > self._coefficients.degree
        ):
            raise ValueError("Invalid harmonic direction")
        support = self.evaluation.support
        directions = tuple(
            _direction(v, q, unit, support.shape, axis)
            for v, q, unit, axis in (
                (latitude, support.latitude, u.rad, 0),
                (longitude, support.longitude, u.rad, 1),
                (height, support.height, u.m, 0),
            )
        )
        size = 6 if self._magnitude else 5
        out = np.zeros((size, *support.shape))
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for ix in self._blocks():
                geo = self._geometry(ix)
                values = np.zeros((len(ix), size))
                if coefficient_mode is not None:
                    f = harmonic_field(
                        coefficient_mode,
                        *geo[5],
                        quantities=("potential", "vector", "radial_second"),
                        **self._options,
                    )
                    v = np.stack([q.m_as(_ACCEL) for q in f[1:4]], axis=-1)
                    vector = np.einsum("nij,nj->ni", geo[8], v)
                    values[:, :5] = np.column_stack(
                        (f.potential.m_as(_POT), vector, f.radial_second.m_as(u.s**-2))
                    )
                    if self._magnitude:
                        values[:, 5] = np.einsum("ni,ni->n", geo[-1], vector)
                delta = np.column_stack([d.flat[ix] for d in directions])
                if np.any(delta):
                    values += np.einsum("nij,nj->ni", self._coordinate_rows(geo), delta)
                # einsum can produce infinities without signalling overflow.
                if not np.isfinite(values).all():
                    raise FloatingPointError("Non-finite grid field response")
                for j in range(size):
                    out[j].flat[ix] = values[:, j]
        return GridFieldResponse(
            out[0] * _POT,
            *(v * _ACCEL for v in out[1:4]),
            out[4] / u.s**2,
            out[5] * _ACCEL if self._magnitude else None,
        )

    def transpose(self, weights):
        """Apply the transpose to grid-shaped real numerical cotangents.

        Parameters
        ----------
        weights : GridFieldResponse
            Plain finite arrays, each with the grid shape, dual to the
            SI magnitudes returned by apply. Supply None for an omitted
            magnitude channel. Excluded entries contribute zero.

        Returns
        -------
        GridParameterPullback
            Canonical packed coefficient gradient and numerical gradients
            with the original latitude, longitude and height shapes,
            dual to radians, radians and metres respectively. No area or
            inverse-variance weighting is implicit. Repeated geometry
            contributes at every unmasked node; broadcasting is transposed
            by summation, including repeated seams.

        Raises
        ------
        FloatingPointError
            If a coordinate contribution or its sum becomes non-finite.
        """
        if not isinstance(weights, GridFieldResponse):
            raise TypeError("Supply GridFieldResponse cotangents")
        support = self.evaluation.support
        if any(v is None for v in weights[:5]):
            raise ValueError("Supply all five physical cotangent channels")
        if (weights.magnitude is None) != (not self._magnitude):
            raise ValueError("Cotangent magnitude channel must match the linearisation")
        channels = [_real(v) for v in weights if v is not None]
        if any(v.shape != support.shape for v in channels):
            raise ValueError("Cotangents must match the grid shape")
        degree = self._coefficients.degree
        c, s = np.zeros((2, harmonic_size(degree)))
        coordinates = np.zeros((3, *support.shape))
        n = np.arange(degree + 1) + 1
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for ix in self._blocks():
                geo = self._geometry(ix)
                _, lat, lon, r, *_ = geo
                w = np.column_stack([q.flat[ix] for q in channels])
                if not np.any(w):
                    continue
                coord = np.einsum("ni,nij->nj", w, self._coordinate_rows(geo))
                if not np.isfinite(coord).all():
                    raise FloatingPointError("Non-finite grid coordinate pullback")
                for j in range(3):
                    coordinates[j].flat[ix] = coord[:, j]
                vector = w[:, 1:4].copy()
                if self._magnitude:
                    vector += w[:, 5, None] * geo[-1]
                spherical = np.einsum("nji,nj->ni", geo[8], vector)
                power = _powers(degree, self._a, r)
                v = self._mass / r
                g = v / r
                parts = (
                    (w[:, 0] * v, power),
                    (-spherical[:, 0] * g, power * n),
                    (
                        AngularField(
                            np.zeros_like(v), spherical[:, 1] * g, spherical[:, 2] * g
                        ),
                        power,
                    ),
                    (w[:, 4] * g / r, power * n * (n + 1)),
                )
                for y, weight in parts:
                    result = synthesis_adjoint(
                        y,
                        degree,
                        lat,
                        lon,
                        degree_weights=weight,
                        block_size=self._block_size,
                    )
                    c += result.cosine
                    s += result.sine

            return GridParameterPullback(
                Harmonics(c, s),
                _reduce(coordinates[0], support.latitude, 0),
                _reduce(coordinates[1], support.longitude, 1),
                _reduce(coordinates[2], support.height, 0),
            )
