"""Resolve body-fixed samples on axes determined by dated positions."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from scipy.sparse import diags, eye

from thegeodesy.geometry import LocalFrame
from thegeodesy.metrology import Quantity, propagate

from ._components import TensorSamples, VectorSamples, rotate


def _angular_path(samples, matrices, derivatives):
    values = np.column_stack(
        [row.values.nominal.magnitude for row in samples.components]
    )
    if isinstance(samples, VectorSamples):
        return np.einsum("nij,nj->ni", derivatives, values)
    t = values.reshape(-1, 3, 3)
    # Rotating an isotropic tensor leaves it unchanged, including when
    # an angular response is unknown. Remove its common diagonal exactly.
    # Centre on the median to preserve small differences between two
    # axes even if the third diagonal entry is much larger.
    t -= np.median(values[:, ::4], axis=1)[:, None, None] * np.eye(3)
    left = derivatives @ t @ matrices.transpose(0, 2, 1)
    right = matrices @ t @ derivatives.transpose(0, 2, 1)
    return (left + right).reshape(-1, 9)


def local_components(samples, *, axes="ENU", pole_longitudes=None):
    """Resolve body-fixed vectors or tensors in the local axes at each site.

    Parameters
    ----------
    samples : VectorSamples or TensorSamples
        Components in the Cartesian frame of the sites.
    axes : {'ENU', 'NED'}, optional
        East, north, up (default) or north, east, down.
    pole_longitudes : mapping of str to pint.Quantity, optional
        Exact orientation meridian for each polar evaluation ID only.

    Returns
    -------
    tuple of ObservationVector
        Three components or nine row-major tensor entries in local order.
        Preserve evaluation IDs, masks, units and shared sources. The axes
        vary with the site coordinates, so these are component observations
        rather than samples in a fixed rotated frame.

    Raises
    ------
    TypeError, ValueError
        For incompatible axes, unknown sites or an undefined local frame.

    Notes
    -----
    For the Cartesian-to-local rotation R, differentiate R v or R T Rᵀ
    in both geodetic angles and add these paths to those of the Cartesian
    components before computing covariance.
    """
    if not isinstance(samples, VectorSamples | TensorSamples):
        raise TypeError("Expected vector or tensor samples")
    sites = samples.sites
    if samples.frame != sites.frame or axes == sites.frame:
        raise ValueError("Use body-fixed components and a distinct local frame")
    poles = {} if pole_longitudes is None else pole_longitudes
    if (
        not isinstance(poles, Mapping)
        or set(poles).difference(sites.ids)
        or any(x is None for x in poles.values())
    ):
        raise ValueError("Supply meridians by polar evaluation ID")
    frames = [
        LocalFrame(site.position, axes, poles.get(k))
        for k, site in sites.points.items()
    ]
    matrices = np.stack([f.matrix for f in frames])
    fixed = rotate(samples, matrices, frame=axes)
    if not any(f.origin.xyz.responses for f in frames):
        return fixed.components

    angles = [f.origin.geodetic for f in frames]
    derivatives = [f.matrix_derivatives for f in frames]
    paths = []
    for j in (0, 1):
        angle = Quantity.stack(pair[j] for pair in angles)
        jac = _angular_path(samples, matrices, np.stack([d[j] for d in derivatives]))
        paths.append((angle, jac))

    identity = eye(len(frames))
    return tuple(
        replace(
            row,
            values=propagate(
                row.values.nominal,
                (row.values, identity),
                *((angle, diags(jac[:, i])) for angle, jac in paths),
            ),
        )
        for i, row in enumerate(fixed.components)
    )
