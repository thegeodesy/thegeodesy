"""Direct degree-two tides from geometric point-mass positions."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from thegeodesy.metrology import Quantity, u

from ._level import _GM
from ._normal import _ACCEL, _POT, _values
from ._simple import _coordinates, _potential

_TERMS = ("zonal", "tesseral", "sectorial")


@dataclass(frozen=True, slots=True, eq=False)
class _Contribution:
    potential: u.Quantity
    gradient: u.Quantity
    hessian: u.Quantity


@dataclass(frozen=True, slots=True, eq=False)
class TidalField(_Contribution):
    """Direct tide and individual body contributions in Cartesian axes.

    Attributes
    ----------
    position : pint.Quantity
        Broadcast positions in metres, shape (..., 3).
    potential, gradient, hessian : pint.Quantity
        Total potential (m²/s²), acceleration (m/s²) and acceleration
        gradient (s⁻²) with respective shapes (...), (..., 3) and
        (..., 3, 3). Each trailing axis follows x, y, z.
    contributions : mapping
        Potential, gradient and Hessian with the same attributes, shapes
        and units for each body in input order.
    terms : tuple of str
        Selected orders in input order.
    """

    position: u.Quantity
    contributions: Mapping[str, _Contribution]
    terms: tuple[str, ...]


def _vector(value):
    xyz = _values(value, u.m)
    if xyz.shape[-1:] != (3,):
        raise ValueError("Expected Cartesian lengths of shape (..., 3)")
    return xyz


def _tensor(vector, gm, terms):
    # Keep extra precision where available through the final contraction.
    x, y, z = np.moveaxis(vector.astype(np.longdouble), -1, 0)
    distance = np.hypot(np.hypot(x, y), z)
    if np.any(distance == 0):
        raise ValueError("Body distance must be positive")
    x, y, z = x / distance, y / distance, z / distance
    scale = gm / distance / distance / distance
    h = np.zeros((*distance.shape, 3, 3), dtype=np.longdouble)
    if "zonal" in terms:
        a = ((z - x) * (z + x) + (z - y) * (z + y)) / 2
        h[..., 0, 0] = h[..., 1, 1] = -a
        h[..., 2, 2] = 2 * a
    if "tesseral" in terms:
        h[..., 0, 2] = h[..., 2, 0] = 3 * x * z
        h[..., 1, 2] = h[..., 2, 1] = 3 * y * z
    if "sectorial" in terms:
        b = 1.5 * (x - y) * (x + y)
        h[..., 0, 0] += b
        h[..., 1, 1] -= b
        h[..., 0, 1] = h[..., 1, 0] = 3 * x * y
    return h * scale[..., None, None]


def _evaluate(xyz, tensor):
    gradient = np.einsum("...ij,...j->...i", tensor, xyz)
    value = np.sum(xyz * gradient, axis=-1) / 2
    return _Contribution(
        value.astype(float) * _POT,
        gradient.astype(float) * _ACCEL,
        tensor.astype(float) * u.s**-2,
    )


def degree_two_tide(position, bodies, *, terms=_TERMS):
    r"""Evaluate the direct degree-two tide of external point masses.

    Parameters
    ----------
    position : pint.Quantity
        Finite Cartesian lengths (..., 3) from the common centre, in
        right-handed x, y, z order. The centre itself is allowed.
    bodies : mapping
        Ordered names to pairs of exact shared-registry Pint quantities.
        Supply a non-zero body position (..., 3) from the same centre in
        the same axes at simultaneous instants and positive scalar GM
        (m³/s²). Leading axes broadcast together. Equal axes pair samples.
    terms : sequence of str, optional
        Non-empty subset of zonal, tesseral and sectorial (orders 0, 1
        and 2 about z), each at most once. All three by default.

    Returns
    -------
    TidalField
        Total and per-body positive-convention potential (m²/s²), gradient
        (m/s²) and Hessian (s⁻²) on the broadcast positions.

    Raises
    ------
    TypeError, ValueError
        For invalid quantities, shapes, names, empty bodies or invalid orders.
    FloatingPointError
        If field evaluation overflows or underflows.

    Notes
    -----
    For body vector :math:`d e` with unit direction :math:`e` and
    :math:`\mu=GM`, insert :math:`P_2(t)=(3t^2-1)/2` and
    :math:`t=e^T x/|x|` into the degree-two term of [1]_. This gives

    .. math::

        V = x^T H x/2, \quad \nabla V = H x, \quad
        H = \mu(3ee^T-I)/d^3.

    The horizontal diagonal mean and zz entry are invariant under rotation
    about z. The xz and yz pair rotates once and the horizontal traceless
    remainder rotates twice, giving the three orders even at the poles.
    The expansion requires :math:`|x|<d` and truncation is useful for
    :math:`|x|\ll d`. The polynomial is evaluated without a range check.
    No ephemeris, time conversion or deformation response is included.

    References
    ----------
    .. [1] Auclair-Desrotour, P., Boué, G. and Loire, B. (2025).
       Anisotropic tidal dissipation in misaligned planetary systems.
       Astronomy & Astrophysics 694, A53, Eq. (G.1).
       https://doi.org/10.1051/0004-6361/202453019

    Examples
    --------
    A synthetic mass on the x axis stretches the field along x.

    >>> from thegeodesy import u
    >>> from thegeodesy.gravity import degree_two_tide
    >>> sources = {"A": ([100, 0, 0]*u.m, 1e6*u.m**3/u.s**2)}
    >>> degree_two_tide([1, 0, 0]*u.m, sources).gradient.magnitude.tolist()
    [2.0, 0.0, 0.0]
    """
    with np.errstate(all="raise"):
        return _field(position, bodies, terms)


def _field(position, bodies, terms, site_count=None):
    if not isinstance(terms, (tuple, list)) or not terms:
        raise ValueError("Select one or more tidal orders")
    terms = tuple(terms)
    if any(not isinstance(t, str) or t not in _TERMS for t in terms) or len(
        set(terms)
    ) != len(terms):
        raise ValueError("Expected distinct zonal, tesseral or sectorial terms")
    if not isinstance(bodies, Mapping) or not bodies:
        raise ValueError("Supply a non-empty mapping of bodies")
    xyz = _vector(position)
    tensors = {}
    for name, pair in bodies.items():
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError("Expected a non-empty body name")
        vector, mass = pair
        gm = _values(mass, _GM)
        if gm.shape or gm <= 0:
            raise ValueError("Expected a positive scalar GM")
        coords = _vector(vector)
        if site_count is not None and coords.shape not in ((3,), (site_count, 3)):
            raise ValueError("Supply one body vector or one per site")
        tensors[name] = _tensor(coords, gm, terms)

    shape = np.broadcast_shapes(
        xyz.shape[:-1], *(h.shape[:-2] for h in tensors.values())
    )
    xyz = np.broadcast_to(xyz, (*shape, 3))
    contributions = {
        name: _evaluate(xyz, np.broadcast_to(h, (*shape, 3, 3)))
        for name, h in tensors.items()
    }
    total = _evaluate(xyz, np.broadcast_to(sum(tensors.values()), (*shape, 3, 3)))
    return TidalField(
        total.potential,
        total.gradient,
        total.hessian,
        xyz * u.m,
        MappingProxyType(contributions),
        terms,
    )


def sample_tide(sites, bodies, *, body, frame, terms=_TERMS):
    r"""Sample the direct tide at ordered, dated sites.

    Parameters
    ----------
    sites : FieldSites
        Positions relative to the central body in body-fixed x, y, z axes.
    bodies : mapping
        Exact Pint inputs as in `degree_two_tide`. Supply one vector (3,)
        per body or (N, 3) vectors explicitly in site order at site epochs.
    body, frame : str
        Central body and frame of the supplied geometry, matching the sites.
    terms : sequence of str, optional
        Distinct orders as in `degree_two_tide`, defaulting to all three.

    Returns
    -------
    ScalarDerivatives
        Potential (m²/s²), gradient (m/s²) and Hessian (s⁻²) in the site
        frame with evaluation identities preserved. For exact sources,
        first-order site effects are :math:`dV=(Hx)^T dx`,
        :math:`d(\nabla V)=H dx` and :math:`dH=0`.

    Raises
    ------
    TypeError, ValueError
        For inconsistent geometry, invalid orders or invalid sources.
    FloatingPointError
        If field evaluation overflows or underflows.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.fields import FieldSites
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.gravity import sample_tide
    >>> from thegeodesy.referencing import Epoch
    >>> sphere = Ellipsoid("sphere", "test", 1*u.m, 0)
    >>> p = Position([1, 0, 0]*u.m, sphere, "F", Epoch(2451545, scale="tt"))
    >>> sites = FieldSites({"visit": Site("A", p)})
    >>> sources = {"B": ([100, 0, 0]*u.m, 1e6*u.m**3/u.s**2)}
    >>> field = sample_tide(sites, sources, body="test", frame="F")
    >>> field.samples.rows.values.nominal.magnitude.tolist()
    [1.0]
    """
    xyz = _coordinates(sites, body)
    if frame != sites.frame:
        raise ValueError("Source frame must match the site frame")
    position = np.stack([x.nominal.m_as(u.m) for x in xyz], axis=-1) * u.m
    with np.errstate(all="raise"):
        field = _field(position, bodies, terms, len(sites.ids))
    dx = tuple(x.with_nominal(0 * x.nominal) for x in xyz)

    def linear(value, coefficients):
        result = Quantity.exact(value)
        for i, delta in enumerate(dx):
            result = result + delta * coefficients[:, i]
        return result

    potential = linear(field.potential, field.gradient)
    gradient = tuple(
        linear(field.gradient[:, i], field.hessian[:, i, :]) for i in range(3)
    )
    upper = tuple(
        Quantity.exact(field.hessian[:, i, j]) for i in range(3) for j in range(i, 3)
    )
    return _potential(sites, potential, gradient, upper)
