"""Offline coordinate operations on dated, unit-bearing points."""

from dataclasses import dataclass, replace

import erfa
import numpy as np
from pyproj import CRS, Transformer, database, network, proj_version_str
from pyproj.transformer import AreaOfInterest, TransformerGroup

from thegeodesy.geometry._position import _measurement
from thegeodesy.metrology import Quantity, magnitude_in, propagate, u

from ._epochs import Epoch
from .heights import Height, VerticalReference

__all__ = ["CoordinateOperation", "TransformedPoint", "transform"]


@dataclass(frozen=True, slots=True)
class CoordinateOperation:
    """Applied EPSG systems, PROJ pipeline, grid names and version.

    Accuracy is the published operation accuracy in metres, or None
    if unknown. It is separate from propagated coordinate uncertainty.
    """

    source: int
    target: int
    description: str
    pipeline: str
    grids: tuple[str, ...]
    version: str
    epsg_version: str | None
    accuracy: float | None
    decimal_year: float


@dataclass(frozen=True, slots=True, eq=False)
class TransformedPoint:
    """Point in target XY order, at the unaltered input coordinate epoch.

    Geographic XY are east longitude and geodetic latitude in degrees.
    Projected XY are easting and northing in metres. Geocentric XYZ are
    metres. Geographic Z is an ellipsoidal Height. Two-dimensional
    operations have no Z or tide declaration.
    """

    x: Quantity
    y: Quantity
    z: Height | Quantity | None
    epoch: Epoch
    tide: str | None
    operation: CoordinateOperation


def _crs(code):
    if type(code) is not int or code <= 0:
        raise ValueError("Specify a positive EPSG code")
    crs = CRS.from_epsg(code)
    axes = crs.axis_info
    directions = tuple(a.direction for a in axes)
    if (
        crs.is_compound
        or crs.prime_meridian is None
        or crs.prime_meridian.longitude != 0
    ):
        raise ValueError("Expected a Greenwich geographic, projected or geocentric CRS")
    if crs.is_geographic and directions in (
        ("north", "east"),
        ("east", "north"),
        ("north", "east", "up"),
        ("east", "north", "up"),
    ):
        units = (u.deg, u.deg) + (u.m,) * (len(axes) - 2)
    elif crs.is_projected and directions in (("east", "north"), ("north", "east")):
        units = (u.m, u.m)
    elif crs.is_geocentric and directions == (
        "geocentricX",
        "geocentricY",
        "geocentricZ",
    ):
        units = (u.m,) * 3
    else:
        raise ValueError("Unsupported CRS or axis directions")
    if any(
        a.unit_name != ("degree" if unit == u.deg else "metre")
        for a, unit in zip(axes, units, strict=True)
    ):
        raise ValueError("Expected CRS axes in degrees or metres")
    return crs, units


def _year(epoch):
    if not isinstance(epoch, Epoch) or epoch.shape:
        raise ValueError("Supply a scalar coordinate epoch")
    utc = replace(epoch.to_scale("utc"), precision=9)
    year = int(utc.isoformat()[:4])
    start = Epoch.from_iso(f"{year:04}-01-01T00:00:00", scale="utc")
    end = Epoch.from_iso(f"{year + 1:04}-01-01T00:00:00", scale="utc")
    return year + float((utc - start).nanoseconds) / float((end - start).nanoseconds)


def _location(crs, values):
    if crs.is_projected:
        inverse = Transformer.from_crs(
            crs, crs.geodetic_crs, always_xy=True, allow_ballpark=False
        )
        lon, lat = inverse.transform(*values, errcheck=True)
        # Inverse projections may wrap invalid eastings by a full revolution.
        check = inverse.transform(lon, lat, direction="INVERSE", errcheck=True)
        if not np.allclose(check, values, rtol=0, atol=1e-5):
            raise ValueError("Projected coordinates outside the invertible area")
        return lon, lat
    ell = crs.ellipsoid
    if crs.is_geocentric:
        if not np.any(values):
            raise ValueError("The geocentre has no geographic location")
        lon, lat, height = erfa.gc2gde(
            ell.semi_major_metre,
            1 / ell.inverse_flattening if ell.inverse_flattening else 0.0,
            values,
        )
        xy = np.degrees(lon), np.degrees(lat)
    elif len(values) == 3:
        xy = values[:2]
        height = values[2]
    else:
        return values[:2]
    if height <= -(ell.semi_minor_metre**2) / ell.semi_major_metre:
        raise ValueError("Outside the regular geodetic domain")
    return xy


def _inside(area, lon, lat):
    if area is None:
        return True
    w, s, e, n = area.bounds
    # Allow inverse-projection roundoff of about 0.1 micrometre at a boundary.
    eps = 1e-12
    return s - eps <= lat <= n + eps and (
        w - eps <= lon <= e + eps if w <= e else lon >= w - eps or lon <= e + eps
    )


def _select(src, dst, lon, lat, description):
    if not (-180 <= lon <= 180 and -90 <= lat <= 90) or not _inside(
        src.area_of_use, lon, lat
    ):
        raise ValueError("Outside source area of use")
    box = AreaOfInterest(
        max(-180, lon - 1e-7),
        max(-90, lat - 1e-7),
        min(180, lon + 1e-7),
        min(90, lat + 1e-7),
    )
    group = TransformerGroup(
        src, dst, area_of_interest=box, always_xy=True, allow_ballpark=False
    )
    candidates = [
        op
        for op in group.transformers
        if _inside(op.area_of_use, lon, lat)
        and (description is None or description == op.description)
    ]
    if not group.best_available or not candidates:
        missing = sorted(
            {
                grid.short_name
                for op in group.unavailable_operations
                for grid in op.grids
                if not grid.available
            }
        )
        raise ValueError(f"Operation unavailable offline. Missing grids: {missing}")
    if len(candidates) != 1:
        raise ValueError(
            f"Specify one operation by description: {[op.description for op in candidates]}"
        )
    op = candidates[0]
    if src.datum != dst.datum and (
        op.definition.startswith("proj=noop")
        or any(
            step.type_name == "Transformation"
            and "+proj=noop" in (step.to_proj4() or "").split()
            for step in op.operations
        )
    ):
        raise ValueError("Refusing a frame change by relabelling")
    return op


def _jacobian(evaluate, values, inputs, geographic):
    jac = np.zeros((len(values), len(values)))
    for i, quantity in enumerate(inputs):
        if not quantity.responses:
            continue
        step = 1e-5 if quantity.nominal.units == u.deg else 1.0
        delta = np.zeros_like(values)
        delta[i] = step

        def central(d, i=i):
            diff = evaluate(values + d) - evaluate(values - d)
            if geographic and abs(diff[0]) > 180:
                raise ValueError("Longitude discontinuity in coordinate uncertainty")
            return diff / (2 * d[i])

        coarse = central(delta)
        fine = central(delta / 2)
        # Compare in metres per metre at an equatorial angular scale.
        scales = np.ones(len(values))
        if geographic:
            scales[:2] = 111320
        if not np.allclose(
            fine * scales * step, coarse * scales * step, rtol=1e-5, atol=1e-7
        ):
            raise ValueError("Unstable local coordinate derivative")
        jac[:, i] = fine
    return jac


def transform(x, y, *, source, target, epoch, z=None, tide=None, operation=None):
    """Transform a point offline using a single identified PROJ operation.

    Parameters
    ----------
    x, y : Quantity or pint.Quantity
        East longitude and latitude, easting and northing, or geocentric
        X and Y. Supply angular or length units. Plain values with units
        are exact. Longitudes must be within [-180, 180] degrees.
    source, target : int
        EPSG codes of equal dimension with metre or degree axes.
    epoch : Epoch
        Scalar observation epoch. Fractional years use elapsed SI seconds
        in the UTC calendar year. No station motion is applied.
    z : Height or quantity, optional
        For geographic 3D supply an ellipsoidal Height with datum
        'EPSG:<source>'. For geocentric coordinates supply Z with length
        units. Omit for 2D. No vertical datum change is inferred.
    tide : str, optional
        Permanent tide convention for geocentric input only. The output
        retains the declaration. No tide correction is made.
    operation : str, optional
        Exact PROJ description to distinguish available operations.

    Returns
    -------
    TransformedPoint
        Coordinates in XY order with operation provenance. The input
        uncertainty propagates as J C J.T at fixed epoch and fixed model
        parameters. Centred differences at two scales (1 m or 0.00001
        degrees and half that step) require a locally smooth map.
        This interface targets terrestrial points. The PROJ inverse
        from geocentric to geographic coordinates can lose height
        accuracy at orbital altitudes.

    Raises
    ------
    ValueError
        For incompatible dimensions, unsupported axes, enabled networking,
        missing grids, ambiguous operations or invalid areas.
    pyproj.exceptions.ProjError
        If EPSG lookup or numerical transformation fails.

    References
    ----------
    PROJ, Coordinate operations, https://proj.org/en/stable/operations/
    pyproj, TransformerGroup, https://pyproj4.github.io/pyproj/stable/api/transformer.html

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.referencing import Epoch
    >>> t = Epoch.from_iso("2020-01-01T00:00:00", scale="utc")
    >>> p = transform(-105*u.deg, 40*u.deg, source=4326, target=32613, epoch=t)
    >>> round(float(p.x.nominal.m_as(u.m)))
    500000
    """
    if network.is_network_enabled():
        raise ValueError("Disable PROJ networking for offline operations")
    src, units = _crs(source)
    dst, out_units = _crs(target)
    year = _year(epoch)
    if len(units) != len(out_units) or (z is None) != (len(units) == 2):
        raise ValueError("Coordinate dimensions must match both systems")
    if tide is not None:
        if not src.is_geocentric:
            raise ValueError("Declare tide separately only for geocentric input")
        tide = VerticalReference("ellipsoidal", f"EPSG:{source}", tide).tide
    if src.is_geographic and z is not None:
        if (
            not isinstance(z, Height)
            or z.reference.kind != "ellipsoidal"
            or z.reference.datum != f"EPSG:{source}"
        ):
            raise ValueError("Supply ellipsoidal height in the source CRS")
        tide = z.reference.tide
        z = z.values

    raw = (x, y) if z is None else (x, y, z)
    inputs = []
    for value, unit in zip(raw, units, strict=True):
        magnitude_in(value.nominal if isinstance(value, Quantity) else value, unit)
        inputs.append(_measurement(value, unit))
    values = np.array([q.nominal.magnitude for q in inputs], dtype=float)
    lon, lat = _location(src, values)
    op = _select(src, dst, lon, lat, operation)
    grids = {g.short_name for step in op.operations for g in step.grids}
    for token in op.definition.split():
        key, _, names = token.partition("=")
        if key in {"grids", "nadgrids", "geoidgrids"}:
            grids.update(names.split(","))
    info = CoordinateOperation(
        source,
        target,
        op.description,
        op.definition,
        tuple(sorted(grids)),
        proj_version_str,
        database.get_database_metadata("EPSG.VERSION"),
        op.accuracy if op.accuracy >= 0 else None,
        year,
    )

    def evaluate(v):
        return np.asarray(op.transform(*v, tt=year, errcheck=True)[:-1])

    nominal = evaluate(values)
    if not _inside(dst.area_of_use, *_location(dst, nominal)):
        raise ValueError("Outside target area of use")
    jac = _jacobian(evaluate, values, inputs, dst.is_geographic)
    result = [
        propagate(v * unit, *[(q, [[d]]) for q, d in zip(inputs, row, strict=True)])
        for v, unit, row in zip(nominal, out_units, jac, strict=True)
    ]
    height = result[2] if len(result) == 3 else None
    if dst.is_geographic and height is not None:
        height = Height(
            height, VerticalReference("ellipsoidal", f"EPSG:{target}", tide)
        )
    return TransformedPoint(result[0], result[1], height, epoch, tide, info)
