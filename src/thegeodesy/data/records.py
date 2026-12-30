"""Versioned data-only exchange of observations, geometry and measurements."""

import json
import math
import os
from collections.abc import Mapping
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

import numpy as np

from thegeodesy.geometry import (
    DirectedEndpoints,
    Ellipsoid,
    GridCell,
    Line,
    Position,
    Site,
)
from thegeodesy.metrology import (
    Quantity,
    QuantityState,
    SourceEffect,
    SourceRegistry,
    u,
)
from thegeodesy.referencing import Epoch, epoch_record, restore_epoch
from thegeodesy.referencing.heights import Height, HeightOffset, VerticalReference
from thegeodesy.referencing.stations import (
    HeightAboveMark,
    LocalTie,
    StationHistory,
    StationSegment,
)

from ._datasets import DatasetFile, DatasetManifest
from ._observations import ObservationVector
from .spatial import LocatedObservations

__all__ = ["load_record", "restore_record", "save_record", "scientific_record"]

# Explicit schema. Never resolve a module, class, path or expression from a file.
_CLASSES = {
    cls.__name__: cls
    for cls in (
        Position,
        DatasetFile,
        DatasetManifest,
        Site,
        DirectedEndpoints,
        Line,
        ObservationVector,
        LocatedObservations,
        StationSegment,
        StationHistory,
        LocalTie,
        HeightAboveMark,
        Height,
        HeightOffset,
        VerticalReference,
    )
}
_DTYPES = {
    dtype.name: dtype
    for dtype in map(
        np.dtype, ("f2", "f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8")
    )
}
_UNITS = {
    u.get_name(name): u.Unit(name)
    for name in (
        "km m cm mm um nm ft s ms us ns minute hour day year Hz rad deg arcmin "
        "arcsec mas Gal mGal uGal nGal Eotvos mE uE gpu Pa hPa kPa mmHg K degC "
        "delta_degC percent ppm ppb kg g A mol cd count"
    ).split()
}


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _checksum(data):
    return sha256(_json(data).encode("ascii")).hexdigest()


def _state(state):
    unit = dict(state.nominal.units._units)
    _restore_unit(unit)
    dtype = state.nominal.magnitude.dtype.name
    if dtype not in _DTYPES:
        raise ValueError("Unsupported nominal dtype")
    effects = []
    for effect in state.effects:
        key = effect.key
        identity = [str(key)] if isinstance(key, UUID) else [str(key[0]), *key[1:]]
        effects.append(
            dict(
                key=identity,
                name=effect.name,
                known=effect.known,
                width=effect.width,
                data=effect.data.tolist(),
                indices=effect.indices.tolist(),
                indptr=effect.indptr.tolist(),
            )
        )
    return dict(
        unit=unit,
        dtype=dtype,
        magnitude=state.nominal.magnitude.tolist(),
        effects=effects,
        origin=None if state.origin is None else _state(state.origin),
    )


def _numbers(data, *, integral=False):
    types = (int,) if integral else (int, float)
    if not isinstance(data, list) or not all(type(n) in types for n in data):
        raise ValueError("Expected a numeric vector")
    return np.asarray(data, dtype=np.int64 if integral else None)


def _restore_unit(tokens):
    unit = u.dimensionless
    for name, power in tokens.items():
        if (
            name not in _UNITS
            or type(power) not in (float, int)
            or not math.isfinite(power)
            or abs(power) > 32
        ):
            raise ValueError("Invalid exchange unit")
        unit *= _UNITS[name] ** power
    return unit


def _restore_state(data, *, original=False):
    unit = _restore_unit(data["unit"])
    magnitude = data["magnitude"]
    # Preserve the precision at which a conversion was originally evaluated.
    dtype = _DTYPES[data["dtype"]]
    if dtype.kind in "iu":
        # Inspect JSON integers before array inference can promote a small
        # change and a large unsigned level to binary64 and lose low bits.
        bounds = np.iinfo(dtype)
        items = magnitude if isinstance(magnitude, list) else (magnitude,)
        if not all(type(n) is int and bounds.min <= n <= bounds.max for n in items):
            raise ValueError("Invalid integral magnitude")
    elif type(magnitude) not in (float, int):
        magnitude = _numbers(magnitude)
    magnitude = np.asarray(magnitude, dtype=dtype)
    effects = []
    for item in data["effects"]:
        identity = item["key"]
        if not isinstance(identity, list) or not 1 <= len(identity) <= 3:
            raise ValueError("Invalid source identity")
        key = UUID(identity[0])
        if len(identity) > 1:
            key = (key, *identity[1:])
        effects.append(
            SourceEffect(
                key,
                item["name"],
                item["known"],
                item["width"],
                _numbers(item["data"]),
                _numbers(item["indices"], integral=True),
                _numbers(item["indptr"], integral=True),
            )
        )
    origin = data["origin"]
    if origin is not None:
        if original:
            raise ValueError("Nested conversion origin")
        origin = _restore_state(origin, original=True)
    return QuantityState(u.Quantity(magnitude, unit), tuple(effects), origin)


def _encode(value):
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.generic):
        item = value.item()
        if isinstance(item, np.generic):
            raise TypeError("Expected a JSON scalar at binary64 precision or lower")
        return _encode(item)
    if isinstance(value, Quantity):
        return ["quantity", _state(QuantityState.capture(value))]
    if isinstance(value, Epoch):
        return ["epoch", epoch_record(value)]
    if isinstance(value, Ellipsoid):
        return [
            "ellipsoid",
            [
                value.name,
                value.body,
                float(value.semi_major_axis.m_as(u.m)),
                value.flattening,
            ],
        ]
    if isinstance(value, GridCell):
        return [
            "cell",
            [
                _encode(x)
                for x in (
                    value.latitudes,
                    value.longitudes,
                    value.height,
                    value.ellipsoid,
                    value.frame,
                    value.epoch,
                )
            ],
        ]
    if type(value) in _CLASSES.values():
        return [
            type(value).__name__,
            {f.name: _encode(getattr(value, f.name)) for f in fields(value)},
        ]
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) and k for k in value):
            raise ValueError("Expected nonempty text keys")
        return ["mapping", {k: _encode(v) for k, v in value.items()}]
    if type(value) in (tuple, list):
        return [type(value).__name__, [_encode(v) for v in value]]
    raise TypeError(f"Unsupported record value of type {type(value).__name__}")


def _decode(node, registry):
    if node is None or type(node) in (str, int, bool, float):
        return node
    if not isinstance(node, list) or len(node) != 2:
        raise ValueError("Invalid record element")
    tag, data = node
    if tag == "epoch":
        return restore_epoch(data)
    if tag == "quantity":
        return _restore_state(data).restore(registry)
    if tag == "ellipsoid":
        name, body, metres, flattening = data
        return Ellipsoid(name, body, metres * u.m, flattening)
    if tag == "cell":
        lat, lon, height, ellipsoid, frame, epoch = (_decode(v, registry) for v in data)
        return GridCell(
            u.Quantity(lat, u.rad),
            u.Quantity(lon, u.rad),
            height,
            ellipsoid=ellipsoid,
            frame=frame,
            epoch=epoch,
        )
    if tag in ("tuple", "list"):
        sequence = [_decode(v, registry) for v in data]
        return tuple(sequence) if tag == "tuple" else sequence
    if tag == "mapping" or tag in _CLASSES:
        contents = {k: _decode(v, registry) for k, v in data.items()}
        return contents if tag == "mapping" else _CLASSES[tag](**contents)
    raise ValueError("Unknown scientific record element")


def scientific_record(value):
    """Capture scientific values as a detached, checksummed JSON object.

    Parameters
    ----------
    value
        A Quantity, Epoch, Position, Ellipsoid, site, endpoint pair, line,
        cell, station segment or history, tie, local height, ObservationVector,
        LocatedObservations, Height, HeightOffset, VerticalReference,
        DatasetFile or DatasetManifest. Combine these in lists, tuples or
        text-keyed mappings with finite JSON scalars. Mapping order has no meaning.
        Use explicit IDs for observation order. Use the shared registry's
        geodetic units and their products. Unsupported units raise ValueError.

    Returns
    -------
    dict
        Versioned data with a SHA-256 checksum for accidental damage.
        It contains nominal values, original units, sparse signed responses
        and conversion origins. It embeds the supplied data and never
        resolves paths or downloads resources.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.data.records import scientific_record, restore_record
    >>> x = Quantity(6*u.mm, uncertainty=2)
    >>> saved = scientific_record({"height": x.to(u.cm)})
    >>> y = restore_record(saved)["height"]
    >>> float((y.to(u.mm) - x).uncertainty.std.magnitude)
    0.0
    """
    payload = {"kind": "thegeodesy.scientific", "version": 1, "data": _encode(value)}
    return {**payload, "sha256": _checksum(payload)}


def restore_record(record, *, sources=None):
    """Validate and restore a scientific record without executing file content.

    Parameters
    ----------
    record : dict
        Output of `scientific_record`, possibly transported through JSON.
    sources : SourceRegistry, optional
        Check definitions across independent records. The default checks
        within one record. Stable source keys survive either way.

    Returns
    -------
    object
        Reconstructed values with units, masks, epochs and source identities.

    Raises
    ------
    ValueError, TypeError
        For unsupported, altered or inconsistent data. An error leaves the
        supplied registry unchanged. Checksums do not authenticate a sender.
    """
    if sources is None:
        sources = SourceRegistry()
    if not isinstance(sources, SourceRegistry):
        raise TypeError("Expected a SourceRegistry")
    if not isinstance(record, dict) or set(record) != {
        "kind",
        "version",
        "data",
        "sha256",
    }:
        raise ValueError("Unexpected scientific record fields")
    payload = record.copy()
    digest = payload.pop("sha256")
    if (
        payload["kind"] != "thegeodesy.scientific"
        or type(payload["version"]) is not int
        or payload["version"] != 1
    ):
        raise ValueError("Unsupported scientific record version")
    if _checksum(payload) != digest:
        raise ValueError("Damaged scientific record")
    with sources.transaction() as staged:
        try:
            value = _decode(payload["data"], staged)
            if scientific_record(value)["sha256"] != digest:
                raise ValueError("Noncanonical scientific record")
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError("Malformed scientific record") from exc
    return value


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def load_record(path, *, sources=None):
    """Open a local UTF-8 record and validate it as for `restore_record`.

    Pass the same optional SourceRegistry to check independent files.
    Return the reconstructed value. Invalid data raise ValueError and
    local read failures propagate as OSError.
    """
    return restore_record(
        json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique),
        sources=sources,
    )


def save_record(path, value, *, overwrite=False):
    """Verify and publish a standalone local scientific record atomically.

    Parameters
    ----------
    path : path-like
        Destination in an existing directory. Parent paths are not recorded.
    value
        Data supported by `scientific_record`. The complete record must
        restore successfully before publication.
    overwrite : bool, optional
        Replace an existing destination only if explicitly set to True.

    Raises
    ------
    FileExistsError, OSError
        If a protected path exists or a file operation fails.
    TypeError, ValueError
        If the measurement or its source definitions cannot round-trip.
    """
    if type(overwrite) is not bool:
        raise TypeError("Expected a Boolean overwrite flag")
    path = Path(path)
    record = scientific_record(value)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(_json(record) + "\n", encoding="utf-8")
        load_record(temporary)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
