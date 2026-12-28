"""Portable, data-only records for epochs and daily orientation grids."""

import json
import math
from dataclasses import asdict
from hashlib import sha256

import erfa
import numpy as np

from thegeodesy.data import IERSTable

from ._clock import ClockConversion
from ._epochs import Epoch
from ._orientation import EarthOrientation


def _digest(data):
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def _record(kind, **data):
    payload = {"kind": kind, "version": 1, **data}
    return {**payload, "sha256": _digest(payload)}


def _payload(record, kind, keys):
    if not isinstance(record, dict) or set(record) != {
        "kind",
        "version",
        "sha256",
        *keys,
    }:
        raise ValueError(f"Unexpected {kind} record fields")
    payload = record.copy()
    checksum = payload.pop("sha256")
    if (
        payload["kind"] != kind
        or type(payload["version"]) is not int
        or payload["version"] != 1
    ):
        raise ValueError(f"Unsupported {kind} record")
    if _digest(payload) != checksum:
        raise ValueError(f"Damaged {kind} record")
    return payload


def epoch_record(epochs):
    """Capture split dates and the clock conversion history as JSON data.

    Parameters
    ----------
    epochs : Epoch
        A scalar or an array of instants on one scale.

    Returns
    -------
    dict
        Detached versioned record with row-major date parts in days.
        The checksum detects accidental damage. It does not authenticate
        the sender.

    Examples
    --------
    >>> from thegeodesy.referencing import Epoch, epoch_record, restore_epoch
    >>> start = Epoch.from_iso("2016-12-31T23:59:60", scale="utc")
    >>> restored = restore_epoch(epoch_record(start.to_scale("tai")))
    >>> restored.history[0].source
    'utc'
    """
    if not isinstance(epochs, Epoch):
        raise TypeError("Expected an Epoch")
    return _record(
        "epoch",
        shape=list(epochs.shape),
        scale=epochs.scale,
        utc_table=epochs.leap_seconds_sha256,
        precision=epochs.precision,
        jd1=epochs.jd1.ravel().tolist(),
        jd2=epochs.jd2.ravel().tolist(),
        history=[asdict(step) for step in epochs.history],
    )


def restore_epoch(record):
    """Restore the recorded instants without repeating clock conversions.

    Parameters
    ----------
    record : dict
        Output of `epoch_record`, optionally passed through JSON.

    Returns
    -------
    Epoch
        Original scale, display precision, shape, date parts and history.
        Further conversions use the locally active ERFA table.

    Raises
    ------
    ValueError
        For an unsupported version, damaged data, inconsistent history or
        a different active leap second table for UTC dates.
    """
    data = _payload(
        record,
        "epoch",
        ("shape", "scale", "precision", "jd1", "jd2", "history", "utc_table"),
    )
    shape = data["shape"]
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("Invalid epoch shape")
    if not isinstance(data["history"], list):
        raise ValueError("Invalid epoch history")
    parts = []
    for key in ("jd1", "jd2"):
        values = data[key]
        if (
            not isinstance(values, list)
            or len(values) != math.prod(shape)
            or any(
                type(value) not in (int, float) or abs(value) > 1e9 for value in values
            )
        ):
            raise ValueError("Invalid Julian date parts")
        parts.append(np.asarray(values, dtype=float).reshape(shape))
    try:
        history = tuple(ClockConversion(**step) for step in data["history"])
    except TypeError as exc:
        raise ValueError("Malformed clock history") from exc
    result = Epoch(
        *parts, scale=data["scale"], precision=data["precision"], history=history
    )
    if data["utc_table"] != result.leap_seconds_sha256:
        raise ValueError("UTC table differs from recorded epoch")
    return result


def _table_record(table):
    if table is None:
        return None
    return dict(
        series=table.series,
        data_version=table.data_version,
        source_sha256=table.source_sha256,
        mjd=table.mjd.tolist(),
        x=table.x.tolist(),
        y=table.y.tolist(),
        ut1_utc=table.ut1_utc.tolist(),
        pole_flags=table.pole_flags.tolist(),
        ut1_flags=table.ut1_flags.tolist(),
    )


def orientation_record(grid):
    """Capture daily orientation inputs for offline reuse.

    Parameters
    ----------
    grid : EarthOrientation
        A grid selected for pole coordinates or UT1.

    Returns
    -------
    dict
        Detached, checksummed JSON data including both input tables
        where supplied, their editions, selection policy, ERFA version
        and UTC table digest. Pole values are in arcseconds and offsets
        in seconds. No source files or local paths are stored.
    """
    if not isinstance(grid, EarthOrientation):
        raise TypeError("Expected an EarthOrientation")
    return _record(
        "orientation",
        final=_table_record(grid.final),
        bulletin=_table_record(grid.bulletin),
        component=grid.component,
        policy=grid.policy,
        leap_seconds_sha256=grid.leap_seconds_sha256,
        erfa_version=erfa.version.erfa_version,
        tai_utc=grid.tai_utc.tolist(),
    )


def restore_orientation(record):
    """Rebuild a daily grid offline, checking the local clock realisation.

    Parameters
    ----------
    record : dict
        Output of `orientation_record`, optionally passed through JSON.

    Returns
    -------
    EarthOrientation
        Reconstructed grid with its original sources, coverage and flags.

    Raises
    ------
    ValueError
        For a malformed or damaged record, or a different ERFA version,
        leap second table or sequence of TAI minus UTC offsets.
    """
    data = _payload(
        record,
        "orientation",
        (
            "final",
            "bulletin",
            "component",
            "policy",
            "leap_seconds_sha256",
            "erfa_version",
            "tai_utc",
        ),
    )
    for item in (data["final"], data["bulletin"]):
        if item is None:
            continue
        if not isinstance(item, dict):
            raise ValueError("Invalid IERS table")
        for key in ("mjd", "x", "y", "ut1_utc"):
            if not isinstance(item.get(key), list) or any(
                type(x) not in (float, int) for x in item[key]
            ):
                raise ValueError(f"Invalid numeric IERS column {key}")
    try:
        final = IERSTable(**data["final"])
        bulletin = None if data["bulletin"] is None else IERSTable(**data["bulletin"])
        grid = EarthOrientation(final, bulletin, data["component"], data["policy"])
    except TypeError as exc:
        raise ValueError("Malformed orientation record") from exc
    if (
        data["erfa_version"] != erfa.version.erfa_version
        or data["leap_seconds_sha256"] != grid.leap_seconds_sha256
        or not np.array_equal(data["tai_utc"], grid.tai_utc)
    ):
        raise ValueError("Recorded and active clock realisations disagree")
    return grid
