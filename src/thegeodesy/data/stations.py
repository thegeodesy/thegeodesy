"""Delimited, labelled station coordinates with a portable scientific record."""

import csv
from collections.abc import Mapping
from dataclasses import dataclass, field
from io import StringIO
from types import MappingProxyType

from thegeodesy.geometry import Site
from thegeodesy.metrology import SourceRegistry, u
from thegeodesy.referencing.heights import Height
from thegeodesy.referencing.stations import LocalTie, _elapsed

from .records import restore_record, scientific_record

__all__ = ["StationTable", "export_stations", "restore_stations"]

_COLUMNS = (
    "id",
    "x_m",
    "y_m",
    "z_m",
    "body",
    "ellipsoid",
    "frame",
    "epoch",
    "scale",
    "height_m",
    "kind",
    "datum",
    "tide",
    "record_sha256",
)


@dataclass(frozen=True, slots=True, eq=False)
class StationTable:
    """Survey marks at their own coordinate epochs, indexed by text ID.

    Parameters
    ----------
    sites : iterable of Site
        One dated position per distinct mark, in display order.
    heights : mapping of str to Height, optional
        Additional scalar heights keyed by mark. Omit missing heights.
        These observations do not change the Cartesian coordinates.
    ties : iterable of LocalTie, optional
        Measured target minus source displacements. Both ends must have
        coordinates at the tie epoch on the same surface and in its frame.
        A measured tie may differ from a coordinate difference.

    Raises
    ------
    ValueError
        For missing or duplicate identifiers or inconsistent support.
    """

    sites: tuple[Site, ...]
    heights: Mapping[str, Height] = field(default_factory=dict)
    ties: tuple[LocalTie, ...] = ()

    def __post_init__(self):
        sites = tuple(self.sites)
        if not sites or not all(isinstance(s, Site) for s in sites):
            raise ValueError("Supply at least one Site")
        indexed = {s.id: s for s in sites}
        if len(indexed) != len(sites):
            raise ValueError("Duplicate station ID")
        if not isinstance(self.heights, Mapping):
            raise TypeError("Supply a mapping of heights by station ID")
        heights = dict(self.heights)
        for key, height in heights.items():
            if (
                key not in indexed
                or not isinstance(height, Height)
                or height.values.nominal.shape
            ):
                raise ValueError("Expected one scalar height per named site")
            if height.reference.kind == "local" and height.reference.datum != key:
                raise ValueError("Local height names another mark")
        ties = tuple(self.ties)
        for tie in ties:
            if (
                not isinstance(tie, LocalTie)
                or tie.start not in indexed
                or tie.end not in indexed
            ):
                raise ValueError("Unknown tie endpoint")
            for key in (tie.start, tie.end):
                p = indexed[key].position
                if (
                    p.frame != tie.frame
                    or p.ellipsoid != tie.ellipsoid
                    or _elapsed(p.epoch, tie.epoch)
                ):
                    raise ValueError("Tie frame, ellipsoid or epoch mismatch")

        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "heights", MappingProxyType(heights))
        object.__setattr__(self, "ties", ties)


def _row(site, height, digest):
    p = site.position
    values = ["", "", "", ""]
    if height is not None:
        ref = height.reference
        values = [
            repr(float(height.values.nominal.m_as(u.m))),
            ref.kind,
            ref.datum,
            ref.tide or "",
        ]
    return [
        site.id,
        *(repr(float(v)) for v in p.xyz.nominal.m_as(u.m)),
        p.ellipsoid.body,
        p.ellipsoid.name,
        p.frame,
        str(p.epoch.isoformat()),
        p.epoch.scale,
        *values,
        digest,
    ]


def _separator(delimiter):
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in '\r\n"\0':
        raise ValueError(
            "Expected a single delimiter distinct from quotes and line breaks"
        )
    return delimiter


def export_stations(table, *, delimiter=","):
    """Create a delimited station table and its linked uncertainty record.

    Parameters
    ----------
    table : StationTable
        Named sites, optional heights and measured local ties.
    delimiter : str, default ','
        Single field separator, e.g. a comma or a tab.

    Returns
    -------
    text : str
        Header and rows for a UTF-8 file. XYZ and optional heights are
        metres. Blank height fields mean missing. Epochs use the declared
        display precision and time scale.
    record : dict
        JSON companion containing full positions, epochs, heights, ties
        and shared uncertainty responses. Store both outputs together.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> globe = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position([6371, 0, 0]*u.km, globe, "survey", Epoch(2451545, scale="tt"))
    >>> text, record = export_stations(StationTable([Site("007", p)]))
    >>> restore_stations(text, record).sites[0].id
    '007'
    """
    if not isinstance(table, StationTable):
        raise TypeError("Expected a StationTable")
    record = scientific_record(
        {
            "sites": {s.id: s for s in table.sites},
            "heights": table.heights,
            "ties": table.ties,
        }
    )
    # Check shared source definitions across sites, heights and ties before export.
    restore_record(record)
    stream = StringIO(newline="")
    writer = csv.writer(stream, delimiter=_separator(delimiter))
    writer.writerow(_COLUMNS)
    for site in table.sites:
        writer.writerow(_row(site, table.heights.get(site.id), record["sha256"]))
    return stream.getvalue(), record


def restore_stations(text, record, *, delimiter=",", sources=None):
    """Read a station table, checking coordinates and uncertainty by ID.

    Parameters
    ----------
    text : str
        Delimited text from `export_stations`. Rows may be reordered.
    record : dict
        Matching scientific record. The digest detects accidental mix-ups
        between tables. It does not authenticate the sender.
    delimiter : str, default ','
        The separator used for export.
    sources : SourceRegistry, optional
        Check shared sources against earlier imports on success.

    Returns
    -------
    StationTable
        Full precision sites in text order and the original measurements.

    Raises
    ------
    ValueError
        If the header, displayed values, identifiers or companion differ.
    """
    if sources is None:
        sources = SourceRegistry()
    if not isinstance(sources, SourceRegistry):
        raise TypeError("Expected a SourceRegistry")
    reader = csv.reader(
        StringIO(text, newline=""), delimiter=_separator(delimiter), strict=True
    )
    with sources.transaction() as staged:
        data = restore_record(record, sources=staged)
        if (
            not isinstance(data, dict)
            or set(data) != {"sites", "heights", "ties"}
            or not isinstance(data["sites"], dict)
            or not isinstance(data["heights"], dict)
            or not isinstance(data["ties"], tuple)
        ):
            raise ValueError("Expected a station companion")
        available = data["sites"].copy()
        rows = []
        ordered = []
        try:
            if next(reader, None) != list(_COLUMNS):
                raise ValueError("Unexpected station columns or units")
            for row in reader:
                site = available.pop(row[0], None) if row else None
                if not isinstance(site, Site) or row[0] != site.id:
                    raise ValueError("Unknown or duplicate station ID")
                ordered.append(site)
                rows.append(row)
        except csv.Error as exc:
            raise ValueError("Malformed station table") from exc
        if available:
            raise ValueError("Missing station rows")
        table = StationTable(ordered, data["heights"], data["ties"])
        for site, row in zip(ordered, rows, strict=True):
            if row != _row(site, table.heights.get(site.id), record["sha256"]):
                raise ValueError("Station row and companion differ")
        return table
