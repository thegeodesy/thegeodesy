"""Check the visible table independently of its companion."""

import csv
import json
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.data.stations import StationTable, export_stations, restore_stations
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity, Source, SourceRegistry
from thegeodesy.referencing import Epoch, Interval
from thegeodesy.referencing.heights import Height, VerticalReference
from thegeodesy.referencing.stations import LocalTie

EPOCH = Epoch.from_iso("2016-12-31T23:59:60.123456789", scale="utc")
GLOBE = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)


def survey():
    common = Quantity([0, 0, 0] * u.mm, uncertainty=[1, 2, 3])
    a = Site("001", Position(common + [6371, 0, 0] * u.km, GLOBE, "frame, one", EPOCH))
    delta = Quantity.exact([2, -5, 3] * u.m) - common
    tie = LocalTie(a.id, "ß", delta, GLOBE, a.position.frame, EPOCH, "traverse")
    b = Site(
        "ß", replace(a.position, xyz=Quantity.exact([6371002, -5, 3] * u.m) - common)
    )
    h = Height(
        Quantity(0 * u.mm, name="survey"), VerticalReference("normal", "datum", None)
    )
    return StationTable([a, b], {a.id: h}, [tie])


@pytest.mark.parametrize("sep", [",", "\t", "|"])
def test_table_exchange(sep):
    text, record = export_stations(survey(), delimiter=sep)
    one, two = csv.DictReader(StringIO(text), delimiter=sep)
    assert one["id"] == "001"
    assert one["epoch"] == "2016-12-31T23:59:60.123456789"
    assert one["frame"] == "frame, one"
    assert one["scale"] == "utc"
    assert one["height_m"] == "0.0" and two["height_m"] == ""
    assert [float(two[c]) for c in ("x_m", "y_m", "z_m")] == [6371002, -5, 3]
    labels, a, b = text.splitlines()

    result = restore_stations(
        "\n".join([labels, b, a]),
        json.loads(json.dumps(record)),
        delimiter=sep,
        sources=SourceRegistry(),
    )
    end, start = result.sites
    assert [end.id, start.id] == ["ß", "001"]
    assert result.heights["001"].values.uncertainty.missing == ("survey",)
    assert_allclose(
        end.position.xyz.covariance(start.position.xyz).m_as(u.mm**2),
        -np.diag([1, 4, 9]),
        rtol=1e-14,
    )
    tied = result.ties[0].apply(start)
    assert_allclose(
        tied.position.xyz.uncertainty.std.m_as(u.mm), np.zeros(3), atol=1e-14
    )


def test_rows_bound_to_uncertainty_and_units():
    text, record = export_stations(survey())
    header, a, b = text.splitlines()
    for invalid in [
        text.replace("x_m", "x_km"),
        text.replace("001,", "1,"),
        text.replace("-5.0", "5.0"),
        text + a,
        text[: text.index(b)],
        "\n".join([header, a, '"', b]),
    ]:
        with pytest.raises(ValueError):
            restore_stations(invalid, record)
    _, other = export_stations(survey())
    with pytest.raises(ValueError, match="companion"):
        restore_stations(text, other)


def test_support():
    table = survey()
    a, b = table.sites
    with pytest.raises(ValueError, match="Duplicate"):
        StationTable([a, a])
    with pytest.raises(ValueError, match="endpoint"):
        StationTable([a], ties=table.ties)
    later = replace(b, position=replace(b.position, epoch=EPOCH + Interval(10**9)))
    with pytest.raises(ValueError, match="epoch"):
        StationTable([a, later], ties=table.ties)
    with pytest.raises(ValueError, match="mark"):
        StationTable(
            [a], {a.id: Height(1 * u.m, VerticalReference("local", b.id, None))}
        )


def test_reject_inconsistent_heights_and_uncertainty_before_writing():
    table = survey()
    with pytest.raises(TypeError, match="mapping"):
        StationTable(table.sites, list(table.heights.items()) * 2)
    source = Source("shared", True)
    sites = []
    for i, site in enumerate(table.sites, 1):
        xyz = Quantity.from_responses(
            site.position.xyz.nominal, {source: np.ones((3, i))}
        )
        sites.append(replace(site, position=replace(site.position, xyz=xyz)))

    with pytest.raises(ValueError, match="Conflicting"):
        export_stations(StationTable(sites))
