"""Portable scientific records preserve signed effects across separate files."""

import json
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import (
    load_record,
    restore_record,
    save_record,
    scientific_record,
)
from thegeodesy.data.spatial import LocatedObservations
from thegeodesy.geometry import (
    DirectedEndpoints,
    Ellipsoid,
    GridCell,
    Line,
    Position,
    Site,
)
from thegeodesy.metrology import Quantity, Source, SourceRegistry
from thegeodesy.referencing import Epoch, Interval
from thegeodesy.referencing.stations import (
    HeightAboveMark,
    LocalTie,
    StationHistory,
    StationSegment,
)

T = Epoch.from_iso("2016-12-31T23:59:60", scale="utc", precision=9)
E = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)
REF = dict(ellipsoid=E, frame="F", epoch=T)


def test_relocated_support_and_observation_covariance(tmp_path, monkeypatch):
    origin = tmp_path / "old"
    origin.mkdir()
    error = Quantity(0 * u.mm, uncertainty=2, name="survey")
    a = Site(
        "A",
        Position(
            Quantity.stack(
                [
                    error + 6371 * u.km,
                    Quantity.exact(0 * u.mm),
                    Quantity.exact(0 * u.mm),
                ]
            ),
            **REF,
        ),
    )
    b = Site("B", Position([0, 6371, 0] * u.km, **REF))
    cell = GridCell([-5, 5] * u.deg, [170, 190] * u.deg, error, **REF)
    support = {"a": a, "b": DirectedEndpoints(b, a), "c": Line((a, b, a)), "d": cell}
    values = Quantity([1, 2, 3, 4] * u.mm, uncertainty=1) + error
    obs = ObservationVector(
        tuple(support), values.to(u.cm), [False, False, True, False]
    )
    record = LocatedObservations(obs, support)
    save_record(origin / "survey", {"rows": record, "utc": T, "tt": T.to_scale("tt")})
    save_record(origin / "other", -error)
    assert str(origin) not in (origin / "survey").read_text()
    moved = origin.rename(tmp_path / "relocated")
    monkeypatch.chdir(tmp_path)
    registry = SourceRegistry()
    other = load_record(moved / "other", sources=registry)
    replay = load_record(moved / "survey", sources=registry)
    assert replay["utc"] == T and replay["tt"].history == T.to_scale("tt").history

    rows = replay["rows"].take(["d", "b", "a", "c"], require_all=True)
    assert rows.observations.mask == (False, False, False, True)
    assert rows.support["d"].longitudes == cell.longitudes
    assert rows.support["b"].start.id == "B" and rows.support["b"].end.id == "A"
    assert [s.id for s in rows.support["c"].vertices] == ["A", "B", "A"]
    q = rows.active.observations.values.to(u.mm)
    assert_array_equal(q.nominal.magnitude, [4, 2, 1])
    assert_array_equal(q.covariance(q).m_as(u.mm**2), np.eye(3) + 4)
    assert_array_equal(q.covariance(other).m_as(u.mm**2), [-4] * 3)
    xyz = rows.support["a"].position.xyz
    assert_allclose(
        xyz.covariance(q).m_as(u.mm**2), [[4] * 3, [0] * 3, [0] * 3], rtol=1e-15
    )
    assert (other + rows.support["d"].height.to(u.mm)).uncertainty.std.magnitude == 0


def test_scoped_unknowns_and_motion_survive_json():
    label = "velocity"
    s = Source(label, False, (uuid4(), label, False))
    v = Quantity.from_responses(
        [3, 0, 0] * u.mm / u.year, {s: [[1, 0], [0, -1], [0, 0]]}
    )
    a = Site("A", Position([6371, 0, 0] * u.km, **REF))
    seg = StationSegment(a, v, T, T + Interval(10**9), "solution")
    tie = LocalTie("A", "B", [0, 0, 2] * u.cm, reference="survey", **REF)
    offset = HeightAboveMark("B", 120 * u.cm)
    history, link, level = restore_record(
        json.loads(json.dumps(scientific_record((StationHistory((seg,)), tie, offset))))
    )
    replay = history.segments[0].velocity.to(u.mm / u.year)
    assert replay.uncertainty.missing == (label,)
    assert_array_equal(replay.responses[s].toarray(), [[1, 0], [0, -1], [0, 0]])
    assert not (replay - v).uncertainty.missing
    assert link.apply(history.at(T)).position.epoch == T
    assert level.mark == "B" and level.height.nominal == 1.2 * u.m


def test_conflicts_rollback_and_protected_output(tmp_path):
    registry = SourceRegistry()
    first = Source("zero", True)
    new = Source("other", True)

    def q(source):
        return Quantity.from_responses(2 * u.uGal, {source: [[1]]})

    path = tmp_path / "record.json"
    save_record(path, q(first))
    load_record(path, sources=registry)
    broken = [q(new), q(replace(first, name="conflict"))]
    with pytest.raises(ValueError, match="Conflicting"):
        restore_record(scientific_record(broken), sources=registry)
    restore_record(scientific_record(q(replace(new, name="ok"))), sources=registry)
    with pytest.raises(FileExistsError):
        save_record(path, q(new))
    with pytest.raises(ValueError):
        save_record(path, [q(first), *broken], overwrite=True)
    assert list(tmp_path.iterdir()) == [path]
    assert (load_record(path) - q(first)).uncertainty.std.magnitude == 0


def test_bad_version_checksum_duplicates_and_invalid_data(tmp_path):
    record = scientific_record([Quantity.exact(12 * u.mm)])
    for bad in (
        record | {"data": None},
        record | {"version": 2},
        record | {"extra": 1},
    ):
        with pytest.raises(ValueError):
            restore_record(bad)
    path = tmp_path / "bad"
    path.write_text('{"data":0,"data":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_record(path)
    for bad in (np.nan, object(), {2: "bad"}, Quantity.exact(3 * u.furlong)):
        with pytest.raises((ValueError, TypeError)):
            scientific_record(bad)


def test_integral_vector_and_converted_unknown_round_trip():
    value = Quantity.from_responses([1, 2] * u.m, {})
    other = Quantity(8 * u.mm, name="scale")
    record = scientific_record([value, other.to(u.ft)])
    v, converted = restore_record(json.loads(json.dumps(record)))
    assert_array_equal(v.nominal.magnitude, [1, 2])
    assert not (converted.to(u.mm) - other).uncertainty.missing


def test_invalid_payloads_with_consistent_checksum():
    from hashlib import sha256

    record = scientific_record(Quantity(4 * u.mm, uncertainty=1))
    for key, bad in (
        ("width", -1),
        ("indptr", [0, 2]),
        ("indices", [False]),
        ("extra", 0),
    ):
        copy = json.loads(json.dumps(record))
        del copy["sha256"]
        copy["data"][1]["effects"][0][key] = bad
        raw = json.dumps(copy, sort_keys=True, separators=(",", ":"))
        copy["sha256"] = sha256(raw.encode()).hexdigest()
        with pytest.raises(ValueError):
            restore_record(copy)


def test_conversion_origin_keeps_its_precision():
    q = Quantity.from_responses(
        u.Quantity(np.array([1, 3], dtype=np.float32), u.cm), {}
    )
    converted = q.to(u.m)
    restored = restore_record(scientific_record(converted))
    assert_array_equal(restored.nominal.magnitude, converted.nominal.magnitude)
    assert restored.to(u.cm).nominal.magnitude.dtype == np.float32
    with pytest.raises(ValueError):
        scientific_record(Quantity.exact(1 * u.m**33))


@pytest.mark.parametrize("invalid", [-1, 2**64, 1.0, True])
def test_unsigned_magnitudes_are_checked_before_conversion(invalid):
    from hashlib import sha256

    raw = np.array([2**64 - 1, 1], dtype=np.uint64)
    record = scientific_record(Quantity.from_responses(u.Quantity(raw, u.nm), {}))
    del record["sha256"]
    record["data"][1]["magnitude"][1] = invalid
    raw_json = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record["sha256"] = sha256(raw_json.encode()).hexdigest()

    with pytest.raises(ValueError, match="integral magnitude"):
        restore_record(record)


@pytest.mark.parametrize("reverse", [True, False])
def test_separate_scaled_records_keep_the_original_sparse_basis(tmp_path, reverse):
    known = Source("standard", True)
    zero = Source("common zero", False)
    pressure = Quantity.from_responses(
        u.Quantity(np.array([960, 980], dtype=np.float32), u.mbar),
        {known: [[0, -2, 0, 0], [0, -2, 0, 0]], zero: [[1], [1]]},
    )
    readings = [pressure[0].to(u.bar), pressure[1].to(u.Pa)]
    paths = [tmp_path / "first", tmp_path / "second"]
    for path, reading in zip(paths, readings, strict=True):
        save_record(path, reading)

    registry = SourceRegistry()
    for path in reversed(paths) if reverse else paths:
        replay = load_record(path, sources=registry)
        copy = path.with_suffix(".copy")
        save_record(copy, replay)
        assert copy.read_bytes() == path.read_bytes()

    a, b = [load_record(p.with_suffix(".copy"), sources=registry) for p in paths]
    assert a.nominal.units == u.bar and b.nominal.units == u.Pa
    for reading in (a, b):
        assert reading.original_unit == u.mbar
        original = reading.to(u.mbar)
        assert original.nominal.magnitude.dtype == np.float32
        assert tuple(original.responses) == (known, zero)
        assert_array_equal(original.responses[known].toarray(), [[0, -2, 0, 0]])
        assert original.uncertainty.missing == ("common zero",)

    # Second minus first, in millibars. The shared unresolved zero and
    # the known response both cancel. The mean retains both terms.
    assert (b - a).uncertainty.std.magnitude == 0
    a, b = a.to(u.mbar), b.to(u.mbar)
    assert a.covariance(b, known_only=True).magnitude == 4
    assert (b - a).nominal == 20 * u.mbar
    assert (b - a).uncertainty.std.magnitude == 0
    mean = (a + b) / 2
    assert mean.uncertainty.missing == ("common zero",)
    assert mean.uncertainty.known_std == 2 * u.mbar


def test_late_scaled_source_conflict_does_not_commit(tmp_path):
    first = Source("standard", True)
    pending = Source("next", True)
    registry = SourceRegistry()

    def reading(source, width):
        q = Quantity.from_responses(2 * u.bar, {source: [[-1] + [0] * (width - 1)]})
        return q.to(u.mbar)

    restore_record(scientific_record(reading(first, 1)), sources=registry)
    path = tmp_path / "conflict"
    save_record(path, [reading(pending, 2), reading(first, 3)])

    with pytest.raises(ValueError, match="Conflicting"):
        load_record(path, sources=registry)
    restore_record(scientific_record(reading(pending, 1)), sources=registry)
    with pytest.raises(ValueError, match="Conflicting"):
        restore_record(scientific_record(reading(first, 3)), sources=registry)


def test_legacy_files_are_byte_stable(tmp_path):
    from hashlib import sha256
    from uuid import UUID

    # Complete UTF-8 files, including the embedded checksum and final newline,
    # saved by the original version 1 writer with a fixed source identity.
    s = Source("zero", True, UUID(int=1))
    converted = Quantity.from_responses(2.5 * u.mm, {s: [[0, -0.5, 0]]}).to(u.cm)
    for value, digest in (
        (
            Quantity.exact(12 * u.mm),
            "e19d20d6daa31e85182e4a6483a3102634a3647cbe2cb35daf6ef4e572ec555a",
        ),
        (
            Quantity.exact(8 * u.m**0.5 / u.s),
            "ff4c3a031c22d41251e0965e08325deab2b22e16021a8a9e16ecb792808a226a",
        ),
        (
            Quantity.exact(u.Quantity(3.0, u.degC * u.count)),
            "b52af67c63c692e54429d01b088f19073e43110665fcac7fd99e32da633f7144",
        ),
        (
            Quantity.exact(u.Quantity(3.0, u.degC * u.percent)),
            "271206c3fbd96ff607dcf3ff7e446a97e8ade35693ec06fdb97bd01df600dffa",
        ),
        (
            Quantity.from_responses(
                u.Quantity(3.0, u.degC * u.m / u.cm), {s: [[0, -0.5, 0]]}
            ),
            "f7254f5c4eabbf0a38bef31f327c91fa30c80c6741512ca9b5a39c96a6095cc8",
        ),
        (converted, "67e6f0d48bf174a72ff083ace073afdf22aee010f3bfa9196ad5c53c9bde0bbe"),
    ):
        path = tmp_path / digest
        save_record(path, value)
        assert sha256(path.read_bytes()).hexdigest() == digest
        save_record(path, load_record(path), overwrite=True)
        assert sha256(path.read_bytes()).hexdigest() == digest
