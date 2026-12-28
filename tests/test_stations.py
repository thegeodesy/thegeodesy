"""Independent signed station motion, discontinuity and tie checks."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch, Interval
from thegeodesy.referencing.stations import (
    HeightAboveMark,
    LocalTie,
    StationHistory,
    StationSegment,
)

T = Epoch.from_iso("2016-12-31T23:59:59", scale="utc")
Y = 31557600 * 10**9
SURFACE = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)
P = Position([6371000, 0, 0] * u.m, SURFACE, "frame", T)
A = Site("A", P)


def test_elapsed_si_time_includes_leap_second():
    seg = StationSegment(A, [0, 2, 0] * u.mm / u.s, T, T + Interval(Y), "test")
    end = Epoch.from_iso("2017-01-01T00:00:00", scale="utc")
    assert_allclose(seg.at(end).position.xyz.nominal.m_as(u.mm)[1], 4, rtol=4e-16)
    with pytest.raises(ValueError):
        seg.at(end.to_scale("tt"))


def test_time_and_position_share_source_in_both_directions():
    error = Quantity([0.0, 0.0, 0.0] * u.mm, uncertainty=[1, 2, 3])
    source = Site("A", replace(P, xyz=P.xyz + error))
    v = error / (1 * u.year)
    segment = StationSegment(source, v, T + Interval(-Y), T + Interval(2 * Y), "survey")
    back = segment.at(T + Interval(-Y)).position.xyz
    forward = segment.at(T + Interval(Y)).position.xyz
    assert_array_equal(back.uncertainty.std.m_as(u.mm), np.zeros(3))
    assert_allclose(
        forward.covariance(error).m_as(u.mm**2), 2 * np.diag([1, 4, 9]), rtol=1e-15
    )


def test_end_exclusive_step_and_gap():
    end = T + Interval(10**9)
    first = StationSegment(A, [0] * 3 * u.m / u.year, T, end, "before")
    moved = Site("A", replace(P, xyz=P.xyz + [0, 1, 0] * u.m, epoch=end))
    second = StationSegment(moved, first.velocity, end, end + Interval(Y), "after")
    history = StationHistory([first, second])
    assert history.at(end + Interval(-1)).position.xyz.nominal[1] == 0 * u.m
    assert history.at(end).position.xyz.nominal[1] == 1 * u.m
    parsed = Epoch.from_iso("2016-12-31T23:59:60", scale="utc")
    mark = history.at(parsed)
    assert mark.position.xyz.nominal[1] == 1 * u.m
    tie = LocalTie("A", "B", [0, 1, 0] * u.m, SURFACE, "frame", end, "test")
    assert tie.apply(mark).position.xyz.nominal[1] == 2 * u.m
    with pytest.raises(ValueError, match="No station"):
        StationHistory([first, replace(second, start=end + Interval(1))]).at(end)
    with pytest.raises(ValueError):
        StationHistory([first, replace(second, start=T)])
    with pytest.raises(ValueError):
        StationHistory([first, replace(second, site=Site("B", P))])
    with pytest.raises(ValueError):
        replace(first, velocity=[1, 2, 3] * u.m)


def test_signed_tie_and_local_normal_height():
    offset = Quantity([5, 0, 0] * u.cm, uncertainty=[0.2, 0, 0])
    tie = LocalTie("A", "B", offset, SURFACE, "frame", T, "field book")
    target = tie.apply(A)
    assert target.id == "B"
    assert_allclose(
        target.position.xyz.nominal.magnitude, [6371000.05, 0, 0], atol=1e-9, rtol=0
    )
    restored = tie.reversed().apply(target)
    assert_array_equal(restored.position.xyz.uncertainty.std.magnitude, np.zeros(3))

    level = HeightAboveMark("B", Quantity(100 * u.cm, uncertainty=0.3))
    sensor = level.locate(target, point="sensor")
    assert_allclose(
        sensor.position.xyz.nominal.magnitude, [6371001.05, 0, 0], atol=2e-9, rtol=0
    )
    assert_allclose(
        sensor.position.xyz.uncertainty.std.m_as(u.cm),
        [np.hypot(0.2, 0.3), 0, 0],
        rtol=1e-15,
    )
    for bad in (A, Site("B", replace(P, frame="other"))):
        with pytest.raises(ValueError):
            tie.reversed().apply(bad)
    with pytest.raises(ValueError):
        level.locate(A, point="sensor")
    with pytest.raises(ValueError):
        tie.apply(Site("A", replace(P, epoch=T + Interval(1))))


def test_normal_offset_transmits_only_the_declared_changes():
    unknown = Quantity([4000000, 3000000, 4000000] * u.m, name="location")
    mark = Site("A", replace(P, xyz=unknown))
    level = HeightAboveMark("A", Quantity(0 * u.m, uncertainty=0.01))
    shifted = level.locate(mark, point="top")
    delta = shifted.position.xyz - unknown
    assert_array_equal(delta.nominal.magnitude, [0, 0, 0])
    assert not delta.uncertainty.missing
    normal = unknown.nominal.magnitude / np.linalg.norm(unknown.nominal.magnitude)
    assert_allclose(delta.uncertainty.std.m_as(u.m), normal * 0.01, rtol=4e-15)
    assert mark.position.offset_normal(0 * u.m) is mark.position

    horizontal = Quantity([6371000, 0, 0] * u.m, uncertainty=[0, 1, 2])
    elevated = replace(P, xyz=horizontal).offset_normal(6371 * u.m)
    assert_allclose(
        elevated.xyz.uncertainty.std.magnitude, [0, 1.001, 2.002], rtol=2e-15
    )
