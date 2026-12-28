"""Signed, datum-specific height conversion and independent record exchange."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.data.records import load_record, save_record
from thegeodesy.metrology import Quantity, SourceRegistry
from thegeodesy.referencing.heights import Height, HeightOffset, VerticalReference

ELL = VerticalReference("ellipsoidal", "frame A", "zero tide")
ORTH = VerticalReference("orthometric", "B", "zero-tide")


def test_offset_retains_correlated_uncertainty_after_separate_saves(tmp_path):
    common = Quantity(10 * u.m, uncertainty=0.2)
    start = Height(Quantity([100, 85] * u.m, uncertainty=[0.1, 0.3]) + common, ELL)
    change = HeightOffset(
        ELL, ORTH, Quantity.exact([-500, 200] * u.cm) - common, "test"
    )
    save_record(tmp_path / "h", start)
    save_record(tmp_path / "change", change)
    registry = SourceRegistry()
    h = load_record(tmp_path / "h", sources=registry)
    offset = load_record(tmp_path / "change", sources=registry)

    result = offset.apply(h)
    assert result.reference == ORTH
    assert_allclose(result.values.nominal.m_as(u.m), [95, 87])
    assert_allclose(
        result.values.covariance(result.values).m_as(u.m**2),
        np.diag([0.01, 0.09]),
        rtol=1e-14,
        atol=0,
    )
    diff = offset.reversed().apply(result).difference(h)
    assert np.all(diff.uncertainty.std.magnitude == 0)
    with pytest.raises(ValueError, match="source"):
        offset.apply(result)
    with pytest.raises(ValueError, match="shape"):
        offset.apply(Height(1 * u.m, ELL))


def test_local_offset_keeps_mark_and_unknown_error():
    h = Height(Quantity(-10 * u.mm), VerticalReference("local", "A-2", None))
    mark = h.above_mark()
    assert mark.mark == "A-2"
    assert mark.height.uncertainty.missing
    assert mark.height.nominal == -0.01 * u.m
    with pytest.raises(ValueError, match="local"):
        Height(1 * u.m, ELL).above_mark()


@pytest.mark.parametrize(
    "reference",
    [
        ORTH,
        VerticalReference("normal", "B", "zero tide"),
        VerticalReference("ellipsoidal", "frame A", "mean tide"),
        VerticalReference("ellipsoidal", "frame B", "zero tide"),
    ],
)
def test_compare_only_like_heights(reference):
    with pytest.raises(ValueError, match="datum"):
        Height(15 * u.m, ELL).difference(Height(15 * u.m, reference))


def test_incomplete_references_and_units():
    unknown = VerticalReference("orthometric", "B", None)
    h = Height(12 * u.m, unknown)
    with pytest.raises(ValueError, match="Unspecified"):
        h.difference(h)
    with pytest.raises(ValueError, match="Unspecified"):
        HeightOffset(unknown, ELL, 0 * u.m, "unknown")
    with pytest.raises(ValueError, match="type"):
        VerticalReference("height", "A", None)
    with pytest.raises(ValueError, match="tide"):
        VerticalReference("normal", "B", "unknown")
    with pytest.raises(TypeError):
        Height(42, ELL)
    with pytest.raises(ValueError, match="convert"):
        Height(1 * u.s, ELL)


def test_local_difference_keeps_identity_and_sample_order():
    mark = VerticalReference("local", "M", None)
    top = Height(25 * u.cm, mark)

    assert top.difference(Height(30 * u.cm, mark)).nominal.m_as(u.cm) == pytest.approx(
        -5
    )
    with pytest.raises(ValueError, match="datum"):
        top.difference(Height(25 * u.cm, VerticalReference("local", "N", None)))
    vector = Height([25] * u.cm, mark)
    with pytest.raises(ValueError, match="shape"):
        top.difference(vector)
    with pytest.raises(ValueError, match="scalar"):
        vector.above_mark()


def test_integral_lengths_use_signed_arithmetic():
    errors = Quantity([1] * u.m, uncertainty=0.1).responses
    start = Height(
        Quantity.from_responses(np.array([110], dtype=np.uint8) * u.m, errors), ELL
    )
    end = Height(Quantity.from_responses(np.array([1], dtype=np.uint8) * u.m, {}), ELL)

    difference = end.difference(start)
    assert_allclose(difference.nominal.m_as(u.m), [-109])
    assert_allclose(difference.uncertainty.std.m_as(u.m), [0.1])
    with pytest.raises(ValueError, match="type"):
        VerticalReference(np.array(["local"]), "A", None)
