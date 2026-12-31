"""Synthetic gravity minus height at +1 microgal per metre, no time dependence."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.analysis import adjust_implicit_huber
from thegeodesy.analysis._huber import _noise
from thegeodesy.analysis._shared import labelled_inputs
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source


@pytest.mark.parametrize("scale", [1, 1000])
@pytest.mark.parametrize("reverse", [False, True])
def test_signed_blocks(scale, reverse):
    # In canonical order the last height is exact. Integer responses make
    # covariance subtraction exact. Allow 100 iteration tolerances after
    # undoing the change of units and the rotation of independent modes.
    basis, extra = Source("zero", True), Source("zero", True)
    g = Quantity.from_responses(
        [1, 3, 12] * u.uGal, {extra: [[1], [0], [1]], basis: [[1, 0], [0, 1], [-1, 1]]}
    )
    h = Quantity.from_responses(
        [0, 1, 2] * u.m, {Source("zero", True, basis.key): [[-1, 0], [1, -1], [0, 0]]}
    )
    if scale == 1000:
        h = h.to(u.mm)
    gravity = ObservationVector(["a", "b", "c"], g)
    heights = ObservationVector(["d", "e", "f"], h)
    blocks = [gravity, heights]
    order = np.arange(6)
    if reverse:
        blocks = [heights.take(["f", "d", "e"]), gravity.take(["b", "c", "a"])]
        order = np.array([5, 3, 4, 1, 2, 0])
    groups = dict(zip("abcdef", [0, 0, 1, 2, 3, 4], strict=True))
    limits = {4: 2, 3: 3, 2: 2, 1: 1, 0: 3}
    units = {key: b.values.nominal.units for b in blocks for key in b.ids}
    sources = [basis, extra]
    effects = np.array(
        [[1, 0, 1], [0, 1, 0], [-1, 1, 1], [-1, 0, 0], [1, -1, 0], [0, 0, 0]]
    )
    noise = np.diag([1, 1, 1, 1, 1, 0])
    total = noise + sum(np.outer(col, col) for col in effects.T)
    assert total[0, 3] == -1
    design = np.column_stack((np.eye(3), -np.eye(3)))

    def reference(x, y):
        return x - design @ y, np.ones((3, 1)), -design

    expected = adjust_implicit_huber(
        reference,
        [1],
        [1, 3, 12, 0, 1, 2],
        total,
        groups=list(groups.values()),
        cutoff=limits,
        shared=effects,
    )
    factors = np.array([1] * 3 + [scale] * 3)
    matrix = (design / factors)[:, order]

    def model(x, y):
        return x - matrix @ y, np.ones((3, 1)), -matrix

    covariance = (total * np.outer(factors, factors))[np.ix_(order, order)]
    columns = [2, 0, 1] if reverse else [0, 1, 2]
    if reverse:
        sources.reverse()
    _, (_, index, _), shared = labelled_inputs(blocks, groups, limits, sources, units)
    assert_array_equal(shared, (effects * factors[:, None])[np.ix_(order, columns)])
    remainder, _ = _noise(covariance, shared, index, allow_singular=True)
    assert_array_equal(remainder, (noise * factors**2)[np.ix_(order, order)])
    fit = adjust_implicit_huber(
        model,
        [1],
        blocks,
        covariance,
        groups=groups,
        cutoff=limits,
        sources=sources,
        units=units,
    )
    inverse = np.argsort(order)
    assert fit.residuals[inverse[-1]] == 0
    assert fit.groups == tuple(dict.fromkeys(np.array(list(groups.values()))[order]))
    # The condition scores (-1/3, -2/3, 1) sum to zero. Multiplying
    # by (design @ effects).T gives the offsets below. Removing these
    # effects and independent errors leaves three differences of 3.
    assert_allclose(fit.parameters, [3], atol=1e-8, rtol=0)
    assert_allclose(
        fit.source_offsets, np.array([-1, -1 / 3, 2 / 3])[columns], atol=1e-8, rtol=0
    )
    assert_allclose(expected.weights[1], 3 / 17, atol=1e-8, rtol=0)
    numeric = adjust_implicit_huber(
        model,
        [1],
        (np.array([1, 3, 12, 0, 1, 2]) * factors)[order],
        covariance,
        groups=np.array(list(groups.values()))[order],
        cutoff=limits,
        shared=(effects * factors[:, None])[np.ix_(order, columns)],
    )
    assert_array_equal(fit.residuals, numeric.residuals)
    assert_array_equal(fit.source_offsets, numeric.source_offsets)
    assert_array_equal(fit.parameters, numeric.parameters)
    for actual, target in [
        (fit.parameters, expected.parameters),
        (fit.source_offsets, expected.source_offsets[columns]),
        (fit.residuals[inverse] / factors, expected.residuals),
        (fit.adjusted_observations[inverse] / factors, expected.adjusted_observations),
        (fit.weights, expected.weights[list(fit.groups)]),
        (fit.radii, expected.radii[list(fit.groups)]),
        (fit.covariance, expected.covariance),
    ]:
        assert_allclose(actual, target, atol=1e-8, rtol=0)


def test_singleton_cutoff():
    zero = Source("zero", True)
    g = Quantity.from_responses([5] * u.uGal, {zero: [[1]]})
    h = Quantity.from_responses([2] * u.m, {zero: [[-1]]})
    blocks = [ObservationVector(["g"], g), ObservationVector(["h"], h)]

    def difference(x, y):
        return x - y[0] + y[1], [[1]], [[-1, 1]]

    for observations, options in [
        (blocks, dict(groups={"h": 2, "g": 1}, sources=[zero])),
        ([5, 2], dict(groups=[1, 2], shared=[[1], [-1]])),
    ]:
        args = difference, [3], observations, [[2, -1], [-1, 2]]
        fit = adjust_implicit_huber(*args, **options)
        assert_array_equal(fit.parameters, [3])
        with pytest.raises(TypeError, match="Expected real numerical cutoff"):
            adjust_implicit_huber(*args, cutoff=None, **options)


def test_invalid_blocks():
    source = Source("zero", True)
    a = ObservationVector(["a"], Quantity.from_responses([1] * u.uGal, {source: [[1]]}))

    def height(s=source, response=-1):
        return ObservationVector(
            ["b"], Quantity.from_responses([2] * u.m, {s: [np.atleast_1d(response)]})
        )

    def check(message, blocks=None, covariance=None, **kwargs):
        options = dict(groups={"a": 1, "b": 2}, sources=[source])
        options.update(kwargs)
        with pytest.raises(ValueError, match=message):
            adjust_implicit_huber(
                None,
                [1],
                blocks or [a, height()],
                covariance or [[2, -1], [-1, 2]],
                **options,
            )

    check("Duplicate", [a, a])
    check("active", [a.with_mask([True]), height()])
    check("Conflicting", [a, height(Source("other", True, source.key))])
    check("Conflicting", [a, height(response=[1, 2])])
    check("Conflicting", [a, height(Source("zero", False, source.key))])
    check("distinct", sources=[source, source])
    check("present", sources=[Source("zero", True)])
    check("Group keys", groups={"a": 1})
    check("explicit cutoff", groups={"a": 1, "b": 1})
    check("unit", units={"a": u.uGal, "b": u.mm})
    check("Cross-group", covariance=[2, 2])
    check("variance|semidefinite", covariance=[[0.5, -1], [-1, 3]])
