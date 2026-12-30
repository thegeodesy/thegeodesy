"""Label alignment and signed source coordinates in grouped Huber fits."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.analysis import RankError, adjust_huber, adjust_huber_observations
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source


def test_signed_block_system():
    first, second = Source("scale", True), Source("scale", True)
    design = np.array([[1], [2], [1.6], [2]])
    effects = np.array([[1, -1, 0], [0, 1, 2], [-1, 0, 1], [1, 1, -1]])
    lower = np.eye(4)
    lower[1, 0] = 0.5
    noise = lower @ lower.T
    # Pair radius 5 gives weight 1/5. The clipped score in row units
    # is (.2, .8, -.5, -.5), orthogonal to the design. The source
    # equations therefore give z = Fᵀ score at parameter 3 mm.
    z = effects.T @ [0.2, 0.8, -0.5, -0.5]
    y = design[:, 0] * 3 + effects @ z + lower @ [3, 4, -0.5, -0.5]
    values = Quantity.from_responses(
        y * u.mm,
        {first: effects[:, 1:], Source("noise", True): lower, second: effects[:, :1]},
    )
    rows = ObservationVector(["a", "b", "c", "d"], values).take(["c", "a", "d", "b"])
    order = [2, 0, 3, 1]
    fit = adjust_huber_observations(
        design[order],
        rows,
        groups={"d": "7", "b": 7, "a": 7, "c": -1},
        sources=[second, first],
        cutoff={"7": 3, 7: 1, -1: 2},
        rtol=1e-12,
    )

    # Solve the weighted normal equations with a unit penalty on z.
    model = np.column_stack((design, effects))
    precision = np.linalg.solve(noise, np.diag([0.2, 0.2, 1, 1]))
    normal = model.T @ precision @ model + np.diag([0, 1, 1, 1])
    expected = np.linalg.solve(normal, model.T @ precision @ y)
    # Allow for iteration tolerance and rounding in the normal equations.
    assert fit.groups == (-1, 7, "7")
    assert_allclose(fit.weights, [1, 0.2, 1], atol=1e-11, rtol=0)
    assert_allclose(fit.radii, [0.5, 5, 0.5], atol=1e-11, rtol=0)
    assert_allclose(
        np.r_[fit.parameters, fit.source_offsets], expected, atol=1e-11, rtol=0
    )

    total = noise + effects @ effects.T
    reference = adjust_huber(
        design[order],
        y[order],
        total[np.ix_(order, order)],
        groups=[-1, 7, "7", 7],
        shared=effects[order],
        cutoff=[2, 1, 3],
        rtol=1e-12,
    )
    assert_array_equal(fit.residuals, reference.residuals)
    assert_array_equal(fit.diagnostics().score, reference.diagnostics().score)
    assert_array_equal(fit.sensitivity().gain, reference.sensitivity().gain)
    assert_array_equal(fit.refit([y[order]]), [reference.parameters])


@pytest.mark.parametrize(
    "cutoff",
    [
        {1: 1},
        {1: 1, "b": 2, 3: 1},
        {True: 1, "b": 2},
        {1.0: 1, "b": 2},
        *[{1: value, "b": 2} for value in (0, -1, np.nan, np.inf, True, "1", [1])],
    ],
)
def test_invalid_limits(cutoff):
    with pytest.raises((TypeError, ValueError)):
        adjust_huber([[1], [1]], [1, 2], [1, 1], groups=[1, "b"], cutoff=cutoff)


def test_array_defaults():
    args = ([[1]] * 4, [1, 1, 1, 9], [1] * 4)
    default = adjust_huber(*args)
    for limits in (1.345, [1.345] * 4, dict.fromkeys(reversed(range(4)), 1.345)):
        fit = adjust_huber(*args, cutoff=limits)
        assert_array_equal(fit.parameters, default.parameters)
        assert_array_equal(fit.weights, default.weights)


def test_labelled_validation():
    source = Source("level", True)
    values = Quantity.from_responses([1, 2] * u.mm, {source: np.eye(2)})
    rows = ObservationVector(["a", "b"], values)
    groups = {"a": 1, "b": 2}
    design = [[1], [1]]
    for bad in ({"a": 1}, {**groups, "c": 3}, {"b": 2, "c": 1}):
        with pytest.raises(ValueError, match="IDs"):
            adjust_huber_observations(design, rows, groups=bad)
    for label in ("", " a", "b ", True, 2.0):
        with pytest.raises(ValueError, match="group"):
            adjust_huber_observations(design, rows, groups={"a": label, "b": 1})
    for sources in ([source, source], [Source("level", True)], ["level"], {source}):
        with pytest.raises((TypeError, ValueError), match=r"[Ss]ource"):
            adjust_huber_observations(design, rows, groups=groups, sources=sources)

    masked = rows.with_mask([False, True])
    with pytest.raises(ValueError, match="active"):
        adjust_huber_observations(design, masked, groups=groups)
    with pytest.raises(ValueError):
        adjust_huber_observations(design, masked.active, groups={"a": 1})
    fit = adjust_huber_observations(design[:1], masked.active, groups={"a": 1})
    assert_array_equal(fit.parameters, [1])


def test_small_residual_noise_with_a_large_shared_response():
    drift, noise = Source("drift", True), Source("reading", True)
    ids = ("a", "b", "c", "d")
    groups = {key: key for key in ids}
    design = np.ones((4, 1))
    signs = np.array([[1], [-1], [1], [-1]])

    def fit(shared, lower):
        y = Quantity.from_responses([4, 2, 4, 2] * u.mm, {drift: shared, noise: lower})
        return adjust_huber_observations(
            design,
            ObservationVector(ids, y),
            groups=groups,
            sources=(drift,),
            column_scales=[2],
            cutoff=2,
        )

    # Here 1e16 + 1 rounds to 1e16 in binary64. The shared column is
    # orthogonal to the constant and the two pairs have common mean 3.
    result = fit(1e8 * signs, np.eye(4))
    # The penalised slope on signs is 4/(4+1e-16). Omitting one row
    # changes the mean by less than an ulp. Allow for the small SVDs.
    assert_allclose(result.parameters, [3], atol=1e-14, rtol=0)
    assert_allclose(result.source_offsets * 1e8, [1], atol=1e-14, rtol=0)
    assert_allclose(result.refit([[5, 3, 5, 3]]), [[4]], atol=1e-14, rtol=0)
    assert_allclose(result.leave_group_out("a").parameters, [3], atol=1e-14, rtol=0)

    # A genuine residual covariance of 0.25 mm² cannot be ignored just
    # because the selected source has a much larger response.
    lower = np.eye(4)
    lower[1, 0] = 0.25
    with pytest.raises(ValueError, match="Cross-group"):
        fit(1e7 * signs, lower)

    # With equal signs the shared offset and intercept are confounded
    # at the precision of their squared singular values.
    for scale in (2e6, 5e6, 1e8):
        with pytest.raises(RankError):
            fit(scale * design, np.eye(4))


def test_exact_interpolation_with_large_calibration_errors():
    calibration = Source("calibration", True)
    sigma = 2.0**-24
    values = Quantity.from_responses(
        [-4, 20] * u.uGal,
        {calibration: np.eye(2), Source("reading", True): sigma * np.eye(2)},
    )
    rows = ObservationVector(["a", "b"], values)
    options = dict(groups={"b": 2, "a": 1}, sources=(calibration,))
    design = [[1, -0.5], [1, 1]]
    # Even a loose iteration tolerance cannot move the exact
    # interpolant to a positive Huber cutoff.
    result = adjust_huber_observations(design, rows, rtol=0.25, **options)

    # Subtracting the two equations gives 1.5 x₂ = 24 µGal. The
    # inverse maps any change of the readings directly to parameters.
    # A few dozen ulps cover the two-column solve and propagation.
    inverse = np.array([[2, 1], [-2, 2]]) / 3
    expected = (1 + sigma**2) * (inverse @ inverse.T)
    assert_allclose(result.parameters, [4, 16], atol=2e-14, rtol=0)
    assert_array_equal(result.source_offsets, [0, 0])
    assert_array_equal(result.weights, [1, 1])
    assert_array_equal(result.radii, [0, 0])
    local = result.sensitivity()
    assert_allclose(local.gain, inverse, atol=1e-15, rtol=0)
    assert_allclose(local.covariance, expected, atol=1e-15, rtol=0)
    assert_allclose(local.design_gain(1), -16 * inverse, atol=2e-14, rtol=0)
    with pytest.raises(RankError):
        adjust_huber_observations([[1, 1], [2, 2]], rows, **options)


def test_unresolved_uncertainty():
    unknown = Source("level", False)
    values = Quantity.from_responses(
        [1, 2] * u.mm, {unknown: [[1], [-1]], Source("noise", True): np.eye(2)}
    )
    rows = ObservationVector(["a", "b"], values)
    for sources in ([], [unknown]):
        with pytest.raises(ValueError, match="known"):
            adjust_huber_observations(
                [[1], [1]], rows, groups={"a": 1, "b": 2}, sources=sources
            )
