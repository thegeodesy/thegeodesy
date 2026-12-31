"""Signed lengths in mm in a fixed frame. Time does not enter the fit."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.analysis.means import covariance_mean
from thegeodesy.metrology import Quantity, Source

# Allow about 100 rounding units for factorisation and the two-row solve.
TOL = 2.5e-14


def test_negative_weight():
    # Errors (e, 2e + f) for independent unit sources give variance
    # (1+b)^2 + b^2, minimised at second weight b = -1/2.
    source = Source("basis", True)
    x = Quantity.from_responses([0, 10] * u.mm, {source: [[1, 0], [2, 1]]})
    result = covariance_mean(x)
    assert_allclose(result.weights, [1.5, -0.5], rtol=TOL)
    assert_allclose(result.estimate.nominal.m_as(u.mm), -5, rtol=TOL)
    assert_allclose(
        result.estimate.responses[source].toarray(), [[0.5, -0.5]], rtol=TOL
    )
    assert_allclose(result.propagated_uncertainty.m_as(u.mm) ** 2, 0.5, rtol=TOL)
    assert_allclose(result.external_uncertainty.m_as(u.mm), 5, rtol=TOL)
    assert result.degrees_of_freedom == 1


def test_exact_observation():
    result = covariance_mean(Quantity([3, 8] * u.mm, uncertainty=[0, 2]))
    assert result.weights == (1, 0)
    assert result.estimate.nominal == 3 * u.mm
    assert result.propagated_uncertainty == 0 * u.mm
    assert result.degrees_of_freedom == 1


def test_shared_error_only():
    x = Quantity([2, 2] * u.mm, covariance=np.ones((2, 2)))
    result = covariance_mean(x)
    assert result.degrees_of_freedom == 0
    assert result.external_uncertainty is None
    assert_allclose(result.propagated_uncertainty.m_as(u.mm), 1, rtol=TOL)
    with pytest.raises(ValueError, match="exact"):
        covariance_mean(Quantity([2, 3] * u.mm, covariance=np.ones((2, 2))))


def test_missing_covariance():
    with pytest.raises(ValueError):
        covariance_mean(Quantity([1, 2] * u.mm))


@pytest.mark.parametrize("values", [[1e16, 1, -1e16], [1, 1e16, -1e16]])
def test_identity_covariance_cancellation(values):
    result = covariance_mean(Quantity(values * u.mm, covariance=np.eye(3)))
    assert result.estimate.nominal == (1 / 3) * u.mm


def test_covariance_extreme_range():
    with np.errstate(over="raise", invalid="raise"):
        result = covariance_mean(Quantity([1e308, -1e308] * u.mm, covariance=np.eye(2)))
    assert result.estimate.nominal == 0 * u.mm
    assert result.degrees_of_freedom == 1
    assert_allclose(result.external_uncertainty.m_as(u.mm), 1e308, rtol=TOL)


@pytest.mark.parametrize("order", [[0, 1, 2], [0, 2, 1]])
def test_orthogonal_signed_responses(order):
    # Orthogonal rows of equal norm give equal weights. The first
    # column retains a unit remainder after the large terms cancel.
    source = Source("basis", True)
    a = 2.0**54
    rows = np.array([[a, a, 1, 1], [1, -1, -a, a], [-a, a, -1, 1]])
    values = Quantity.from_responses([0, 0, 0] * u.mm, {source: rows[order]})
    result = covariance_mean(values)
    assert result.estimate.responses[source][0, 0] == 1 / 3


@pytest.mark.parametrize("step", [1, -1])
@pytest.mark.parametrize("sign", [1, -1])
def test_common_source_cancellation(step, sign):
    source = Source("basis", True)
    rows = [[1, 0, sign], [0, 1, sign]]
    x = Quantity.from_responses([1e16, -1e16][::step] * u.m, {source: rows[::step]})
    result = covariance_mean(x)
    assert result.weights == (0.5, 0.5)
    assert result.estimate.nominal == 0 * u.m
    assert result.estimate.responses[source][0, 2] == sign


@pytest.mark.parametrize("a,b", [(0, 1e-200), (0, -1e300), (1e16, 1e16 + 2), (5, 5)])
def test_common_source_scatter(a, b):
    source = Source("basis", True)
    x = Quantity.from_responses([a, b] * u.m, {source: [[1, 0, 1], [0, 1, 1]]})
    result = covariance_mean(x)
    # The contrast has variance 2 and the mean has variance 3/2.
    expected = abs(b - a) * (np.sqrt(3) / 2)
    assert result.degrees_of_freedom == 1
    assert_allclose(result.external_uncertainty.m_as(u.m), expected, rtol=TOL, atol=0)


@pytest.mark.parametrize("step", [1, -1])
def test_mixed_signed_contrast(step):
    # The first row is orthogonal to the contrast, so the second gain is zero.
    source = Source("basis", True)
    rows = [[1, -2, 1], [3, -1, 1]]
    x = Quantity.from_responses([1, 1e16][::step] * u.m, {source: rows[::step]})
    result = covariance_mean(x)
    assert result.weights == (1, 0)[::step]
    assert result.estimate.nominal == 1 * u.m
    np.testing.assert_array_equal(result.estimate.responses[source].toarray(), rows[:1])


def test_unequal_common_source_weights():
    source = Source("basis", True)
    rows = [[3, 0, 0, -2], [0, -3, 0, -2], [0, 0, 1, -2]]
    x = Quantity.from_responses([9e16, 1, -1e16] * u.m, {source: rows})
    result = covariance_mean(x)
    assert result.estimate.nominal == (1 / 11) * u.m
    np.testing.assert_array_equal(
        result.estimate.responses[source].toarray(), [[3 / 11, -3 / 11, 9 / 11, -2]]
    )


def test_independent_covariance_weight_underflow():
    with pytest.raises(ValueError, match="Weight underflow"):
        covariance_mean(Quantity([0, 1] * u.m, uncertainty=[1e-90, 1e90]))


@pytest.mark.parametrize("step", [1, -1])
def test_two_exact_readings(step):
    scales = [0, 0, 1][::step]
    result = covariance_mean(Quantity([0, 0, 1e16][::step] * u.m, uncertainty=scales))
    assert result.weights == (0.5, 0.5, 0)[::step]
    assert result.estimate.nominal == 0 * u.m
    assert result.propagated_uncertainty == result.external_uncertainty == 0 * u.m
    assert result.degrees_of_freedom == 1
    with pytest.raises(ValueError, match="exact"):
        covariance_mean(Quantity([0, 1, 1e16][::step] * u.m, uncertainty=scales))


@pytest.mark.parametrize("step", [1, -1])
def test_duplicate_reading(step):
    source = Source("basis", True)
    rows = [[1, 0], [1, 0], [0, 1]]
    values = [1e16, 1e16, -1e16]
    x = Quantity.from_responses(values[::step] * u.m, {source: rows[::step]})
    result = covariance_mean(x)
    assert result.weights == (0.25, 0.25, 0.5)[::step]
    assert result.estimate.nominal == 0 * u.m
    np.testing.assert_array_equal(
        result.estimate.responses[source].toarray(), [[0.5, 0.5]]
    )
    assert result.degrees_of_freedom == 1
    assert result.external_uncertainty == 1e16 * u.m
    assert_allclose(result.propagated_uncertainty.m_as(u.m), np.sqrt(0.5), rtol=TOL)


@pytest.mark.parametrize("step", [1, -1])
def test_redundant_signed_average(step):
    # The third row is the midpoint of two independent errors.
    source = Source("basis", True)
    rows = [[-2, 0], [0, 2], [-1, 1]]

    def fit(midpoint):
        return covariance_mean(
            Quantity.from_responses(
                [1e16, -1e16, midpoint][::step] * u.m, {source: rows[::step]}
            )
        )

    result = fit(0)
    assert result.weights == (1 / 3,) * 3
    assert result.estimate.nominal == 0 * u.m
    np.testing.assert_array_equal(
        result.estimate.responses[source].toarray(), [[-1, 1]]
    )
    assert result.degrees_of_freedom == 1
    assert result.external_uncertainty == 1e16 * u.m
    with pytest.raises(ValueError, match="exact"):
        fit(1)


def test_fully_exact_group():
    result = covariance_mean(Quantity([7, 7, 7] * u.m, uncertainty=[0, 0, 0]))
    assert result.weights == (1 / 3,) * 3
    assert result.estimate.nominal == 7 * u.m
    assert result.propagated_uncertainty == 0 * u.m
    assert result.external_uncertainty is None
    assert result.degrees_of_freedom == 0


@pytest.mark.parametrize("z", [1e-200, 1.0, 1e200])
@pytest.mark.parametrize("unit", [u.m, u.mm])
@pytest.mark.parametrize(
    "readings,rows,weights,level,external,response",
    [
        ([3, 3], [[1, 0], [0, 2]], (0.8, 0.2), 3, 0, [0.8, 0.4]),
        ([0, 10], [[1, 0], [0, 2]], (0.8, 0.2), 2, 4, [0.8, 0.4]),
        ([0, 10], [[1, 0], [2, 1]], (1.5, -0.5), -5, 5, [0.5, -0.5]),
        ([3, 8], [[0, 0], [0, 1]], (1, 0), 3, 0, [0, 0]),
    ],
)
def test_response_scale(z, unit, readings, rows, weights, level, external, response):
    # A common change of error scale cancels in the gain and external error.
    source = Source("basis", True)
    x = Quantity.from_responses(readings * u.m, {source: z * np.array(rows)})
    result = covariance_mean(x.to(unit))

    assert result.weights == weights
    assert result.degrees_of_freedom == 1
    assert_allclose(result.estimate.nominal.m_as(u.m), level, rtol=TOL, atol=0)
    assert_allclose(result.external_uncertainty.m_as(u.m), external, rtol=TOL, atol=0)
    assert_allclose(
        result.propagated_uncertainty.m_as(u.m),
        z * np.hypot(*response),
        rtol=TOL,
        atol=0,
    )
    assert_allclose(
        result.estimate.to(u.m).responses[source].toarray(),
        [z * np.array(response)],
        rtol=TOL,
        atol=0,
    )


@pytest.mark.parametrize("z", [1e-200, 1e200])
def test_scaled_duplicate(z):
    source = Source("basis", True)
    x = Quantity.from_responses([0, 1] * u.m, {source: [[z], [z]]})
    with pytest.raises(ValueError, match="exact"):
        covariance_mean(x)


def test_small_contrast_under_large_common_error():
    # The common error drops out of the contrast. Equal readings give
    # zero scatter, distinguishable from a missing residual scale.
    source = Source("basis", True)
    rows = [[1e200, 1e-200, 0], [1e200, 0, -2e-200]]
    result = covariance_mean(Quantity.from_responses([3, 3] * u.m, {source: rows}))
    assert result.weights == (0.8, 0.2)
    assert result.degrees_of_freedom == 1
    assert result.estimate.nominal == 3 * u.m
    assert result.external_uncertainty == 0 * u.m
    assert result.propagated_uncertainty == 1e200 * u.m
    assert_allclose(
        result.estimate.responses[source].toarray(),
        [[1e200, 8e-201, -4e-201]],
        rtol=TOL,
        atol=0,
    )


@pytest.mark.parametrize("step", [1, -1])
def test_opposing_gains(step):
    source = Source("x", True)

    def fit(a):
        rows = [[1, 0], [1, 1], [2, a]]
        return covariance_mean(
            Quantity.from_responses([1, 1, 1] * u.m, {source: rows[::step]})
        )

    # Null response fixes the weights to (2-a, a, -1).
    with pytest.raises(ValueError, match="unit gain"):
        fit(2**56)
    a = 2**54
    result = fit(a)
    assert result.weights == (2 - a, a, -1)[::step]
    assert result.estimate.nominal == 1 * u.m
    assert result.propagated_uncertainty == 0 * u.m
    assert not result.estimate.responses[source].count_nonzero()


def test_negative_weight_output_overflow():
    source = Source("basis", True)
    with pytest.raises(ValueError, match="Estimate overflow"):
        covariance_mean(
            Quantity.from_responses([1e308, -1e308] * u.m, {source: [[1, 0], [2, 1]]})
        )
    # The common term survives, while the contrast fixes the external scale.
    with pytest.raises(ValueError, match="External uncertainty overflow"):
        covariance_mean(
            Quantity.from_responses([0, 10] * u.m, {source: [[1e308, 1], [1e308, -1]]})
        )


@pytest.mark.parametrize("n", [3, 5])
def test_common_response_and_factorised_covariance(n):
    source = Source("common", True)
    readings = [1] * n * u.m
    direct = Quantity.from_responses(readings, {source: [[1]] * n})
    reconstructed = Quantity(readings, covariance=np.ones((n, n)))
    for values in (direct, reconstructed):
        fit = covariance_mean(values)
        assert fit.weights == (1 / n,) * n
        assert fit.estimate.nominal == 1 * u.m
        assert fit.degrees_of_freedom == 0
        assert fit.external_uncertainty is None
        assert fit.propagated_uncertainty == 1 * u.m
    assert covariance_mean(direct).estimate.responses[source][0, 0] == 1


@pytest.mark.parametrize("k", [0, 0.5, 0.75, 0.875, 1, 1.125, 1.25, 1.5, 2])
def test_translated_negative_weight(k):
    # Minimise (1+b)^2 + 4b^2, then scale by the squared contrast / 5.
    source = Source("basis", True)
    values = Quantity.from_responses([k, k + 5] * u.m, {source: [[1, 0], [2, 2]]})
    fit = covariance_mean(values)
    assert fit.weights == (6 / 5, -1 / 5)
    assert fit.estimate.nominal == (k - 1) * u.m
    assert fit.external_uncertainty == 2 * u.m
    assert_allclose(fit.propagated_uncertainty.m_as(u.m), np.sqrt(0.8), rtol=TOL)


def test_opposing_weights_lose_response_despite_unit_gain():
    # The exact second gain is -2**52/3. Its rounded value and the
    # first gain still sum to one but no longer cancel the source.
    source = Source("shared", True)
    rows = [[1], [1 + 3 * 2.0**-52]]
    values = Quantity.from_responses([1, 1] * u.m, {source: rows})
    with pytest.raises(ValueError, match="fitted effect"):
        covariance_mean(values)


@pytest.mark.parametrize("repeats", [2, 3, 4, 5])
@pytest.mark.parametrize("position", [0, 1, 5])
def test_repeated_measurement_and_independent_reading(repeats, position):
    # Only two independent unit errors remain. The difference of one
    # metre has variance 2 m² and the average has variance 1/2 m².
    rows = [[1, 0]] * repeats
    rows.insert(position, [0, 1])
    basis = np.array(rows)
    readings = basis[:, 1]
    covariance = basis @ basis.T
    values = Quantity(readings * u.m, covariance=covariance)
    fit = covariance_mean(values)

    expected = np.where(readings, 0.5, 0.5 / repeats)
    np.testing.assert_array_equal(fit.weights, expected)
    assert fit.estimate.nominal == 0.5 * u.m
    assert fit.degrees_of_freedom == 1
    assert fit.external_uncertainty == 0.5 * u.m
    assert_allclose(fit.propagated_uncertainty.m_as(u.m), np.sqrt(0.5), rtol=TOL)

    # Observations with identical errors must agree exactly.
    inconsistent = readings.copy()
    inconsistent[np.flatnonzero(readings == 0)[1]] = 1
    with pytest.raises(ValueError, match="Inconsistent exact"):
        covariance_mean(Quantity(inconsistent * u.m, covariance=covariance))


def test_close_but_distinct_error_among_repeats():
    # An extra independent error on the third row gives a second
    # residual contrast. Rounding rows to equality would remove it.
    matrix = np.ones((4, 4))
    matrix[3] = matrix[:, 3] = [0, 0, 0, 1]
    matrix[2, 2] += 2.0**-42
    fit = covariance_mean(Quantity([0, 0, 1, 1] * u.m, covariance=matrix))
    assert fit.degrees_of_freedom == 2
    assert fit.external_uncertainty > 0 * u.m


def test_correlated_repeats_preserve_the_joint_error():
    # Two unit errors with covariance 1/2. Each error occurs on two
    # interleaved rows, so only one random contrast remains.
    matrix = np.tile([[1.0, 0.5], [0.5, 1.0]], (2, 2))
    values = Quantity([0, 2, 0, 2] * u.m, covariance=matrix)
    (factor,) = values.responses.values()
    rows = factor.toarray()
    assert rows.shape == matrix.shape
    np.testing.assert_array_equal(rows[:2], rows[2:])
    assert_allclose(rows @ rows.T, matrix, rtol=TOL)

    fit = covariance_mean(values)
    assert fit.degrees_of_freedom == 1
    assert_allclose(fit.weights, [0.25] * 4, rtol=TOL)
    assert_allclose(fit.estimate.nominal.m_as(u.m), 1, rtol=TOL)
    assert_allclose(fit.propagated_uncertainty.m_as(u.m), np.sqrt(0.75), rtol=TOL)
    assert_allclose(fit.external_uncertainty.m_as(u.m), np.sqrt(3), rtol=TOL)
