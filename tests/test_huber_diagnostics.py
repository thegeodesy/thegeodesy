"""Known-scale fault tests and case deletion controls."""

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from thegeodesy.analysis import (
    FaultDiagnostics,
    RankError,
    adjust_huber,
    diagnose_linear,
)


def test_shared_shift_and_invisible_datum():
    f = np.array([1.0, -1.0, 0.0, 2.0])
    a = np.ones((4, 1))
    y = 3 + 6 * f
    c = np.eye(4) + np.outer(f, f)
    fit = adjust_huber(a, y, c, shared=f[:, None])
    # Subtracting the mean leaves a direction of squared length 5.
    # Variance 1/5 from independent readings plus 1 from the shared source.
    test = fit.diagnostics(np.column_stack([f, -f, a]), targets=[[2]])
    assert test.observable.tolist() == [True, True, False]
    assert test.flagged.tolist() == [True, True, False]
    assert np.isnan(test.score[2]) and np.isinf(test.detectable[2])
    # Small dense projections, allowing for subtraction of the mean.
    assert_allclose(test.amplitude[:2], [6, -6], rtol=1e-13)
    assert_allclose(test.standard_error[:2], np.sqrt(6 / 5), rtol=1e-13)
    assert_allclose(test.score[:2], np.sqrt(30) * np.array([1, -1]), rtol=1e-13)
    assert_allclose(test.influence, [[1 / 6, -1 / 6, 2]], rtol=1e-13)
    assert_allclose(test.leverage.sum(), 1, atol=1e-14)
    assert_allclose(6 * norm.sf(test.critical), 0.05, atol=1e-14)
    shift = test.detectable[0] / test.standard_error[0]
    assert_allclose(
        norm.sf(test.critical - shift) + norm.cdf(-test.critical - shift),
        0.8,
        atol=1e-12,
        rtol=0,
    )


def test_high_leverage_masks_a_remote_endpoint():
    a = np.column_stack([np.ones(5), [0, 1, 2, 3, 30]])
    y = [0, 0, 0, 0, 10]
    fit = adjust_huber(a, y, np.ones(5))
    test = fit.diagnostics(targets=[[1, 15]])
    reduced = fit.leave_group_out(4)

    # Deleting the only remote point recovers a zero line. Its
    # influence at 15 km follows by centring the abscissae at 7.2 km.
    change = np.array([1, 15]) @ (fit.parameters - reduced.parameters)
    expected = 10 * (0.2 + (30 - 7.2) * (15 - 7.2) / np.sum((a[:, 1] - 7.2) ** 2))
    assert_allclose(change, expected, rtol=1e-14)
    assert_allclose(test.influence[0, 4] * 10, expected, rtol=1e-14)
    assert_allclose(fit.weights, 1)
    assert not test.flagged.any()
    assert test.leverage[4] > 0.99


def test_delete_interleaved_group_recomputes_weights():
    x = np.ones((5, 1))
    fit = adjust_huber(
        x, [1, 9, 1, 8, 1], np.ones(5), groups=list("ababc"), cutoff=[2, 1, 3]
    )
    reduced = fit.leave_group_out("b")
    assert reduced.groups == ("a", "c")
    assert_allclose(reduced.parameters, [1], rtol=1e-14)
    assert fit.parameters[0] > 1 and fit.weights[1] < 1
    with pytest.raises(ValueError):
        reduced.leave_group_out("b")

    fixed = adjust_huber(np.eye(2), [0, 1], [1, 1])
    result = fixed.diagnostics()
    assert not result.observable.any()
    assert np.isnan(result.global_pvalue)
    with pytest.raises(RankError):
        fixed.leave_group_out(0)


@pytest.mark.parametrize(
    "options",
    [
        {"alpha": 0},
        {"power": 1},
        {"power": 0.01},
        {"patterns": [1, 2]},
        {"targets": [[1, 2]]},
    ],
)
def test_invalid_test_settings(options):
    with pytest.raises(ValueError):
        diagnose_linear([[1], [1]], [0, 1], [1, 1], **options)


def test_cancelling_columns_and_small_visible_shift():
    a = np.column_stack([np.ones(4), 1 + 1e-6 * np.arange(4)])
    b = np.column_stack([a[:, 1] - a[:, 0], [1e-16, 0, 0, 0]])
    result = diagnose_linear(a, [2, 5, 3, 10], np.ones(4), b)

    assert result.observable.tolist() == [False, True]
    # Amplification of roundoff by the condition number of order 1e6.
    assert_allclose(result.influence[:, 0], [-1, 1], rtol=1e-9)


def test_known_covariance_and_representable_scale():
    with pytest.raises(ValueError, match="known"):
        diagnose_linear([[1]] * 3, [0, 1, 2], None)
    with pytest.raises(FloatingPointError):
        diagnose_linear([[1]] * 3, [0, 1, 2], [1] * 3, [[0], [5e-311], [1e-310]])


@pytest.mark.parametrize("group", [True, 1.0, np.array([1.0])])
def test_invalid_label_does_not_delete_integer_group(group):
    fit = adjust_huber([[1]] * 3, [0, 1, 2], [1] * 3)
    with pytest.raises(ValueError):
        fit.leave_group_out(group)


def test_saved_reference_diagnostics_keep_the_original_fields():
    fit = adjust_huber([[1]] * 4, [0, 0, 0, 8], [1] * 4, cutoff=1)
    result = fit.diagnostics()
    # The reference uses the original quadratic fit, including the outlier.
    assert_allclose(result.leverage, 0.25, rtol=1e-14)
    assert_allclose(result.redundancy, 0.75, rtol=1e-14)
    assert_allclose(
        result.residual_response[:, 3], [-0.25, -0.25, -0.25, 0.75], rtol=1e-14
    )
    assert result.flagged[3]

    saved = pickle.loads(pickle.dumps(result))
    np.testing.assert_array_equal(saved.residual_response, result.residual_response)
    original = result.__getstate__()[:10]
    restored = FaultDiagnostics.__new__(FaultDiagnostics)
    restored.__setstate__(original)
    for before, after in zip(original, restored.__getstate__()[:10], strict=True):
        np.testing.assert_array_equal(before, after)
    assert restored.residual_response is restored.redundancy is None
    assert restored.visibility is restored.degrees_of_freedom is None
    assert restored.covariance_kind == "known" and restored.test == "family"
