"""Synthetic controls for signed shifts in fixed linear adjustments."""

from dataclasses import fields, replace
from math import erfc, exp, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import analysis
from thegeodesy.analysis import _diagnostics, _linear, adjust_linear, diagnose_linear

# Centred readings in microgals, A as datum, no drift or epoch dependence.
# Parameters are the common intercept and B minus A. Each residual is y - Ax.
DESIGN = np.array([[1, 0], [1, 1], [1, 1], [1, 0]])
READINGS = np.array([0, 9, 11, 0])
TIE = [[0, 1]]

# A few dozen double-precision operations on short, well-scaled rows.
# Absolute allowances cover cancellation at zero in the stated units.
TOL = 5e-14


def test_abba_projection_without_refitting(monkeypatch):
    a, y, c = DESIGN, READINGS, np.ones(4)
    fit = adjust_linear(a, y, c)
    fresh = diagnose_linear(a, y, c, targets=TIE)
    # Independent fits with one extra microgal in each row.
    samples = np.column_stack((y, y[:, None] + np.eye(4)))
    estimates = np.linalg.lstsq(a, samples, rcond=None)[0]
    residuals = samples - a @ estimates

    def unexpected_solve(*args, **kwargs):
        pytest.fail("Supplied adjustment was solved again")

    for module in (analysis, _diagnostics, _linear):
        monkeypatch.setattr(module, "adjust_linear", unexpected_solve)
    monkeypatch.setattr(_linear, "_decompose", unexpected_solve)
    monkeypatch.setattr(np.linalg, "lstsq", unexpected_solve)

    result = diagnose_linear(a, y, c, targets=TIE, adjustment=fit)

    # Subtract the A and B pair means from the respective readings.
    projection = (
        np.array([[1, 0, 0, -1], [0, 1, -1, 0], [0, -1, 1, 0], [-1, 0, 0, 1]]) / 2
    )
    assert_allclose(result.residual_response, projection, rtol=0, atol=TOL)
    assert_allclose(result.influence, [[-0.5, 0.5, 0.5, -0.5]], rtol=0, atol=TOL)
    assert_allclose(
        result.residual_response, residuals[:, 1:] - residuals[:, :1], rtol=0, atol=TOL
    )
    assert_allclose(
        result.influence[0], estimates[1, 1:] - estimates[1, 0], rtol=0, atol=TOL
    )
    assert_allclose(result.redundancy, 0.5, rtol=TOL)
    assert_allclose(result.visibility, 1 / sqrt(2), rtol=TOL)
    assert_allclose(result.amplitude, [0, -2, 2, 0], rtol=0, atol=TOL)
    assert_allclose(result.standard_error, sqrt(2), rtol=TOL)
    assert_allclose(result.global_pvalue, exp(-1), rtol=TOL)
    assert result.degrees_of_freedom == 2
    assert result.observable.all() and not result.flagged.any()
    assert result.covariance_kind == "known" and result.test == "family"
    for field in fields(fresh):
        assert_array_equal(getattr(result, field.name), getattr(fresh, field.name))


def test_common_b_bias_moves_the_tie_without_a_signature():
    a, y, c = DESIGN, READINGS, np.ones(4)
    fit = adjust_linear(a, y, c)
    bias = np.array([0, 9, 9, 0])
    patterns = np.column_stack((bias, -bias, np.zeros(4)))
    result = diagnose_linear(a, y, c, patterns, targets=TIE, adjustment=fit)
    shifted = adjust_linear(a, y + bias, c)

    assert_allclose(result.influence, [[9, -9, 0]], rtol=0, atol=TOL)
    assert_allclose(shifted.parameters - fit.parameters, [0, 9], rtol=0, atol=TOL)
    assert_allclose(shifted.residuals, fit.residuals, rtol=0, atol=TOL)
    assert_array_equal(result.residual_response, np.zeros((4, 3)))
    assert_array_equal(result.redundancy, 0)
    assert_array_equal(result.visibility, 0)
    assert not result.observable.any() and not result.flagged.any()
    assert np.isposinf(result.detectable).all()
    for values in (result.amplitude, result.standard_error, result.score):
        assert np.isnan(values).all()


def test_single_and_family_power():
    # A 3 microgal within-pair difference gives a score between cutoffs.
    a, y, c = DESIGN, [0, 8, 11, 0], np.ones(4)
    fit = adjust_linear(a, y, c)
    family = diagnose_linear(a, y, c, adjustment=fit)
    single = diagnose_linear(a, y, c, np.eye(4)[:, [1]], adjustment=fit, test="single")

    # Independent bisection using erfc, with a standard error of sqrt(2).
    # Allow 4e-12 microgals for the scalar root tolerance times sqrt(2).
    assert_allclose(family.detectable, 4.722521106206087, rtol=0, atol=4e-12)
    assert_allclose(single.detectable, [3.962034959292055], rtol=0, atol=4e-12)
    assert single.test == "single"
    assert_array_equal(single.flagged, [True])
    assert not family.flagged.any()
    for result, count in ((single, 1), (family, 4)):
        z = result.critical
        shift = result.detectable[0] / sqrt(2)
        assert_allclose(count * erfc(z / sqrt(2)), 0.05, rtol=0, atol=TOL)
        power = (erfc((z - shift) / sqrt(2)) + erfc((z + shift) / sqrt(2))) / 2
        assert_allclose(power, 0.8, rtol=0, atol=1e-12)


def test_correlated_ties_by_two_independent_closures():
    a, y = DESIGN, READINGS
    c = np.array([[4, 1, 0, 1], [1, 3, -0.5, 0], [0, -0.5, 2, 0], [1, 0, 0, 2]])
    b = np.array([[1, 0, 2], [0, 1, -1], [0, 0, 0], [0, 0, 1]])
    # Eliminate both means. The two within-pair differences F y carry
    # all residual information. Project their covariance back to the rows.
    f = np.array([[1, 0, 0, -1], [0, 1, -1, 0]])
    weights = np.linalg.solve(f @ c @ f.T, f @ b)
    signature = c @ f.T @ weights
    information = ((f @ b) * weights).sum(axis=0)
    total = (b * np.linalg.solve(c, b)).sum(axis=0)
    target = np.array([[-1, 1, 0, 0]]) @ (b - signature)

    result = diagnose_linear(a, y, c, b, targets=TIE, adjustment=adjust_linear(a, y, c))

    assert_allclose(result.residual_response, signature, atol=TOL, rtol=TOL)
    assert_allclose(result.influence, target, atol=TOL, rtol=TOL)
    assert_allclose(result.redundancy, information / total, rtol=TOL)
    assert_allclose(result.visibility, np.sqrt(information), rtol=TOL)
    assert_allclose(result.amplitude, (f @ y) @ weights / information, rtol=TOL)
    assert_allclose(result.standard_error, 1 / np.sqrt(information), rtol=TOL)
    assert not np.isclose(result.redundancy[0], 1 - result.leverage[0])

    order = [2, 0, 3, 1]
    inputs = a[order], y[order], c[np.ix_(order, order)]
    reverse = diagnose_linear(
        *inputs, -b[order], targets=TIE, adjustment=adjust_linear(*inputs)
    )
    assert_allclose(reverse.residual_response, -signature[order], atol=TOL, rtol=TOL)
    assert_allclose(reverse.leverage, result.leverage[order], rtol=TOL)
    for name in ("amplitude", "score", "influence"):
        assert_allclose(
            getattr(reverse, name), -getattr(result, name), atol=TOL, rtol=TOL
        )
    for name in ("standard_error", "visibility", "redundancy", "detectable"):
        assert_allclose(getattr(reverse, name), getattr(result, name), rtol=TOL)
    assert_array_equal(reverse.observable, result.observable)
    assert_array_equal(reverse.flagged, result.flagged)


@pytest.mark.parametrize("ratio", [1, 1e6, 1e12])
def test_visibility_survives_unequal_precision(ratio):
    # Cover a millionfold ratio in inverse variance and in reciprocal
    # standard deviation. The latter can amplify round-off by 10**6.
    a, y = DESIGN, READINGS
    c = [1, 1 / ratio, 1, 1]
    b = np.column_stack((a, np.eye(4)[:, 1:3]))
    fit = adjust_linear(a, y, c)
    result = diagnose_linear(a, y, c, b, adjustment=fit, targets=TIE)

    assert_array_equal(result.observable, [False, False, True, True])
    assert np.isinf(result.detectable[:2]).all()
    assert_array_equal(result.residual_response[:, :2], 0)
    fractions = np.array([1, ratio]) / (1 + ratio)
    assert_allclose(result.redundancy[2:], fractions, rtol=2e-9)
    assert_allclose(result.visibility[2:], sqrt(ratio / (1 + ratio)), rtol=2e-9)
    assert_allclose(result.influence, [[0, 1, *fractions[::-1]]], rtol=0, atol=2e-9)


def test_tiny_weighted_fraction_is_still_visible():
    # A shift nearly common to both rows differs by 2**-30 on the less
    # precise reading. Its relative weighted length can fall below epsilon.
    a, y = [[1], [1]], [0, 1]
    delta = 2.0**-30
    for variance in (1, 1e12):
        c = [1, variance]
        result = diagnose_linear(
            a, y, c, [[1], [1 + delta]], adjustment=adjust_linear(a, y, c)
        )
        assert result.observable.item()
        # Subtraction loses about 30 bits from a binary64 unit shift.
        assert_allclose(result.visibility, delta / sqrt(1 + variance), rtol=1e-6)
        assert np.isfinite(result.detectable).all()


def test_working_metric_supplies_no_significance():
    a, y = DESIGN, [0, -50, 50, 0]
    b = np.column_stack((np.eye(4)[:, 1], a[:, 1]))
    for scale in (1, 100):
        c = np.full(4, scale)
        result = diagnose_linear(
            a,
            y,
            c,
            b,
            targets=TIE,
            adjustment=adjust_linear(a, y, c),
            covariance_kind="working",
        )
        assert result.covariance_kind == "working"
        assert_array_equal(result.observable, [True, False])
        assert_allclose(result.amplitude[0], -100, rtol=TOL)
        assert_allclose(result.influence, [[0.5, 1]], rtol=TOL)
        assert_allclose(result.redundancy, [0.5, 0], rtol=TOL)
        assert not result.flagged.any()
        assert np.isnan(result.global_pvalue) and np.isnan(result.critical)
        assert np.isnan(result.score).all() and np.isnan(result.standard_error).all()
        assert np.isnan(result.detectable[0]) and np.isposinf(result.detectable[1])


def test_exactly_determined_fit_has_no_detection_power():
    a = np.array([[1, 0], [1, 1]])
    y, c = [1, 3], [[3, -1], [-1, 2]]
    result = diagnose_linear(a, y, c, adjustment=adjust_linear(a, y, c), targets=TIE)
    assert result.degrees_of_freedom == 0
    assert np.isnan(result.global_pvalue)
    assert not result.observable.any()
    assert np.isposinf(result.detectable).all()
    assert_array_equal(result.redundancy, 0)
    assert_array_equal(result.residual_response, 0)
    assert_allclose(result.influence, [[-1, 1]], rtol=TOL)


def test_incompatible_adjustment_is_rejected_even_if_it_fits_the_data():
    a, y, c = DESIGN, READINGS, np.ones(4)
    fit = adjust_linear(a, y, c)
    # An oblique left inverse agrees on both design columns and these y.
    # Even its own propagated covariance cannot make it the GLS gain.
    gain = fit.gain + np.array([[1, 0, 0, -1], [0, 0, 0, 0]])
    wrong = replace(fit, gain=gain, covariance=gain @ gain.T)
    with pytest.raises(ValueError, match="gain or metric"):
        diagnose_linear(a, y, c, adjustment=wrong)

    for inputs in (
        (a, y + 1, c),
        (a, y[::-1], c),
        (a[:, ::-1], y, c),
        (a, y, 2 * c),
        (a, y, [1, 2, 1, 1]),
    ):
        with pytest.raises(ValueError, match="adjustment"):
            diagnose_linear(*inputs, adjustment=fit)

    for changed in (
        {"gain": np.zeros_like(fit.gain)},
        {"gain": fit.gain.T},
        {"rank": 1},
        {"degrees_of_freedom": 0},
        {"parameters": fit.parameters + 1},
        {"residuals": -fit.residuals},
        {"weighted_residuals": np.ones(4)},
        {"chi_square": 0.0},
        {"covariance": 2 * fit.covariance},
        {"null_space": np.ones((2, 1))},
    ):
        with pytest.raises(ValueError, match="adjustment"):
            diagnose_linear(a, y, c, adjustment=replace(fit, **changed))


def test_supplied_fit_requires_the_full_rank_model_and_valid_inputs():
    a, y, c = DESIGN, READINGS, np.ones(4)
    fit = adjust_linear(a, y, c)
    constrained = adjust_linear(a, y, c, constraints=([[1, 0]], [0]))
    with pytest.raises(ValueError, match="unconstrained"):
        diagnose_linear(a, y, c, adjustment=constrained)
    with pytest.raises(TypeError, match="LinearAdjustment"):
        diagnose_linear(a, y, c, adjustment=analysis.adjust_huber(a, y, c))
    with pytest.raises(ValueError, match="positive definite"):
        diagnose_linear(a, y, np.ones((4, 4)), adjustment=fit)
    with pytest.raises(ValueError, match="finite"):
        diagnose_linear(a, [0, np.nan, 11, 0], c, adjustment=fit)
    with pytest.raises(ValueError, match="finite"):
        diagnose_linear(a, y, c, adjustment=replace(fit, gain=fit.gain * np.nan))
    with pytest.raises(ValueError, match="prespecified"):
        diagnose_linear(a, y, c, test="single", adjustment=fit)
    with pytest.raises(ValueError, match="covariance_kind"):
        diagnose_linear(a, y, c, covariance_kind="estimated", adjustment=fit)
    with pytest.raises(ValueError, match="test"):
        diagnose_linear(a, y, c, test="multiple", adjustment=fit)


def test_visibility_at_the_rounding_limit_is_geometric():
    # With two equal rows the distance to the mean line is delta/sqrt(2).
    # The bound near [1, 1] is 32 * 2 * eps * 2 * sqrt(2), about 4e-14.
    a, y = [[1], [1]], [0, 1]
    b = [[1, 1], [1 + 5e-14, 1 + 1e-13]]
    for c in ([1, 1], [1, 1e6], [1e6, 1], [1, 1e12]):
        result = diagnose_linear(a, y, c, b, adjustment=adjust_linear(a, y, c))
        assert_array_equal(result.observable, [False, True])
        assert np.isinf(result.detectable[0])
        assert np.isfinite(result.detectable[1])


@pytest.mark.parametrize("y", (READINGS, [0, 10, 10, 0]))
def test_unconstrained_dense_adjustment_with_positive_definite_covariance(y):
    # Permitting singular covariance also selects the dense solver for
    # regular problems. Its error contrasts round independently of y - Ax.
    a, c = DESIGN, np.eye(4) + 1
    fit = adjust_linear(a, y, c, allow_singular=True)
    result = diagnose_linear(a, y, c, adjustment=fit, targets=TIE)
    assert_allclose(result.influence, [[-0.5, 0.5, 0.5, -0.5]], rtol=0, atol=TOL)
    assert_allclose(
        result.amplitude, [0, y[1] - y[2], y[2] - y[1], 0], rtol=0, atol=TOL
    )


def test_large_gain_cannot_certify_a_rank_deficient_design():
    # A tiny trend is still resolved at the default rank threshold.
    # Erasing the trend destroys rank even though y and its fit are zero.
    a = np.ones((4, 2))
    a[:, 1] += 1e-14 * np.arange(4)
    y, c = np.zeros(4), np.ones(4)
    fit = adjust_linear(a, y, c)
    with pytest.raises(ValueError, match="adjustment"):
        diagnose_linear(np.ones_like(a), y, c, adjustment=fit)


def test_oblique_gain_with_cancelling_parameters():
    a = [[1, 1], [1, 1], [0, 1e-7]]
    y = [0, 0, 0]
    c = [1, 1, 1]
    # The sum is the mean, independent of the third observation.
    fit = adjust_linear(a, y, c)
    result = diagnose_linear(a, y, c, targets=[[1, 1]], adjustment=fit)
    assert_allclose(result.influence, [[0.5, 0.5, 0]], atol=1e-8, rtol=0)
    assert_allclose(result.redundancy, [0.5, 0.5, 0], atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match="gain or metric"):
        diagnose_linear(
            a, y, c, targets=[[1, 1]], adjustment=adjust_linear(a, y, [1, 9, 1])
        )


def test_exact_row_cannot_mask_wrong_contrast_cost():
    a = [[1, 0], [0, 1], [0, 1]]
    y = [1e8, -2, 2]
    c = [[1e-12, 0, 0], [0, 2, -1], [0, -1, 2]]
    fit = adjust_linear(a, y, c)
    # The only contrast has squared length 4**2 / 6.
    result = diagnose_linear(a, y, c, adjustment=fit)
    assert_allclose(result.global_pvalue, erfc(sqrt(4 / 3)), atol=TOL, rtol=0)
    old = adjust_linear(a, y, [1e-12, 1, 1])
    for wrong in (
        old,
        replace(fit, chi_square=8),
        replace(fit, weighted_residuals=old.weighted_residuals),
    ):
        with pytest.raises(ValueError, match="adjustment"):
            diagnose_linear(a, y, c, adjustment=wrong)


@pytest.mark.parametrize("rho,dense", [(0.999999999, False), (0.9999, True)])
def test_correlated_gain_cancellation(rho, dense):
    a, y, c = [[1], [2]], [0, 1], [[1, rho], [rho, 1]]
    fit = adjust_linear(a, y, c, allow_singular=dense)
    result = diagnose_linear(a, y, c, adjustment=fit)
    # Contrast (2, -1). Whitening can amplify errors by about 5e4.
    assert_allclose(result.score, np.array([-1, 1]) / sqrt(5 - 4 * rho), rtol=2e-11)


@pytest.mark.parametrize("dense", [True, False])
def test_correlated_weighted_residual_cancellation(dense):
    if dense:
        a, y, c = [[1]] * 2, [0, 1], [[1, 0.9999], [0.9999, 1]]
    else:
        rho = 0.99999999
        a, y, c = [[1]] * 3, [0, 1, 2], [[1, rho, 0], [rho, 1, 0], [0, 0, 1]]
    fit = adjust_linear(a, y, c, allow_singular=dense)
    result = diagnose_linear(a, y, c, adjustment=fit)
    assert result.degrees_of_freedom == len(y) - 1
    assert_allclose(result.score, diagnose_linear(a, y, c).score, rtol=2e-11)
    if dense:
        assert_allclose(result.score, np.array([-1, 1]) / sqrt(0.0002), rtol=2e-11)


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("s", [1e-20, 1e-15, 2e-15, 1.0])
@pytest.mark.parametrize("absorbed", [False, True])
def test_small_design_row(order, reuse, absorbed, s):
    a = np.array([[1, 1], [1, 1], [0, s]])[order]
    y = np.array([1, -1, 0])[order]
    c = np.array([1, 1, s * s])[order]
    b = a[:, 1] - a[:, 0] if absorbed else y
    fit = adjust_linear(a, y, c) if reuse else None
    result = diagnose_linear(a, y, c, b[:, None], adjustment=fit)
    assert result.observable.item() != absorbed
    if absorbed:
        assert_allclose(result.influence[:, 0], [-1, 1], atol=TOL, rtol=0)
        assert_array_equal(result.residual_response, 0)
        assert not result.flagged.item()
        assert np.isinf(result.detectable.item())
    else:
        assert_allclose(result.visibility, sqrt(2), atol=TOL, rtol=0)
        assert_allclose(result.detectable, 1.9810174796460276, atol=TOL, rtol=0)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
def test_exact_zero_with_independently_formed_contrast(dense, order):
    a = np.array([[1, 0], [1, 1], [1, 1]])[order]
    y = np.array([0, 1, -1])[order]
    c = np.ones(3)
    fit = adjust_linear(a, y, c, allow_singular=dense)
    result = diagnose_linear(a, y, c, adjustment=fit)
    # Only the difference of the two repeated readings survives.
    assert_array_equal(result.observable, y != 0)
    assert_allclose(result.redundancy, abs(y) / 2, atol=TOL, rtol=0)
    assert_allclose(result.score[y != 0], y[y != 0] * sqrt(2), atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="weighted residuals"):
        diagnose_linear(
            a, y, c, adjustment=replace(fit, weighted_residuals=y + (y == 0))
        )


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_common_mode_with_small_difference_variance(dense, sign):
    rho = 0.99999
    a, y = [[1], [1]], np.array([0, 1])[::sign]
    c = [[1, rho], [rho, 1]]
    fit = adjust_linear(a, y, c, allow_singular=dense)
    result = diagnose_linear(a, y, c, adjustment=fit)
    # Symmetric mean and a single difference. The small eigenvalue
    # amplifies binary64 errors by up to 1 / (1 - rho).
    assert result.degrees_of_freedom == 1
    assert_allclose(result.influence, [[0.5, 0.5]], rtol=2e-11)
    expected = sign * np.array([-1, 1]) / sqrt(2 * (1 - rho))
    assert_allclose(result.score, expected, rtol=2e-11)
    with pytest.raises(ValueError, match="adjustment"):
        diagnose_linear(
            a, y, c, adjustment=replace(fit, gain=fit.gain + np.array([1e-5, -1e-5]))
        )
    with pytest.raises(ValueError, match="adjustment"):
        diagnose_linear(a, y[::-1], c, adjustment=fit)
    with pytest.raises(ValueError, match="adjustment"):
        diagnose_linear(a, y, [[1, 0.9999], [0.9999, 1]], adjustment=fit)


@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_resolved_low_precision_difference_in_equivalent_units(scale):
    # Scale the second reading and its standard deviation together.
    delta = 2.0**-30
    a = [[1], [scale]]
    y = [0, scale]
    c = [1, (scale * 1e6) ** 2]
    b = [[1], [scale * (1 + delta)]]
    result = diagnose_linear(a, y, c, b, adjustment=adjust_linear(a, y, c))
    assert result.observable.item()
    assert_allclose(result.visibility, delta / sqrt(1 + 1e12), rtol=1e-6)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("rho", [0.99999, -0.99999, 0.9999999, -0.9999999])
def test_repeated_reading_with_correlated_intercept(dense, rho):
    # The only closure is y3 - y2, variance 2. Correlation transfers
    # half its value times rho to the fitted intercept.
    args = DESIGN[:3], [0, 0, 1], [[1, rho, 0], [rho, 1, 0], [0, 0, 1]]
    fit = adjust_linear(*args, allow_singular=dense)
    result = diagnose_linear(*args, adjustment=fit)
    # Whitening can amplify round-off by 1/sqrt(1-|rho|).
    tol = TOL / sqrt(1 - abs(rho))
    assert_allclose(fit.parameters, [rho / 2, (1 - rho) / 2], atol=tol, rtol=0)
    assert_allclose(fit.chi_square, 0.5, atol=tol, rtol=0)
    assert_allclose(result.score, [np.nan, -sqrt(0.5), sqrt(0.5)], atol=tol, rtol=0)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("rho", [0.9999999, -0.9999999])
@pytest.mark.parametrize("t", [2.0, 1e-10])
def test_small_slope_from_independent_contrasts(dense, rho, t):
    # Multiply the scalar normal equation by 1 - rho². For y = e3
    # the right side is 3(1-rho²). Two parameter-free contrasts give
    # the score numerator and variance independently of the gain.
    a = np.array([[1], [t], [3]])
    y = np.array([0, 0, 1])
    c = np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1]])
    delta = (1 - rho) * (1 + rho)
    slope = 3 * delta / (1 + t * t - 2 * rho * t + 9 * delta)
    b = np.array([[-t, 1, 0], [-3, 0, 1]])
    precision = b.T @ np.linalg.inv(b @ c @ b.T) @ b
    scores = precision @ y / np.sqrt(precision.diagonal())
    fit = adjust_linear(a, y, c, allow_singular=dense)
    result = diagnose_linear(a, y, c, adjustment=fit)
    assert result.degrees_of_freedom == 2
    assert_allclose(fit.parameters, [slope], atol=TOL, rtol=0)
    assert_allclose(result.score, scores, atol=TOL / sqrt(delta), rtol=0)
    with pytest.raises(ValueError, match="parameters"):
        diagnose_linear(
            a, y, c, adjustment=replace(fit, parameters=fit.parameters + 1e-7)
        )


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("rho", [-0.9, 0.9])
def test_exact_row_sharing_a_correlated_parameter(dense, rho):
    # x2 is fixed by the third reading. In the contrast solver its
    # computed value can retain rounding from the first two readings.
    args = [[1, 1], [1, 1], [0, 1]], [1, 0, 0], [[1, rho, 0], [rho, 1, 0], [0, 0, 1]]
    fit = adjust_linear(*args, allow_singular=dense)
    result = diagnose_linear(*args, adjustment=fit)
    assert_allclose(fit.parameters, [0.5, 0], atol=TOL, rtol=0)
    expected = np.array([1, -1, np.nan]) / sqrt(2 * (1 - rho))
    assert_allclose(result.score, expected, atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="weighted residuals"):
        diagnose_linear(
            *args,
            adjustment=replace(
                fit, weighted_residuals=fit.weighted_residuals + np.array([0, 0, 1e-7])
            ),
        )


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 3, 1]])
@pytest.mark.parametrize("c", [np.ones(4), np.eye(4), np.eye(4) + 0.2])
@pytest.mark.parametrize("pair", [(1, 0), (0, 0), (1, 1)])
def test_disconnected_pair_means(dense, order, c, pair):
    a = np.repeat(np.eye(2), 2, axis=0)[order]
    y = np.array([*pair, 0, 0])[order]
    fit = adjust_linear(a, y, c, allow_singular=dense)
    result = diagnose_linear(a, y, c, adjustment=fit)
    # Each difference has variance two, even on the all-zero block.
    expected = (pair[0] - pair[1]) * np.array([1, -1, 0, 0])[order] / sqrt(2)
    assert_allclose(result.score, expected, atol=TOL, rtol=0)
    wrong = replace(fit, weighted_residuals=fit.weighted_residuals + (a[:, 1] * 1e-7))
    with pytest.raises(ValueError, match="weighted residuals"):
        diagnose_linear(a, y, c, adjustment=wrong)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
@pytest.mark.parametrize("datum", [0, 2**45, -(2**45)])
@pytest.mark.parametrize("shift", [0, 2**45])
def test_contrast_metric_independent_of_intercept(dense, order, datum, shift):
    a = DESIGN[:3][order]
    y = np.array([datum, -2, 2])[order] + shift
    c = np.array([[1, 0, 0], [0, 2, -1], [0, -1, 2]])[np.ix_(order, order)]
    old = adjust_linear(a, y, np.ones(3), allow_singular=dense)
    fit = adjust_linear(a, y, c, allow_singular=dense)
    # Changing only the difference variance leaves the pair mean intact.
    assert_allclose(old.gain, fit.gain, atol=TOL, rtol=0)
    result = diagnose_linear(a, y, c, adjustment=fit)
    assert_allclose(
        result.score, np.array([np.nan, -4, 4])[order] / sqrt(6), atol=TOL, rtol=0
    )
    if not datum and not shift:
        assert_allclose(result.global_pvalue, erfc(sqrt(4 / 3)), atol=TOL, rtol=0)
    for wrong in (
        old,
        replace(fit, chi_square=old.chi_square),
        replace(fit, weighted_residuals=-fit.weighted_residuals),
    ):
        with pytest.raises(ValueError, match="adjustment"):
            diagnose_linear(a, y, c, adjustment=wrong)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_unequal_precision_contrast(order, modes, matrix, scale):
    # The unit difference has variance 1e12 + 1 before changing units.
    v = np.array([1e12, 1])[order] * scale**2
    args = [[1], [1]], np.array([0, 1])[order] * scale, np.diag(v) if matrix else v
    fit = adjust_linear(*args, allow_singular=modes)
    result = diagnose_linear(*args, adjustment=fit)
    assert result.degrees_of_freedom == 1
    signs = np.array([-1, 1])[order]
    assert_allclose(result.score, signs / sqrt(1e12 + 1), atol=TOL, rtol=0)
    # A unit mode rotated by a few ulps loses up to a factor 1e6
    # in relative accuracy on the small contrast.
    relative = 8 * np.finfo(float).eps * 1e6
    assert_allclose(fit.weighted_residuals * scale, signs / (1e12 + 1), rtol=relative)
    assert_allclose(fit.chi_square, 1 / (1e12 + 1), rtol=relative)
    wrong = replace(fit, weighted_residuals=-fit.weighted_residuals)
    with pytest.raises(ValueError, match="weighted residuals"):
        diagnose_linear(*args, adjustment=wrong)


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
@pytest.mark.parametrize("datum", [0, 2**45, -(2**45)])
@pytest.mark.parametrize("shift", [0, 2**45])
@pytest.mark.parametrize("delta", [0, 2])
def test_ordinary_cost_from_pair_difference(order, datum, shift, delta):
    y = np.array([datum, -delta, delta])[order] + shift
    c = np.array([[1, 0, 0], [0, 2, -1], [0, -1, 2]])[np.ix_(order, order)]
    args = DESIGN[:3][order], y, c
    fit = adjust_linear(*args)
    # The difference has variance six, independent of the pair mean
    # (variance 1/2) and the datum (variance one).
    residual = np.array([0, -delta, delta])[order]
    cost = (2 * delta) ** 2 / 6
    assert_allclose(fit.residuals, residual, atol=TOL, rtol=0)
    assert_allclose(fit.weighted_residuals, residual / 3, atol=TOL, rtol=0)
    assert_allclose(fit.chi_square, cost, atol=TOL, rtol=0)
    assert_allclose(fit.covariance, [[1, -1], [-1, 1.5]], atol=TOL, rtol=0)
    for supplied in (fit, None):
        result = diagnose_linear(*args, adjustment=supplied)
        assert_allclose(result.global_pvalue, erfc(sqrt(cost / 2)), atol=TOL, rtol=0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("level", [0, 1])
def test_unequal_precision_with_independent_zero_contrasts(reverse, modes, level):
    order = slice(None, None, -1 if reverse else 1)
    a = np.repeat(np.eye(3), 2, axis=0)[order]
    y = np.array([0, 1, level, level, 0, 0])[order]
    v = np.array([1e12, 1, 1, 1, 1, 1])[order]
    fit = adjust_linear(a, y, v, allow_singular=modes)
    result = diagnose_linear(a, y, v, adjustment=fit)
    expected = np.array([-1, 1, 0, 0, 0, 0])[order] / sqrt(1e12 + 1)
    assert_allclose(result.score, expected, atol=TOL, rtol=0)
    wrong = replace(fit, weighted_residuals=fit.weighted_residuals + a[:, 2] * 1e-9)
    with pytest.raises(ValueError, match="weighted residuals"):
        diagnose_linear(a, y, v, adjustment=wrong)


@pytest.mark.parametrize("multiple", [1, 5, 1.1])
@pytest.mark.parametrize("datum", [0, 2**45])
@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("disconnected", [False, True])
def test_resolved_contrast_with_cancelling_levels(
    multiple, datum, dense, reverse, disconnected
):
    # The only closure is y3 - multiple * y2. Its variance is q.T C q,
    # so the signed weighted residual is q times closure / variance.
    a = np.array([[1, 0], [1, 1], [multiple, multiple]])
    y = np.array([datum, -2, 2])
    q = np.array([0, -multiple, 1])
    if disconnected:
        a = np.pad(a, ((0, 1), (0, 1)))
        a[-1, -1] = 1
        y = np.append(y, -(2**45))
        q = np.append(q, 0)
    old = y.copy()
    old[1:3] = 0
    c = np.eye(len(y))
    if dense:
        c[1:3, 1:3] = [[2, -1], [-1, 2]]
    if reverse:
        a, y, old, q, c = a[::-1], y[::-1], old[::-1], q[::-1], c[::-1, ::-1]
    metric = c if dense else c.diagonal()
    closure = 2 * (1 + multiple)
    variance = q @ c @ q
    weighted = q * (closure / variance)
    cost = closure**2 / variance
    fit = adjust_linear(a, y, metric)
    assert_allclose(fit.residuals, c @ weighted, atol=TOL, rtol=0)
    assert_allclose(fit.weighted_residuals, weighted, atol=TOL, rtol=0)
    assert_allclose(fit.chi_square, cost, atol=TOL, rtol=0)
    for supplied in (fit, None):
        result = diagnose_linear(a, y, metric, adjustment=supplied)
        assert_allclose(result.global_pvalue, erfc(sqrt(cost / 2)), atol=TOL, rtol=0)
    stale = adjust_linear(a, old, metric)
    with pytest.raises(ValueError, match="adjustment"):
        diagnose_linear(a, y, metric, adjustment=stale)


def test_exact_fit_with_unrepresentable_sum_of_magnitudes():
    fit = adjust_linear([[1]], [1e308], [1])
    assert_array_equal(fit.residuals, [0])
    assert_array_equal(fit.weighted_residuals, [0])
    assert fit.chi_square == 0


@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("level", [1, 2**30])
@pytest.mark.parametrize("metric", [[1e12, 1, 1], [[2, 1, 0], [1, 2, 0], [0, 0, 1]]])
def test_exact_mean_at_mode_resolution(modes, level, metric):
    # Constant readings have zero contrast. Rounding a mode dot product
    # can leave a nonzero squared cost even when subtraction is exact.
    args = [[1]] * 3, [level] * 3, metric
    fit = adjust_linear(*args, allow_singular=modes)
    for supplied in (None, fit):
        result = diagnose_linear(*args, adjustment=supplied)
        assert result.degrees_of_freedom == 2
        assert_allclose(result.score, 0, atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="Inconsistent adjustment"):
        diagnose_linear(*args, adjustment=replace(fit, chi_square=1))


@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("metric", [[1, 1], [[1, 0.5], [0.5, 1]]])
def test_no_contrast_with_opposite_levels(modes, metric):
    args = np.eye(2), [1, -1], metric
    fit = adjust_linear(*args, allow_singular=modes)
    result = diagnose_linear(*args, adjustment=fit)
    assert result.degrees_of_freedom == 0
    assert not result.observable.any()


@pytest.mark.parametrize("level", [1e308, -1e308, 1e-300])
def test_extreme_exact_reading(level):
    args = [[1]], [level], [1]
    for supplied in (None, adjust_linear(*args)):
        result = diagnose_linear(*args, adjustment=supplied)
        assert_array_equal(result.influence, [[1]])
        assert_array_equal(result.redundancy, [0])
        assert np.isnan(result.score.item())
    with pytest.raises(ValueError, match="adjustment"):
        diagnose_linear(*args, adjustment=adjust_linear([[1]], [-level], [1]))


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("pair", [[1, 1], [-2, 2]])
def test_extreme_independent_datum(dense, pair):
    a = [[1, 0], [0, 1], [0, 1]]
    y = [1e308, *pair]
    c = np.eye(3) if dense else np.ones(3)
    fit = adjust_linear(a, y, c)
    result = diagnose_linear(a, y, c, adjustment=fit)
    # Only the last two readings enter the unit-variance pair difference.
    if pair[1] != pair[0]:
        wrong = replace(fit, weighted_residuals=-fit.weighted_residuals)
        with pytest.raises(ValueError, match="weighted residuals"):
            diagnose_linear(a, y, c, adjustment=wrong)
    expected = (pair[1] - pair[0]) / sqrt(2)
    assert_allclose(result.score[1:], [-expected, expected], atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="adjustment"):
        diagnose_linear(a, [1e308, pair[0], pair[1] + 1], c, adjustment=fit)


@pytest.mark.parametrize("variance", [1, 1e6])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scale", [1, 1e-6, 1e6])
def test_visible_zero_design_row(variance, reverse, scale):
    order = slice(None, None, -1 if reverse else 1)
    a = np.array([[1], [0]])[order]
    y = np.array([0, 4])[order] * scale
    c = np.array([variance, 1])[order] * scale**2
    b = np.array([[1e14, 1e14], [1, 0]])[order] * scale
    for supplied in (None, adjust_linear(a, y, c)):
        result = diagnose_linear(a, y, c, b, adjustment=supplied)
        assert_array_equal(result.observable, [True, False])
        assert_array_equal(result.flagged, [True, False])
        assert_allclose(result.score[0], 4, atol=TOL, rtol=0)
        assert_allclose(result.visibility, [1, 0], atol=TOL, rtol=0)
        assert np.isinf(result.detectable[1])


@pytest.mark.parametrize("reverse", [False, True])
def test_local_closure_in_disconnected_design(reverse):
    # Difference of the final rows has variance one. Their common level
    # can absorb the second pattern but cannot absorb the first.
    order = slice(None, None, -1 if reverse else 1)
    a = np.array([[1, 0], [0, 1], [0, 1]])[order]
    y = np.array([0, 0, 4])[order]
    c = np.array([[1, 0, 0], [0, 1, 0.5], [0, 0.5, 1]])[order, order]
    b = np.array([[1e14, 1e14], [0, 1], [1, 1]])[order]
    for supplied in (None, adjust_linear(a, y, c)):
        result = diagnose_linear(a, y, c, b, adjustment=supplied)
        assert_array_equal(result.observable, [True, False])
        assert_allclose(result.score[0], 4, atol=TOL, rtol=0)
        assert_allclose(result.visibility, [1, 0], atol=TOL, rtol=0)


def test_opposite_extreme_exact_blocks():
    args = np.eye(2), [1e308, -1e308], [1, 1]
    result = diagnose_linear(*args, adjustment=adjust_linear(*args))
    assert_array_equal(result.influence, np.eye(2))
    assert_array_equal(result.redundancy, [0, 0])


@pytest.mark.parametrize("modes", [False, True])
def test_correlated_zero_design_response(modes):
    args = [[1], [0]], [0, 4], [[1, 0.5], [0.5, 1]]
    for supplied in (None, adjust_linear(*args, allow_singular=modes)):
        result = diagnose_linear(*args, [[1e14], [1]], adjustment=supplied)
        # The first response is the conditional mean given the second.
        assert_allclose(result.residual_response[:, 0], [0.5, 1], atol=TOL, rtol=0)
        assert_allclose(result.score, [4], atol=TOL, rtol=0)
        assert result.flagged.item()


@pytest.mark.parametrize("power,small", [(60, 0), (100, 0), (500, -100), (1022, -400)])
@pytest.mark.parametrize("multiple,reverse", [(3, False), (5, True)])
@pytest.mark.parametrize("correlated", [False, True])
def test_signed_closure_across_refinements(power, small, multiple, reverse, correlated):
    # q annihilates both columns. The first level drops out exactly,
    # leaving 2(m+1) units of closure before scaling. Compare in units
    # of the small signal so that a tiny contrast cannot pass as zero.
    order = slice(None, None, -1 if reverse else 1)
    a = np.array([[1, 0], [1, 1], [multiple, multiple]])[order]
    scale = 2.0**small
    y = np.array([2.0**power, -2 * scale, 2 * scale])[order]
    q = np.array([0, -multiple, 1])[order]
    c = np.eye(3)
    if correlated:
        c[1:, 1:] = [[2, -1], [-1, 2]]
    c = c[order, order]
    metric = c if correlated else c.diagonal()
    closure = 2 * (multiple + 1)
    variance = q @ c @ q
    expected = closure / sqrt(variance)
    weighted = q * (closure / variance)
    signature = c @ weighted
    fit = adjust_linear(a, y, metric)
    assert_allclose(fit.residuals / scale, signature, rtol=0, atol=TOL)
    assert_allclose(fit.weighted_residuals / scale, weighted, rtol=0, atol=TOL)
    assert_allclose(fit.chi_square / scale**2, expected**2, rtol=0, atol=TOL)
    patterns = np.column_stack((y, -y, a[:, 1]))
    for supplied in (None, fit):
        r = diagnose_linear(a, y, metric, patterns, adjustment=supplied)
        assert_array_equal(r.observable, [True, True, False])
        assert_allclose(
            r.residual_response / scale,
            np.column_stack((signature, -signature, np.zeros(3))),
            rtol=0,
            atol=TOL,
        )
        assert_allclose(r.visibility / scale, [expected, expected, 0], rtol=0, atol=TOL)
        assert_allclose(r.score[:2] / scale, [expected, -expected], rtol=0, atol=TOL)
        assert_allclose(
            r.global_pvalue, erfc(scale * expected / sqrt(2)), rtol=0, atol=TOL
        )


def test_large_pattern_with_small_observations():
    # The datum is absent from q = (0, -3, 1). Both closures are +8.
    args = [[1, 0], [1, 1], [3, 3]], [0, -2, 2], [1] * 3
    for supplied in (None, adjust_linear(*args)):
        r = diagnose_linear(*args, [[2**60], [-2], [2]], adjustment=supplied)
        assert_allclose(r.score, 8 / sqrt(10), atol=TOL, rtol=0)
        assert_allclose(r.visibility, 8 / sqrt(10), atol=TOL, rtol=0)
        assert_allclose(r.residual_response[:, 0], [0, -2.4, 0.8], atol=TOL, rtol=0)


@pytest.mark.parametrize("power", [45, 60, 100, 500])
@pytest.mark.parametrize("extra", [False, True])
def test_target_cancellation_across_refinements(power, extra):
    # The sum of the first two parameters fits (-2, 2) against (1, 3),
    # giving 4/10. An independent fourth reading fixes a third parameter.
    a = [[1, 0], [1, 1], [3, 3]]
    y = [0, -2, 2]
    pattern = [2.0**power, -2, 2]
    absorbed = [2.0**power, 1, 3]
    targets = [[1, 1], [-2.5, -2.5]]
    expected = np.array([[0.4, -0.4, 1], [-1, 1, -2.5]])
    if extra:
        a = [[*row, 0] for row in a] + [[0, 0, 1]]
        y.append(0)
        pattern.append(2)
        absorbed.append(-1)
        targets = [[*row, 0] for row in targets] + [[2, 2, -0.5]]
        expected = np.vstack((expected, [-0.2, 0.2, 2.5]))
    args = a, y, np.ones(len(y))
    patterns = np.column_stack((pattern, np.negative(pattern), absorbed))
    for fit in (None, adjust_linear(*args)):
        result = diagnose_linear(*args, patterns, targets=targets, adjustment=fit)
        assert_allclose(result.influence, expected, atol=TOL, rtol=0)
        assert_array_equal(result.observable, [True, True, False])
        assert np.isinf(result.detectable[-1])


@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("scale", [1.0, 2.0**-20])
@pytest.mark.parametrize("rho", [0.9999, 0.99999, -0.99999])
@pytest.mark.parametrize("delta", [0, 1])
@pytest.mark.parametrize("pairs", [1, 2])
def test_whitened_pair_roundoff(modes, scale, rho, delta, pairs):
    # Each pair has its own mean. Scaling readings and standard deviations
    # together leaves the difference score unchanged. As for the common
    # mode control, allow binary64 error amplified by 1 / (1 - |rho|).
    a = np.repeat(np.eye(pairs), 2, axis=0)
    y = np.zeros(len(a))
    y[:2] = [1, 1 + delta]
    c = np.eye(len(a))
    c[0, 1] = c[1, 0] = rho
    args = a, scale * y, scale**2 * c
    fit = adjust_linear(*args, allow_singular=modes)
    score = delta / sqrt(2 * (1 - rho))
    expected = np.zeros(len(a))
    expected[:2] = [-score, score]
    assert_allclose(fit.chi_square, score**2, atol=TOL, rtol=2e-11)
    for supplied in (None, fit):
        result = diagnose_linear(*args, adjustment=supplied)
        assert_allclose(result.score, expected, atol=TOL, rtol=2e-11)
    if delta:
        with pytest.raises(ValueError, match="adjustment"):
            diagnose_linear(a, scale * y, scale**2 * np.eye(len(a)), adjustment=fit)
        with pytest.raises(ValueError, match="adjustment"):
            diagnose_linear(a, -scale * y, args[2], adjustment=fit)


@pytest.mark.parametrize("scale", [1.0, 2.0**120, 2.0**500])
@pytest.mark.parametrize("small_readings", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_target_invariant_to_independent_row_units(scale, small_readings, reverse):
    # The fourth row contributes exactly one to the squared pattern norm
    # after projection and whitening, regardless of its measurement unit.
    # The middle rows alone determine the sum of parameters as 4/10.
    order = slice(None, None, -1 if reverse else 1)
    a = np.array([[1, 0], [1, 1], [3, 3], [0, 0]])[order]
    pattern = np.array([2.0**110, -2, 2, scale])[order]
    y = np.array([0, -2, 2, 0])[order] if small_readings else pattern
    units = np.array([1, 1, 1, scale])[order]
    c = units**2
    expected = np.array([0, -2.4, 0.8, 1])[order]
    cost = 6.4 if small_readings else 7.4
    residuals = np.array([0, -2.4, 0.8, 0])[order] if small_readings else expected

    fit = adjust_linear(a, y, c)
    assert_allclose(fit.residuals / units, residuals, atol=TOL, rtol=0)
    assert_allclose(fit.weighted_residuals * units, residuals, atol=TOL, rtol=0)
    assert_allclose(fit.chi_square, cost, atol=TOL, rtol=0)

    for supplied in (None, fit):
        result = diagnose_linear(
            a, y, c, pattern[:, None], targets=[[1, 1]], adjustment=supplied
        )
        assert_allclose(result.influence, [[0.4]], atol=TOL, rtol=0)
        assert_allclose(
            result.residual_response[:, 0] / units, expected, atol=TOL, rtol=0
        )
        assert_allclose(result.score, cost / sqrt(7.4), atol=TOL, rtol=0)
        assert_allclose(result.global_pvalue, exp(-cost / 2), atol=TOL, rtol=0)
