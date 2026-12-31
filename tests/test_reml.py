"""Static synthetic gravity (positive down) and heights (positive up)."""

from decimal import ROUND_DOWN, Decimal, localcontext

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.analysis import variance_design
from thegeodesy.analysis.reml import fit_reml, reml_objective, reml_score

# Six rows, moderate condition number. Allow projection and solve roundoff
# in the direct controls and 100 times the scaled stopping tolerance in fits.
DIRECT = 2e-12
FIT = 1e-7


@pytest.mark.parametrize("unit", [u.microGal, u.mm])
@pytest.mark.parametrize("initial", [(1, 1), (50, 0), (0.1, 100)])
def test_pairs(unit, initial):
    pair = np.kron(np.eye(3), np.ones((2, 2)))
    d = variance_design(
        np.ones((6, 1)),
        [-1, 1, 3, 5, 7, 9] * unit,
        {"reading": np.eye(6), "pair": pair},
    )
    fit = fit_reml(d, start=dict(zip(d.labels, initial, strict=True)))
    assert fit.converged
    # Three differences and two contrasts of pair sums, each normalised.
    # Independent mean squares 6/3 and 64/2 estimate a and a+2b.
    assert_allclose(fit.estimates, [2, 15], atol=FIT, rtol=0)
    assert_allclose(
        fit.parameter_covariance,
        [[8 / 3, -4 / 3], [-4 / 3, 256 + 2 / 3]],
        atol=FIT,
        rtol=0,
    )
    assert_allclose(fit.score, 0, atol=DIRECT)
    a, b = fit.profile("reading", [4, 32])
    assert a.converged and b.converged
    assert_allclose([a.estimates, b.estimates], [[4, 14], [32, 0]], atol=FIT, rtol=0)
    assert_allclose(
        2 * (a.objective - fit.objective), 3 * np.log(2) - 1.5, atol=DIRECT, rtol=0
    )
    (zero,) = fit.profile("pair", [0])
    assert zero.converged
    assert_allclose(zero.estimates, [14, 0], atol=FIT, rtol=0)


@pytest.mark.parametrize("unit", [u.microGal, u.mm])
def test_likelihood_and_score(unit):
    # Original coordinates with one fitted level. Orthogonal contrast
    # determinant equals det(C) times (1' C^-1 1)/n by the Schur complement.
    y = np.array([1.0, 3.0, 2.0, 5.0])
    x = np.ones((4, 1))
    shape = np.diag([1.0, 2.0, 4.0, 8.0])
    fixed = np.ones((4, 4)) + np.eye(4)
    d = variance_design(
        x, y * unit, {"a": np.eye(4), "b": shape * unit**2}, fixed=fixed * unit**2
    )
    start = {"b": 0.5, "a": 2 * unit**2}
    c = fixed + 2 * np.eye(4) + 0.5 * shape
    precision = np.linalg.inv(c)
    weight = precision @ x
    total = (x.T @ weight).item()
    p = precision - weight @ weight.T / total
    expected = (np.log(np.linalg.det(c) * total / 4) + y @ p @ y) / 2
    assert_allclose(reml_objective(d, start), expected, atol=DIRECT, rtol=0)
    response = p @ y
    scores = [
        (response @ q @ response - np.trace(p @ q)) / 2 for q in (np.eye(4), shape)
    ]
    assert_allclose(reml_score(d, start), scores, atol=DIRECT, rtol=0)
    # Difference against the first reading. Divide by the Gram determinant
    # to restore the volume of an orthonormal basis.
    k = np.column_stack((-np.ones(3), np.eye(3)))
    v = k @ c @ k.T
    z = k @ y
    ref = (
        np.log(np.linalg.det(v) / np.linalg.det(k @ k.T)) + z @ np.linalg.solve(v, z)
    ) / 2
    assert_allclose(expected, ref, atol=DIRECT, rtol=0)
    fit = fit_reml(d, start=start)
    assert fit.converged
    assert d.units == (unit**2, u.dimensionless)
    a, b = fit.estimates
    inv = np.linalg.inv(k @ (fixed + a * np.eye(4) + b * shape) @ k.T)
    error = inv @ z
    scores = [
        (error @ q @ error - np.trace(inv @ q)) / 2 for q in (k @ k.T, k @ shape @ k.T)
    ]
    assert_allclose(fit.score, scores, atol=DIRECT, rtol=0)


def test_height_units():
    d = variance_design(np.ones((3, 1)), [0, 2, 4] * u.mm, {"a": np.eye(3)})
    fit = fit_reml(d, start={"a": 0.03 * u.cm**2})
    assert_allclose(fit.start, [3], atol=DIRECT, rtol=0)
    (point,) = fit.profile("a", [0.1 * u.cm**2])
    assert point.converged
    assert_allclose(point.estimates, [10], atol=DIRECT, rtol=0)


@pytest.mark.parametrize(
    ("height", "shape", "initial", "halvings"),
    [
        (1.5e-146, 1, 1e-300, 15),
        (1.5e-146, 1, 1e-299, 12),
        (1.5e-96, 1e100, 1e-300, 15),
        (1.5e-46, 1, 1e-100, 15),
        (1.5e4, 1, 1, 15),
    ],
)
def test_scalar_scoring_range(height, shape, initial, halvings):
    # One height with known zero mean and variance shape * a. Decimal
    # keeps I = 1/(2a²) in range independently of the numerical solve.
    d = variance_design(np.empty((1, 0)), [height] * u.mm, {"a": shape * np.eye(1)})
    start = {"a": initial}
    a = Decimal(str(initial))
    optimum = Decimal(str(height)) ** 2 / Decimal(str(shape))
    information = 1 / (2 * a**2)
    score = (optimum / a - 1) / (2 * a)
    step = score / information
    first = a + step / 2**halvings
    objective = ((optimum * Decimal(str(shape))).ln() + 1) / 2

    # Allow a few dozen binary64 rounding errors, with no absolute floor.
    with np.errstate(over="raise", invalid="raise"):
        derivative = reml_score(d, start)
        limited = fit_reml(d, start=start, max_iterations=1)
        fit = fit_reml(d, start=start)
    assert_allclose(derivative, float(score), rtol=1e-14, atol=0)
    assert not limited.converged and "limit" in limited.message
    assert_allclose(limited.estimates, float(first), rtol=1e-14, atol=0)
    assert fit.converged
    assert_allclose(fit.estimates, float(optimum), rtol=1e-14, atol=0)
    assert_allclose(fit.objective, float(objective), rtol=1e-14, atol=0)
    inverse = float(2 * optimum**2)
    if inverse:
        assert_allclose(fit.parameter_covariance, [[inverse]], rtol=1e-14, atol=0)
    else:
        assert fit.parameter_covariance is None


def test_scalar_output_range():
    d = variance_design(np.empty((1, 0)), [1.5e-146] * u.mm, {"a": np.eye(1)})
    assert np.isposinf(reml_score(d, {"a": 1e-301})).all()

    # The optimum exceeds the largest finite coefficient.
    d = variance_design(np.empty((1, 0)), [1.5e154] * u.mm, {"a": np.eye(1)})
    fit = fit_reml(d, start={"a": 1e300})
    assert not fit.converged and "Backtracking failed" in fit.message
    assert np.isfinite(fit.estimates).all()
    assert fit.parameter_covariance is None


@pytest.mark.parametrize("k", [1, 3, 4])
def test_subnormal_scalar_objective(k):
    # y² is one binary64 quantum. Evaluate the log in decimal arithmetic.
    d = variance_design(np.empty((1, 0)), [2.0**-537] * u.mm, {"a": np.eye(1)})
    expected = ((Decimal(k) * Decimal(2) ** -1074).ln() + Decimal(1) / k) / 2
    actual = reml_objective(d, {"a": k * 2.0**-1074})
    assert_allclose(actual, float(expected), atol=DIRECT, rtol=0)


@pytest.mark.parametrize("power", [-537, 0, 511])
def test_correlated_covariance_range(power):
    # Static heights along the difference eigenvector. Eigenvalues are
    # 2a and 4a, so the quadratic form is one and det(V) is 8a².
    a = 2.0 ** (2 * power)
    y = np.array([1, -1]) * 2.0**power * u.mm
    d = variance_design(np.empty((2, 0)), y, {"a": np.array([[3, 1], [1, 3]])})
    expected = np.log(a) + (np.log(8) + 1) / 2
    with np.errstate(over="raise", invalid="raise"):
        actual = reml_objective(d, {"a": a})
        score = reml_score(d, {"a": a})
    assert_allclose(actual, expected, atol=DIRECT, rtol=0)
    assert_allclose(score, [-0.5 / a], atol=0, rtol=DIRECT)
    with pytest.raises(ValueError, match="support"):
        reml_objective(d, {"a": 0})


@pytest.mark.parametrize("h", [2.0**-40, -(2.0**-40), 2.0**-90])
@pytest.mark.parametrize(
    "axes",
    [
        np.eye(2),
        np.eye(2)[::-1],
        np.array([[1, 1, 0, 0], [0, 0, 1, 1]]) / np.sqrt(2),
    ],
)
def test_conditional_height_score(h, axes):
    # Conditioning on the second height leaves -8 mm with variance
    # 1 + a - h² in mm². Disjoint axes keep h off the diagonal even
    # after an orthogonal change to a non-diagonal rank-one shape.
    x, y = axes
    n = len(x)
    fixed = np.eye(n) + h * (np.outer(x, y) + np.outer(y, x))
    d = variance_design(
        np.empty((n, 0)),
        (8 / h * y) * u.mm,
        {"a": np.outer(x, x)},
        fixed=fixed * u.mm**2,
    )
    with localcontext(prec=3, Emin=-3, Emax=3, rounding=ROUND_DOWN) as ctx:
        for signal in ctx.traps:
            ctx.traps[signal] = True
        assert_allclose(reml_score(d, {"a": 0}), [31.5], atol=DIRECT, rtol=0)
        for start in (0, 1, 1000):
            fit = fit_reml(d, start={"a": start})
            assert fit.converged and fit.parameter_covariance is not None
            assert_allclose(fit.estimates, [63], atol=FIT, rtol=0)
            zero, optimum = fit.profile("a", [0, 63])
            assert zero.converged and optimum.converged
            assert_allclose(zero.score, [31.5], atol=DIRECT, rtol=0)
            assert_allclose(optimum.score, [0], atol=DIRECT, rtol=0)


def test_conditional_backtracking():
    # The common marginal hides even the complete step in binary64.
    # Conditional decrease (r² - r²/v - log v)/2 meets the Armijo
    # bound 1e-4 (r²-1)(v-1)/2 first at the seventh halving.
    h = 2.0**-40
    d = variance_design(
        np.empty((2, 0)),
        [0, 800 / h] * u.mm,
        {"a": np.diag([1, 0])},
        fixed=np.array([[1, h], [h, 1]]) * u.mm**2,
    )
    first = fit_reml(d, start={"a": 0}, max_iterations=1)
    assert not first.converged
    assert_allclose(first.estimates, [639999 / 128], atol=FIT, rtol=0)
    fit = fit_reml(d, start={"a": 0})
    assert fit.converged
    assert_allclose(fit.estimates, [639999], atol=FIT, rtol=0)


def test_conditional_profile_refit():
    # A third independent height estimates b = 4. Holding b at 1
    # reduces the variance on the first axis by 3, so a must rise by 3.
    h = 2.0**-40
    d = variance_design(
        np.empty((3, 0)),
        [0, 8 / h, 2] * u.mm,
        {"a": np.diag([1, 0, 0]), "b": np.diag([1, 0, 1])},
        fixed=np.array([[1, h, 0], [h, 1, 0], [0, 0, 0]]) * u.mm**2,
    )
    fit = fit_reml(d, start={"a": 0, "b": 1})
    assert fit.converged
    assert_allclose(fit.estimates, [59, 4], atol=FIT, rtol=0)
    (point,) = fit.profile("b", [1])
    assert point.converged
    assert_allclose(point.estimates, [62, 1], atol=FIT, rtol=0)


@pytest.mark.parametrize("h", [2.0**-40, -(2.0**-40)])
def test_rotated_conditional_score(h):
    # In orthonormal sum and difference coordinates the data are
    # (0, 8√2/h) mm, giving a conditional squared residual of 128 mm².
    d = variance_design(
        np.empty((2, 0)),
        [8 / h, -8 / h] * u.mm,
        {"a": np.ones((2, 2)) / 2},
        fixed=np.diag([1 + h, 1 - h]) * u.mm**2,
    )
    assert_allclose(reml_score(d, {"a": 0}), [63.5], atol=DIRECT, rtol=0)
    for start in (0, 1, 10000):
        fit = fit_reml(d, start={"a": start})
        assert fit.converged
        assert_allclose(fit.estimates, [127], atol=FIT, rtol=0)
