"""Constrained fits, invalid inputs and failure diagnostics."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.analysis import variance_design
from thegeodesy.analysis.reml import fit_reml, reml_objective, reml_score


@pytest.mark.parametrize("unit", [u.microGal, u.mm])
def test_boundary(unit):
    d = variance_design(
        np.ones((6, 1)),
        [-1, 1] * 3 * unit,
        {"reading": np.eye(6), "pair": np.kron(np.eye(3), np.ones((2, 2)))},
    )
    fit = fit_reml(d)
    assert fit.converged
    # Pool 6 squared units over five contrasts at zero pair variance.
    assert_allclose(fit.estimates, [1.2, 0], atol=1e-7, rtol=0)
    assert fit.estimates[1] == 0 and fit.score[1] < 0
    assert fit.parameter_covariance is None
    failed = fit_reml(d, max_iterations=1)
    assert not failed.converged and failed.iterations == 1
    assert "limit" in failed.message
    assert failed.parameter_covariance is None
    with pytest.raises(ValueError, match="converged"):
        failed.profile("pair", [1])
    (singular,) = fit.profile("reading", [0])
    assert not singular.converged and "support" in singular.message
    assert np.isinf(singular.objective)


def test_invalid_inputs():
    x = np.ones((3, 1))
    y = [1, 2, 3] * u.mm
    with pytest.raises(ValueError, match="Unidentifiable"):
        fit_reml(variance_design(x, y, {"a": np.eye(3), "b": np.eye(3)}))
    d = variance_design(x, y, {"a": np.eye(3)})
    for bad in ({}, {"b": 2}, {"a": -1}, {"a": np.nan}, {"a": 1 * u.s}, {"a": 0}):
        with pytest.raises(ValueError):
            reml_objective(d, bad)
    for limit in (0, True, 1.2):
        with pytest.raises(ValueError):
            fit_reml(d, max_iterations=limit)


def test_no_maximum_on_fixed_support():
    # First observation deterministic, two stochastic contrasts with zero data.
    d = variance_design(np.empty((3, 0)), np.zeros(3) * u.mm, {"a": np.diag([0, 1, 1])})
    assert len(d.contrasts) == 2
    fit = fit_reml(d, max_iterations=3)
    assert not fit.converged
    assert_allclose(fit.estimates, [0.125], atol=2e-12, rtol=0)
    assert fit.parameter_covariance is None


def test_profile_can_restore_support():
    d = variance_design(
        np.empty((2, 0)), [2, 1] * u.mm, {"common": np.eye(2), "extra": np.diag([1, 2])}
    )
    fit = fit_reml(d)
    assert fit.converged and fit.estimates[1] == 0
    (point,) = fit.profile("common", [0])
    assert point.converged
    assert_allclose(point.estimates, [0, 2.25], atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    "start",
    [
        None,
        {"a": 10, "b": 10},
        {"a": 100, "b": 100},
        {"a": 2, "b": 1e-10},
        {"a": 1e6, "b": 1e6},
    ],
)
def test_equal_mean_squares_at_boundary(start):
    # Static heights, positive up. Both mean squares are 2 mm², so the
    # pair variance is zero even though its score also vanishes.
    d = variance_design(
        np.ones((6, 1)),
        [-2, 0, -1, 1, 0, 2] * u.mm,
        {"a": np.eye(6), "b": np.kron(np.eye(3), np.ones((2, 2)))},
    )
    fit = fit_reml(d, start=start)
    assert fit.converged
    assert_allclose(fit.estimates, [2, 0], atol=1e-7, rtol=0)
    assert fit.estimates[1] == 0
    assert fit.parameter_covariance is None


@pytest.mark.parametrize("scale", [1e-6, 1, 1e6])
@pytest.mark.parametrize("delta", [-1e-10, 0, 1e-10])
def test_near_equal_mean_squares(scale, delta):
    # Static heights in mm. The correlated shape adds one reading
    # variance as well as the pair effect per unit of scaled coefficient.
    pair = np.kron(np.eye(3), np.ones((2, 2)))
    y = np.repeat([-1 - delta, 0, 1 + delta], 2) + np.tile([-1, 1], 3)
    d = variance_design(
        np.ones((6, 1)),
        y * u.mm,
        {"a": np.eye(6), "b": scale * (np.eye(6) + pair)},
    )
    fit = fit_reml(d, start={"a": 2, "b": 0})
    assert fit.converged
    # Within and between variances are a + scale*b and a + 3*scale*b.
    # Allow projection roundoff well below the separation of the cases.
    excess = (1 + delta) ** 2 - 1
    pooled = 2 + 4 * excess / 5
    expected = [2 - excess, excess] if delta > 0 else [pooled, 0]
    assert_allclose(fit.estimates * [1, scale], expected, atol=2e-12, rtol=0)
    assert (fit.parameter_covariance is None) == (delta <= 0)
    if delta <= 0:
        assert fit.estimates[1] == 0
    (point,) = fit.profile("b", [0])
    assert point.converged
    assert_allclose(point.estimates, [pooled, 0], atol=2e-12, rtol=0)


def test_correlated_boundary_refit():
    # Equal mean squares with nearly parallel covariance shapes.
    pair = np.kron(np.eye(3), np.ones((2, 2)))
    d = variance_design(
        np.ones((6, 1)),
        [-2, 0, -1, 1, 0, 2] * u.mm,
        {"a": np.eye(6), "b": 100 * np.eye(6) + pair},
    )
    fit = fit_reml(d, start={"a": 100, "b": 100})
    assert fit.converged and fit.estimates[1] == 0
    assert fit.parameter_covariance is None
    assert_allclose(fit.estimates[0], 2, atol=2e-12, rtol=0)
    (point,) = fit.profile("a", [2])
    assert point.converged and point.estimates[1] == 0


def test_unrepresentable_inverse_information():
    # One contrast with variance a has inverse information 2a² in mm⁴.
    d = variance_design(np.empty((1, 0)), [1e80] * u.mm, {"a": np.eye(1)})
    with np.errstate(over="raise"):
        fit = fit_reml(d, start={"a": 1e160})
    assert fit.converged
    assert fit.parameter_covariance is None


@pytest.mark.parametrize("start", [None, {"a": 0}, {"a": 100}, {"a": 2**-27}])
@pytest.mark.parametrize("centre", [100, 10000, 100000])
@pytest.mark.parametrize(("unit", "scale"), [(u.cm, 1), (u.mm, 10), (u.mm, 1)])
@pytest.mark.parametrize("delta", [0, 2**-31])
def test_fixed_common_variance(start, centre, unit, scale, delta):
    # Known zero mean, static heights positive up. Form the same pair
    # in cm and mm. Dyadic perturbations keep the difference exact.
    fixed = (
        np.array([[centre**2 + 1, centre**2 - 1], [centre**2 - 1, centre**2 + 1]])
        * scale**2
    )
    y = np.array([centre + 1 + delta, centre - 1 - delta]) * scale
    d = variance_design(
        np.empty((2, 0)), y * unit, {"a": np.eye(2)}, fixed=fixed * unit**2
    )
    # Orthonormal sum and difference have squared heights L and 2+e
    # in units of (scale * unit)². At zero excess the score is strictly negative for a>0.
    large = 2 * centre**2
    excess = 2 * delta * (2 + delta)
    for a in (0, 2**-27, 1):
        trial = {"a": a * scale**2}
        expected = (
            np.log(large + a)
            + np.log(2 + a)
            + large / (large + a)
            + (2 + excess) / (2 + a)
        ) / 2 + 2 * np.log(scale)
        score = ((excess - a) / (2 + a) ** 2 - a / (large + a) ** 2) / 2
        assert_allclose(reml_objective(d, trial), expected, atol=2e-12, rtol=0)
        assert_allclose(reml_score(d, trial) * scale**2, score, atol=2e-15, rtol=0)
    result = fit_reml(d, start=start)
    assert result.converged
    # The positive root differs from e by at most e*((2+e)/L)**2.
    # Bound this and the rounding of two whitened products after removing scale².
    assert_allclose(result.estimates / scale**2, excess, atol=2e-14, rtol=0)
    if delta:
        assert result.parameter_covariance is not None
    else:
        assert result.estimates[0] == 0
        assert result.parameter_covariance is None


@pytest.mark.parametrize("start", [None, {"a": 0}])
@pytest.mark.parametrize(("unit", "scale"), [(u.mm, 1), (u.cm, 1), (u.mm, 10)])
@pytest.mark.parametrize("delta", [-(2**-32), 0, 2**-32])
@pytest.mark.parametrize("centre", [1000, 100000])
def test_rotated_fixed_score(start, unit, scale, delta, centre):
    # Static heights positive up, known zero mean. The orthonormal axes
    # (4,-3)/5 and (3,4)/5 give heights 5*(1+delta) and 5*centre.
    fixed = centre**2 * np.array([[9, 12], [12, 16]]) + np.array([[16, -12], [-12, 9]])
    heights = np.array([3 * centre + 4 * (1 + delta), 4 * centre - 3 * (1 + delta)])
    design = variance_design(
        np.empty((2, 0)),
        heights * scale * unit,
        {"a": np.eye(2)},
        fixed=fixed * scale**2 * unit**2,
    )
    excess = 25 * delta * (2 + delta)
    expected = excess / (2 * 25**2)
    # Absolute allowance for rounding two normalised products.
    assert_allclose(
        reml_score(design, {"a": 0}) * scale**2, expected, atol=2e-17, rtol=0
    )
    fit = fit_reml(design, start=start)
    assert fit.converged
    if delta > 0:
        # The second axis shifts the root by less than 2e-12 times excess.
        assert_allclose(fit.estimates / scale**2, excess, atol=1e-13, rtol=0)
        assert fit.parameter_covariance is not None
    else:
        assert fit.estimates[0] == 0
        assert fit.parameter_covariance is None


@pytest.mark.parametrize(
    "unit, scale", [(u.mm, 1.0), (u.microGal, 1e-120), (u.m, 1e120)]
)
def test_profile_rescales_positive_start(unit, scale):
    # Static heights positive up or gravity positive down, known zero mean.
    # Variances below are in scale * unit**2. For b fixed, stationarity
    # gives 2a² + (b - 100)a - 100b = 0. Use the stable positive root.
    d = variance_design(
        np.empty((2, 0)),
        np.array([0, 10]) * np.sqrt(scale) * unit,
        {"a": np.eye(2), "b": np.diag([1, 0])},
    )
    fit = fit_reml(d, start={"a": scale, "b": scale})
    assert fit.converged
    for b in (1e16, 0, 1e-16):
        (point,) = fit.profile("b", [b * scale * unit**2])
        root = np.hypot(b - 100, np.sqrt(800 * b))
        a = 200 * b / (root + (b - 100)) if b > 100 else (root + (100 - b)) / 4
        expected = np.log(scale) + (np.log(a + b) + np.log(a) + 100 / a) / 2
        assert point.converged and point.parameter_covariance is None
        assert point.estimates[1] == b * scale
        # Allow the scaled score tolerance and log rounding at large exponents.
        assert_allclose(point.estimates[0] / scale, a, rtol=2e-9, atol=0)
        assert_allclose(point.objective, expected, rtol=0, atol=2e-12)
        x = point.estimates[0] / scale
        derivative = (1 / (x + b) + (x - 100) / x**2) / 2
        assert_allclose(point.score[0] * scale, -derivative, atol=2e-15, rtol=0)
        assert abs(x * derivative) < 1e-9


def test_profile_balances_multiple_free_shapes():
    # Independent static heights, positive up. Each free variance minimises
    # log(v) + y²/v at v=y² including the known noise and shape multiplier.
    d = variance_design(
        np.empty((3, 0)),
        [10, 12, 15] * u.mm,
        {"a": np.diag([2, 0, 0]), "b": np.diag([0, 1, 0]), "c": np.diag([0, 0, 3])},
        fixed=np.diag([4, 0, 9]) * u.mm**2,
    )
    fit = fit_reml(d)
    assert fit.converged
    high, low, lost = fit.profile("b", [8e15, 1e-11, 0])
    for point, b in ((high, 8e15), (low, 1e-11)):
        assert point.converged and point.parameter_covariance is None
        assert_allclose(point.estimates, [48, b, 72], atol=0, rtol=2e-9)
        assert_allclose(point.score[[0, 2]], 0, atol=1e-11)
        expected = (np.log(100 * b * 225) + 2 + 144 / b) / 2
        assert_allclose(point.objective, expected, rtol=2e-15, atol=2e-12)
    assert not lost.converged and "support" in lost.message
    assert np.isinf(lost.objective) and np.isnan(lost.score).all()


def test_profile_adapts_to_fixed_variance():
    # The middle coordinate has fixed variance 1 mm². Matching the held
    # term initially swamps it, while the warm start loses the last axis.
    d = variance_design(
        np.empty((3, 0)),
        [0, 1, 1] * u.mm,
        {"a": np.diag([1, 0, 1]), "b": np.diag([1, 0, 0])},
        fixed=np.diag([0, 1, 0]) * u.mm**2,
    )
    fit = fit_reml(d)
    b = 8e13
    (limited,) = fit.profile("b", [b], max_iterations=1)
    assert not limited.converged and "limit" in limited.message
    assert limited.iterations == 1 and np.isfinite(limited.objective)
    (point,) = fit.profile("b", [b])
    assert point.converged
    a = 2 * b / (np.hypot(b - 1, np.sqrt(8 * b)) + (b - 1))
    assert_allclose(point.estimates, [a, b], rtol=2e-9, atol=0)
    assert_allclose(point.score[0], 0, atol=5e-10)
    expected = (np.log(a + b) + np.log(a) + 1 + 1 / a) / 2
    assert_allclose(point.objective, expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("t", [2.8e-163, 2.0**-537, 1e-145, 1.0])
def test_rounded_inverse_information(t, reverse):
    # Independent static heights, positive up, known zero mean. The first
    # two component estimates are 3*y1²-y2² and y2²-2*y1². Their sum is
    # y1², with variance 2*(2*t)². The third height has a unit-bearing
    # shape, hence a dimensionless coefficient independent of the first two.
    shapes = {
        "a": np.diag([1, 2, 0]),
        "b": np.diag([1, 3, 0]),
        "c": np.diag([0, 0, 1]) * u.mm**2,
    }
    if reverse:
        shapes = dict(reversed(shapes.items()))
    design = variance_design(
        np.empty((3, 0)), np.sqrt([2 * t, 5 * t, 10 * t]) * u.mm, shapes
    )
    result = fit_reml(design, start={"a": t, "b": t, "c": 10 * t})
    assert result.converged
    covariance = result.parameter_covariance
    if t == 2.8e-163:
        # [[2, -2], [-2, 1]] in binary64 quanta gives negative sum variance.
        assert covariance is None
        return

    # Divide separately to avoid squaring t before scaling. At the smallest
    # retained scale all expected entries are exact multiples of one quantum.
    order = [design.labels.index(name) for name in "abc"]
    scaled = covariance[np.ix_(order, order)] / [t, t, 10 * t]
    scaled /= np.array([t, t, 10 * t])[:, None]
    # Allow roundoff in whitening and inversion of the correlated columns.
    assert_allclose(scaled, [[122, -98, 0], [-98, 82, 0], [0, 0, 2]], rtol=2e-13)
    assert_allclose(scaled[:2, :2].sum(), 8, rtol=2e-13)


def test_negative_rounded_sum_variance():
    t = 2.8e-163
    design = variance_design(
        np.empty((2, 0)),
        np.sqrt([2 * t, 5 * t]) * u.mm,
        {"a": np.diag([1, 2]), "b": np.diag([1, 3])},
    )
    result = fit_reml(design, start={"a": t, "b": t})
    assert result.converged
    assert_allclose(result.estimates, [t, t], rtol=1e-14, atol=0)
    assert result.parameter_covariance is None


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("entry", ["objective", "score", "start", "profile"])
@pytest.mark.parametrize("source", ["quantity", "bare"])
def test_variance_conversion_underflow(sign, entry, source):
    design = variance_design(
        np.ones((6, 1)),
        [-1, 1] * 3 * u.mm,
        {"reading": np.eye(6), "pair": np.kron(np.eye(3), np.ones((2, 2)))},
    )
    if source == "quantity":
        tiny = sign * 1e-315 * u.nm**2
    else:
        if np.finfo(np.longdouble).minexp >= np.finfo(float).minexp:
            pytest.skip("No wider exponent range for long double")
        tiny = sign * np.longdouble("1e-400")
        assert tiny != 0 and float(tiny) == 0

    coefficients = {"reading": 1, "pair": tiny}
    fit = fit_reml(design)
    with pytest.raises(ValueError, match="nonnegative" if sign < 0 else "underflow"):
        if entry == "objective":
            reml_objective(design, coefficients)
        elif entry == "score":
            reml_score(design, coefficients)
        elif entry == "start":
            fit_reml(design, start=coefficients)
        else:
            fit.profile("pair", [tiny])


@pytest.mark.parametrize("zero", [np.longdouble(0), 0 * u.nm**2])
def test_true_zero_coefficient(zero):
    # Known zero mean, one reading of 2 mm and fixed variance 1 mm².
    # At zero extra variance the objective is 4/2 and score (4 - 1)/2.
    design = variance_design(
        np.empty((1, 0)), [2] * u.mm, {"a": np.eye(1)}, fixed=np.eye(1) * u.mm**2
    )
    coefficients = {"a": zero}

    assert reml_objective(design, coefficients) == 2
    assert reml_score(design, coefficients)[0] == 1.5
    fit = fit_reml(design, start=coefficients)
    assert fit.converged and fit.start[0] == 0
    (point,) = fit.profile("a", [zero])
    assert point.converged and point.estimates[0] == 0
