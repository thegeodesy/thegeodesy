"""Independent score equations for Huber adjustment."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize

from thegeodesy.analysis import ConvergenceError, RankError, adjust_huber, adjust_linear


def test_mean_and_weighted_limit():
    # With the last score capped at +1, the first three sum to -1.
    x = [[1]] * 4
    y = [1, 1, 1, 9]
    fit = adjust_huber(x, y, [1] * 4, cutoff=1)
    assert_allclose(fit.parameters, [4 / 3], atol=1e-10, rtol=0)
    assert_allclose(fit.weights, [1, 1, 1, 3 / 23], atol=1e-10, rtol=0)
    assert fit.iterations > 1
    assert fit.groups == (0, 1, 2, 3)
    assert fit.source_offsets.size == 0

    cov = [4, 1, 2, 9]
    ordinary = adjust_linear(x, y, cov)
    quadratic = adjust_huber(x, y, cov, cutoff=100)
    assert quadratic.iterations == 1
    assert_allclose(quadratic.parameters, ordinary.parameters, rtol=1e-14)
    assert_allclose(quadratic.residuals, ordinary.residuals, rtol=1e-14)
    assert_allclose(2 * quadratic.objective, ordinary.chi_square, rtol=1e-14)
    with pytest.raises(ConvergenceError, match="Huber"):
        adjust_huber(x, y, cov, cutoff=1, max_iterations=1)


def shared_case():
    f = np.array([1.0, -1.0, 0.0, 2.0])[:, None]
    return np.ones((4, 1)), np.array([6.4, 10.6, 4.3, 1.1]), np.eye(4) + f @ f.T, f


def test_shared_error_and_change_of_basis():
    # At x=5, z=-1.6 the conditional errors are [3,4,-.7,-.7].
    # Clipping gives [.6,.8,-.7,-.7], orthogonal to A with Fᵀψ=z.
    a, y, c, f = shared_case()
    transform = np.eye(4)
    transform[:2, :2] = [[1, 2], [3, 1]]
    for t in (np.eye(4), transform[[0, 2, 1, 3]]):
        labels = ["pair", "pair", "b", "c"] if t[1, 1] else ["pair", "b", "pair", "c"]
        fit = adjust_huber(
            t @ a,
            t @ y,
            t @ c @ t.T,
            shared=t @ f,
            groups=labels,
            cutoff=[1, 2, 1],
            rtol=1e-12,
        )
        # Allow a few iteration tolerances after changing coordinates.
        assert_allclose(fit.parameters, [5], atol=1e-11, rtol=0)
        assert_allclose(fit.source_offsets, [-1.6], atol=1e-11, rtol=0)
        assert_allclose(fit.residuals, t @ [1.4, 5.6, -0.7, -3.9], atol=1e-11, rtol=0)
        assert_allclose(fit.radii, [5, 0.7, 0.7], atol=1e-11, rtol=0)
        assert_allclose(fit.weights, [0.2, 1, 1], atol=1e-11, rtol=0)
        assert_allclose(fit.objective, 6.27, atol=1e-12, rtol=0)


def test_correlated_lines_against_direct_minimisation():
    a = np.column_stack((np.ones(8), np.arange(8)))
    y = np.array([2.0, 3.0, 14.0, 12.0, 5.0, 8.0, 9.0, 9.0])
    c = np.kron(np.eye(4), [[1, 0.5], [0.5, 2.0]])

    def cost(x):
        e = (y - a @ x).reshape(4, 2)
        radius = np.sqrt(np.sum(e * np.linalg.solve(c[:2, :2], e.T).T, axis=1))
        return np.where(radius <= 2, 0.5 * radius**2, 2 * radius - 2).sum()

    expected = minimize(cost, [2.0, 1.0], method="Nelder-Mead", tol=1e-11)
    fit = adjust_huber(a, y, c, groups=list("aabbccdd"), cutoff=2)
    assert expected.success
    # Finite precision in the independent function minimum limits
    # recoverable parameter differences to order sqrt(epsilon).
    assert_allclose(fit.parameters, expected.x, atol=3e-7, rtol=0)
    assert_allclose(fit.objective, expected.fun, atol=1e-11, rtol=0)


@pytest.mark.parametrize(
    "settings",
    [
        dict(groups=[1, 1, 2]),
        dict(groups="abcd"),
        dict(groups=[True] * 4),
        dict(groups=["a", "", "a", "b"]),
        dict(cutoff=0),
        dict(cutoff=np.nan),
        dict(cutoff=[1, 1]),
        dict(rtol=0),
        dict(max_iterations=False),
        dict(shared=[2]),
        dict(shared=np.ones((3, 1))),
        dict(shared=np.eye(4)),
        dict(column_scales=[-1]),
    ],
)
def test_invalid_settings(settings):
    with pytest.raises((ValueError, TypeError)):
        adjust_huber([[1]] * 4, [1, 2, 4, 5], [1] * 4, **settings)


def test_preserve_independence_and_rank():
    a, y, c, _ = shared_case()
    with pytest.raises(ValueError, match="Cross-group"):
        adjust_huber(a, y, c)
    with pytest.raises(RankError):
        adjust_huber(np.ones((4, 2)), y, np.ones(4))


def test_small_cross_group_covariance_after_removing_sources():
    # The two independent source columns contribute no covariance between
    # rows. The remaining errors have a correlation of approximately 0.6.
    c = [[1 + 1e-14, 6e-15], [6e-15, 1 + 1e-14]]
    with pytest.raises(ValueError, match="Cross-group"):
        adjust_huber([[1], [1]], [0, 0], c, shared=np.eye(2))


def test_sensitivity_of_grouped_fit_with_shared_error():
    a, y, c, f = shared_case()
    options = dict(shared=f, groups=list("aabc"), cutoff=1, rtol=1e-12)
    fit = adjust_huber(a, y, c, **options)
    local = fit.sensitivity()

    # For (3,4), dψ/du = [[16,-12],[-12,9]] / 125. Eliminating z
    # from the two score equations gives the following rational gains.
    # Allow for the iterative solution and the subsequent elimination.
    assert_allclose(
        local.gain, [[-12 / 275, 9 / 275, 674 / 825, 32 / 165]], atol=1e-11, rtol=0
    )
    assert_allclose(local.covariance, [[7306 / 9075]], atol=1e-11, rtol=0)
    assert_allclose(
        local.design_gain(0),
        [[974 / 1375, 2021 / 4125, -6403 / 1375, -6359 / 4125]],
        atol=2e-11,
        rtol=0,
    )

    # Check both derivatives in a different basis, including a
    # non-diagonal group. Centred differences balance O(h²) truncation
    # against the iteration error divided by h.
    t = np.eye(4)
    t[:2, :2] = [[1, 2], [3, 1]]
    a, y, c = t @ a, t @ y, t @ c @ t.T
    options["shared"] = t @ f
    fit = adjust_huber(a, y, c, **options)
    h = 1e-5
    changes = h * np.eye(4)
    plus, minus = fit.refit(y + changes), fit.refit(y - changes)
    assert_allclose(
        fit.sensitivity().gain, (plus - minus).T / (2 * h), rtol=0, atol=2e-7
    )

    def estimate(delta):
        return adjust_huber(a + delta[:, None], y, c, **options).parameters

    derivative = [(estimate(d) - estimate(-d)) / (2 * h) for d in changes]
    assert_allclose(
        fit.sensitivity().design_gain(0), np.array(derivative).T, rtol=0, atol=2e-7
    )


def test_refitting_across_cutoff():
    fit = adjust_huber([[1]] * 5, [0] * 5, [1] * 5, cutoff=1)
    draws = np.zeros((5, 5))
    draws[:, -1] = [-4, -1, 0, 1, 4]
    samples = fit.refit(draws)
    # The mean applies inside the cutoff. Outside, four uncapped scores
    # balance one unit score regardless of further increases in the fault.
    assert_allclose(samples[:, 0], [-0.25, -0.2, 0, 0.2, 0.25], rtol=0, atol=1e-10)
    assert_allclose(fit.sensitivity().gain, np.full((1, 5), 0.2), atol=1e-14, rtol=0)

    clipped = adjust_huber([[1]] * 5, draws[-1], [1] * 5, cutoff=1)
    assert clipped.weights[-1] > 0
    assert_allclose(clipped.sensitivity().gain, [[0.25] * 4 + [0]], atol=1e-14, rtol=0)
    with pytest.raises(ValueError):
        fit.refit(draws[:, 1:])
    for bad in [True, -1, 1, 0.5]:
        with pytest.raises(ValueError):
            fit.sensitivity().design_gain(bad)


def test_undefined_sensitivity():
    with pytest.raises(ValueError, match="cutoff"):
        adjust_huber([[1]] * 3, [-1, 0, 1], [1] * 3, cutoff=1).sensitivity()
    with pytest.raises(RankError):
        adjust_huber([[1]] * 4, [0, 0, 3, 3], [1] * 4, cutoff=1).sensitivity()

    # Both pairs have a constant score along the fitted direction.
    with pytest.raises(RankError):
        adjust_huber(
            [[1]] * 4, [100, 100, 110, 110], [1.44] * 4, groups=list("aabb"), cutoff=1
        ).sensitivity()

    short = adjust_huber([[1]] * 4, [0] * 4, [1] * 4, max_iterations=1)
    with pytest.raises(ConvergenceError):
        short.refit([[0] * 4, [1, 1, 1, 9]])
