"""Analytical checks on first-order signed propagation."""

import numpy as np
import pytest
from scipy import sparse

from thegeodesy.analysis import covariance_factor, cross_covariance, propagate_responses


def test_two_paths_in_the_same_basis():
    # The two paths share the same first error. Their net response is
    # [-1, 7]. The second error is independent and enters only output 2.
    left = {"shared": [[2], [1]], "other": [[0], [4]]}
    right = {"shared": [[3]]}
    effects = propagate_responses(2, (sparse.eye(2), left), ([[-1], [2]], right))

    np.testing.assert_array_equal(effects["shared"].toarray(), [[-1], [7]])
    np.testing.assert_array_equal(
        cross_covariance(effects, effects, shape=(2, 2)), [[1, -7], [-7, 65]]
    )
    np.testing.assert_array_equal(
        cross_covariance(effects, right, shape=(2, 1)), [[-3], [21]]
    )
    np.testing.assert_array_equal(
        cross_covariance(effects, {}, shape=(2, 3)), np.zeros((2, 3))
    )


@pytest.mark.parametrize("rho", [-1.0, -0.25, 0.0, 0.5, 1.0])
def test_correlated_contrast_including_singular_endpoints(rho):
    matrix = covariance_factor([[9, 12 * rho], [12 * rho, 16]])
    contrast = propagate_responses(1, ([[-1, 1]], {"pair": matrix}))
    variance = cross_covariance(contrast, contrast, shape=(1, 1))

    # 3² + 4² - 2 rho * 3 * 4. Allow eigensolver roundoff at this scale.
    np.testing.assert_allclose(variance, [[25 - 24 * rho]], atol=5e-14, rtol=0)


@pytest.mark.parametrize(
    "bad", [[], [[-1]], [[1, 2], [0, 1]], [[1, 2], [2, 1]], [[np.nan]], [[1, 2]]]
)
def test_invalid_covariance(bad):
    with pytest.raises(ValueError):
        covariance_factor(bad)


def test_source_width_is_identity():
    with pytest.raises(ValueError):
        propagate_responses(1, ([[1]], {"a": [[1]]}), ([[1]], {"a": [[1, 2]]}))
    with pytest.raises(ValueError):
        cross_covariance({"a": [[1]]}, {"a": [[1, 2]]}, shape=(1, 1))


def test_sparse_path_does_not_require_dense_observation_covariance():
    size = 100_000
    first = sparse.csr_matrix(([1.0], ([0], [0])), shape=(1, size))
    effects = propagate_responses(1, (first, {"a": sparse.eye(size, format="csr")}))
    assert effects["a"].shape == (1, size)
    assert effects["a"].nnz == 1
