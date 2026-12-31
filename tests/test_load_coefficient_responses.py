"""Independent two-source Jacobians for matched spherical load conversion."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from thegeodesy import u
from thegeodesy.earth import surface_load_coefficient_responses
from thegeodesy.metrology import Quantity, Source

D = u.kg / u.m**3
KW = dict(
    frame="CE",
    normalisation="4pi",
    degree_zero="include",
    degree_one="include",
    observed_degrees=[True, True],
)


def test_correlated_two_mode_and_inverse():
    src = Source("joint", True)
    C = np.array([[0.2, -0.1], [0, 0], [-0.4, 0.3]])
    height = Quantity.from_responses([2, 0, -3] * u.m, {src: C})
    sine = Quantity.exact([0, 0, 1] * u.m)
    K = np.array([[0.01, 0.04], [-0.03, 0.02]])
    k = Quantity.from_responses([0.2, -0.25] * u.dimensionless, {src: K})
    a = Quantity.from_responses(200 * u.cm, {src: [[10, -20]]})
    mean = Quantity.from_responses(3 * D, {src: [[0.1, 0.3]]})
    rho = Quantity.from_responses(1 * D, {src: [[-0.1, 0.1]]})
    kw = KW | dict(radius=a, mean_density=mean, density=rho, k_prime=k)
    y = surface_load_coefficient_responses(height, sine, **kw)
    n = np.array([0, 1, 1])
    f = (1 + np.array([0.2, -0.25])[n]) / (2 * (2 * n + 1))
    x = np.array([2, 0, -3])
    expected = f * x
    J = (
        f[:, None] * C
        + (x / (2 * (2 * n + 1)))[:, None] * K[n]
        + expected[:, None]
        * (np.array([-0.1, 0.1]) - np.array([0.1, 0.3]) / 3 - np.array([0.1, -0.2]) / 2)
    )
    assert_allclose(y.cosine.nominal.magnitude, expected, rtol=2e-15, atol=0)
    assert_allclose(y.cosine.responses[src].toarray(), J, rtol=3e-15, atol=2e-16)
    assert_allclose(
        y.cosine.covariance(y.cosine).magnitude, J @ J.T, rtol=3e-15, atol=2e-16
    )
    recovered = surface_load_coefficient_responses(y.cosine, y.sine, inverse=True, **kw)
    assert_allclose(recovered.cosine.nominal.m_as(u.m), x, rtol=2e-15)
    assert_allclose(recovered.cosine.responses[src].toarray(), C, rtol=0, atol=3e-16)


def test_unobserved_and_singular_response():
    kw = KW | dict(radius=2 * u.m, mean_density=3 * D, density=1 * D, k_prime=[0, -1])
    v = surface_load_coefficient_responses(
        [0, 0, 0] * u.dimensionless,
        [0, 0, 0] * u.dimensionless,
        inverse=True,
        **(kw | dict(observed_degrees=[True, False])),
    )
    assert_array_equal(v.observed_degrees, [True, False])
    with pytest.raises(ValueError, match="Noninvertible"):
        surface_load_coefficient_responses(
            [0, 0, 0] * u.dimensionless, [0, 0, 0] * u.dimensionless, inverse=True, **kw
        )
    src = Source("love", True)
    k = Quantity.from_responses([0, -1] * u.dimensionless, {src: [[0], [0.1]]})
    f = surface_load_coefficient_responses(
        [0, 0, 3] * u.m, [0, 0, 0] * u.m, **(kw | dict(k_prime=k))
    )
    assert_array_equal(f.cosine.nominal.magnitude, [0, 0, 0])
    assert_allclose(f.cosine.responses[src].toarray(), [[0], [0], [0.05]], rtol=2e-15)
    with pytest.raises(ValueError, match="no responses"):
        surface_load_coefficient_responses(
            Quantity([0, 0, 0] * u.m, uncertainty=[0, 0, 1]),
            [0, 0, 0] * u.m,
            **(kw | dict(observed_degrees=[True, False])),
        )


def test_load_channel_source_consistency_and_sparse_zeros():
    kw = KW | dict(radius=2 * u.m, mean_density=3 * D, density=1 * D, k_prime=[0, 0])
    src = Source("shared", True)
    x = [0, 0, 1] * u.m
    # Zonal rows can contain explicitly stored zeros in a sparse matrix.
    matrix = sparse.csr_matrix(([0.0, 0.0, 1.0], [0, 0, 0], [0, 1, 2, 3]), shape=(3, 1))
    sine = Quantity.from_responses(x, {src: matrix})
    value = surface_load_coefficient_responses(x, sine, **kw)
    assert_allclose(
        value.sine.responses[src].toarray(), [[0], [0], [1 / 6]], rtol=2e-15
    )
    cosine = Quantity.from_responses(x, {src: [[0, 0], [0, 0], [1, 0]]})
    with pytest.raises(ValueError, match="Conflicting"):
        surface_load_coefficient_responses(cosine, sine, **kw)


def test_load_measurement_units_and_flags():
    kw = KW | dict(radius=2 * u.m, mean_density=3 * D, density=1 * D, k_prime=[0, 0])
    x = [0, 0, 1] * u.m
    with pytest.raises(ValueError, match="angular"):
        surface_load_coefficient_responses(x / u.rad, x, **kw)
    with pytest.raises(ValueError):
        surface_load_coefficient_responses(
            x, x, **(kw | dict(k_prime=u.Quantity([True, False], u.dimensionless)))
        )
    with pytest.raises(TypeError, match="flags"):
        surface_load_coefficient_responses(
            x, x, **(kw | dict(observed_degrees=u.Quantity([True, True], u.m)))
        )
