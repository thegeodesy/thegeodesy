"""Matched sphere potential coefficients for signed synthetic loads."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.earth import (
    inverse_surface_load_coefficients,
    surface_load_coefficients,
    surface_load_response,
)
from thegeodesy.numerics import Harmonics

KW = dict(
    radius=2 * u.m,
    mean_density=3 * u.kg / u.m**3,
    density=1 * u.kg / u.m**3,
    frame="CE",
    normalisation="4pi",
    degree_zero="include",
    degree_one="include",
)


@pytest.mark.parametrize("k", [[0, 0, 0], [0.25, -0.3, 0.5]])
def test_matched_sphere(k):
    h = Harmonics([2, -1, 0.4, 3, -2, 5], [0, 0, -0.2, 0, 0.6, -0.8])
    # Independent degree factors from thin sheet potential divided by GM/a.
    n = np.array([0, 1, 1, 2, 2, 2])
    factor = (1 + np.asarray(k)[n]) / (2 * (2 * n + 1))
    got = surface_load_coefficients(h, k_prime=k, **KW)
    assert_allclose(got.cosine, h.cosine * factor, rtol=2e-15, atol=0)
    assert_allclose(got.sine, h.sine * factor, rtol=2e-15, atol=0)
    restored = inverse_surface_load_coefficients(got, k_prime=k, **KW)
    assert_allclose(restored.cosine, h.cosine, rtol=2e-15, atol=0)
    assert_allclose(restored.sine, h.sine, rtol=2e-15, atol=0)
    # In the compatible rigid symmetric-sheet convention, D_n times
    # 2a gives the surface potential per height; dividing by GM/a
    # recovers the same rigid coefficient factor. Elastic displacement
    # gravity is a different observable and is not inverted here.
    G = 1 * u.m**3 / (u.kg * u.s**2)
    direct = surface_load_response(
        [0] * 3, [0] * 3, frame="CE", density=KW["density"], gravitational_constant=G
    ).direct
    gm = 4 * np.pi * G * KW["mean_density"] * KW["radius"] ** 3 / 3
    rigid = (direct * 2 * KW["radius"] / (gm / KW["radius"])).magnitude
    assert_allclose(rigid, [0.5, 1 / 6, 0.1], rtol=2e-15)


def test_singular_low_degree_policy_and_coverage():
    zero = Harmonics([0, 0, 0, 1, 0, -2], [0, 0, 0, 0, 0, 1])
    kw = KW | dict(
        frame="CM", degree_zero="exclude", degree_one="exclude", k_prime=[0, -1, 0.5]
    )
    y = surface_load_coefficients(zero, **kw)
    assert_array_equal(y.cosine[:3], 0)
    assert_allclose(
        inverse_surface_load_coefficients(y, **kw).cosine, zero.cosine, rtol=2e-15
    )
    with pytest.raises(ValueError, match="Noninvertible"):
        inverse_surface_load_coefficients(y, **(kw | dict(degree_one="include")))
    with pytest.raises(ValueError, match="Excluded"):
        surface_load_coefficients(Harmonics([1], [0]), **kw)
    with pytest.raises(ValueError, match="cover"):
        surface_load_coefficients(zero, **(kw | dict(k_prime=[0])))
    with pytest.raises(ValueError, match="normalisation"):
        surface_load_coefficients(zero, **(kw | dict(normalisation="schmidt")))


def test_scalar_spectral_conventions():
    for key in ("degree_zero", "degree_one", "normalisation"):
        kw = KW | {key: np.array([KW[key]])}
        with pytest.raises(ValueError):
            surface_load_coefficients(Harmonics([1], [0]), k_prime=[0], **kw)
