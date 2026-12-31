"""Independent signed responses of the scalar second radial derivative."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.gravity import GravityObservables, harmonic_observables
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics


def test_radial_response_matrix_and_transpose():
    # V=mu/r + mu*a*c*z/r³; V_rr=2mu/r³+6mu*a*c*z/r⁵.
    # Differentiate in Cartesian coordinates, including the changing
    # radial direction in the centrifugal part.
    mu, a, c, omega = 20.0, 2.0, 0.25, 0.1
    model = Harmonics([1, c / np.sqrt(3), 0], [0, 0, 0])
    dipole = Harmonics([0, 1 / np.sqrt(3), 0], [0, 0, 0])
    monopole = Harmonics([1], [0])
    points = np.array(
        [[2.0, 1.0, 0.5], [0.0, 0.0, -2.0], [2.0, 1.0, 0.5], [-0.4, 1.0, 3.0]]
    )
    r = np.linalg.norm(points, axis=1)
    z = points[:, 2]
    axis = np.array([0.0, 0.0, 1.0])
    B = np.column_stack((2 * mu / r**3, 6 * mu * a * z / r**5))
    R = B @ [1, c] + omega**2 * (1 - z * z / r**2)
    grad = (
        -6 * mu * points / r[:, None] ** 5
        + 6
        * mu
        * a
        * c
        * (axis / r[:, None] ** 5 - 5 * z[:, None] * points / r[:, None] ** 7)
        - 2
        * omega**2
        * (
            z[:, None] * axis / r[:, None] ** 2
            - z[:, None] ** 2 * points / r[:, None] ** 4
        )
    )
    # Dense response matrix is formed independently of package propagation.
    J = np.zeros((len(points), points.size))
    for i, row in enumerate(grad):
        J[i, 3 * i : 3 * i + 3] = row
    psource = Source("position", True)
    csource = Source("coefficient", True)
    msource = Source("mass", True)
    design = np.arange(points.size * 2, dtype=float).reshape(-1, 2) / 50 - 0.2
    C = np.array([[0.2, -0.3], [-0.4, 0.1]])
    xyz = Quantity.from_responses(points.ravel() * u.m, {psource: design})
    mass = Quantity.from_responses(mu * u.m**3 / u.s**2, {msource: [[0.5]]})
    errors = [
        Quantity.from_responses(0 * u.dimensionless, {csource: [row]}) for row in C
    ]
    opt = dict(
        gm=mass,
        reference_radius=a * u.m,
        omega=omega * u.rad / u.s,
        coefficient_modes=list(zip((monopole, dipole), errors, strict=True)),
    )
    for block in (1, 64):
        result = harmonic_observables(
            model, xyz, fields=("radial_second",), block_size=block, **opt
        )
        q = result.radial_second
        assert result.potential is None and result.magnitude is None
        # A handful of small-degree sums and Cartesian products in float64.
        assert_allclose(q.nominal.m_as(u.s**-2), R, rtol=3e-15, atol=3e-14)
        for source, expected in [
            (psource, J @ design),
            (csource, B @ C),
            (msource, (B @ [1, c])[:, None] * 0.5 / mu),
        ]:
            actual = q.responses[source]
            assert_allclose(actual.toarray(), expected, rtol=3e-15, atol=3e-14)
            x = np.linspace(-0.7, 0.9, expected.shape[1])
            y = np.array([0.3, -0.1, 0.5, -0.4])
            assert_allclose(
                y @ (actual @ x), x @ (expected.T @ y), rtol=3e-15, atol=3e-14
            )
        mixed = harmonic_observables(
            model,
            xyz,
            fields=("potential", "x", "radial_second"),
            block_size=block,
            **opt,
        )
        assert_allclose(
            mixed.radial_second.nominal.m_as(u.s**-2), R, rtol=3e-15, atol=3e-14
        )
        legacy = harmonic_observables(
            model, xyz, fields=("potential", "x"), block_size=block, **opt
        )
        assert isinstance(legacy, GravityObservables)
        assert mixed.potential.nominal.tolist() == legacy.potential.nominal.tolist()


def test_null_field_nonzero_response_and_undefined_norm():
    zero = Harmonics([0], [0])
    model = Harmonics([1], [0])
    source = Source("coefficient", True)
    q = Quantity.from_responses(0 * u.dimensionless, {source: [[0.25]]})
    kwargs = dict(
        gm=20 * u.m**3 / u.s**2,
        reference_radius=2 * u.m,
        coefficient_modes=[(model, q)],
    )
    result = harmonic_observables(
        zero,
        [2, 0, 0, 2, 0, 0] * u.m,
        fields=("radial_second", "potential", "x"),
        **kwargs,
    )
    assert_allclose(result.radial_second.nominal.m_as(u.s**-2), 0, rtol=0, atol=0)
    assert_allclose(
        result.radial_second.responses[source].toarray(),
        [[1.25], [1.25]],
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="not differentiable"):
        harmonic_observables(
            zero, [2, 0, 0] * u.m, fields=("radial_second", "magnitude"), **kwargs
        )


def test_radial_only_avoids_hessian(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unnecessary full tensor")

    monkeypatch.setattr("thegeodesy.gravity._observations.harmonic_tensor", forbidden)
    xyz = Quantity([2, 0, 0] * u.m, uncertainty=[1, 0, 0])
    result = harmonic_observables(
        Harmonics([1], [0]),
        xyz,
        gm=20 * u.m**3 / u.s**2,
        reference_radius=2 * u.m,
        fields=("radial_second",),
    )
    assert_allclose(
        result.radial_second.covariance(xyz).m_as(u.m / u.s**2),
        [[-7.5, 0, 0]],
        rtol=0,
        atol=0,
    )
    result = harmonic_observables(
        Harmonics([0], [0]),
        xyz,
        gm=20 * u.m**3 / u.s**2,
        reference_radius=2 * u.m,
        fields=("radial_second",),
    )
    assert_allclose(
        result.radial_second.covariance(xyz).m_as(u.m / u.s**2),
        [[0, 0, 0]],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("radius", [1e80, 1e-90])
def test_radial_response_with_extreme_length_scales(radius):
    # With GM = r³, the monopole gives V_rr = 2 and r dV_rr/dr = -6.
    # The intermediate r⁴ would overflow or underflow in binary64.
    source = Source("position", True)
    xyz = Quantity.from_responses([radius, 0, 0] * u.m, {source: [[radius], [0], [0]]})
    field = harmonic_observables(
        Harmonics([1], [0]),
        xyz,
        gm=radius**3 * u.m**3 / u.s**2,
        reference_radius=radius * u.m,
        fields=("radial_second",),
    )
    assert_allclose(field.radial_second.nominal.m_as(u.s**-2), [2], rtol=2e-15)
    assert_allclose(field.radial_second.responses[source].toarray(), [[-6]], rtol=2e-15)


def test_mixed_observables_stream_coefficient_modes(monkeypatch):
    from thegeodesy.gravity import _observations

    source = Source("coefficient", True)
    amplitude = Quantity.from_responses(0 * u.dimensionless, {source: [[1.0]]})
    calls = []
    original = _observations.harmonic_field

    def evaluate(series, *args, **kwargs):
        calls.append(series.cosine[0])
        return original(series, *args, **kwargs)

    def modes():
        yield Harmonics([2], [0]), amplitude
        # Consume the current mode before requesting another packed field.
        assert calls == [1, 2]
        yield Harmonics([-1], [0]), amplitude

    monkeypatch.setattr(_observations, "harmonic_field", evaluate)
    result = harmonic_observables(
        Harmonics([1], [0]),
        [2, 0, 0] * u.m,
        gm=20 * u.m**3 / u.s**2,
        reference_radius=2 * u.m,
        coefficient_modes=modes(),
        fields=("potential", "x", "radial_second"),
    )
    assert calls == [1, 2, -1]
    for value, target in [
        (result.potential, 10),
        (result.x, -5),
        (result.radial_second, 5),
    ]:
        assert_allclose(value.responses[source].toarray(), [[target]], rtol=0, atol=0)


@pytest.mark.parametrize("x", [0, 1e-8])
def test_centrifugal_position_response_at_axis(x):
    source = Source("height", True)
    xyz = Quantity.from_responses([x, 0, 1] * u.m, {source: [[0], [0], [1]]})
    result = harmonic_observables(
        Harmonics([0], [0]),
        xyz,
        gm=1 * u.m**3 / u.s**2,
        reference_radius=1 * u.m,
        omega=1 * u.rad / u.s,
        fields=("radial_second",),
    )
    # R = x²/(x²+z²). Retain the vertical response when z/r rounds to 1.
    expected = -2 * x**2 / (1 + x**2) ** 2
    assert_allclose(
        result.radial_second.responses[source].toarray(),
        [[expected]],
        rtol=2e-15,
        atol=0,
    )
