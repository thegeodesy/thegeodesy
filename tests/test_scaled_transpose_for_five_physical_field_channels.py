from decimal import Decimal, localcontext
from math import factorial, pi

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.gravity import harmonic_field
from thegeodesy.gravity._physical_adjoint import _physical_adjoint
from thegeodesy.gravity._scaled_weights import _physical_sums
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

NAMES = ("potential", "radial", "north", "east", "radial_curvature")


@pytest.mark.parametrize("block_size", [1, 3, 8])
def test_dense_dot_product_and_poles(block_size):
    degree = 5
    rng = np.random.default_rng(724)
    c, s = rng.normal(size=(2, harmonic_size(degree)))
    s[[harmonic_index(n, 0) for n in range(degree + 1)]] = 0
    field = Harmonics(c, s)
    phi = np.array([[pi / 2, -pi / 2, 0.33], [-0.7, 0.33, 0]])
    lam = np.array([[0.4, 1.1, -0.1], [0.6, -0.1, pi / 2]])
    r = np.array([[2, 3, 4], [5, 4, 2.1]])
    cotangents = rng.normal(size=(5, *phi.shape))
    y = _physical_adjoint(
        degree,
        phi,
        lam,
        r,
        4,
        2,
        block_size=block_size,
        **dict(zip(NAMES, cotangents, strict=True)),
    )
    forward = harmonic_field(
        field,
        phi * u.rad,
        lam * u.rad,
        r * u.m,
        gm=4 * u.m**3 / u.s**2,
        reference_radius=2 * u.m,
        extended_degree=True,
        block_size=4,
        quantities=("potential", "vector", "radial_second"),
    )
    lhs = sum(np.sum(x * z.magnitude) for x, z in zip(cotangents, forward, strict=True))
    rhs = y.cosine @ c + y.sine @ s
    assert rhs == pytest.approx(lhs, rel=0, abs=2e-12)
    # Independent dense columns from each basis coefficient, each channel
    # evaluated using the actual private physical sums.
    for packed in (0, 1, 2, 5, 20):
        for channel in (0, 1):
            if channel and packed in [harmonic_index(n, 0) for n in range(degree + 1)]:
                assert y.sine[packed] == 0
                continue
            vectors = np.zeros((2, harmonic_size(degree)))
            vectors[channel, packed] = 1
            physical = _physical_sums(
                Harmonics(*vectors),
                phi.ravel(),
                lam.ravel(),
                r.ravel(),
                4,
                2,
                [True] * 5,
            )
            expected = sum(
                np.dot(x.ravel(), z) for x, z in zip(cotangents, physical, strict=True)
            )
            actual = (y.cosine, y.sine)[channel][packed]
            assert actual == pytest.approx(expected, rel=0, abs=2e-12)


def gegenbauer(k, m, x):
    # Explicit alternating polynomial coefficient of (1-2xt+t²)^(-m-1/2),
    # independent of the implementation's streamed Legendre recurrence.
    alpha = Decimal(m) + Decimal("0.5")
    rising = Decimal(1)
    for j in range(k):
        rising *= alpha + j
    term = rising * (2 * x) ** k / Decimal(factorial(k))
    total = term
    for j in range(k // 2):
        term *= -Decimal((k - 2 * j) * (k - 2 * j - 1)) / (
            4 * x * x * (j + 1) * (alpha + k - j - 1)
        )
        total += term
    return total


def turning(n, m, phi, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        x = Decimal.from_float(float(np.sin(phi)))
        c = Decimal.from_float(float(np.cos(phi)))
        norm = (
            Decimal(2 * (2 * n + 1))
            * Decimal(factorial(n - m))
            / Decimal(factorial(n + m))
        ).sqrt()
        scale = norm * Decimal(factorial(2 * m)) / Decimal(2**m * factorial(m))
        poly = gegenbauer(n - m, m, x)
        derivative = Decimal(2 * m + 1) * gegenbauer(n - m - 1, m + 1, x)
        p = scale * c**m * poly
        north = scale * (-m * x * c ** (m - 1) * poly + c ** (m + 1) * derivative)
        return p, north, m * p / c


def polar(n, phi):
    # Taylor expansion of ordinary P_n about x=1, and its first two
    # derivatives, then phase-free order-one normalisation.
    with localcontext() as ctx:
        ctx.prec = 80
        c = Decimal.from_float(float(np.cos(phi)))
        x = (1 - c * c).sqrt()
        t = x - 1
        p1, p2 = Decimal(0), Decimal(0)
        for k in range(1, 12):
            coeff = Decimal(factorial(n + k)) / Decimal(
                2**k * factorial(n - k) * factorial(k) ** 2
            )
            p1 += k * coeff * t ** (k - 1)
            if k >= 2:
                p2 += k * (k - 1) * coeff * t ** (k - 2)
        norm = (Decimal(2 * (2 * n + 1)) / Decimal(n * (n + 1))).sqrt()
        return norm * c * p1, norm * (-x * p1 + c * c * p2), norm * p1


def expected_columns(degree, order, lon, r, gm, a, cot, p, d, e):
    with localcontext() as ctx:
        ctx.prec = 80
        r, gm, a = map(Decimal.from_float, map(float, (r, gm, a)))
        v, rad, north, east, rr = map(Decimal.from_float, map(float, cot))
        base = gm / r * (a / r) ** degree
        aligned = base * (
            p * (v - (degree + 1) * rad / r + (degree + 1) * (degree + 2) * rr / r**2)
            + d * north / r
        )
        transverse = base * e * east / r
        co = Decimal.from_float(float(np.cos(order * lon)))
        si = Decimal.from_float(float(np.sin(order * lon)))
        return float(aligned * co - transverse * si), float(
            aligned * si + transverse * co
        )


@pytest.mark.parametrize("case", ["turning", "near-pole"])
def test_high_precision_columns(case):
    n = 3660
    r, a, gm = 6.4e6, 6.399e6, 4e14
    lon = 0.37
    cot = (0.2, -0.5, 0.3, 0.7, -0.1)
    if case == "turning":
        phi = float(np.arccos(1 / np.e))
        m = round(n / np.e)
        # Confirm cancellation in the independent polynomial is resolved.
        p = turning(n, m, phi, 2000)
        reference = turning(n, m, phi, 3000)
        assert np.allclose(
            list(map(float, p)), list(map(float, reference)), rtol=1e-14, atol=0
        )
    else:
        phi = pi / 2 - 1e-8
        m = 1
        reference = polar(n, phi)
    expected = expected_columns(n, m, lon, r, gm, a, cot, *reference)
    got = _physical_adjoint(n, phi, lon, r, gm, a, **dict(zip(NAMES, cot, strict=True)))
    i = harmonic_index(n, m)
    # Allow argument rounding and accumulated recurrence error over 3660
    # degrees; relative tolerance, no absolute zero loophole.
    np.testing.assert_allclose(
        (got.cosine[i], got.sine[i]), expected, rtol=8e-10, atol=0
    )
    assert np.all(got.sine[[harmonic_index(k, 0) for k in range(n + 1)]] == 0)
    with pytest.raises(ValueError, match="2190"):
        harmonic_field(
            got,
            0 * u.rad,
            0 * u.rad,
            2 * u.m,
            gm=4 * u.m**3 / u.s**2,
            reference_radius=2 * u.m,
        )


def test_scaled_radial_and_cross_block_cancellation():
    n = 180
    # Raw radial factor 100**180 overflows, but two small cotangents remain
    # finite; also test that opposite individually overflowing blocks can
    # cancel before restoration.
    cot = np.array([1e-300, -2e-301])
    zeros = np.zeros(2)
    result = _physical_adjoint(
        n,
        [0, 0],
        [0, 0],
        [1, 1],
        1,
        100,
        block_size=1,
        potential=cot,
        radial=zeros,
        north=zeros,
        east=zeros,
        radial_curvature=zeros,
    )
    with localcontext() as ctx:
        ctx.prec = 80
        p = (Decimal(2 * (2 * n + 1) * factorial(2 * n))).sqrt() / Decimal(
            2**n * factorial(n)
        )
        expected = float(Decimal(100) ** n * p * sum(map(Decimal.from_float, cot)))
    assert result.cosine[-1] == pytest.approx(expected, rel=3e-13, abs=0)
    cancel = _physical_adjoint(
        n,
        [0, 0],
        [0, 0],
        [1, 1],
        1,
        100,
        block_size=1,
        potential=[1, -1],
        radial=zeros,
        north=zeros,
        east=zeros,
        radial_curvature=zeros,
    )
    assert not cancel.cosine.any() and not cancel.sine.any()


def test_invalid_inputs():
    kw = dict.fromkeys(NAMES, 0.0)
    with pytest.raises(ValueError, match="3660"):
        _physical_adjoint(3661, 0, 0, 1, 1, 1, **kw)
    for args in ((1, 0, 0, 0, 1, 1), (1, 2, 0, 1, 1, 1), (1, 0, 0, 1, -1, 1)):
        with pytest.raises(ValueError):
            _physical_adjoint(*args, **kw)
    with pytest.raises(ValueError, match="cotangent"):
        _physical_adjoint(2, [0, 1], 0, 1, 1, 1, **kw)
    with pytest.raises(ValueError, match="positive"):
        _physical_adjoint(2, 0, 0, 1, 1, 1, block_size=0, **kw)


def test_sectorial_below_binary64_range():
    n = 3660
    phi, lon = 0.65, 0.0
    with localcontext() as ctx:
        ctx.prec = 80
        normal = (Decimal(2 * (2 * n + 1) * factorial(2 * n))).sqrt() / Decimal(
            2**n * factorial(n)
        )
        p = normal * Decimal.from_float(float(np.cos(phi))) ** n
        assert float(p) == 0
        # North derivative of P_nn = -n tan(phi) P_nn. Although the
        # angular basis rounds to zero, its weighted cotangent survives.
        target = float(
            -n * Decimal.from_float(float(np.tan(phi))) * p * Decimal.from_float(1e280)
        )
    dual = _physical_adjoint(
        n,
        phi,
        lon,
        1,
        1,
        1,
        potential=0,
        radial=0,
        north=1e280,
        east=0,
        radial_curvature=0,
    )
    assert target != 0
    assert dual.cosine[-1] == pytest.approx(target, rel=3e-12, abs=0)
    assert dual.sine[-1] == 0
