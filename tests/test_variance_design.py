"""Analytical controls for synthetic repeated measurements in a common unit."""

from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.analysis import VarianceDesign, variance_design

# At most six observations. Allow 128 binary64 rounding units for the
# orthogonal projections and change of basis, per unit of input scale.
# Use absolute bounds for cancellations and compare all ranks exactly.
EPS = np.finfo(float).eps
TOL = 128 * EPS


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 3, 1]])
def test_height_differences_from_first_mark(order):
    # Four height readings in mm, positive upwards. Subtract the first
    # reading from each of the others, independently of the returned basis.
    x = np.ones((4, 1))
    y = np.array([4, 7, 5, 6]) * u.mm
    fixed = np.diag([1, 2, 3, 4]) * u.mm**2
    shapes = {"a": np.eye(4), "b": np.eye(4), "offset": np.ones((4, 4))}
    differences = np.array([[-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]])
    assert_array_equal(differences @ x, 0)
    expected_fixed = differences @ fixed.magnitude @ differences.T
    expected = [differences @ q @ differences.T for q in shapes.values()]
    # The shared first reading contributes 1 mm² to every covariance.
    assert_array_equal(expected_fixed, [[3, 1, 1], [1, 4, 1], [1, 1, 5]])
    assert_array_equal(expected[0], np.eye(3) + 1)
    assert_array_equal(expected[2], 0)
    total = np.array([1, 1, 0])
    identifiable = np.outer(total, total) / 2

    ix = np.ix_(order, order)
    result = variance_design(
        x[order], y[order], {k: q[ix] for k, q in shapes.items()}, fixed=fixed[ix]
    )

    assert isinstance(result, VarianceDesign)
    assert result.labels == ("a", "b", "offset")
    assert result.units == (u.mm**2,) * 3
    assert (result.functional_rank, result.rank) == (1, 1)
    k = result.contrasts
    assert k.shape == (3, 4)
    assert_allclose(k @ x[order], 0, atol=TOL, rtol=0)
    assert_allclose(k.T @ k, np.eye(4) - 0.25, atol=TOL, rtol=0)
    change = differences[:, order] @ k.T
    assert_allclose(
        change @ result.projected_observations, [3, 1, 2], atol=7 * TOL, rtol=0
    )
    assert_allclose(
        change @ result.projected_fixed @ change.T, expected_fixed, atol=5 * TOL, rtol=0
    )
    assert_allclose(
        change @ result.projected @ change.T, expected, atol=2 * TOL, rtol=0
    )
    assert_array_equal(result.projected[2], 0)
    assert result.unresolved == result.labels
    assert result.estimable({"a": 1, "b": 1})
    assert not result.estimable({"a": 1, "b": -1})
    assert not result.estimable({"offset": 1})
    assert result.combinations.shape == (1, 3)
    assert result.ambiguities.shape == (2, 3)
    assert_allclose(
        result.combinations.T @ result.combinations, identifiable, atol=TOL, rtol=0
    )
    assert_allclose(
        result.ambiguities.T @ result.ambiguities,
        np.eye(3) - identifiable,
        atol=TOL,
        rtol=0,
    )


@pytest.mark.parametrize("unit", [u.uGal, u.mm])
def test_pair_means_lose_within_pair_information(unit):
    # Three independent pairs centred on 0, 4 and 8 in the stated unit.
    # Within-pair differences remove the pair effect. In each pair mean
    # only half the reading variance plus the whole pair variance survives.
    y = np.array([-1, 1, 3, 5, 7, 9]) * unit
    x = np.ones((6, 1))
    means = np.kron(np.eye(3), [[0.5, 0.5]])
    shapes = {"reading": np.eye(6), "pair": np.kron(np.eye(3), np.ones((2, 2)))}
    reduced = {name: means @ q @ means.T for name, q in shapes.items()}
    assert_array_equal(reduced["reading"], np.eye(3) / 2)
    assert_array_equal(reduced["pair"], np.eye(3))

    full = variance_design(x, y, shapes)
    grouped = variance_design(means @ x, means @ y, reduced)

    assert full.rank == 2 and full.unresolved == ()
    assert full.contrasts.shape == (5, 6)
    assert grouped.rank == 1 and grouped.unresolved == ("reading", "pair")
    assert grouped.contrasts.shape == (2, 3)
    assert grouped.estimable({"reading": 0.5, "pair": 1})
    assert not grouped.estimable({"reading": 1, "pair": 1})
    assert_allclose(
        grouped.ambiguities.T @ grouped.ambiguities,
        np.array([[4, -2], [-2, 1]]) / 5,
        atol=TOL,
        rtol=0,
    )
    assert_allclose(
        grouped.combinations.T @ grouped.combinations,
        np.array([[1, 2], [2, 4]]) / 5,
        atol=TOL,
        rtol=0,
    )


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 1, 0, 2]])
def test_signed_cross_covariances_distinguish_equal_diagonals(order):
    # Two unknown levels in mm. In the two within-level differences
    # the responses are (2, 2) and (2, -2). Their covariance shapes
    # sum to four times that of independent noise, so (-1, -1, 4)
    # spans the ambiguity. Diagonals alone would give rank one.
    x = np.array([[1, 0], [1, 0], [1, 1], [1, 1]])
    y = [1, 3, 6, 5] * u.mm
    diff = np.array([[-1, 1, 0, 0], [0, 0, -1, 1]])
    assert_array_equal(diff @ x, 0)
    same = np.array([-1, 1, -1, 1])
    opposite = np.array([-1, 1, 1, -1])
    shapes = {
        "same": np.outer(same, same),
        "opposite": np.outer(opposite, opposite),
        "independent": np.eye(4),
    }
    expected = [[[4, 4], [4, 4]], [[4, -4], [-4, 4]], [[2, 0], [0, 2]]]
    null = np.array([-1, -1, 4])
    projector = np.outer(null, null) / 18
    permuted = {key: q[np.ix_(order, order)] for key, q in shapes.items()}

    result = variance_design(x[order], y[order], permuted)

    assert (result.functional_rank, result.rank) == (2, 2)
    assert result.unresolved == tuple(shapes)
    assert result.estimable({"same": 1, "opposite": -1})
    assert result.estimable({"same": 4, "independent": 1})
    assert not result.estimable({"same": 1, "opposite": 1})
    change = diff[:, order] @ result.contrasts.T
    assert_allclose(
        change @ result.projected @ change.T, expected, atol=4 * TOL, rtol=0
    )
    assert_allclose(
        result.ambiguities.T @ result.ambiguities, projector, atol=TOL, rtol=0
    )
    rows = result.combinations
    span = rows.T @ np.linalg.solve(rows @ rows.T, rows)
    assert_allclose(span, np.eye(3) - projector, atol=TOL, rtol=0)


@pytest.mark.parametrize("unit, factor", [(u.mm, 1), (u.m, 1e-6)])
@pytest.mark.parametrize("scale", [4.0, 1e16, 1e-16])
def test_variance_and_dimensionless_multiplier(unit, factor, scale):
    # In mm² the observable variance is a + scale*b. In m² the factor
    # on the dimensionless b changes by 10^-6. The known 9 mm² adds no column.
    covariance = np.eye(4) * u.mm**2
    shapes = {"a": np.eye(4), "b": scale * covariance, "absent": np.zeros((4, 4))}
    weight = scale * factor
    result = variance_design(
        np.ones((4, 1)), ([1, 2, 2, 5] * u.mm).to(unit), shapes, fixed=9 * covariance
    )

    assert result.units == (unit**2, u.dimensionless, unit**2)
    assert result.rank == 1 and result.unresolved == tuple(shapes)
    assert result.estimable({"a": 1, "b": weight})
    assert not result.estimable({"a": 1, "b": weight * 2})
    assert not result.estimable({"a": 1, "b": weight, "absent": 1})
    assert_allclose(
        result.projected_fixed / factor, 9 * np.eye(3), atol=9 * TOL, rtol=0
    )
    assert_allclose(result.projected[1] / weight, np.eye(3), atol=TOL, rtol=0)
    assert_array_equal(result.projected[2], 0)
    row = result.combinations[0]
    assert_allclose(row[1] / row[0], weight, atol=0, rtol=TOL)


def test_datum_defect_and_exact_observation_relation():
    # Duplicating and rescaling the mean leaves one independent parameter.
    # Two independent differences span the support. Equality of the two
    # pair means is exact, even though the parameterisation is deficient.
    x = np.tile([1, 1e16, 0], (4, 1))
    a = np.array([1, -1, 0, 0])
    b = np.array([0, 0, 1, -1])
    shapes = {"first": np.outer(a, a)}
    fixed = 1e-20 * np.outer(b, b) * u.s**2
    projector = (np.outer(a, a) + np.outer(b, b)) / 2

    result = variance_design(x, [4, 2, 5, 1] * u.s, shapes, fixed=fixed)

    assert result.functional_rank == 1
    assert result.rank == 1 and result.estimable({"first": 1})
    k = result.contrasts
    assert k.shape == (2, 4)
    assert_allclose(k.T @ k, projector, atol=TOL, rtol=0)
    assert_allclose(k.T @ result.projected[0] @ k, shapes["first"], atol=TOL, rtol=0)
    assert_allclose(
        k.T @ (result.projected_fixed / 1e-20) @ k, np.outer(b, b), atol=TOL, rtol=0
    )
    with pytest.raises(ValueError, match="deterministic"):
        variance_design(x, [4, 2, 5, 1.01] * u.s, shapes, fixed=fixed)
    with pytest.raises(ValueError, match="deterministic"):
        variance_design(x, [4, 2, 5, 1] * u.s, shapes)


def test_only_known_noise_survives_a_large_common_offset():
    # At 2^50 mm² the binary64 spacing is 1/4 mm². The independent
    # 1 mm² on the diagonal is still exactly represented.
    shared = np.full((4, 4), 2.0**50)
    x = np.ones((4, 1))
    y = np.arange(4) * u.mm
    shapes = {"zero": shared, "absent": np.zeros((4, 4))}
    result = variance_design(x, y, shapes, fixed=(shared + np.eye(4)) * u.mm**2)

    assert result.rank == 0 and result.unresolved == tuple(shapes)
    assert result.contrasts.shape == (3, 4)
    assert_allclose(result.projected_fixed, np.eye(3), atol=TOL, rtol=0)
    assert_array_equal(result.projected, 0)
    with pytest.raises(ValueError, match="semidefinite"):
        variance_design(x, y, shapes, fixed=(shared - np.eye(4)) * u.mm**2)


@pytest.mark.parametrize("level", [0.0, 2.0**50])
def test_common_level_cannot_hide_an_exact_difference(level):
    # The two heights must coincide. A 1 mm discrepancy remains exactly
    # representable after adding the same large level to both readings.
    x = np.ones((2, 1))
    y = np.array([level, level + 1]) * u.mm
    with pytest.raises(ValueError, match="deterministic"):
        variance_design(x, y, {"common": np.ones((2, 2))})


@pytest.mark.parametrize("order", [["a", "b", "c"], ["b", "a", "c"], ["b", "c", "a"]])
def test_independent_component_cannot_hide_an_ambiguity(order):
    # a acts on the first row only. Differences among the other three
    # rows determine b + c, irrespective of the numerical scale of a.
    other = np.diag([0, 1, 1, 1])
    shapes = {"a": 1e-16 * np.diag([1, 0, 0, 0]), "b": other, "c": other}
    direction = np.array([{"a": 0, "b": 1, "c": -1}[name] for name in order])
    result = variance_design(
        np.ones((4, 1)), np.arange(4) * u.mm, {name: shapes[name] for name in order}
    )
    assert result.labels == tuple(order)
    assert result.rank == 2 and result.unresolved == ("b", "c")
    assert_allclose(
        result.ambiguities.T @ result.ambiguities,
        np.outer(direction, direction) / 2,
        atol=TOL,
        rtol=0,
    )
    assert result.estimable({"a": 1, "b": 1, "c": 1})
    assert not result.estimable({"a": 1, "b": 1})


def test_angular_covariance_needs_squared_angles():
    # The shape is four square arcseconds, or (2/3600)^2 square degrees.
    x = np.ones((2, 1))
    y = [1, 2] * u.degree
    q = 4 * np.eye(2) * u.arcsecond**2
    result = variance_design(x, y, {"angle": q})
    assert result.observation_unit == u.degree
    assert result.units == (u.dimensionless,)
    assert_allclose(result.projected[0, 0, 0], (2 / 3600) ** 2, rtol=TOL, atol=0)
    with pytest.raises(ValueError, match="squared"):
        variance_design(x, y, {"angle": np.eye(2) * u.radian})
    with pytest.raises(ValueError, match="squared"):
        variance_design(x, y, {"angle": q}, fixed=np.eye(2) * u.radian)


@pytest.mark.parametrize("x, rank", [(np.eye(2), 2), (np.ones((2, 1)), 1)])
def test_empty_stochastic_support(x, rank):
    result = variance_design(x, [2, 2] * u.mm, {"zero": np.ones((2, 2))})
    assert result.functional_rank == rank and result.rank == 0
    assert result.contrasts.shape == (0, 2)
    assert result.projected.shape == (1, 0, 0)
    assert result.projected_fixed.shape == (0, 0)
    assert result.combinations.shape == (0, 1)
    assert result.ambiguities.shape == (1, 1)
    assert not result.estimable({"zero": 1})
    assert result.estimable({})


@pytest.mark.parametrize("multiple, rank", [(1, 1), (4, 2)])
def test_scaled_rank_thresholds(multiple, rank):
    # For unit columns along (1, 0) and (1, t), the ratio of singular
    # values is tan(atan(t)/2) = t/(1 + sqrt(1+t²)). Thus t equal to
    # one or four times each cutoff brackets it by a factor of two.
    # Diagonal shapes have the same Frobenius geometry as those columns.
    y = np.zeros(2) * u.mm
    design_cutoff = 2 * EPS
    x = np.array([[1, 1], [0, multiple * design_cutoff]]) * [1e-12, 1e12]
    fit = variance_design(x, y, {"noise": np.eye(2)})
    assert fit.functional_rank == rank
    assert fit.contrasts.shape == (2 - rank, 2)

    component_cutoff = 16 * 2 * EPS
    shapes = {
        "a": np.diag([1, 0]),
        "b": 1e-16 * np.diag([1, multiple * component_cutoff]),
    }
    result = variance_design(np.zeros((2, 1)), y, shapes, fixed=np.eye(2) * u.mm**2)
    assert result.functional_rank == 0 and result.rank == rank
    assert result.estimable({"b": 1}) is (rank == 2)


@pytest.mark.parametrize("multiple, count", [(0.5, 1), (2, 2)])
def test_support_threshold(multiple, count):
    # No mean effect. The eigenvalue ratio is the second diagonal entry.
    cutoff = 16 * 2 * EPS
    shapes = {"clock": np.diag([1, multiple * cutoff])}
    result = variance_design(np.zeros((2, 1)), [1, 0] * u.s, shapes)
    assert result.contrasts.shape == (count, 2)
    assert result.rank == 1


def test_deterministic_closure_threshold():
    # Only the first row can vary. The second is zero to within the
    # stated rounding allowance relative to the unit-length observation.
    x = np.zeros((2, 1))
    shapes = {"pulse": np.diag([1, 0])}
    cutoff = 32 * 2 * EPS
    result = variance_design(x, [1, cutoff / 2] * u.s, shapes)
    assert result.contrasts.shape == (1, 2)
    with pytest.raises(ValueError, match="deterministic"):
        variance_design(x, [1, cutoff * 2] * u.s, shapes)


def test_sum_estimability_threshold():
    # For two identical shapes the ambiguity is (1, -1). The relative
    # cancellation error of weights (1, 1 + t) is t / (2 + t).
    cutoff = 64 * 2 * EPS
    shapes = {"left": np.eye(2), "right": np.eye(2)}
    result = variance_design(np.ones((2, 1)), [0, 1] * u.mm, shapes)
    assert result.estimable({"left": 1, "right": 1 + cutoff})
    assert not result.estimable({"left": 1, "right": 1 + 4 * cutoff})


@pytest.mark.parametrize("scale, error", [(1e-200, "overflow"), (1e200, "underflow")])
def test_unrepresentable_scaled_weight(scale, error):
    # A weight of 1/scale would become 1/scale², outside binary64.
    # A numerical zero here would spuriously declare a single term estimable.
    shapes = {"a": scale * np.eye(2), "b": scale * np.eye(2)}
    result = variance_design([[1], [1]], [0, 1] * u.mm, shapes)
    assert result.rank == 1 and result.unresolved == ("a", "b")
    assert result.estimable({"a": scale, "b": scale})
    with pytest.raises(FloatingPointError, match=error):
        result.estimable({"a": 1 / scale})


@pytest.mark.parametrize(
    "bad",
    [
        [[1, 0], [1, 1]],  # asymmetric
        [[1, 2], [2, 1]],  # negative eigenvalue
        [[1, -2], [-2, 1]],  # indefinite only along the eliminated mean
        [[1, 1e-26], [1e-26, 0]],  # covariance with an exact row
        [[1e16, 2], [2, 1e-16]],  # invalid correlation despite the scale
        [[1, 0], [0, -1e-20]],
        [[np.nan, 0], [0, 1]],
        np.eye(3),
        np.eye(2, dtype=complex),
        np.ma.array(np.eye(2), mask=True),
    ],
)
def test_invalid_covariances_even_before_projection(bad):
    x = np.ones((2, 1))
    y = [0, 0] * u.mm
    with pytest.raises((TypeError, ValueError)):
        variance_design(x, y, {"bad": bad})
    with pytest.raises((TypeError, ValueError)):
        variance_design(x, y, {"ok": np.eye(2)}, fixed=u.Quantity(bad, u.mm**2))


def test_input_and_combination_validation():
    x = np.ones((2, 1))
    y = [1, 3] * u.mm
    shapes = {"read": np.eye(2)}
    for wrong in (x.T, x * u.m, [[1], [np.inf]], [1, 1]):
        with pytest.raises((TypeError, ValueError)):
            variance_design(wrong, y, shapes)
    for wrong in (y.magnitude, y[:1], [1, np.inf] * u.mm, y.reshape(1, 2)):
        with pytest.raises((TypeError, ValueError)):
            variance_design(x, wrong, shapes)
    for wrong in ({}, {"": np.eye(2)}, [np.eye(2)], {"read": np.eye(2) * u.mm}):
        with pytest.raises((TypeError, ValueError)):
            variance_design(x, y, wrong)
    with pytest.raises(ValueError, match="convert"):
        variance_design(x, y, shapes, fixed=np.eye(2) * u.s**2)

    result = variance_design(x, y, shapes)
    for wrong in ({"unknown": 0}, {"read": np.nan}, {"read": [1]}, {"read": 1j}):
        with pytest.raises((TypeError, ValueError)):
            result.estimable(wrong)


def test_mean_terms_cannot_create_another_random_contrast():
    # These two orthogonal contrasts annihilate both a level and a trend.
    # Only v is stochastic. A trend in its response changes no projection.
    t = np.arange(4)
    x = np.column_stack((np.ones(4), t))
    v = np.array([1, -1, -1, 1])
    w = np.array([-1, 3, -3, 1])
    differences = np.stack([v, w])
    assert_array_equal(differences @ x, 0)
    shapes = {"a": np.outer(v, v), "b": np.outer(v + 50 * t, v + 50 * t)}
    for shape in shapes.values():
        assert_array_equal(differences @ shape @ differences.T, np.diag([16, 0]))

    for order in permutations(range(4)):
        rows = list(order)
        q = {label: a[np.ix_(rows, rows)] for label, a in shapes.items()}
        for fixed, count in [(None, 1), (np.eye(4) * u.uGal**2, 2)]:
            d = variance_design(x[rows], v[rows] * u.uGal, q, fixed=fixed)
            assert d.contrasts.shape == (count, 4)
            assert d.rank == 1 and d.unresolved == ("a", "b")
            assert d.estimable({"a": 1, "b": 1})
            change = differences[:, rows] @ d.contrasts.T
            assert_allclose(
                change @ d.projected @ change.T,
                [np.diag([16, 0])] * 2,
                atol=16 * TOL,
                rtol=0,
            )
        with pytest.raises(ValueError, match="deterministic"):
            variance_design(x[rows], w[rows] * u.uGal, q)


@pytest.mark.parametrize("unit, factor", [(u.uGal, 1), (u.mGal, 1e-6)])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_cancellation_precedes_covariance_conversion(unit, factor, precision):
    # Supplying the same noise in physical units does not add information,
    # even if a large common variance is present before differencing.
    a = np.diag([1, 2, 3])
    x = np.ones((3, 1))
    y = (np.arange(3) * u.uGal).to(unit)
    differences = np.array([[-1, 1, 0], [-1, 0, 1]])
    expected = differences @ a @ differences.T
    for common in (0, 10_000):
        q = u.Quantity((common + a).astype(precision), u.uGal**2)
        d = variance_design(x, y, {"reading": a, "physical": q}, fixed=q)
        assert d.rank == 1 and d.unresolved == ("reading", "physical")
        assert d.estimable({"reading": 1, "physical": factor})
        change = differences @ d.contrasts.T
        for projected in [d.projected[1], d.projected_fixed]:
            assert_allclose(
                change @ (projected / factor) @ change.T, expected, rtol=0, atol=4 * TOL
            )

    # An exactly representable outer product must remain PSD on conversion.
    v = np.arange(1, 4)
    q = u.Quantity(np.outer(v, v).astype(precision), u.uGal**2)
    d = variance_design(x, y, {"physical": q}, fixed=q)
    assert d.contrasts.shape == (1, 3)
    assert_allclose(d.projected_fixed / factor, [[2]], atol=2 * TOL, rtol=0)


def test_large_mean_levels_in_equivalent_designs():
    # Independent levels for the two groups, with only the second group
    # allowed to vary. Both pair differences are exact binary64 numbers.
    b = np.array([0, 0, 1, 1])
    groups = np.column_stack((1 - b, b))
    explicit = np.column_stack((np.ones(4), b))
    assert_array_equal(explicit @ [[1, 0], [-1, 1]], groups)
    second = np.array([0, 0, -1, 1])

    for order in permutations(range(4)):
        rows = list(order)
        q = {"reading": np.diag(b[rows])}
        for design in [explicit[rows], groups[rows]]:
            for other in [2.0**45, -(2.0**49)]:
                y = np.array([2.0**45, 2.0**45, other, other + 1])
                d = variance_design(design, y[rows] * u.mm, q)
                assert d.contrasts.shape == (1, 4)
                diff = second[rows] @ d.contrasts.T
                assert_allclose(diff @ d.projected_observations, 1, atol=TOL, rtol=0)
                y[1] += 1
                with pytest.raises(ValueError, match="deterministic"):
                    variance_design(design, y[rows] * u.mm, q)


def test_scaled_ambiguity_has_a_small_but_essential_link():
    # The second variance contributes just 2^-46 of the scale of the first.
    # A change of +1 in each variance cancels a change of -1 in their sum.
    a = np.diag([2.0**46, 0])
    b = np.diag([0, 1])
    shapes = {"a": a, "b": b, "c": a + b}
    for order in permutations(shapes):
        q = {key: shapes[key] * u.uGal**2 for key in order}
        d = variance_design(np.zeros((2, 1)), [0, 0] * u.uGal, q)
        assert d.rank == 2 and d.unresolved == order
        assert d.estimable({"a": 1, "c": 1})
        assert d.estimable({"b": 1, "c": 1})
        assert not d.estimable({"a": 1, "b": 1})
        direction = d.ambiguities[0]
        change = direction @ d.projected.reshape(3, -1)
        assert_allclose(change / (a + b).diagonal().repeat(2), 0, atol=TOL, rtol=0)
        assert_allclose(abs(direction), 1 / np.sqrt(3), atol=TOL, rtol=0)


@pytest.mark.parametrize("factor", [1, 3, 5])
def test_duplicate_shapes_next_to_a_similar_but_distinct_shape(factor):
    q = np.eye(4)
    shapes = {"a": q, "b": factor * q, "c": q + np.diag([0, 0, 0, 2.0**-12])}
    for order in permutations(shapes):
        d = variance_design(
            np.ones((4, 1)), np.arange(4) * u.mm, {key: shapes[key] for key in order}
        )
        assert d.rank == 2
        assert d.estimable({"c": 1})
        assert d.estimable({"a": 1, "b": factor})
        assert set(d.unresolved) == {"a", "b"}


@pytest.mark.parametrize("power", [20, 46, 60])
@pytest.mark.parametrize("level", [0, 1])
def test_ambiguity_survives_a_rotation_of_unequal_variances(power, level):
    # Differences from the third observation retain the two separate
    # diagonal entries, even if adding the smaller to the larger rounds it away.
    a = np.diag([2.0**power, 0, 0])
    b = np.diag([0, 1, 0])
    q = {"a": a, "b": b, "c": a + b}
    x = np.full((3, 1), level)
    for order in permutations(q):
        for rows in permutations(range(3)):
            shapes = {key: q[key][np.ix_(rows, rows)] for key in order}
            d = variance_design(x, np.zeros(3) * u.mm, shapes)
            assert d.rank == 2 and d.unresolved == order
            assert d.estimable({"a": 1, "c": 1})
            assert d.estimable({"b": 1, "c": 1})


def test_unrelated_large_group_preserves_a_small_height_difference():
    x = np.array([[1, 0], [1, 0], [1, 1], [1, 1]])
    y = [2.0**60, 2.0**60, 0, 0.1] * u.mm
    d = variance_design(x, y, {"reading": np.diag(x[:, 1])})
    difference = [0, 0, -1, 1] @ d.contrasts.T
    assert_allclose(difference @ d.projected_observations, 0.1, atol=0.1 * TOL, rtol=0)


def test_correlated_directions_retain_their_common_support():
    v = np.array([1, -1, 1, -1])
    w = np.array([1, -1, -1, 1])
    projector = (np.outer(v, v) + np.outer(w, w)) / 4
    # Both responses have a large part along v. Their difference determines
    # w. Allow for the 1024-fold amplification of rounding in recovering w.
    x = np.ones((4, 1))
    for order in permutations(range(4)):
        rows = list(order)
        a = v[rows]
        b = a + w[rows] / 1024
        q = {"a": np.outer(a, a), "b": np.outer(b, b)}
        for y in [v, w]:
            d = variance_design(x, y[rows] * u.mm, q)
            assert d.rank == 2
            assert d.contrasts.shape == (2, 4)
            assert_allclose(
                d.contrasts.T @ d.contrasts,
                projector[np.ix_(rows, rows)],
                rtol=0,
                atol=1024 * TOL,
            )
        with pytest.raises(ValueError, match="deterministic"):
            variance_design(x, (v * w)[rows] * u.mm, q)


def test_known_mean_uses_all_observations():
    q = {"read": np.eye(2), "setup": np.diag([2, 1])}
    y = [0.5, 2] * u.uGal
    for design in [np.empty((2, 0)), np.zeros((2, 1))]:
        d = variance_design(design, y, q)
        assert (d.functional_rank, d.rank) == (0, 2)
        k = d.contrasts
        assert_allclose(k.T @ k, np.eye(2), atol=TOL, rtol=0)
        assert_allclose(
            k.T @ d.projected_observations, y.magnitude, atol=2 * TOL, rtol=0
        )
        assert_allclose(k.T @ d.projected @ k, list(q.values()), atol=2 * TOL, rtol=0)


def test_mean_with_two_levels_and_a_trend():
    # The stochastic contribution acts only in the first row. The
    # final three readings must be collinear, regardless of the level
    # of the first two. A 1 mm departure is not a rounding residual.
    group = np.array([0, 0, 1, 1, 1])
    t = np.array([0, 0, 0, 1, 2])
    a = np.diag([1, 0, 0, 0, 0])
    valid = np.array([2, 2, 0, 0.1, 0.2])
    invalid = np.array([2**54, 2**54, 0, 0, 1])
    for left in (1 - group, np.ones(5)):
        x = np.column_stack((left, group, t))
        for order in permutations(range(5)):
            rows = list(order)
            q = {"a": a[np.ix_(rows, rows)]}
            d = variance_design(x[rows], valid[rows] * u.mm, q)
            assert d.contrasts.shape == (1, 5)
            assert_array_equal(d.projected_observations, 0)
            with pytest.raises(ValueError, match="deterministic"):
                variance_design(x[rows], invalid[rows] * u.mm, q)


def test_nearly_constant_design_is_not_an_intercept():
    x = np.array([[1], [1 + 2.0**-48]])
    q = {"a": np.zeros((2, 2))}
    y = 2.0**48 * x[:, 0]
    assert y[1] - y[0] == 1
    d = variance_design(x, y * u.mm, q)
    assert d.contrasts.shape == (0, 2)
    with pytest.raises(ValueError, match="deterministic"):
        variance_design(x, np.full(2, y[0]) * u.mm, q)


def test_covariance_conversion_must_preserve_nonzero_variance():
    x = np.empty((1, 0))
    y = [0] * u.km
    small = np.array([[1e-300]]) * u.nm**2
    with pytest.raises(FloatingPointError, match="underflow"):
        variance_design(x, y, {"a": small})
    with pytest.raises(FloatingPointError, match="underflow"):
        variance_design(x, y, {"a": np.eye(1)}, fixed=small)


def test_joint_and_separate_covariances_have_the_same_weak_direction():
    p = np.array([1, -1, 1, -1])
    v = np.array([1, -1, -1, 1])
    strong, weak = 2**32 * np.outer(p, p), np.outer(v, v)
    projector = (np.outer(p, p) + weak) / 4
    for q in ({"joint": strong + weak}, {"strong": strong, "weak": weak}):
        d = variance_design(np.ones((4, 1)), v * u.mm, q)
        assert d.contrasts.shape == (2, 4)
        assert_allclose(d.contrasts.T @ d.contrasts, projector, atol=TOL, rtol=0)
        assert_allclose(d.contrasts.T @ d.projected_observations, v, atol=TOL, rtol=0)


def test_logarithmic_units_are_not_additive():
    y = u.Quantity([0.0, 10.0], u.dB)
    x = np.ones((2, 1))
    with pytest.raises(ValueError, match="linear"):
        variance_design(x, y, {"signal": np.eye(2)})
    with pytest.raises(ValueError, match="linear"):
        variance_design(x, [1, 2] * u.mm, {"signal": u.Quantity(np.eye(2), u.dB)})


def test_fixed_covariance_requires_linear_units_for_ratios():
    # A decibel denotes a logarithmic ratio. Its label must not be
    # interpreted as a fixed multiplier on a covariance matrix.
    y = [0.5, 0.75] * u.dimensionless
    x = np.empty((2, 0))
    components = {"signal": np.eye(2)}

    with pytest.raises(ValueError, match="linear"):
        variance_design(x, y, components, fixed=u.Quantity(np.eye(2), u.dB))

    # A percentage remains a linear scale, including on the known part.
    result = variance_design(x, y, components, fixed=np.eye(2) * u.percent)
    assert_array_equal(result.projected_fixed, 0.01 * np.eye(2))


def test_weak_direction_within_one_covariance():
    # The two signed responses and a constant span a three-dimensional
    # subspace. The weak response alone belongs to it, independently of
    # the strength of the other one. A unit change in row one does not.
    a = np.array([3, -4, 4, -4])
    b = np.array([-1, -2, -1, 0])
    x = np.ones((4, 1))
    q = 2**24 * np.outer(a, a) + np.outer(b, b)
    for order in permutations(range(4)):
        rows = list(order)
        shapes = {"noise": q[np.ix_(rows, rows)]}
        d = variance_design(x, b[rows] * u.mm, shapes)
        assert d.contrasts.shape == (2, 4)
        assert_allclose(
            d.contrasts.T @ d.projected_observations, b[rows] + 1, atol=TOL, rtol=0
        )
        with pytest.raises(ValueError, match="deterministic"):
            variance_design(x, (b + np.array([1, 0, 0, 0]))[rows] * u.mm, shapes)


def test_trend_removal_preserves_exact_millimetre_discrepancy():
    t = np.arange(6)
    x = np.column_stack((np.ones_like(t), t, t**2))
    response = np.array([-1, -3, 4, 3, 1, 1])
    data = x @ (np.array([-4, 4, -3]) * 2**48)
    # A 1 mm change in the first observation is representable exactly.
    # Annihilating a fitted trend must preserve this difference.
    modified = data.copy()
    modified[0] += 1
    assert float(modified[0]) - float(data[0]) == 1
    for rows in [list(range(6)), [4, 0, 2, 5, 1, 3]]:
        shapes = {"a": np.outer(response[rows], response[rows])}
        d = variance_design(x[rows], data[rows] * u.mm, shapes)
        assert_array_equal(d.projected_observations, 0)
        with pytest.raises(ValueError, match="deterministic"):
            variance_design(x[rows], modified[rows] * u.mm, shapes)


def test_trend_units_cannot_change_the_observable_sum():
    # In milliseconds the epochs are 0, 1, 2, 3. Their binary64
    # representations in seconds are exactly proportional. Removing a
    # linear trend leaves the two shapes in ratio 1 to 3 in both designs.
    t = np.arange(4)
    v = np.array([1, -1, -1, 1])
    w = np.array([-1, 3, -3, 1])
    a = np.outer(v, v)
    b = 3 * np.outer(v + 50 * t, v + 50 * t)
    for times in [t, t / 1000]:
        x = np.column_stack((np.ones(4), times))
        for order in permutations(range(4)):
            rows = list(order)
            ix = np.ix_(rows, rows)
            q = {"a": a[ix], "b": b[ix]}
            for fixed, count in [(None, 1), (np.eye(4) * u.uGal**2, 2)]:
                d = variance_design(x[rows], v[rows] * u.uGal, q, fixed=fixed)
                assert d.contrasts.shape == (count, 4)
                assert d.rank == 1 and d.unresolved == ("a", "b")
                assert d.estimable({"a": 1, "b": 3})
            with pytest.raises(ValueError, match="deterministic"):
                variance_design(x[rows], w[rows] * u.uGal, q)


def test_a_resolved_diagonal_survives_a_large_shared_variance():
    # One mm² is precisely one spacing above the common term.
    x = np.ones((4, 1))
    q = np.eye(4)
    d = variance_design(x, np.arange(4) * u.mm, {"a": q, "b": 2.0**52 + q})
    assert d.rank == 1 and d.unresolved == ("a", "b")
    assert d.estimable({"a": 1, "b": 1})
    assert_allclose(d.projected[1], np.eye(3), atol=TOL, rtol=0)


def test_common_offset_preserves_a_weak_component_relation():
    # In differences from row 3 the shapes reduce to A, B and A+B.
    # Starting from row 1 instead would bury the entire second term.
    a = np.diag([2.0**60, 0, 0])
    b = np.diag([0, 1, 0])
    c = a + b + 1024
    x = np.ones((3, 1))
    for order in permutations(range(3)):
        ix = np.ix_(order, order)
        d = variance_design(x, np.zeros(3) * u.mm, {"a": a[ix], "b": b[ix], "c": c[ix]})
        assert d.rank == 2 and d.unresolved == ("a", "b", "c")
        assert d.estimable({"a": 1, "c": 1})
        assert d.estimable({"b": 1, "c": 1})


@pytest.mark.parametrize("power", [12, 44])
def test_fitted_trend_preserves_exact_covariance_relations(power):
    # The contrasts (1,-2,1,0) and (0,1,-2,1) have equal squared
    # lengths, and both remove the fitted line. The difference of
    # their variances is b + c, independent of the magnitude of a.
    t = np.arange(4.0)
    x = np.column_stack((np.ones(4), t))
    a = 2.0**power * np.eye(4)
    b = np.diag([1, 0, 0, 0])
    for fitted in [0, np.outer(t, t)]:
        shapes = {"a": a, "b": b, "c": a + b + fitted}
        for rows in permutations(range(4)):
            ix = np.ix_(rows, rows)
            for order in permutations(shapes):
                q = {key: shapes[key][ix] * u.mm**2 for key in order}
                d = variance_design(x[list(rows)], np.ones(4) * u.mm, q)
                assert d.rank == 2 and d.unresolved == order
                assert d.estimable({"a": 1, "c": 1})
                assert d.estimable({"b": 1, "c": 1})
                delta = d.ambiguities[0, [order.index(k) for k in "abc"]]
                assert_allclose(delta / delta[2], [-1, -1, 1], atol=TOL, rtol=0)


def test_common_covariance_cannot_replace_an_exact_ambiguity():
    a = 2.0**44 * (np.eye(3) + 1)
    b = np.diag([0, 1, 0])
    shapes = {"a": a, "b": b, "c": a + b + 1}
    for rows in permutations(range(3)):
        ix = np.ix_(rows, rows)
        for order in permutations(shapes):
            q = {key: shapes[key][ix] * u.mm**2 for key in order}
            d = variance_design(np.ones((3, 1)), np.zeros(3) * u.mm, q)
            assert d.rank == 2 and d.unresolved == order
            assert d.estimable({"b": 1, "c": 1})
            # The ambiguity leaves both difference variances unchanged.
            # Allow four rounding units for scaling the large variance
            # and check the small contribution separately in mm².
            da, db, dc = d.ambiguities[0, [order.index(k) for k in "abc"]]
            first = 2.0**45 * (da + dc)
            second = first + (db + dc)
            assert abs(first) <= 4 * EPS * 2.0**45
            assert abs(second - first) <= TOL


@pytest.mark.parametrize("scale", [1.0, 2.0**-54])
def test_proportional_pair_next_to_a_small_independent_signal(scale):
    # Only a + 9 b and c survive. Exact proportionality of the first
    # two shapes is unaffected by the scale of a third similar one.
    z = np.array([6, 0, 2, 1])
    a = np.outer(z, z) + 8 * np.eye(4)
    c = scale * (a + np.diag([2.0**-22, 0, 0, 0]))
    shapes = {"a": a, "b": 9 * a, "c": c}
    for rows in permutations(range(4)):
        ix = np.ix_(rows, rows)
        for order in permutations(shapes):
            q = {key: shapes[key][ix] * u.uGal**2 for key in order}
            d = variance_design(np.ones((4, 1)), np.array(rows) * u.uGal, q)
            assert d.rank == 2 and set(d.unresolved) == {"a", "b"}
            assert d.estimable({"a": 1, "b": 9})
            assert d.estimable({"c": 1})
            assert d.ambiguities[0, order.index("c")] == 0


def test_proportional_diagonals_do_not_leak_into_the_third_component():
    a = np.diag([1, 2, 3])
    c = a + np.diag([0, 0, 2.0**-39])
    shapes = {"a": a, "b": 3 * a, "c": c}
    for order in permutations(shapes):
        q = {key: shapes[key] for key in order}
        d = variance_design(np.ones((3, 1)), np.zeros(3) * u.s, q)
        assert d.rank == 2 and set(d.unresolved) == {"a", "b"}
        assert d.estimable({"a": 1, "b": 3})


def test_implicit_level_with_a_fractional_trend():
    # All three designs span exactly the same two columns in binary64.
    # In the third design the difference between the columns is a level.
    t = np.array([0.6, 0.7, 0.8, 0.9])
    level = np.ones(4)
    one_row = np.diag([1, 0, 0, 0])
    designs = [
        np.column_stack((level, t)),
        np.column_stack((1 - t, t)),
        np.column_stack((t - 0.5, t - 0.75)),
    ]
    assert_array_equal(designs[1].sum(axis=1), level)
    assert_array_equal(designs[2] @ [4, -4], level)
    shapes = {"a": np.eye(4), "b": np.eye(4) + 2.0**20}

    for design in designs:
        for order in permutations(range(4)):
            rows = list(order)
            x = design[rows]
            for labels in permutations(shapes):
                q = {key: shapes[key] for key in labels}
                d = variance_design(x, level * u.mm, q)
                assert (d.functional_rank, d.rank) == (2, 1)
                assert d.unresolved == labels
                assert d.estimable({"a": 1, "b": 1})
                assert_allclose(d.projected, [np.eye(2)] * 2, atol=TOL, rtol=0)

            # The first measurement alone varies. The other three must
            # lie exactly on a straight line, including a constant one.
            q = {"a": one_row[np.ix_(rows, rows)]}
            for y in (level, t):
                d = variance_design(x, y[rows] * u.mm, q)
                assert d.contrasts.shape == (1, 4)
                assert_array_equal(d.projected_observations, 0)
            with pytest.raises(ValueError, match="deterministic"):
                variance_design(x, np.array([1, 1, 1, 2])[rows] * u.mm, q)


def test_exact_fitted_observations_without_a_level():
    t = np.array([0.6, 0.7, 0.8, 0.9])
    x = np.column_stack((t, t**2))
    q = {"zero": np.zeros((4, 4))}
    for y in x.T:
        d = variance_design(x, y * u.mm, q)
        assert d.contrasts.shape == (0, 4)
    with pytest.raises(ValueError, match="deterministic"):
        variance_design(x, np.ones(4) * u.mm, q)
