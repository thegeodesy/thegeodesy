import numpy as np
import pytest

from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size


def test_layout():
    assert harmonic_size(2190) == 2_401_336
    c = np.arange(6)
    field = Harmonics(c, [0, 0, -2, 0, 4, 5])
    c[0] = 17
    assert field.degree == 2
    assert field.cosine[0] == 0
    assert not field.sine.flags.writeable
    assert [harmonic_index(n, m) for n in range(3) for m in range(n + 1)] == list(
        range(6)
    )
    np.testing.assert_array_equal(field.arrays()[1], [[0, 0, 0], [0, -2, 0], [0, 4, 5]])


@pytest.mark.parametrize("phase", [False, True])
@pytest.mark.parametrize(
    "norm, divisor",
    [
        ("4pi", 1.0),
        ("schmidt", np.sqrt([1, 3, 5])[:, None]),
        ("orthonormal", np.sqrt(4 * np.pi)),
    ],
)
def test_basis_conversion(norm, divisor, phase):
    values = np.array(
        [[[2, 0, 0], [0, 3, 0], [4, -1, 6]], [[0, 0, 0], [0, -7, 0], [0, 2, -1]]]
    )
    expected = values / divisor
    if phase:
        expected[:, :, 1] *= -1
    field = Harmonics.from_arrays(values, normalisation=norm, csphase=phase)
    np.testing.assert_allclose(field.arrays(), expected, rtol=4e-16)
    np.testing.assert_allclose(
        field.arrays(normalisation=norm, csphase=phase), values, rtol=4e-16
    )


@pytest.mark.parametrize("bad", [-1, 1.0, False, np.bool_(True)])
def test_indices(bad):
    with pytest.raises((ValueError, TypeError)):
        harmonic_size(bad)
    with pytest.raises((ValueError, TypeError)):
        harmonic_index(2, bad)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        harmonic_index(1, 2)
    for c, s in [
        ([], []),
        ([0, 1], [0, 0]),
        ([1], [1]),
        ([np.inf], [0]),
        ([1], [0, 0, 0]),
    ]:
        with pytest.raises(ValueError):
            Harmonics(c, s)
    with pytest.raises(TypeError):
        Harmonics([1j], [0])
    for values in [np.ones((2, 2, 2)), np.zeros((2, 2, 3)), np.zeros((2, 0, 0))]:
        with pytest.raises(ValueError):
            Harmonics.from_arrays(values)
    with pytest.raises(ValueError):
        Harmonics.from_arrays(np.zeros((2, 1, 1)), normalisation="unknown")
    with pytest.raises(TypeError):
        Harmonics.from_arrays(np.zeros((2, 1, 1)), csphase=-1)


def test_nested_tables_keep_units_and_masks_visible():
    from thegeodesy import u

    zero = np.zeros((1, 1))
    for invalid in [np.ma.array([[3.0]], mask=True), np.ones((1, 1)) * u.m]:
        with pytest.raises(TypeError):
            Harmonics.from_arrays([invalid, zero])
    with pytest.raises(ValueError):
        Harmonics.from_arrays(
            [zero, [[np.nextafter(0.0, 1.0)]]], normalisation="orthonormal"
        )
