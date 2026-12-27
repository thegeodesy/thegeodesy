# thegeodesy

Basic algorithms for geodesy and related fields.

## Development

Using [uv](https://docs.astral.sh/uv/):

```sh
uv sync --extra dev
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).

## Physical units

Use the shared Pint registry for physical inputs. Convert to the units
required by a numerical model before evaluating it. A vertical gradient
of downward gravity with respect to upward height can be expressed in
either microgals per metre or eotvos.

```python
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

gradient = -308 * u.uGal / u.m
gradient_eotvos = magnitude_in(gradient, u.E)
```

One E is 10⁻⁹ s⁻². One geopotential unit (`gpu`) is 10 m²/s².
The registry also defines parts per billion (`ppb`) and `rev` for a
complete turn. Unit names are case-sensitive. Use `mGal` for milligal.
Pass explicit angles such as `45 * u.deg` to angular models.

## Measurement uncertainty

Use one measurement object for every occurrence of the same physical
source. In this example the offset contributes to the mean. It cancels
from the difference, whose standard uncertainty is 0.5 mm.

```python
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState

zero = Quantity(0 * u.mm, uncertainty=0.5, name="common zero")
readings = Quantity([10, 11] * u.mm, uncertainty=[0.3, 0.4]) + zero
first, second = (QuantityState.capture(readings[i]) for i in range(2))
change = second.restore() - first.restore()
print(change.nominal, change.uncertainty.std)
```

This is first-order propagation at the supplied estimates. Ordinary
numbers and Pint quantities used in arithmetic are exact. Constructing
a measurement without an uncertainty declares that information missing.
Pass zero explicitly for an exact measurement. Use temperature differences
for standard uncertainties on offset temperature scales.

Each scalar budget provides `contributions()`. Install
`thegeodesy[tables]` for its optional pandas `table()` method.
`QuantityState` preserves source identities, signed responses and the
original basis of a unit conversion. Archive formats belong to the
application that persists these records.

## Verification and releases

Run `uv sync --extra dev` followed by
`uv run pytest --doctest-modules src tests` for examples and scientific
checks, including comparisons with GTC 1.5.2. The clean distribution jobs
exercise the base installation without pandas or GTC.

Publishing a GitHub release with a version tag such as `v0.0.1` verifies
the commit's ancestry on main, the package metadata and both built
distributions. The PyPI trusted publisher uses the repository
`thegeodesy/thegeodesy`, workflow `release.yml` and environment `pypi`.
Manual workflow runs perform validation only.
