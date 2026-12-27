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
