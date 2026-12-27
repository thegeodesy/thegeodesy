"""Exercise a base installation with no reference or table dependencies."""

from importlib.metadata import distributions, version
from pathlib import Path

import numpy as np

import thegeodesy
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState

root = Path(__file__).resolve().parents[2]
assert not Path(thegeodesy.__file__).is_relative_to(root / "src")
assert thegeodesy.__version__ == version("thegeodesy")
installed = {d.name.lower() for d in distributions()}
assert not installed.intersection({"pandas", "gtc", "astropy", "pyshtools", "gmeterpy"})

zero = Quantity(0 * u.mm, uncertainty=0.5)
a = QuantityState.capture(Quantity(10 * u.mm, uncertainty=0.3) + zero)
b = QuantityState.capture(Quantity(11 * u.mm, uncertainty=0.4) + zero)
change = b.restore() - a.restore()
np.testing.assert_allclose(
    [change.nominal.m_as(u.mm), change.uncertainty.std.m_as(u.mm)],
    [1, 0.5],
    rtol=1e-15,
)
