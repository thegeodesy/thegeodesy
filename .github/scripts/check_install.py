"""Check a clean distribution with and without the optional table adapter."""

import sys
from importlib.metadata import distributions, version
from pathlib import Path

import numpy as np

import thegeodesy
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState
from thegeodesy.referencing import Epoch, Interval, epoch_record, restore_epoch

root = Path(__file__).resolve().parents[2]
assert not Path(thegeodesy.__file__).is_relative_to(root / "src")
assert thegeodesy.__version__ == version("thegeodesy")
installed = {d.name.lower() for d in distributions()}
assert not installed.intersection(
    {
        "gtc",
        "astropy",
        "pyshtools",
        "gmeterpy",
        "pygeoid",
        "boule",
        "harmonica",
        "choclo",
        "shtns",
    }
)
assert ("pandas" in installed) == ("--tables" in sys.argv)

utc = Epoch.from_iso("2016-12-31T23:59:60", scale="utc", precision=3)
restored = restore_epoch(epoch_record(utc.to_scale("tt")))
assert restored.isoformat() == "2017-01-01T00:01:08.184"
assert (
    restored.to_scale("utc") + Interval(10**9)
).isoformat() == "2017-01-01T00:00:00.000"

zero = Quantity(0 * u.mm, uncertainty=0.5)
a = QuantityState.capture(Quantity(10 * u.mm, uncertainty=0.3) + zero)
b = QuantityState.capture(Quantity(11 * u.mm, uncertainty=0.4) + zero)
change = b.restore() - a.restore()
np.testing.assert_allclose(
    [change.nominal.m_as(u.mm), change.uncertainty.std.m_as(u.mm)],
    [1, 0.5],
    rtol=1e-15,
)

if "--tables" in sys.argv:
    assert zero.uncertainty.table().shape[0] == 1
