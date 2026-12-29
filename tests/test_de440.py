"""Check the published DE440 values and their individual sources."""

from math import ulp

import pytest

from thegeodesy import u
from thegeodesy.conventions import constants, de440

# Park et al. (2021), Table 2, https://doi.org/10.3847/1538-3881/abd414.
# Shift the published decimal point nine places to obtain exact SI integers
# independently of Pint and the binary floating-point values in the module.
_TABLE = {
    "GM_sun": (132712440041.279419, 132_712_440_041_279_419_000),
    "GM_mercury": (22031.868551, 22_031_868_551_000),
    "GM_venus": (324858.592000, 324_858_592_000_000),
    "GM_earth": (398600.435507, 398_600_435_507_000),
    "GM_mars_system": (42828.375816, 42_828_375_816_000),
    "GM_jupiter_system": (126712764.100000, 126_712_764_100_000_000),
    "GM_saturn_system": (37940584.841800, 37_940_584_841_800_000),
    "GM_uranus_system": (5794556.400000, 5_794_556_400_000_000),
    "GM_neptune_system": (6836527.100580, 6_836_527_100_580_000),
    "GM_pluto_system": (975.500000, 975_500_000_000),
    "GM_moon": (4902.800118, 4_902_800_118_000),
    "GM_ceres": (62.62890, 62_628_900_000),
    "GM_vesta": (17.288245, 17_288_245_000),
}


@pytest.mark.parametrize("name", _TABLE)
def test_published_values(name):
    native, si = _TABLE[name]
    definition = de440.info(name)
    nominal = getattr(de440, name)

    assert isinstance(nominal, u.Quantity)
    assert nominal.units == definition.unit == u.km**3 / u.s**2
    assert nominal.magnitude == definition.value == native
    # Allow one last-place step for rounding to binary64 then scaling by 10⁹.
    assert abs(float(nominal.m_as(u.m**3 / u.s**2)) - float(si)) <= ulp(si)

    nominal.magnitude[...] = 0
    assert getattr(de440, name).magnitude == native


@pytest.mark.parametrize("name", _TABLE)
def test_physical_definition(name):
    definition = de440.info(name)
    body = name.removeprefix("GM_").replace("_", " ")

    assert definition.description.lower().endswith(body)
    assert definition.edition == "DE440 and DE441"
    assert definition.scale == "TDB"
    assert definition.tide_system is None
    assert definition.standard_uncertainty is None
    assert "Table 2" in definition.source
    assert "10.3847/1538-3881/abd414" in definition.source

    if name in {"GM_sun", "GM_earth", "GM_moon"}:
        assert definition.status == "estimated"
        assert "Estimated from DE440" in definition.source
    else:
        assert definition.status == "adopted"


@pytest.mark.parametrize(
    ("name", "origins"),
    [
        ("GM_mercury", ["Konopliv et al. (2020)"]),
        ("GM_venus", ["Konopliv et al. (1999)"]),
        ("GM_mars_system", ["Konopliv et al. (2016)"]),
        ("GM_jupiter_system", ["SSD JPL 2020"]),
        ("GM_saturn_system", ["SSD JPL 2020"]),
        ("GM_uranus_system", ["Jacobson (2014)"]),
        ("GM_neptune_system", ["Jacobson (2009)"]),
        ("GM_pluto_system", ["Brozović et al. (2015)"]),
        (
            "GM_ceres",
            [
                "Park et al. (2016)",
                "Konopliv et al. (2018)",
                "Park et al. (2019)",
                "Park et al. (2020a)",
            ],
        ),
        ("GM_vesta", ["Konopliv et al. (2014)", "Park et al. (2014)"]),
    ],
)
def test_adopted_sources(name, origins):
    source = de440.info(name).source
    for origin in origins:
        assert origin in source


def test_exports_are_separate_from_defaults():
    assert set(de440.__all__) == {"info", *_TABLE}
    assert set(_TABLE).issubset(dir(de440))
    assert set(_TABLE).isdisjoint(dir(constants))


@pytest.mark.parametrize("name", ["GM_mars", "GM_jupiter", "gm_earth", "G"])
def test_unknown_parameter(name):
    with pytest.raises(KeyError):
        de440.info(name)
    with pytest.raises(AttributeError):
        getattr(de440, name)
