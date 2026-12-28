"""Check a clean distribution with and without optional adapters."""

import sys
from hashlib import sha256
from importlib.metadata import distributions, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import thegeodesy
from thegeodesy import u
from thegeodesy.analysis import ObservationOperator, ObservationRow
from thegeodesy.data import DatasetFile, ObservationVector
from thegeodesy.data.records import load_record, save_record
from thegeodesy.data.spatial import LocatedObservations
from thegeodesy.data.stations import StationTable, export_stations, restore_stations
from thegeodesy.earth import permanent_tide
from thegeodesy.fields import FieldSites, local_components
from thegeodesy.geometry import (
    Ellipsoid,
    GeodesicPath,
    LocalFrame,
    Position,
    Site,
    auxiliary_latitudes,
    meridian_arc,
    parallel_arc,
    spherical_distance,
)
from thegeodesy.gravity import (
    GRS80,
    harmonic_observables,
    normal_gravity,
    prism_field,
    sample_harmonics,
    vertical_gradient,
)
from thegeodesy.metrology import Quantity, QuantityState, SourceRegistry
from thegeodesy.numerics import Harmonics, analysis, gauss_legendre_grid, grid_synthesis
from thegeodesy.referencing import Epoch, Interval, epoch_record, restore_epoch
from thegeodesy.referencing.heights import Height, VerticalReference
from thegeodesy.referencing.operations import transform
from thegeodesy.referencing.stations import LocalTie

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
        "ducc0",
        "numba",
    }
)
assert ("pandas" in installed) == ("--tables" in sys.argv)

# Exercise both numerical and physical entry points without an accelerator.
grid = gauss_legendre_grid(1, origin=0.2)
series = Harmonics([1, 0, 0], [0, 0, 1 / np.sqrt(3)])
values = grid_synthesis(series, grid.latitude, grid.longitude)
restored_field = analysis(values, 1, grid.latitude, grid.longitude)
np.testing.assert_allclose(restored_field.cosine, series.cosine, atol=5e-16, rtol=0)
np.testing.assert_allclose(restored_field.sine, series.sine, atol=5e-16, rtol=0)
control = harmonic_observables(
    series,
    [0, 0, 6400] * u.km,
    gm=4.096e14 * u.m**3 / u.s**2,
    reference_radius=6400 * u.km,
)
np.testing.assert_allclose(control.y.nominal.m_as(u.m / u.s**2), [10.0], rtol=2e-15)

utc = Epoch.from_iso("2016-12-31T23:59:60", scale="utc", precision=3)
sphere = Ellipsoid("sphere", "Earth", 6400 * u.km, 0)
points = FieldSites(
    {
        k: Site(k, Position(xyz * u.km, sphere, "F", utc))
        for k, xyz in (("north", [0, 0, 6400]), ("east", [0, 6400, 0]))
    }
)
sample = sample_harmonics(
    series,
    points,
    body="Earth",
    gm=4.096e14 * u.m**3 / u.s**2,
    reference_radius=6400 * u.km,
)
np.testing.assert_allclose(
    sample.field.gradient.components[1].values.nominal.magnitude, [10, -30], rtol=2e-15
)
# The Y axis points east at the north pole on
# meridian zero and up at the equatorial station on meridian 90°.
east, north, up = local_components(
    sample.field.gradient, pole_longitudes={"north": 0 * u.deg}
)
np.testing.assert_allclose(east.values.nominal.magnitude[0], 10, rtol=2e-15)
np.testing.assert_allclose(up.values.nominal.magnitude[1], -30, rtol=2e-15)

# A quarter circumference in two legs with a turn at the antimeridian.
route = GeodesicPath([0, 0, 60] * u.deg, [150, 180, 180] * u.deg, ellipsoid=sphere)
np.testing.assert_allclose(route.length.m_as(u.km), 3200 * np.pi, rtol=1e-15)
mid = route.sample(route.length / 2)
np.testing.assert_allclose(mid.latitude.m_as(u.deg), 15, atol=1e-13, rtol=0)
angle = spherical_distance(0 * u.deg, 180 * u.deg, mid.latitude, mid.longitude)
np.testing.assert_allclose(angle.m_as(u.deg), 15, atol=1e-13, rtol=0)
for arc in (meridian_arc, parallel_arc):
    length = arc(0 * u.deg, 90 * u.deg, ellipsoid=sphere)
    np.testing.assert_allclose(length.m_as(u.km), 3200 * np.pi, rtol=1e-15)

# A 3-4-5 meridian ellipse has focal length 3. The reduced
# latitude of a surface point is its confocal latitude.
oblate = Ellipsoid("ellipse", "test", 5 * u.km, 0.2)
np.testing.assert_allclose(oblate.linear_eccentricity.m_as(u.km), 3, rtol=1e-15)
beta = auxiliary_latitudes(45 * u.deg, ellipsoid=oblate).reduced
p = Position.from_confocal(
    beta, 0 * u.deg, 4 * u.km, ellipsoid=oblate, frame="F", epoch=utc
)
np.testing.assert_allclose(
    p.geodetic.latitude.nominal.m_as(u.deg), 45, atol=1e-13, rtol=0
)
np.testing.assert_allclose(p.confocal.axis.nominal.m_as(u.km), 4, rtol=1e-15)
np.testing.assert_allclose(
    LocalFrame(p).matrix[2], np.array([1, 0, 1]) / np.sqrt(2), rtol=2e-15
)

tide = permanent_tide(points)
op = ObservationOperator(
    points.ids, {"change": ObservationRow("difference", points.ids, (-1, 1))}
)
assert op.apply(tide.samples.rows).values.nominal.magnitude[0] > 0
prism = prism_field(
    [-1, 1, -1, 1, -1, 1] * u.m, [1, 1, 3] * u.m, density=2.67 * u.g / u.cm**3
)
assert (
    prism.acceleration.magnitude[2] < 0 and np.isfinite(prism.hessian.magnitude).all()
)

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

# Replay a moved record containing two independently saved observations.
assert ("pooch" in installed) == ("--fetch" in sys.argv)
assert "pooch" not in sys.modules
with TemporaryDirectory() as folder:
    base = Path(folder)
    old = base / "input"
    old.mkdir()
    surface = Ellipsoid("sphere", "test", 6371 * u.km, 0)
    mark = Site("A", Position([6371, 0, 0] * u.km, surface, "test", utc))
    for index, value in enumerate((a.restore(), b.restore())):
        obs = ObservationVector([str(index)], Quantity.stack([value]))
        save_record(old / str(index), LocatedObservations(obs, {str(index): mark}))
    assert "pooch" not in sys.modules
    moved = old.rename(base / "moved")
    sources = SourceRegistry()
    right, left = (load_record(moved / name, sources=sources) for name in ("1", "0"))
    difference = right.observations.values - left.observations.values
    np.testing.assert_allclose(difference.nominal.m_as(u.mm), [1], rtol=0, atol=0)
    np.testing.assert_allclose(difference.uncertainty.std.m_as(u.mm), [0.5], rtol=1e-15)
    assert right.support["1"].position.epoch == utc

    data = b"synthetic"
    entry = DatasetFile(
        "a", "1", "a.dat", len(data), sha256(data).hexdigest(), "https://example.org/a"
    )
    if "--fetch" in sys.argv:

        def transfer(url, output, pooch):
            Path(output).write_bytes(data)

        entry.fetch(moved, downloader=transfer)
    else:
        (moved / entry.filename).write_bytes(data)
    assert entry.verify(moved).read_bytes() == data


# Offline projection, dated mark exchange and gravity from an installed package.
longitude, latitude = -105 * u.deg, 38 * u.deg
projected = transform(longitude, latitude, source=4326, target=32613, epoch=utc)
np.testing.assert_allclose(projected.x.nominal.m_as(u.m), 500000, rtol=0, atol=1e-8)
height = Height(
    Quantity(6 * u.km, uncertainty=1 * u.cm),
    VerticalReference("ellipsoidal", "survey", "tide-free"),
)
point = Position.from_geodetic(
    latitude,
    longitude,
    height.values,
    ellipsoid=GRS80.surface,
    frame="survey",
    epoch=utc,
)
site = Site("001", point)
tie = LocalTie("001", "002", [0, 0, 1] * u.m, GRS80.surface, "survey", utc, "test")
text, companion = export_stations(
    StationTable([site, tie.apply(site)], {site.id: height}, [tie])
)
table = restore_stations(text, companion)
assert table.ties[0].end == "002"
value = normal_gravity(latitude, ellipsoidal_height=table.heights["001"].values)
np.testing.assert_allclose(
    value.nominal.m_as(u.m / u.s**2), 9.781438915074778, rtol=0, atol=2e-14
)
np.testing.assert_allclose(
    value.uncertainty.std.m_as(u.uGal), 3.077438940954759, rtol=4e-15
)
np.testing.assert_allclose(
    vertical_gradient(latitude, ellipsoidal_height=6 * u.km).m_as(u.s**-2),
    -3.077438940954759e-6,
    rtol=4e-15,
)
