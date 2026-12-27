"""Synthetic IERS records at the 1999/2000 year boundary."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.data import read_iers_a, read_iers_b


def c04(day):
    return f"2000   1{day:4}   0{51543 + day:10.2f}{-0.1:12.6f}{0.3:12.6f}{0.4:12.7f}"


def bulletin(day, pole="I", rotation="P"):
    stamp = "991231" if day == 0 else f"00 1{day:2}"
    return (
        f"{stamp} {51543 + day:8.2f} {pole} {-0.25:9.6f}{0.001:9.6f} "
        f"{0.75:9.6f}{0.002:9.6f}  {rotation}{-0.1:10.7f}"
    )


def test_read_final(tmp_path):
    path = tmp_path / "c04"
    path.write_bytes(("# edition\r\n" + "\r\n".join(map(c04, (1, 2, 3)))).encode())
    digest = sha256(path.read_bytes()).hexdigest()

    table = read_iers_b(path, version="daily", expected_sha256=digest)

    assert (table.source_sha256, table.data_version) == (digest, "daily")
    np.testing.assert_array_equal(table.mjd, [51544, 51545, 51546])
    np.testing.assert_array_equal(table.x, -0.1)
    np.testing.assert_array_equal(table.y, 0.3)
    np.testing.assert_array_equal(table.ut1_utc, 0.4)
    np.testing.assert_array_equal(table.pole_flags, "B")
    with pytest.raises(ValueError):
        table.x.setflags(write=True)
    with pytest.raises(ValueError, match="units"):
        replace(table, x=table.x * u.radian)

    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        read_iers_b(path, version="daily", expected_sha256=digest)


def test_bulletin_a(tmp_path):
    path = tmp_path / "finals"
    rows = [
        bulletin(0, rotation="I"),
        bulletin(1),
        bulletin(2, "P"),
        bulletin(3)[:15] + " " * 80,
    ]
    path.write_text("\n".join(rows), encoding="ascii")

    table = read_iers_a(path, version="predictions")

    np.testing.assert_array_equal(table.mjd, [51543, 51544, 51545])
    np.testing.assert_array_equal(table.x, -0.25)
    np.testing.assert_array_equal(table.y, 0.75)
    np.testing.assert_array_equal(table.ut1_utc, -0.1)
    np.testing.assert_array_equal(table.pole_flags, ["I", "I", "P"])
    np.testing.assert_array_equal(table.ut1_flags, ["I", "P", "P"])
    for values in (
        np.ma.array(table.x, mask=[False, True, False]),
        [1.0, 2.0],
        [np.nan] * 3,
    ):
        with pytest.raises(ValueError):
            replace(table, x=values)


@pytest.mark.parametrize(
    "rows",
    [
        [c04(1), c04(1)],
        [c04(1), c04(3)],
        [c04(2), c04(1)],
        [c04(1).replace("51544", "51545")],
        [c04(1).replace("   0 ", "  12 ", 1)],
        [c04(1)[:60]],
        [c04(1).replace("-0.100000", "      nan")],
        [""],
    ],
)
def test_reject_bad_final_grid(tmp_path, rows):
    path = tmp_path / "final"
    path.write_text("\n".join(rows), encoding="ascii")

    with pytest.raises(ValueError):
        read_iers_b(path, version="synthetic")


@pytest.mark.parametrize(
    "rows",
    [
        [bulletin(1, "P"), bulletin(2)],
        [bulletin(0), bulletin(1, rotation="I")],
        [bulletin(1, "?")],
        [bulletin(1).replace(" I ", " II")],
        [bulletin(1), bulletin(1)[:15]],
        [bulletin(1).replace("0.750000", "00_1.234")],
        [bulletin(0)[:15], bulletin(1)],
        [bulletin(1)[:-1]],
        [bulletin(1).replace("51544.00", "51544.25")],
        [bulletin(1).replace("-0.250000", " " * 9)],
    ],
)
def test_reject_bad_extension(tmp_path, rows):
    path = tmp_path / "bulletin"
    path.write_text("\n".join(rows), encoding="ascii")

    with pytest.raises(ValueError):
        read_iers_a(path, version="synthetic")
