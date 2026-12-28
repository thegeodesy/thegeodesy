import subprocess
import sys
from pathlib import Path

TOP_LEVEL_PACKAGES = {
    "numerics",
    "geometry",
    "fields",
    "physics",
    "gravity",
    "celestial",
    "earth",
    "referencing",
    "metrology",
    "analysis",
    "conventions",
    "data",
}

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "thegeodesy"


def test_top_level_structure():
    entries = {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if not path.name.startswith("_") and (path.is_dir() or path.suffix == ".py")
    }

    # Packages may be introduced gradually, but additions to the
    # top-level structure require an architectural decision.
    unexpected = entries - TOP_LEVEL_PACKAGES

    assert not unexpected, f"Unexpected top-level entries: {unexpected}"


def test_top_level_packages_have_init():
    missing = {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if path.is_dir()
        and not path.name.startswith("_")
        and not (path / "__init__.py").is_file()
    }

    assert not missing, f"Top-level packages without __init__.py: {missing}"


def test_fields_import_without_physical_models_or_applications():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import thegeodesy.fields
for name in ("thegeodesy.gravity", "thegeodesy.earth", "pygeoid", "gmeterpy"):
    assert name not in sys.modules, name
""",
        ],
        check=True,
    )


def test_earth_import_has_no_consumer_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import thegeodesy.earth
assert not {"pygeoid","gmeterpy"}.intersection(sys.modules)
""",
        ],
        check=True,
    )
