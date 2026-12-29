"""Test one built distribution outside the checkout in clean environments."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]


def install(directory, *requirements):
    """Resolve requirements independently for this interpreter and check the result."""
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(directory)], check=True
    )
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), "--upgrade", *requirements],
        check=True,
    )
    subprocess.run(["uv", "pip", "check", "--python", str(python)], check=True)
    return python


def run_tests(python, work, *paths):
    """Run installed tests without the checkout, user site or coverage defaults."""
    subprocess.run(
        [
            str(python),
            "-I",
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            "--import-mode=importlib",
            *paths,
        ],
        cwd=work,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", choices=["wheel", "sdist"])
    args = parser.parse_args()
    pattern = "*.whl" if args.distribution == "wheel" else "*.tar.gz"
    artifacts = list((ROOT / "dist").glob(pattern))
    if len(artifacts) != 1:
        raise ValueError("Expected exactly one selected distribution in dist/")
    artifact = artifacts[0]
    os.environ.pop("PYTHONPATH", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="installed-") as directory:
        work = Path(directory)

        # The architecture tests inspect the source tree by absolute path.
        # Run them from the temporary directory with the package installed.
        python = install(work / "base", str(artifact), "pytest")
        script = str(SCRIPTS / "check_install.py")
        subprocess.run([str(python), "-I", script], cwd=work, check=True)
        run_tests(python, work, str(ROOT / "tests"))

        for extra in ("fetch", "tables", "fetch,tables"):
            python = install(work / extra, f"{artifact}[{extra}]")
            flags = [f"--{name}" for name in extra.split(",")]
            subprocess.run([str(python), "-I", script, *flags], cwd=work, check=True)


if __name__ == "__main__":
    main()
