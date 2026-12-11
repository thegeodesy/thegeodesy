from importlib.metadata import version

import thegeodesy


def test_version_is_defined():
    assert isinstance(thegeodesy.__version__, str)
    assert thegeodesy.__version__


def test_version_matches_installed_metadata():
    assert thegeodesy.__version__ == version("thegeodesy")
