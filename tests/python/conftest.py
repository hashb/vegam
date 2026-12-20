"""Refuse to test a stale build of the C++ core.

An editable install (``uv pip install -e .``) imports the extension that was
built at install time: after a change to the C++ sources, the Python tests
would silently test the previous code. Rebuild it with
``uv pip install -e . --no-build-isolation`` (or install with
``-Ceditable.rebuild=true`` to rebuild on import), or set
``VEGAM_ALLOW_STALE_EXTENSION=1`` to test it anyway.
"""

import os
import pathlib
import re

import pytest

import vegam._vegam as _core

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SOURCES = ("src", "include", "bindings")


def _newest_source():
    newest = None
    for directory in _SOURCES:
        for path in (_ROOT / directory).rglob("*"):
            if path.suffix in (".cpp", ".hpp") and (newest is None or path.stat().st_mtime > newest.stat().st_mtime):
                newest = path
    return newest


def _extension_timestamp(extension: pathlib.Path) -> float:
    """Return when ``extension`` was built or installed.

    uv deduplicates identical wheel files in its cache and preserves their
    original mtime when installing them into site-packages, so a fresh install
    whose compiled binary matches a cached build can carry an older mtime on
    the extension than a newly checked-out source tree. ``RECORD`` in the
    sibling ``pyvegam-*.dist-info`` directory is written on every install, so
    taking the newer of the two catches stale builds without false positives
    under uv.
    """
    mtime = extension.stat().st_mtime
    for record in extension.parent.parent.glob("pyvegam-*.dist-info/RECORD"):
        mtime = max(mtime, record.stat().st_mtime)
    return mtime


def pytest_configure(config):
    if os.environ.get("VEGAM_ALLOW_STALE_EXTENSION"):
        return
    extension = pathlib.Path(_core.__file__)
    newest = _newest_source() if (_ROOT / "src").is_dir() else None
    if newest is not None and newest.stat().st_mtime > _extension_timestamp(extension) + 1:
        raise pytest.UsageError(
            f"The vegam extension {extension} is older than {newest.relative_to(_ROOT)}: rebuild it with "
            "`uv pip install -e . --no-build-isolation` (or set "
            "VEGAM_ALLOW_STALE_EXTENSION=1 to test it anyway)."
        )


@pytest.fixture
def expect_invalid_input():
    """Check that a solver reports invalid input as ERR_INVALID_INPUT, with a message
    matching ``match``, instead of raising."""

    def check(solver, match=None):
        assert solver.compute_trajectory() is None
        data = solver.problem_data
        assert data.status == _core.ReturnCode.ERR_INVALID_INPUT, data.message
        if match is not None:
            assert re.search(match, data.message), data.message
        return data

    return check
