"""The Python API reference (docs/api/python.rst) is in sync with the code.

The docs build runs the same checks, and the C++ ones (docs/_ext/api_sync.py).
"""

import importlib.util
from pathlib import Path

import pytest

API_SYNC = Path(__file__).resolve().parents[2] / "docs" / "_ext" / "api_sync.py"


@pytest.mark.skipif(not API_SYNC.exists(), reason="the docs are not in this source tree")
def test_python_api_reference_in_sync():
    spec = importlib.util.spec_from_file_location("api_sync", API_SYNC)
    assert spec is not None and spec.loader is not None
    api_sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api_sync)
    assert api_sync.check_python() == []


def test_toppra_compat_keeps_ss_waypoints():
    import numpy as np

    import vegam
    import vegam.compat.toppra as ta

    waypoints = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]])
    path = ta.SplineInterpolator([0.0, 0.4, 1.0], waypoints)
    np.testing.assert_allclose(path.ss_waypoints, [0.0, 0.4, 1.0])
    native = vegam.SplineInterpolator(waypoints, path_positions=[0.0, 0.4, 1.0])
    np.testing.assert_allclose(native.waypoint_positions, [0.0, 0.4, 1.0])
    assert not hasattr(native, "ss_waypoints")
