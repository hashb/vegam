"""The example programs that need only vegam and NumPy run to completion."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = [
    "one_joint",
    "waypoints",
    "zuegig",
    "controller_ticks",
    "stop_or_blend",
    "diagnostics",
    "port_from_toppra",
]


@pytest.mark.skipif(not (ROOT / "examples").is_dir(), reason="no examples directory")
@pytest.mark.parametrize("name", EXAMPLES)
def test_example_runs(name):
    run = subprocess.run(
        [sys.executable, "-m", f"examples.{name}"], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip()
