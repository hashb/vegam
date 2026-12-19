"""MuJoCo scenes for the vegam documentation examples."""

import os
import sys

# Render headless on Linux. MuJoCo reads this when it is first imported.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
