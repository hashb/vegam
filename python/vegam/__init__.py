"""vegam: time-optimal path parameterization for robots with joint, tool,
torque, and custom constraints up to third order.
"""

import atexit as _atexit
import contextlib as _contextlib
import logging as _logging
import threading as _threading
from collections.abc import Callable, Generator

from . import _vegam
from ._vegam import (
    BlendedWaypointsOptions,
    BoundaryCond,
    GeometricPath,
    JointState,
    LimitEnforcementOptions,
    LogLevel,
    OutputType,
    ParameterizationData,
    Parameterizer,
    PathSmoothingOptions,
    PathState,
    PiecewisePolyPath,
    ReturnCode,
    TOPPRA3Options,
    smooth_path,
)
from . import algorithm, constraint, parameterizer
from .planner import (
    PlanOptions,
    PlanResult,
    ZuegigOptions,
    fast_plan_options,
    plan,
    plan_waypoints,
    strict_plan_options,
)
from .interpolator import BlendedPath, SplineInterpolator, remove_duplicate_waypoints

__version__: str = _vegam.__version__

LogHandler = Callable[[LogLevel, str], None]

_PYTHON_LOG_LEVELS = {
    LogLevel.Debug: _logging.DEBUG,
    LogLevel.Info: _logging.INFO,
    LogLevel.Warning: _logging.WARNING,
}

_logger = _logging.getLogger("vegam")
_logger.addHandler(_logging.NullHandler())

_log_lock = _threading.RLock()
_base_log_handler: tuple[LogHandler | None, LogLevel] = (None, LogLevel.Warning)
_scoped_log_handlers: dict[object, tuple[LogHandler | None, LogLevel]] = {}


def python_log_handler(level: LogLevel, message: str) -> None:
    """Forward a C++ core log message to Python's ``logging.getLogger('vegam')``.

    Note that the C++ threshold is independent of Python's logger level: because this
    handler is installed at ``LogLevel.Warning`` by default, calling
    ``logging.getLogger("vegam").setLevel(logging.DEBUG)`` does not surface C++
    ``Info`` or ``Debug`` messages unless you also call
    ``vegam.set_log_handler(vegam.python_log_handler, vegam.LogLevel.Debug)``.
    """
    _logger.log(_PYTHON_LOG_LEVELS.get(level, _logging.WARNING), "%s", message.rstrip())


def get_log_handler() -> tuple[LogHandler | None, LogLevel]:
    """Return the active ``(handler, level)`` installed for C++ core logs."""
    with _log_lock:
        return next(reversed(_scoped_log_handlers.values()), _base_log_handler)


def set_log_handler(handler: LogHandler | None, level: LogLevel = LogLevel.Warning) -> None:
    """Install ``handler(level, message)`` for C++ core logs >= ``level`` (``None`` disables).

    By default, ``python_log_handler`` is installed at ``LogLevel.Warning``, bridging
    warnings from the C++ core to Python's ``logging.getLogger('vegam')``. To surface
    C++ ``Info`` or ``Debug`` logs through Python logging, call
    ``vegam.set_log_handler(vegam.python_log_handler, vegam.LogLevel.Debug)`` in
    addition to lowering Python's logger level.
    """
    global _base_log_handler
    with _log_lock:
        _vegam._set_log_handler(handler, level)
        if _scoped_log_handlers:
            _scoped_log_handlers[next(reversed(_scoped_log_handlers))] = (handler, level)
        else:
            _base_log_handler = (handler, level)


@_contextlib.contextmanager
def log_handler(handler: LogHandler | None, level: LogLevel = LogLevel.Warning) -> Generator[None, None, None]:
    """Temporarily install a process-wide handler. The most recently entered active scope wins."""
    scope = object()
    with _log_lock:
        _vegam._set_log_handler(handler, level)
        _scoped_log_handlers[scope] = (handler, level)
    try:
        yield
    finally:
        with _log_lock:
            was_active = scope is next(reversed(_scoped_log_handlers))
            del _scoped_log_handlers[scope]
            if was_active:
                _vegam._set_log_handler(*get_log_handler())


set_log_handler(python_log_handler, LogLevel.Warning)

# A Python handler must not outlive the interpreter.
_atexit.register(_vegam._set_log_handler, None)

__all__ = [
    "BlendedPath",
    "BlendedWaypointsOptions",
    "BoundaryCond",
    "GeometricPath",
    "JointState",
    "LimitEnforcementOptions",
    "LogHandler",
    "LogLevel",
    "OutputType",
    "ParameterizationData",
    "Parameterizer",
    "PathSmoothingOptions",
    "PathState",
    "PiecewisePolyPath",
    "PlanOptions",
    "PlanResult",
    "ReturnCode",
    "SplineInterpolator",
    "TOPPRA3Options",
    "ZuegigOptions",
    "algorithm",
    "constraint",
    "fast_plan_options",
    "get_log_handler",
    "log_handler",
    "parameterizer",
    "plan",
    "plan_waypoints",
    "python_log_handler",
    "remove_duplicate_waypoints",
    "set_log_handler",
    "smooth_path",
    "strict_plan_options",
]
