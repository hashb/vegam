^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package vegam
^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.0.3 (2026-12-21)
------------------

* Build ``vegam`` as a shared library (``BUILD_SHARED_LIBS=ON``) by default for
  top-level Unix installs, including ROS 2 Debian packages, while keeping
  static linking for Python wheels, Rust, WebAssembly, Windows, and
  ``add_subdirectory`` consumers.
* Default ``VEGAM_BUILD_EXAMPLES`` to ``OFF`` when ``BUILD_TESTING=OFF`` (such
  as on the ROS build farm).
* Verify offline ROS 2 C++ tests and ``bloom`` Debian package builds in CI
  (``tools/ros2_ci.sh --deb``) and document ROS 2 build farm releases in
  ``CONTRIBUTING.md``.
* Speed up CI and wheel builds by splitting Rust into a parallel matrix job,
  trimming redundant Rust example builds off Linux, and standardizing on
  ``sccache`` (``tools/install_sccache.sh``) in place of ``ccache``.

0.0.2 (2026-12-20)
------------------

* Initial C++17 library (Eigen-only) with Python (``pyvegam``), Rust
  (``vegam``), and WebAssembly (Emscripten) bindings for rest-to-rest
  time-optimal path parameterization via ``TOPPRA`` (second-order) and
  ``TOPPRA3`` (third-order jerk and torque-rate limits).
* Geometric paths: ``PiecewisePolyPath`` (cubic splines, cubic Hermite
  splines, ``BlendedPath`` / ``blendedWaypoints``), custom ``GeometricPath``
  subclasses, ``removeDuplicateWaypoints``, and bounded-deviation path
  smoothing (``smoothPath``).
* Joint constraints (velocity, acceleration, jerk, rigid-body torque, torque
  rate), Cartesian tool
  constraints (per-axis and Euclidean norm velocity, acceleration, jerk),
  path-varying limits, and custom ``LinearConstraint`` subclasses in C++ and
  Python.
* Trajectory parameterizers (``ConstAccel``, ``QuinticSpline``, ``Stationary``),
  controller cycle quantization (``cycle_time``), fixed-duration scaling,
  sampled limit enforcement with adaptive grid refinement, and structured
  ``ParameterizationData`` diagnostics. Planning reports errors as
  ``ReturnCode`` status codes, never as exceptions.
* ``vegam.compat.toppra`` compatibility layer matching toppra 0.6 defaults
  (fixed grid, cubic ``ParametrizeSpline`` output, limit enforcement off),
  with opt-in flags for vegam's adaptive grid, limit enforcement, and
  ``QuinticSpline`` output.
* CMake package exports with automatic dependency fetching
  (``VEGAM_FETCH_DEPENDENCIES``) and a ROS 2 example node.
* Experimental ``vegam::algorithm::WaypointSolver`` (C++ and WebAssembly
  ``solveWaypoints``) for joint-space minimum-time waypoint optimization
  under symmetric joint velocity, acceleration, and jerk limits.
* Licensed under ``MIT OR Apache-2.0`` (``LICENSE-MIT`` and
  ``LICENSE-APACHE``).
