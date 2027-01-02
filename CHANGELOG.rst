^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package vegam
^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.0.10 (2027-01-02)
-------------------

* **Breaking:** Unify ``PlanOptions``, ``LimitEnforcementOptions``, and
  ``TOPPRA3Options`` defaults to fast mode (``fast_mode = true``,
  ``enforcement``: ``max_iterations = 5``, ``tolerance = 5e-4``,
  ``grid_refinements = 2``, ``toppra3``: ``max_iterations = 50``,
  ``tolerance = 1e-3``) across ``plan()``, direct ``TOPPRA`` / ``TOPPRA3``
  construction, and ``PlanOptions()`` in C++, Python, Rust, and WebAssembly
  (matching ``fastPlanOptions()`` / ``fast_plan_options()`` /
  ``PlanOptions::fast()``; use ``strictPlanOptions()`` /
  ``strict_plan_options()`` / ``PlanOptions::strict()`` for strict defaults).
  Remove silent solver overrides of ``TOPPRA3Options::max_iterations`` and
  ``tolerance`` so configured values are respected verbatim.
* **Breaking:** On failure (``ERR_LIMITS_NOT_SATISFIED`` and
  ``ERR_TARGET_DURATION``), ``PlanResult::trajectory`` (WebAssembly:
  ``trajectory``) is now always null (``nullptr`` / ``None`` / ``null``) and
  the best attempt is exposed separately via ``PlanResult::best_attempt``
  (WebAssembly: ``bestAttempt``; algorithm classes: ``makeBestAttempt()`` /
  ``make_best_attempt()``). In Rust, ``PlanError::trajectory`` is renamed to
  ``PlanError::best_attempt``.
* **Breaking:** In Rust, ``Trajectory::eval_into()`` now evaluates a single
  derivative order (``eval_into(time, order, out, hint)``). The four-buffer
  variant is renamed to ``Trajectory::eval_derivatives_into()``, and
  non-throwing real-time variants ``try_eval_into()`` and
  ``try_eval_derivatives_into()`` are added.
* **Breaking:** On ``JointTorque`` and ``JointTorqueRate``, non-dynamics
  virtual hooks are now ``final`` so ``TOPPRA3``'s torque-curve path cannot
  bypass subclass overrides; subclasses override only
  ``computeInverseDynamics()`` (and ``computeInverseDynamicsDot()`` on
  ``JointTorqueRate``, plus ``print()``). Add
  ``JointTorqueRate::fromInverseDynamics()`` and
  ``JointTorqueRate::fromInverseDynamicsDot()`` factories, make
  ``LinearConstraint``'s copy constructor ``protected``, hide internal
  ``Limits`` / ``ComponentwiseConstraint`` accessors behind ``vegam::detail``,
  and validate ``Limits(lower, upper)`` eagerly at construction.
* **Breaking:** In Python, unset optional vector attributes on ``JointState``,
  ``ZuegigOptions``, ``PlanOptions.gridpoints``, and ``SmoothingOptions``
  return ``None`` instead of empty arrays, and ``PlanOptions.fast_mode``
  rejects non-boolean values. In WebAssembly, ``plan()`` and
  ``planWaypoints()`` throw ``Error`` on unknown option keys, expose
  ``output``, ``toppra3``, object ``enforcement``, and full diagnostic fields
  on ``PlanResult``, and ship TypeScript definitions
  (``bindings/wasm/vegam.d.ts``).
* **Breaking:** The options ``global_steps`` and ``local_steps`` of
  ``planWaypoints()`` / ``plan_waypoints()`` are removed: also the C++ setters
  ``withGlobalSteps()`` and ``withLocalSteps()``, ``with_global_steps()`` and
  ``with_local_steps()`` in Rust, and ``globalSteps`` and ``localSteps`` in
  WebAssembly. The new optimizer has no options for its effort.
* **Breaking:** In Python, ``plan()`` and ``plan_waypoints()`` take settings only
  as ``options=``, not as separate keywords: instead of ``plan(path, limits,
  duration=2.0)``, write ``plan(path, limits,
  options=vegam.fast_plan_options(duration=2.0))``, and instead of
  ``plan_waypoints(points, limits, cycle_time=0.004)``, write
  ``plan_waypoints(points, limits, options=vegam.ZuegigOptions(cycle_time=0.004))``.
  The keyword ``parameterizer=`` is ``output=`` there. Settings of a wrong type
  now raise ``TypeError`` or ``ValueError`` when the options are created. Values out
  of range, such as a negative ``duration``, still return ``ERR_INVALID_INPUT``.
* ``planWaypoints()`` / ``plan_waypoints()`` now verifies the output
  trajectory against all constraints and populates ``limits_satisfied``,
  ``max_limit_ratio``, ``limiting_constraint``, and ``limiting_position``
  (emitting a warning if a missed limit-function dip exceeds tolerance).
* Add ``PiecewisePolyPath::bounds()`` (Python, Rust, and WebAssembly:
  ``path.bounds()``) to compute the exact per-joint minimum and maximum
  positions of any piecewise polynomial path (splines, blended paths,
  smoothed paths, and segments), making it easy to check for spline overshoot
  against joint limits without sampling.
* Plan motions that start or end while the robot moves. ``plan()`` and
  ``planWaypoints()`` / ``plan_waypoints()`` take a start and an end state:
  ``JointState`` for waypoints and ``PathState`` for paths, with a position, a
  velocity, and an acceleration. ``Parameterizer::jointState(t)`` and
  ``pathState(t)`` (Python and Rust: ``joint_state(t)`` and ``path_state(t)``)
  return the state of a trajectory, to continue it with a new one. Rust has
  ``plan_between()`` and ``plan_waypoints_between()``, and WebAssembly takes
  ``start`` and ``end`` in the options.
* ``planWaypoints()`` has a new optimizer, which uses the exact limits of each
  section. It replaces the interior-point method and the search over sampled
  states. Motions between states at rest are 0.1% shorter on average, and 2% with
  ``max_path_deviation``. The median planning time is less than half as long
  with up to 8 waypoints, a little shorter with up to 16, about twice as long with up
  to 40, and 2 to 5 times as long for drawn shapes with 200, such as a spiral. With
  ``max_path_deviation``, some problems take much longer than before, and the mean
  time is 3 to 6 times as long.
* ``planWaypoints()`` gives the same motion in any unit of length. Before, the
  motions between waypoints less than about 0.01 apart in all joints could be much
  longer than necessary, or fail.
* ``vegam.compat.toppra`` supports ``sd_start`` and ``sd_end`` other than zero,
  except in ``TOPPRAsd``.
* Messages about states or waypoints outside the position bounds name the state
  or waypoint, the joint, and the bounds.
* Harden ``TOPPRA3``'s interior-point solver and profile repair: enforce
  moving-end boundary monotonicity, handle non-monotone cubic box scaling,
  reject non-finite/negative Newton decrements, and exit stalled line searches
  with ``MaxIterations`` instead of returning a false ``OK``.
* Fix ``TOPPRA`` / ``TOPPRA3`` constraint ``order()`` validation, consistent
  velocity/acceleration bound tightening, ``TorqueCurve::setGrid()`` error
  handling, warm-retry cold-start fallback, and moving-end seeding on
  unbounded jerk-only problems.
* Fix ``planWaypoints()`` (``zuegig``) third-order Step 2 kinematics, length
  and time normalization for ultra-short or large-offset motions, plateau
  search over concave infeasible gaps, tube realization, and ``CubicSpline``
  null-path and rate-underflow checks.
* Fix empty-waypoints crash in ``planWaypoints()``, enforce the non-throwing
  constructor contract on ``TOPPRA`` and ``TOPPRA3``, fix Python
  ``JointState`` and ``ZuegigOptions`` equality against ``None`` and other
  types, reject ``TypedArray`` / ``ArrayBuffer`` state objects in WebAssembly,
  and reject non-finite boundary velocities and durations in
  ``vegam.compat.toppra``.
* Fix CMake ``vegam_internal`` link-option forwarding for shared libFuzzer
  builds and Windows shared-library test DLL copying, harden
  ``tools/check_exports.sh``, and tighten fuzz oracles.
* Refresh the documentation for clarity and add "Which tool should I use?",
  ``llms.txt``, and a Docker docs preview runner (``tools/docker.sh
  serve_docs``).
* The fuzz tests cover motions between moving states of earlier trajectories and
  random ones.

0.0.9 (2027-01-01)
------------------

* **Breaking:** In C++, ``planWaypoints()`` returns ``ERR_INVALID_INPUT`` for
  subclasses of ``JointVelocity``, ``JointAcceleration``, and ``JointJerk``. It
  planned with the limits of the base class and ignored the subclass's overrides
  before.
* **Breaking:** The shared library exports only the public API
  (``VEGAM_EXPORT``), not the internal solver symbols: 370 symbols instead of
  1,107 on Linux. This also replaces ``WINDOWS_EXPORT_ALL_SYMBOLS`` for
  Windows DLLs. Code that links ``vegam::detail`` or other internals must build
  vegam as a static library.
* Add the Zenodo DOI for all versions, `10.5281/zenodo.25845258
  <https://doi.org/10.5281/zenodo.25845258>`_, to the README, ``CITATION.cff``,
  and the documentation.
* Credit every paper vegam refers to in ``NOTICE``. Credit Chen & Ding (2026),
  which inspired the ``TOPPRA3`` interior-point solver, and Berscheid & Kröger
  (2021), the Ruckig paper, in the documentation, README, and citation metadata.
* ``planWaypoints()`` / ``plan_waypoints()`` now solves in a time unit that fits
  the limits. Fixed thresholds in seconds made some motions with very low or high
  limits a few percent longer or shorter, or made them fail.
* Plan faster. Plans without jerk limits use about a third fewer default
  gridpoints when limits are enforced, and are then about 1.3 times as fast on
  splines and 1.1 times on blended paths. Their durations change by -4% to +0.4%
  (0.6% shorter on average). Plans with jerk limits are about 7% faster in fast
  mode and keep their durations.
* Document that position-dependent limits of ``planWaypoints()`` /
  ``plan_waypoints()`` are best effort.
* Describe the algorithms and main constants in the comments of the ``TOPPRA3``
  and limit enforcement sources.
* ``plan_waypoints()`` passes on ``KeyboardInterrupt`` and ``SystemExit`` from limit
  functions, as ``plan()`` does. Python integer options such as ``intervals`` and
  ``global_steps`` reject fractions and strings (``50.0`` still works), other numeric
  options reject strings, and numbers too large for a float return
  ``ERR_INVALID_INPUT`` instead of raising ``OverflowError``.
* WebAssembly: ``plan()`` returns ``ERR_INVALID_INPUT`` for an unknown ``algorithm``
  and throws on a fractional or out-of-range ``intervals``. Results include
  ``warnings``, and those of ``planWaypoints()`` have all the fields of ``plan()``.
* Move the internals of the waypoint solver from the top-level namespace
  ``zuegig`` to ``vegam::detail::zuegig``. Trajectories are unchanged.

0.0.8 (2027-01-01)
------------------

* Add ``.zenodo.json`` so Zenodo archives GitHub releases. Zenodo rejects the
  list-valued ``license`` in ``CITATION.cff``, which made the v0.0.7 archive
  fail; ``.zenodo.json`` takes precedence and lists MIT.
* ``planWaypoints()`` / ``plan_waypoints()`` is no longer labeled experimental.
* Bring the documentation and API comments up to date with the code: correct the
  descriptions of ``TOPPRA3``, its ``max_iterations`` and ``stop_at_first_valid``
  options, and waypoint planning, add guides for real-time evaluation in C++ and
  for fuzzing, and replace the outdated benchmark tables with a link to
  ``vegam_demos``. The library behaves as in 0.0.7.

0.0.7 (2026-12-31)
------------------

* **Breaking:** Control fast-mode heuristics and torque/tool curve interpolation
  via an explicit ``fast_mode`` flag on ``PlanOptions`` (``withFastMode()`` in
  C++, ``fast_mode`` on ``PlanOptions`` / ``plan()`` / ``fast_plan_options()`` /
  ``strict_plan_options()`` in Python, ``fast_mode`` / ``with_fast_mode()`` in
  Rust, and ``fastMode`` in WebAssembly; ``true`` in fast presets, ``false`` in
  struct defaults and strict presets) instead of inferring fast mode from
  ``tolerance >= 5e-4``. Callers constructing ``PlanOptions`` by hand with
  ``tolerance >= 5e-4`` must now set ``fast_mode = true`` (or start from
  ``fastPlanOptions()`` / ``fast_plan_options()`` / ``PlanOptions::fast()``) to
  enable fast mode.
* Replace the experimental ``algorithm::WaypointSolver`` (WebAssembly:
  ``solveWaypoints``) with ``planWaypoints()``, which returns a ``PlanResult``
  and is also available in Python and Rust (``plan_waypoints``). Its output is
  the new ``parameterizer::CubicSpline``, and ``waypointTimes()`` /
  ``waypoint_times`` give the arrival times at the waypoints.
* Optimize all waypoint states and section durations of ``planWaypoints()``
  jointly with a structured interior-point method before falling back to the
  Bellman search. On 19 dense two-joint shapes, trajectories are 13% shorter
  on average and are planned about seven times faster. Also find the fastest profile of
  symmetric velocity reversals within a section, which was missed before.
* Replace ``TOPPRA3``'s outer sequential linear programming (SLP) stack with a
  direct ``QuinticSpline`` band-3/band-5 nonlinear primal-dual interior-point
  solver (``solver::QuinticIPM`` + ``Band3Cholesky`` / ``Band5Cholesky``)
  optimizing nodal ``(x_k, a_k)`` directly over exact Hermite kinematics with
  smooth Euclidean norm constraints when ``ToolCurve`` is active, exact 1-step
  time-scaling warm starting, 2-level coarse-to-fine multigrid warm starts on
  long grids, dynamic active working sets, and incremental ``O(|W|)``
  local-window enforcement retries.
* Add real-time-safe trajectory evaluation: ``Parameterizer::evalInto()`` for a
  single derivative order, and ``noexcept`` ``tryEvalInto()`` /
  ``tryEvalDerivativesSingle()``, which return ``false`` instead of throwing or
  allocating on invalid input and take an optional interval hint for O(1)
  lookup on sequential controller ticks. ``CorrectedPath::evalInto()`` no
  longer allocates above 16 DOF, and C++ path and trajectory evaluation now
  rejects ``NaN`` / ``Inf`` times and path positions, as the Rust bindings
  already did.
* Speed up ``TOPPRA3`` with torque and tool limits by ~1.1--1.3x on the
  constraint benchmarks, with slightly shorter trajectories: torque and tool
  curves are fitted once per path instead of being rebuilt on each grid
  refinement, ``TorqueCurve`` supports more than 8 DOF, ``ToolCurve`` supports
  ``ToolJerk`` without ``ToolAcceleration``, and both are also used by
  second-order ``TOPPRA`` in fast mode. Also fix over-tightened asymmetric
  ``ToolJerk`` limits and slow fallbacks on wide nonuniform spline segments.
* Improve portability: exact-type constraint checks work across shared-library
  boundaries (``RTLD_LOCAL``, hidden visibility),
  ``PiecewisePolyPath::serialize()`` / ``deserialize()`` ignore the global C++
  locale, and sorts used during planning break ties deterministically so results
  do not depend on the standard library. CI now also runs the C++ tests with
  Clang on Linux.
* Extend the ``vegam_fuzz_1m`` harness with motion-quality checks (arc-length
  bloat and speed chatter), metamorphic resampling and ``planWaypoints()`` vs.
  ``TOPPRA3`` differential families, and a 6-DOF Cartesian family that sweeps
  wrist, elbow, and shoulder singularities and IK branch flips.
* Add ``CITATION.cff`` and a "Citing vegam" section to the README.

0.0.6 (2026-12-26)
------------------

* **Breaking:** Rename ``plan()`` presets from ``default`` / ``conservative``
  to ``fast`` / ``strict``: ``fastPlanOptions()`` / ``strictPlanOptions()``
  (C++), ``fast_plan_options()`` / ``strict_plan_options()`` (Python),
  ``PlanOptions::fast()`` / ``strict()`` (Rust), ``strict: true`` (WASM), and
  ``--fast`` / ``--strict`` (fuzz CLI); struct defaults are unchanged.
* Speed up ``TOPPRA3`` in fast mode (``tolerance >= 5e-4``, used by
  ``plan()`` / ``fastPlanOptions()``) by ~2.5--3x on UR5e via sparser grids,
  looser continuation tolerances, 0.99 initial accel/jerk scaling (velocity
  stays 1.0), width-4 ``BandedLP``, SoA jerk screening, and strict fallback.
* Speed up ``plan()`` with tool norm limits by ~3.5x on UR5e with joint limits
  and tool speed, acceleration and jerk limits: the tool motion is interpolated
  between a few calls of the tool functions per grid interval, and the first
  steps of ``TOPPRA3`` in fast mode use a coarser model. Strict options and
  motions without tool norm limits are unchanged.
* Speed up ``plan()`` with ``JointTorque`` limits by ~2.5x on UR5e with joint
  limits up to jerk: the torques are interpolated between a few calls of the
  inverse dynamics per grid interval, and the first steps of ``TOPPRA3`` in fast
  mode use a coarser model. Strict options are unchanged.
* Speed up ``plan()`` with ``JointTorqueRate`` limits by ~2--3x on UR5e with
  joint limits up to jerk and torque limits: the torque rates come from the same
  interpolated torques. This needs a ``JointTorque`` limit or a
  ``JointTorqueRate`` that is made from the inverse dynamics. Strict options are
  unchanged.
* Speed up planning with path-varying limits that change in steps by ~1.5--12x on
  UR5e, to about the time with constant limits: the automatic grid has a gridpoint
  at each step, so limit enforcement needs fewer re-solves and samples. Motions are
  equally long or slightly shorter. The torque interpolation now also works with
  such limits. Limits that ramp keep the grid of at least 100 intervals, which
  ``TOPPRA`` and ``TOPPRA3`` now also use when constructed directly.
* Extend tool curve interpolation to componentwise ``ToolVelocity``,
  ``ToolAcceleration``, and ``ToolJerk`` limits (sharing curves with matching
  norm constraints and supporting stepped limits), merge smooth intervals on
  dense ``TorqueCurve`` grids, add quadratic cost terms to ``BandedLP``,
  optimize curve-mode ``TOPPRA3`` settings and output limit checks, and fix
  planar XZ jerk, step-knot snapping, infinite/subnormal torque bounds, and
  mixed NaN/negative ratio edge cases.
* Speed up ``TOPPRA3`` by up to ~2x on paths where the grid is too coarse at a sharp
  turn or a limit step: the grid is bisected there before the first jerk solve
  instead of after a whole limit enforcement that then starts over.
* Replace exact floating-point equality comparisons in C++, Python, Rust, and
  WebAssembly tests with tolerance-based checks for FMA/ARM portability.
* Add ``ComponentwiseConstraint::scalePositions()`` and ``scaleFactors()``.
* Add ``JointTorqueRate::inverseDynamics()``.
* Add ``TOPPRA3Options::stop_at_first_valid`` (off by default) to return the
  first motion that meets all limits instead of shortening it further.

0.0.5 (2026-12-23)
------------------

* Add a conservative ``plan()`` options preset (``conservativePlanOptions()``
  in C++, ``conservative_plan_options()`` in Python,
  ``PlanOptions::conservative()`` in Rust, and ``conservative: true`` in WASM).
* Guard ``PiecewisePolyPath::deserialize`` against integer overflow and
  oversized header allocations.
* Add C++ property unit tests for limit monotonicity, ``TOPPRA``/``TOPPRA3``
  duration parity, and inverse path-position lookup.
* Add a Linux duration-regression baseline test covering demo spline/blended
  paths, generated cases, and noisy action chunks.
* Add native C++17 fuzzing to CI (PR dual-preset runs, nightly 100k and
  ASan/UBSan runs) and a ``PiecewisePolyPath::deserialize`` libFuzzer target.
* Make ``proposeGridpoints`` uncapped by default (``maxIntervals = 0``; pass a
  positive value to cap total intervals) for both piecewise polynomial and
  generic paths, and remove the ``1800 / straightLegs`` cap in ``TOPPRA``.
* Update docs and Python/C++/Rust examples to omit explicit evenly spaced
  spline ``path_positions`` (``np.linspace``, ``Vector::LinSpaced``, uniform
  slices) in favor of default chord-length spacing and
  ``path.waypoint_positions``.
* Add pronunciation guide for vegam.

0.0.4 (2026-12-22)
------------------

* Speed up ROS 2 CI job by adding SCCACHE build caching.
* Improve ``TOPPRA3`` default gridpoint selection by removing the 400-interval
  density floor on multi-knot splines, allocating intervals per segment from
  intrinsic turning, length share, and localized blend detection, using a
  robust active-length reference speed and discontinuity-graded breakpoint
  spacing so closely spaced waypoints stay well-resolved without inflating the
  per-segment cap, and skipping redundant ``C3`` interior spline knots while
  preserving ``C0``/``C1`` derivative jumps, ``q'''`` discontinuities, and
  blended-path switching resolution for second-order ``TOPPRA``.
* Fix release workflows for immutable GitHub Releases by keeping releases in
  draft state until assets finish uploading.
* Publish versioned documentation (``/stable/``, ``/latest/``, ``/vX.Y.Z/``)
  to Cloudflare R2 behind a Cloudflare Worker with a sidebar version switcher.

0.0.3 (2026-12-21)
------------------

* Replace MuJoCo docs video rendering with an interactive Three.js 3D viewer,
  dropping MuJoCo/EGL from docs builds.
* Add dedicated ``plan()`` defaults (``vegam::defaultPlanOptions()`` in C++,
  ``vegam.default_plan_options()`` in Python, ``PlanOptions::for_plan()`` in
  Rust, and ``plan()`` in WebAssembly) tuned for fast, reliable out-of-the-box
  planning (``enforcement`` 5 iterations / ``5e-4`` tolerance / 2 grid
  refinements; ``toppra3`` 30 iterations / ``5e-4`` tolerance) while keeping
  all struct defaults unchanged for direct solver construction. In Rust,
  ``plan(path, constraints)`` now uses ``PlanOptions::for_plan()``, and
  ``plan_with(path, constraints, options)`` accepts explicit ``PlanOptions``.
  Add fluent ``with*`` / ``with_*`` builders on C++ and Rust ``PlanOptions``
  and keyword arguments on Python ``default_plan_options(**kwargs)``.
* Harden ``plan()`` against edge cases surfaced by a 1M-case fuzzing campaign:
  raise the automatic grid proposal floor to a minimum-interval target of 100
  when position-dependent constraints are present, and tighten ``cycle_time``
  quantization alignment tolerance to ``max(1e-9, 1e-12 * ratio)``.
* Add ``duplicate_tolerance`` (default ``1e-6`` of total path length, capped
  by the minimum blend tolerance; ``0`` keeps the ``1e-12`` floor) to
  ``BlendedWaypointsOptions`` and ``BlendedPath``, matching ``cubicSpline``'s
  near-duplicate collapsing while preserving micro-motions.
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
