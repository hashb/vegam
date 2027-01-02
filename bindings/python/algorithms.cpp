#include "common.hpp"

#include <nanobind/stl/variant.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <exception>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>

#include "algorithm/toppra3_core.hpp"
#include "planner_internal.hpp"  // plan*WithCause: retain exceptions from failed solves

namespace vegam::py {
namespace {

PlanOptions::Algorithm parseAlgorithmArg(
    const std::variant<PlanOptions::Algorithm, std::string>& arg) {
  if (const auto* alg = std::get_if<PlanOptions::Algorithm>(&arg)) return *alg;
  std::string key = std::get<std::string>(arg);
  const auto first = key.find_first_not_of(" \t\r\n");
  const auto last = key.find_last_not_of(" \t\r\n");
  key = (first == std::string::npos) ? "" : key.substr(first, last - first + 1);
  std::transform(key.begin(), key.end(), key.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (key == "auto") return PlanOptions::Algorithm::Auto;
  if (key == "toppra") return PlanOptions::Algorithm::TOPPRA;
  if (key == "toppra3") return PlanOptions::Algorithm::TOPPRA3;
  throw std::invalid_argument(
      "algorithm must be 'auto', 'toppra', 'toppra3', or PlanOptions.Algorithm, got '" +
      std::get<std::string>(arg) + "'.");
}

OutputType parseOutputTypeArg(const std::variant<OutputType, std::string>& arg) {
  if (const auto* out = std::get_if<OutputType>(&arg)) return *out;
  std::string key = std::get<std::string>(arg);
  const auto first = key.find_first_not_of(" \t\r\n");
  const auto last = key.find_last_not_of(" \t\r\n");
  key = (first == std::string::npos) ? "" : key.substr(first, last - first + 1);
  std::transform(key.begin(), key.end(), key.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (key == "default") return OutputType::Default;
  if (key == "constaccel" || key == "const_accel") return OutputType::ConstAccel;
  if (key == "quinticspline" || key == "quintic_spline") return OutputType::QuinticSpline;
  throw std::invalid_argument("Unknown parameterizer '" + std::get<std::string>(arg) +
                              "'; expected 'ConstAccel', 'QuinticSpline', or OutputType.");
}

// Re-raise a Python BaseException that is not an Exception (KeyboardInterrupt,
// SystemExit) raised by a callback during a computation, which the solver
// reports as ERR_UNKNOWN like any other callback error.
void reraiseInterrupt(const std::exception_ptr& cause) {
  if (!cause) return;
  try {
    std::rethrow_exception(cause);
  } catch (nb::python_error& e) {
    if (!e.matches(PyExc_Exception)) throw;
  } catch (...) {
  }
}

// The Python exception behind a failed plan, or None: C++ errors already have a
// status and message.
nb::object pythonCause(const std::exception_ptr& cause) {
  if (!cause) return nb::none();
  try {
    std::rethrow_exception(cause);
  } catch (const nb::python_error& e) {
    return nb::borrow(e.value());
  } catch (...) {
    return nb::none();
  }
}

void bindDiagnostics(nb::module_& m) {
  withIntConversion(
      nb::enum_<ReturnCode>(m, "ReturnCode", "Outcome of a computation.")
          .value("OK", ReturnCode::OK, "Success.")
          .value("ERR_UNKNOWN", ReturnCode::ERR_UNKNOWN,
                 "Unexpected failure (for example an exception in a callback).")
          .value("ERR_FAIL_CONTROLLABLE", ReturnCode::ERR_FAIL_CONTROLLABLE,
                 "The constraints are infeasible along the path (backward pass).")
          .value("ERR_FAIL_FORWARD_PASS", ReturnCode::ERR_FAIL_FORWARD_PASS,
                 "The forward pass failed.")
          .value("ERR_UNINITIALIZED", ReturnCode::ERR_UNINITIALIZED, "Nothing computed yet.")
          .value("ERR_FAIL_FEASIBLE", ReturnCode::ERR_FAIL_FEASIBLE,
                 "Computing the feasible sets failed, or plan_waypoints() found no motion.")
          .value("ERR_FAIL_JERK_REFINEMENT", ReturnCode::ERR_FAIL_JERK_REFINEMENT,
                 "The jerk refinement found no profile within the third-order limits.")
          .value("ERR_LIMITS_NOT_SATISFIED", ReturnCode::ERR_LIMITS_NOT_SATISFIED,
                 "The output still exceeds a limit after enforcement; best attempt is in "
                 "best_attempt / make_best_attempt().")
          .value("ERR_TARGET_DURATION", ReturnCode::ERR_TARGET_DURATION,
                 "The requested duration is shorter than the minimum duration; best attempt is "
                 "in best_attempt / make_best_attempt().")
          .value("ERR_INVALID_INPUT", ReturnCode::ERR_INVALID_INPUT,
                 "Invalid input: a null or mismatched path or constraint, or invalid options."));

  nb::class_<ParameterizationData>(m, "ParameterizationData",
                                   "Results and diagnostics from the last planning run.")
      .def_ro("gridpoints", &ParameterizationData::gridpoints,
              "Gridpoints actually used (size N + 1).")
      .def_ro("path_velocities_squared", &ParameterizationData::path_velocities_squared,
              "Squared path velocity x = sd^2 at each gridpoint.")
      .def_prop_ro("path_velocities", &ParameterizationData::pathVelocities,
                   "Path velocity sd = sqrt(max(x, 0)) at each gridpoint.")
      .def("_toppra_profile",
           [](const ParameterizationData& data) {
             const Vector& grid = data.gridpoints;
             const Vector& x = data.path_velocities_squared;
             const Eigen::Index n = x.size();
             if (n != grid.size() || n < 2)
               throw std::invalid_argument("Expected a solved path velocity profile.");
             // TOPPRA reports one path acceleration per grid interval, unlike the
             // gridpoint path accelerations used by third-order parameterizers.
             Vector velocities(n), acceleration(n - 1);
             value_type prev = std::max(x[0], value_type(0));
             velocities[0] = std::sqrt(prev);
             for (Eigen::Index i = 0; i + 1 < n; ++i) {
               const value_type cur = std::max(x[i + 1], value_type(0));
               velocities[i + 1] = std::sqrt(cur);
               acceleration[i] = (cur - prev) / (2 * (grid[i + 1] - grid[i]));
               prev = cur;
             }
             return nb::make_tuple(std::move(velocities), std::move(acceleration));
           })
      .def_ro(
          "path_accelerations", &ParameterizationData::path_accelerations,
          "Path acceleration sdd at each gridpoint (when QuinticSpline is used; empty otherwise).")
      .def_ro("controllable_sets", &ParameterizationData::controllable_sets,
              "(N + 1, 2): lower and upper controllable squared path velocity at each gridpoint "
              "(TOPPRA and second-order TOPPRA3; empty for third-order TOPPRA3).")
      .def_ro(
          "feasible_sets", &ParameterizationData::feasible_sets,
          "(N + 1, 2): feasible squared path velocities at each gridpoint (compute_feasible_sets).")
      .def_ro("status", &ParameterizationData::status, "ReturnCode of the computation.")
      .def_ro("max_limit_ratio", &ParameterizationData::max_limit_ratio,
              "Largest sampled or model limit ratio. None when checking is disabled or "
              "no ratio is available.")
      .def_ro("limits_satisfied", &ParameterizationData::limits_satisfied,
              "True when verification ran and all sampled and model checks passed.")
      .def_ro("time_scaling", &ParameterizationData::time_scaling,
              "Uniform slowdown factor from enforcement, excluding duration and cycle rounding.")
      .def_ro("minimum_duration", &ParameterizationData::minimum_duration,
              "Duration in seconds computed on this grid before applying the requested "
              "duration or controller period. None if unavailable.")
      .def_ro("stationary", &ParameterizationData::stationary, "True when the path does not move.")
      .def_ro("limiting_constraint", &ParameterizationData::limiting_constraint,
              "Index of the constraint attaining max_limit_ratio (None if none).")
      .def_ro("limiting_position", &ParameterizationData::limiting_position,
              "Path position where max_limit_ratio occurred (None if none).")
      .def_ro("failure_position", &ParameterizationData::failure_position,
              "Path position where infeasibility occurred (None if not localized).")
      .def_ro("warnings", &ParameterizationData::warnings, "Warnings emitted during planning.")
      .def_ro("compute_time", &ParameterizationData::compute_time,
              "Wall-clock duration of the computation, in seconds.")
      .def_ro("message", &ParameterizationData::message,
              "Error and diagnostic messages, including the remedies applied; the status "
              "name when a failure has no other message.")
      .def("__repr__", [](const ParameterizationData& d) {
        std::ostringstream os;
        os << "ParameterizationData(status=" << toString(d.status)
           << ", gridpoints=" << d.gridpoints.size()
           << ", limits_satisfied=" << boolStr(d.limits_satisfied);
        if (d.max_limit_ratio) os << ", max_limit_ratio=" << *d.max_limit_ratio;
        if (d.minimum_duration) os << ", minimum_duration=" << *d.minimum_duration;
        os << ")";
        return os.str();
      });
}

void bindOptions(nb::module_& m) {
  withIntConversion(
      nb::enum_<OutputType>(m, "OutputType", "Type of the output trajectory.")
          .value("Default", OutputType::Default,
                 "ConstAccel for TOPPRA, QuinticSpline for TOPPRA3.")
          .value("ConstAccel", OutputType::ConstAccel,
                 "Constant path acceleration per interval (acceleration jumps at gridpoints).")
          .value("QuinticSpline", OutputType::QuinticSpline,
                 "C2 quintic time parameterization with continuous joint accelerations."));

  {
    const LimitEnforcementOptions d;
    nb::class_<LimitEnforcementOptions>(
        m, "LimitEnforcementOptions",
        "Options for iterative limit enforcement on the continuous output trajectory.")
        .def(
            "__init__",
            [](LimitEnforcementOptions* self, bool enabled, int max_iterations,
               value_type tolerance, int grid_refinements, bool uniform_slowdown,
               int samples_per_segment) {
              new (self) LimitEnforcementOptions();
              self->enabled = enabled;
              self->max_iterations = max_iterations;
              self->tolerance = tolerance;
              self->grid_refinements = grid_refinements;
              self->uniform_slowdown = uniform_slowdown;
              self->samples_per_segment = samples_per_segment;
            },
            nb::arg("enabled") = d.enabled, nb::arg("max_iterations") = d.max_iterations,
            nb::arg("tolerance") = d.tolerance, nb::arg("grid_refinements") = d.grid_refinements,
            nb::arg("uniform_slowdown") = d.uniform_slowdown,
            nb::arg("samples_per_segment") = d.samples_per_segment)
        .def(nb::init<const LimitEnforcementOptions&>(), nb::arg("other"))
        .def_rw("enabled", &LimitEnforcementOptions::enabled,
                "False disables continuous output checking and enforcement.")
        .def_rw("max_iterations", &LimitEnforcementOptions::max_iterations,
                "Maximum tightening solves per grid (0 disables checking; 1 checks each grid once "
                "without tightening retries; grid_refinements and uniform_slowdown still apply).")
        .def_rw("tolerance", &LimitEnforcementOptions::tolerance,
                "Ratios <= 1 + tolerance are accepted.")
        .def_rw("grid_refinements", &LimitEnforcementOptions::grid_refinements,
                "Maximum adaptive bisection passes on coarse grids.")
        .def_rw("uniform_slowdown", &LimitEnforcementOptions::uniform_slowdown,
                "Allow uniform time scaling as a last resort.")
        .def_rw("samples_per_segment", &LimitEnforcementOptions::samples_per_segment,
                "Base verification samples per grid interval (>= 1).")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def("__repr__", [](const LimitEnforcementOptions& o) {
          std::ostringstream os;
          os << "LimitEnforcementOptions(enabled=" << boolStr(o.enabled)
             << ", max_iterations=" << o.max_iterations << ", tolerance=" << o.tolerance
             << ", grid_refinements=" << o.grid_refinements
             << ", uniform_slowdown=" << boolStr(o.uniform_slowdown)
             << ", samples_per_segment=" << o.samples_per_segment << ")";
          return os.str();
        });
  }

  {
    const algorithm::TOPPRA3Options d;
    nb::class_<algorithm::TOPPRA3Options>(
        m, "TOPPRA3Options",
        "Options for TOPPRA3 third-order direct QuinticSpline IPM optimization.")
        .def(
            "__init__",
            [](algorithm::TOPPRA3Options* self, int max_iterations, value_type tolerance,
               bool zero_end_acceleration, bool stop_at_first_valid) {
              new (self) algorithm::TOPPRA3Options();
              self->max_iterations = max_iterations;
              self->tolerance = tolerance;
              self->zero_end_acceleration = zero_end_acceleration;
              self->stop_at_first_valid = stop_at_first_valid;
            },
            nb::arg("max_iterations") = d.max_iterations, nb::arg("tolerance") = d.tolerance,
            nb::arg("zero_end_acceleration") = d.zero_end_acceleration,
            nb::arg("stop_at_first_valid") = d.stop_at_first_valid)
        .def(nb::init<const algorithm::TOPPRA3Options&>(), nb::arg("other"))
        .def_rw("max_iterations", &algorithm::TOPPRA3Options::max_iterations,
                "Maximum number of interior-point iterations (passed verbatim to the solver).")
        .def_rw("tolerance", &algorithm::TOPPRA3Options::tolerance,
                "Relative convergence tolerance on complementarity and objective.")
        .def_rw("zero_end_acceleration", &algorithm::TOPPRA3Options::zero_end_acceleration,
                "Set path acceleration to zero at rest. Third-order optimization leaves it free "
                "where the endpoint path tangent is effectively zero.")
        .def_rw("stop_at_first_valid", &algorithm::TOPPRA3Options::stop_at_first_valid,
                "Stop at a relative gap of 3e-2 instead of tolerance. Faster to compute, but the "
                "motion can take a few percent longer.")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def("__repr__", [](const algorithm::TOPPRA3Options& o) {
          std::ostringstream os;
          os << "TOPPRA3Options(max_iterations=" << o.max_iterations
             << ", tolerance=" << o.tolerance
             << ", zero_end_acceleration=" << boolStr(o.zero_end_acceleration)
             << ", stop_at_first_valid=" << boolStr(o.stop_at_first_valid) << ")";
          return os.str();
        });
  }

  nb::class_<PlanOptions> planOptions(
      m, "PlanOptions",
      "Configuration of a solve: the options of plan and of the TOPPRA and TOPPRA3 "
      "constructors. fast_plan_options and strict_plan_options accept the same fields as "
      "keyword arguments.");
  withIntConversion(
      nb::enum_<PlanOptions::Algorithm>(planOptions, "Algorithm", "Solver used by plan.")
          .value("Auto", PlanOptions::Algorithm::Auto,
                 "TOPPRA3 if any third-order constraint is present, TOPPRA otherwise.")
          .value("TOPPRA", PlanOptions::Algorithm::TOPPRA,
                 "TOPPRA (second-order constraints only).")
          .value("TOPPRA3", PlanOptions::Algorithm::TOPPRA3, "TOPPRA3."));
  {
    const PlanOptions d;
    planOptions
        .def(
            "__init__",
            [](PlanOptions* self, std::variant<PlanOptions::Algorithm, std::string> algorithm,
               std::optional<Vector> gridpoints, int intervals,
               const LimitEnforcementOptions& enforcement, const algorithm::TOPPRA3Options& toppra3,
               value_type duration, value_type cycle_time,
               std::variant<OutputType, std::string> output, bool fast_mode) {
              new (self) PlanOptions();
              self->algorithm = parseAlgorithmArg(algorithm);
              if (gridpoints) self->gridpoints = std::move(*gridpoints);
              self->intervals = intervals;
              self->enforcement = enforcement;
              self->toppra3 = toppra3;
              self->duration = duration;
              self->cycle_time = cycle_time;
              self->output = parseOutputTypeArg(output);
              self->fast_mode = fast_mode;
            },
            nb::arg("algorithm").sig("PlanOptions.Algorithm.Auto") = d.algorithm,
            nb::arg("gridpoints") = nb::none(), nb::arg("intervals") = d.intervals,
            nb::arg("enforcement").sig("LimitEnforcementOptions()") = d.enforcement,
            nb::arg("toppra3").sig("TOPPRA3Options()") = d.toppra3,
            nb::arg("duration") = d.duration, nb::arg("cycle_time") = d.cycle_time,
            nb::arg("output").sig("OutputType.Default") = d.output,
            nb::arg("fast_mode") = d.fast_mode)
        .def(nb::init<const PlanOptions&>(), nb::arg("other"))
        .def_prop_rw(
            "algorithm", [](const PlanOptions& o) { return o.algorithm; },
            [](PlanOptions& o, std::variant<PlanOptions::Algorithm, std::string> v) {
              o.algorithm = parseAlgorithmArg(v);
            },
            "PlanOptions.Algorithm: Auto (TOPPRA3 when any third-order constraint is present, "
            "else TOPPRA), TOPPRA, or TOPPRA3.")
        .def_rw(
            "intervals", &PlanOptions::intervals,
            "Uniform interval count when `gridpoints` is None (0 = auto-proposed from the path).")
        .def_rw("enforcement", &PlanOptions::enforcement,
                "Limit enforcement options (LimitEnforcementOptions).")
        .def_rw("toppra3", &PlanOptions::toppra3,
                "TOPPRA3 third-order solver options (TOPPRA3Options).")
        .def_rw("duration", &PlanOptions::duration,
                "Target duration in seconds (0 = time-optimal).")
        .def_rw("cycle_time", &PlanOptions::cycle_time,
                "Controller period to round duration up to (0 = none).")
        .def_prop_rw(
            "output", [](const PlanOptions& o) { return o.output; },
            [](PlanOptions& o, std::variant<OutputType, std::string> v) {
              o.output = parseOutputTypeArg(v);
            },
            "Output trajectory type (OutputType).")
        .def_rw("fast_mode", &PlanOptions::fast_mode,
                "Enable fast-mode solver heuristics and torque/tool curve interpolation "
                "(True by default and in fast_plan_options(), False in strict_plan_options()).")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def("__repr__", [](const PlanOptions& o) {
          static const char* algNames[] = {"Auto", "TOPPRA", "TOPPRA3"};
          static const char* outNames[] = {"Default", "ConstAccel", "QuinticSpline"};
          std::ostringstream os;
          os << "PlanOptions(algorithm=" << algNames[static_cast<int>(o.algorithm)]
             << ", intervals=" << o.intervals << ", duration=" << o.duration
             << ", cycle_time=" << o.cycle_time
             << ", output=" << outNames[static_cast<int>(o.output)]
             << ", fast_mode=" << boolStr(o.fast_mode);
          if (o.gridpoints.size() > 0) os << ", gridpoints=" << o.gridpoints.size();
          os << ")";
          return os.str();
        });
    bindOptionalVectorProp(
        planOptions, "gridpoints", &PlanOptions::gridpoints,
        "Explicit gridpoints, or None to use `intervals` or auto-proposed gridpoints.");
  }
}

template <class Solver>
void bindSolverInit(nb::class_<Solver, PathParameterizationAlgorithm>& cls) {
  cls.def(
      "__init__",
      [](Solver* self, const GeometricPathPtr& path, LinearConstraintPtrs constraints,
         const PlanOptions& options, const PathState& start, const PathState& end) {
        new (self) Solver(path, std::move(constraints), start, end, options);
      },
      nb::arg("path"), nb::arg("constraints"),
      nb::arg("options").sig("PlanOptions()") = PlanOptions(), nb::kw_only(),
      nb::arg("start").sig("PathState()") = PathState(),
      nb::arg("end").sig("PathState()") = PathState());
}

void bindSolversAndPlanner(nb::module_& m) {
  nb::class_<PathParameterizationAlgorithm>(m, "PathParameterizationAlgorithm")
      .def_prop_ro("options", &PathParameterizationAlgorithm::options, nb::rv_policy::copy,
                   "Options the solver was constructed with (PlanOptions).")
      .def_prop_ro("path", &PathParameterizationAlgorithm::path, "Path passed to the constructor.")
      .def_prop_ro("gridpoints", &PathParameterizationAlgorithm::gridpoints, nb::rv_policy::copy,
                   "Gridpoints actually used (after solving, including adaptive refinement), "
                   "or configured explicit gridpoints before solving.")
      .def(
          "compute_path_parameterization",
          [](PathParameterizationAlgorithm& algo) {
            ReturnCode rc;
            {
              nb::gil_scoped_release release;
              rc = algo.computePathParameterization();
            }
            reraiseInterrupt(vegam::detail::lastException(algo));
            return rc;
          },
          "Compute the parameterization and return its ReturnCode (never raises "
          "for invalid input).")
      .def("compute_feasible_sets",
           [](PathParameterizationAlgorithm& algo) {
             ReturnCode rc;
             {
               nb::gil_scoped_release release;
               rc = algo.computeFeasibleSets();
             }
             reraiseInterrupt(vegam::detail::lastException(algo));
             return rc;
           })
      .def_prop_ro("parameterization_data", &PathParameterizationAlgorithm::parameterizationData,
                   nb::rv_policy::copy)
      .def("make_parameterizer", &PathParameterizationAlgorithm::makeParameterizer,
           "The trajectory of the last computation when status is OK; None after any other "
           "status.")
      .def("make_best_attempt", &PathParameterizationAlgorithm::makeBestAttempt,
           "Best-attempt trajectory after ERR_LIMITS_NOT_SATISFIED or ERR_TARGET_DURATION; None "
           "after OK or any other status.");

  nb::class_<algorithm::TOPPRA, PathParameterizationAlgorithm> toppra(m, "TOPPRA");
  bindSolverInit(toppra);
  nb::class_<algorithm::TOPPRA3, PathParameterizationAlgorithm> toppra3(m, "TOPPRA3");
  bindSolverInit(toppra3);

  // Internal: the gridpoints that TOPPRA (third_order false) or TOPPRA3 uses when
  // neither gridpoints nor intervals are set, before its adaptive refinement.
  m.def(
      "_default_gridpoints",
      [](const GeometricPath& path, bool thirdOrder, bool fastMode) {
        if (thirdOrder)
          return algorithm::Toppra3Core::proposeGridpoints(
              path, fastMode ? algorithm::Toppra3Core::kFastIntervalsPerSegment : 15);
        return vegam::detail::AlgorithmCore::proposeGridpoints(path);
      },
      nb::arg("path"), nb::arg("third_order"), nb::arg("fast_mode") = false);

  withIntConversion(
      nb::enum_<LogLevel>(m, "LogLevel", "Severity of a log message.")
          .value("Debug", LogLevel::Debug, "Verbose solver iterations.")
          .value("Info", LogLevel::Info, "Remedies applied (grid refinement, slowdown).")
          .value("Warning", LogLevel::Warning, "Failed computations and warnings."));
  m.def(
      "_set_log_handler",
      [](nb::object handler, LogLevel level) {
        if (handler.is_none())
          setLogHandler(LogHandler());
        else
          setLogHandler(nb::cast<LogHandler>(handler), level);
      },
      nb::arg("handler").none(), nb::arg("level").sig("LogLevel.Warning") = LogLevel::Warning);

  nb::class_<PlanResult>(m, "PlanResult",
                         "Result of plan: a trajectory, and the status and diagnostics in data.")
      .def_prop_ro("status", &PlanResult::status, "ReturnCode of the planning (data.status).")
      .def("__bool__", &PlanResult::ok)
      .def_prop_ro("ok", &PlanResult::ok, "Whether status is OK.")
      .def_ro("trajectory", &PlanResult::trajectory,
              "Planned trajectory when ok; None on any non-OK status.")
      .def_ro("best_attempt", &PlanResult::best_attempt,
              "Best-attempt trajectory on ERR_LIMITS_NOT_SATISFIED (exceeds a limit) or "
              "ERR_TARGET_DURATION (misses the target duration); None on OK and all other "
              "statuses.")
      .def_ro("data", &PlanResult::data, "Status, message and diagnostics (ParameterizationData).")
      .def("__repr__", [](const PlanResult& r) {
        std::ostringstream os;
        os << "PlanResult(" << toString(r.status());
        if (r.trajectory) os << ", duration=" << r.trajectory->duration();
        os << ")";
        return os.str();
      });

  m.def("fast_plan_options", &fastPlanOptions,
        "Return a fresh PlanOptions with the default fast-balanced settings.");
  m.def("strict_plan_options", &strictPlanOptions,
        "Return a fresh PlanOptions populated with strict verification and solver settings.");
  m.def("_plan_with_cause",
        [](const GeometricPathPtr& path, const LinearConstraintPtrs& constraints, PathState start,
           PathState end, PlanOptions options) {
          std::exception_ptr cause;
          PlanResult result;
          {
            nb::gil_scoped_release release;
            result = vegam::detail::planWithCause(path, constraints, start, end, options, cause);
          }
          return nb::make_tuple(std::move(result), pythonCause(cause));
        });
  m.def(
      "_invalid_plan_result",
      [](const std::string& message) {
        PlanResult result;
        result.data.status = ReturnCode::ERR_INVALID_INPUT;
        result.data.message = message;
        return result;
      },
      nb::arg("message"));
}

void bindZuegigOptionsAndPlanner(nb::module_& m) {
  {
    const ZuegigOptions d;
    nb::class_<ZuegigOptions>(
        m, "ZuegigOptions",
        "Options for plan_waypoints (backed by zuegig's jerk-limited multi-waypoint solver).")
        .def(
            "__init__",
            [](ZuegigOptions* self, value_type max_path_deviation, value_type duplicate_tolerance,
               std::optional<Vector> lower_bound, std::optional<Vector> upper_bound,
               value_type duration, value_type cycle_time, int smoothing_steps) {
              new (self) ZuegigOptions();
              self->max_path_deviation = max_path_deviation;
              self->duplicate_tolerance = duplicate_tolerance;
              if (lower_bound) self->lower_bound = std::move(*lower_bound);
              if (upper_bound) self->upper_bound = std::move(*upper_bound);
              self->duration = duration;
              self->cycle_time = cycle_time;
              self->smoothing_steps = smoothing_steps;
            },
            nb::arg("max_path_deviation") = d.max_path_deviation,
            nb::arg("duplicate_tolerance") = d.duplicate_tolerance,
            nb::arg("lower_bound") = nb::none(), nb::arg("upper_bound") = nb::none(),
            nb::arg("duration") = d.duration, nb::arg("cycle_time") = d.cycle_time,
            nb::arg("smoothing_steps") = d.smoothing_steps)
        .def(nb::init<const ZuegigOptions&>(), nb::arg("other"))
        .def_rw("max_path_deviation", &ZuegigOptions::max_path_deviation,
                "Maximum Euclidean deviation from the waypoint polyline (inf = unconstrained).")
        .def_rw("duplicate_tolerance", &ZuegigOptions::duplicate_tolerance,
                "L-infinity threshold for collapsing near-duplicate waypoints (0 = exact only).")
        .def_rw("duration", &ZuegigOptions::duration, "Target duration [s] (0 = minimum time).")
        .def_rw("cycle_time", &ZuegigOptions::cycle_time,
                "Controller period [s] to quantize duration up to (0 = none).")
        .def_rw("smoothing_steps", &ZuegigOptions::smoothing_steps,
                "Zero-duration-cost slack-axis smoothing passes (>= 0).")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def("__repr__", [](const ZuegigOptions& o) {
          std::ostringstream os;
          os << "ZuegigOptions(max_path_deviation=" << o.max_path_deviation
             << ", duplicate_tolerance=" << o.duplicate_tolerance
             << ", lower_bound=" << optVectorRepr(o.lower_bound)
             << ", upper_bound=" << optVectorRepr(o.upper_bound) << ", duration=" << o.duration
             << ", cycle_time=" << o.cycle_time << ", smoothing_steps=" << o.smoothing_steps << ")";
          return os.str();
        });
    nb::class_<ZuegigOptions> optsCls =
        nb::borrow<nb::class_<ZuegigOptions>>(m.attr("ZuegigOptions"));
    bindOptionalVectorProp(optsCls, "lower_bound", &ZuegigOptions::lower_bound,
                           "Optional per-joint lower position bounds (None or size dof).");
    bindOptionalVectorProp(optsCls, "upper_bound", &ZuegigOptions::upper_bound,
                           "Optional per-joint upper position bounds (None or size dof).");
  }

  m.def(
      "_plan_waypoints_with_cause",
      // The states and options are copies: another thread can change those of the caller.
      [](const Vectors& waypoints, const LinearConstraintPtrs& constraints, JointState start,
         JointState end, ZuegigOptions options) {
        std::exception_ptr cause;
        PlanResult result;
        {
          nb::gil_scoped_release release;
          result = vegam::detail::planWaypointsWithCause(waypoints, constraints, start, end,
                                                         options, cause);
        }
        return nb::make_tuple(std::move(result), pythonCause(cause));
      },
      nb::arg("waypoints"), nb::arg("constraints"), nb::arg("start"), nb::arg("end"),
      nb::arg("options"));
}

}  // namespace

void bindAlgorithms(nb::module_& m) {
  bindDiagnostics(m);
  bindOptions(m);
  bindSolversAndPlanner(m);
  bindZuegigOptionsAndPlanner(m);
}

}  // namespace vegam::py
