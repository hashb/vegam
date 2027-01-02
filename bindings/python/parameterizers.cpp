#include "common.hpp"

#include <optional>
#include <sstream>
#include <string>

namespace vegam::py {
namespace {

// A row of a C-contiguous NumPy array is a column in the native evaluation API.
nb::tuple trajectorySamples(const Parameterizer& p, Vector times, bool includeTimes) {
  const Eigen::Index n = times.size();
  RowMajorMatrix q(n, p.configSize()), qd(n, p.dof()), qdd(n, p.dof()), qddd(n, p.dof());
  if (n > 0) {
    nb::gil_scoped_release release;
    p.evalDerivatives(times, q.transpose(), qd.transpose(), qdd.transpose(), qddd.transpose());
  }
  if (includeTimes)
    return nb::make_tuple(std::move(times), std::move(q), std::move(qd), std::move(qdd),
                          std::move(qddd));
  return nb::make_tuple(std::move(q), std::move(qd), std::move(qdd), std::move(qddd));
}

void bindStates(nb::module_& m) {
  nb::class_<JointState> jointState(
      m, "JointState",
      "Joint state at the start or the end of a plan_waypoints motion. Everything left out is "
      "zero, and the position is that of the first or last waypoint. "
      "Parameterizer.joint_state(t) returns the state of a trajectory.");
  jointState
      .def(
          "__init__",
          [](JointState* self, std::optional<Vector> position, std::optional<Vector> velocity,
             std::optional<Vector> acceleration) {
            new (self) JointState();
            if (position) self->position = std::move(*position);
            if (velocity) self->velocity = std::move(*velocity);
            if (acceleration) self->acceleration = std::move(*acceleration);
          },
          nb::arg("position") = nb::none(), nb::arg("velocity") = nb::none(),
          nb::arg("acceleration") = nb::none())
      .def(nb::init<const JointState&>(), nb::arg("other"))
      .def(nb::self == nb::self)
      .def(nb::self != nb::self)
      .def("__reduce__",
           [](const JointState& s) {
             return nb::make_tuple(nb::type<JointState>(),
                                   nb::make_tuple(s.position, s.velocity, s.acceleration));
           })
      .def("__repr__", [](const JointState& s) {
        return "JointState(position=" + optVectorRepr(s.position) +
               ", velocity=" + optVectorRepr(s.velocity) +
               ", acceleration=" + optVectorRepr(s.acceleration) + ")";
      });
  bindOptionalVectorProp(jointState, "position", &JointState::position,
                         "Joint position, or None for the first or last waypoint.");
  bindOptionalVectorProp(jointState, "velocity", &JointState::velocity,
                         "Joint velocity, or None for zero.");
  bindOptionalVectorProp(jointState, "acceleration", &JointState::acceleration,
                         "Joint acceleration, or None for zero.");

  nb::class_<PathState>(
      m, "PathState",
      "State along the path at the start or the end of a plan motion. Everything left out is "
      "zero, and the position is the start or the end of the path. "
      "Parameterizer.path_state(t) returns the state of a trajectory.")
      .def(
          "__init__",
          [](PathState* self, std::optional<value_type> position, value_type velocity,
             value_type acceleration) { new (self) PathState{position, velocity, acceleration}; },
          nb::arg("position") = nb::none(), nb::arg("velocity") = 0.0,
          nb::arg("acceleration") = 0.0)
      .def(nb::init<const PathState&>(), nb::arg("other"))
      .def_rw("position", &PathState::position, nb::arg().none(),
              "Path position s, or None for the start or the end of the path.")
      .def_rw("velocity", &PathState::velocity, "Path velocity ds/dt (not negative).")
      .def_rw("acceleration", &PathState::acceleration, "Path acceleration d2s/dt2.")
      .def(nb::self == nb::self)
      .def(nb::self != nb::self)
      .def("__reduce__",
           [](const PathState& s) {
             return nb::make_tuple(nb::type<PathState>(),
                                   nb::make_tuple(s.position, s.velocity, s.acceleration));
           })
      .def("__repr__", [](const PathState& s) {
        std::ostringstream os;
        os << "PathState(position=";
        if (s.position)
          os << *s.position;
        else
          os << "None";
        os << ", velocity=" << s.velocity << ", acceleration=" << s.acceleration << ")";
        return os.str();
      });
}

}  // namespace

void bindParameterizers(nb::module_& m) {
  bindStates(m);
  auto param = nb::class_<Parameterizer>(
      m, "Parameterizer",
      "A time-parameterized trajectory mapping time t in [0, duration] to joint positions "
      "(eval), velocities (evald), accelerations (evaldd), and jerks (evalddd). Times within "
      "``tol = 1e-9 * max(duration, 1)`` of the endpoints clamp to ``[0, duration]`` (preserving "
      "moving-end derivatives); times strictly outside hold the endpoint position with zero "
      "derivatives.");
  bindEvalMethods<Parameterizer>(
      param, "times", "Evaluate the trajectory at `times`: scalar -> (dof,), 1D array -> (n, dof).",
      "Joint positions at `times`: scalar -> (dof,), 1D -> (n, dof).",
      "Joint velocities at `times`: scalar -> (dof,), 1D -> (n, dof).",
      "Joint accelerations at `times`: scalar -> (dof,), 1D -> (n, dof).",
      "Joint jerks at `times`: scalar -> (dof,), 1D -> (n, dof).");
  param
      .def("validate", &Parameterizer::validate,
           "Whether the trajectory is well formed (finite times, increasing).")
      .def_prop_ro("times", &Parameterizer::times, "Times of the gridpoints.")
      .def_prop_ro(
          "waypoint_times", &Parameterizer::waypointTimes,
          "Arrival times [s] at the path's input waypoints. Empty if the path has none, or if "
          "the motion covers only a part of it: use ``time_at_path_position()`` then.")
      .def_prop_ro("duration", &Parameterizer::duration, "Total duration of the trajectory [s].")
      .def_prop_ro(
          "time_interval",
          [](const Parameterizer& p) {
            const Bound b = p.timeInterval();
            return Vector(b.transpose());
          },
          "Time interval [0, duration] of the trajectory [s].")
      .def_prop_ro("gridpoints", &Parameterizer::gridpoints,
                   "Gridpoints (path positions) of the parameterization.")
      .def_prop_ro("geometric_path", &Parameterizer::geometricPath,
                   "Underlying geometric path followed by the trajectory.")
      .def_prop_ro("dof", &Parameterizer::dof, "Size of the derivatives of q(t).")
      .def_prop_ro("config_size", &Parameterizer::configSize, "Size of a configuration q(t).")
      .def(
          "eval_derivatives",
          [](const Parameterizer& p, nb::handle t) -> nb::tuple {
            const ArrayN times = toDoubleArray(t, "times");
            if (times.ndim() != 0) return trajectorySamples(p, toVector(times), false);
            Vector q(p.configSize()), qd(p.dof()), qdd(p.dof()), qddd(p.dof());
            {
              nb::gil_scoped_release release;
              p.evalDerivativesSingle(*times.data(), q, qd, qdd, qddd);
            }
            return nb::make_tuple(q, qd, qdd, qddd);
          },
          nb::arg("times"),
          "Return (q, qd, qdd, qddd). For a scalar time, q has shape (config_size,) and "
          "each derivative has shape (dof,). For an array of n times, the shapes are "
          "(n, config_size) for q and (n, dof) for each derivative.")
      .def(
          "eval_path_position",
          [](const Parameterizer& p, nb::handle t) -> nb::tuple {
            const ArrayN times = toDoubleArray(t, "times");
            if (times.ndim() == 0) {
              const value_type tv = *times.data();
              value_type s = 0, sd = 0, sdd = 0, sddd = 0;
              {
                nb::gil_scoped_release release;
                p.evalPathPositionSingle(tv, s, sd, sdd, sddd);
              }
              return nb::make_tuple(s, sd, sdd, sddd);
            }
            const Vector ts = toVector(times);
            Vector s, sd, sdd, sddd;
            {
              nb::gil_scoped_release release;
              p.evalPathPosition(ts, s, sd, sdd, sddd);
            }
            return nb::make_tuple(s, sd, sdd, sddd);
          },
          nb::arg("times"),
          "Time parameterization at `times`: path position s and its time derivatives "
          "(sd, sdd, sddd). Scalar -> 4 floats, 1D array -> 4 arrays.")
      .def("joint_state", &Parameterizer::jointState, nb::arg("time"),
           "JointState at one time in [0, duration], to continue this trajectory with "
           "vegam.plan_waypoints(..., start=state).")
      .def("path_state", &Parameterizer::pathState, nb::arg("time"),
           "PathState at one time in [0, duration], to continue this trajectory on the same path "
           "with vegam.plan(..., start=state).")
      .def(
          "time_at_path_position",
          [](const Parameterizer& p, nb::handle positionsArg) -> nb::object {
            const ArrayN positions = toDoubleArray(positionsArg, "positions");
            const Vector s = toVector(positions);
            if (positions.ndim() == 0) {
              value_type t;
              {
                nb::gil_scoped_release release;
                t = p.timeAtPathPosition(s[0]);
              }
              return nb::float_(t);
            }
            Vector out;
            {
              nb::gil_scoped_release release;
              out = p.timesAtPathPositions(s);
            }
            return nb::cast(out);
          },
          nb::arg("positions"),
          "Earliest time at which the trajectory reaches each path position "
          "(inverse of eval_path_position). Scalar -> float, 1D array -> array.")
      .def(
          "sample_at_cycle",
          [](const Parameterizer& p, value_type dt) {
            return trajectorySamples(p, p.cycleTimes(dt), true);
          },
          nb::arg("dt"),
          "Return (times, q, qd, qdd, qddd) at intervals of dt seconds, starting at zero. "
          "If the duration falls between ticks, the last sample is at the end of the "
          "motion and the final step is shorter.")
      .def("__repr__", [](nb::handle self) {
        const auto& p = nb::cast<const Parameterizer&>(self);
        std::ostringstream os;
        os << nb::cast<std::string>(self.type().attr("__name__")) << "(dof=" << p.dof()
           << ", duration=" << p.duration() << ", gridpoints=" << p.gridpoints().size() << ")";
        return os.str();
      });

  nb::class_<parameterizer::ConstAccel, Parameterizer>(
      m, "ConstAccel", "Constant path acceleration on each gridpoint interval.")
      .def(nb::init<GeometricPathPtr, const Vector&, const Vector&>(), nb::arg("path"),
           nb::arg("gridpoints"), nb::arg("vs"),
           "From path velocities `vs` (sd, not squared) at `gridpoints`.")
      .def("__reduce__",
           [](const parameterizer::ConstAccel& p) {
             return nb::make_tuple(
                 nb::type<parameterizer::ConstAccel>(),
                 nb::make_tuple(p.geometricPath(), p.gridpoints(), p.pathVelocities()));
           })
      .def_static("from_squared_velocities", &parameterizer::ConstAccel::fromSquaredVelocities,
                  nb::arg("path"), nb::arg("gridpoints"), nb::arg("vsquared"),
                  "Construct from squared path velocities x = sd^2.");

  nb::class_<parameterizer::CubicSpline, Parameterizer>(
      m, "CubicSpline",
      "C2 cubic trajectory in time with piecewise-constant joint jerk (output of "
      "plan_waypoints).\n\n"
      "Wraps a cubic PiecewisePolyPath with uniform time scaling ``s(t) = s0 + (t / duration) * "
      "(s1 - s0)``.")
      .def(nb::init<PiecewisePolyPathPtr, value_type>(), nb::arg("path"), nb::arg("duration") = 0.0,
           "Wrap a cubic PiecewisePolyPath (`duration=0` uses `path.length`).")
      .def("__reduce__", [](const parameterizer::CubicSpline& p) {
        return nb::make_tuple(nb::type<parameterizer::CubicSpline>(),
                              nb::make_tuple(p.geometricPath(), p.duration()));
      });

  nb::class_<parameterizer::QuinticSpline, Parameterizer>(
      m, "QuinticSpline",
      "C2 quintic time parameterization with bounded jerk (default output of TOPPRA3).\n\n"
      "``vs`` are path velocities sd at the gridpoints; ``accelerations`` are path\n"
      "accelerations sdd at the gridpoints (estimated from ``vs`` when None).")
      .def(
          "__init__",
          [](parameterizer::QuinticSpline* self, GeometricPathPtr path, const Vector& gridpoints,
             const Vector& vs, std::optional<Vector> accelerations, bool zero_end_acceleration) {
            if (accelerations)
              new (self)
                  parameterizer::QuinticSpline(std::move(path), gridpoints, vs, *accelerations);
            else
              new (self) parameterizer::QuinticSpline(std::move(path), gridpoints, vs,
                                                      zero_end_acceleration);
          },
          nb::arg("path"), nb::arg("gridpoints"), nb::arg("vs"),
          nb::arg("accelerations") = nb::none(), nb::arg("zero_end_acceleration") = true)
      .def("__reduce__",
           [](const parameterizer::QuinticSpline& p) {
             return nb::make_tuple(nb::type<parameterizer::QuinticSpline>(),
                                   nb::make_tuple(p.geometricPath(), p.gridpoints(),
                                                  p.pathVelocities(), p.pathAccelerations()));
           })
      .def_static(
          "from_squared_velocities",
          [](GeometricPathPtr path, const Vector& gridpoints, const Vector& vsquared,
             std::optional<Vector> accelerations, bool zero_end_acceleration) {
            if (accelerations)
              return parameterizer::QuinticSpline::fromSquaredVelocities(
                  std::move(path), gridpoints, vsquared, *accelerations);
            return parameterizer::QuinticSpline::fromSquaredVelocities(
                std::move(path), gridpoints, vsquared, zero_end_acceleration);
          },
          nb::arg("path"), nb::arg("gridpoints"), nb::arg("vsquared"),
          nb::arg("accelerations") = nb::none(), nb::arg("zero_end_acceleration") = true,
          "Construct from squared path velocities x = sd^2.")
      .def_prop_ro("path_accelerations", &parameterizer::QuinticSpline::pathAccelerations,
                   "Path accelerations sdd at the gridpoints.");

  nb::class_<parameterizer::Stationary, Parameterizer>(
      m, "Stationary", "Holds the start of a path that does not move, at rest, for `duration`.")
      .def("__reduce__",
           [](const parameterizer::Stationary& p) {
             return nb::make_tuple(nb::type<parameterizer::Stationary>(),
                                   nb::make_tuple(p.geometricPath(), p.duration()));
           })
      .def(nb::init<GeometricPathPtr, value_type>(), nb::arg("path"), nb::arg("duration") = 0.0);
}

}  // namespace vegam::py
