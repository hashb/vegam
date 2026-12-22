#include "common.hpp"
#include "py_linear_constraint.hpp"

#include <optional>
#include <stdexcept>
#include <string>

#include "constraint/batch_scale.hpp"
#include "constraint/limit_ratios.hpp"

namespace vegam::py {
namespace {

// Parse single or batched (s, q, qd, qdd, qddd) inputs with optional None defaults.
struct ParsedLimitInputs {
  bool batched = false;
  Vector s;
  Matrix q, qd, qdd, qddd;  // columns = samples
};

ParsedLimitInputs parseLimitInputs(nb::handle sObj, nb::handle qObj, nb::handle qdObj,
                                   nb::handle qddObj, nb::handle qdddObj) {
  nb::handle vecs[4] = {qObj, qdObj, qddObj, qdddObj};
  const char* names[4] = {"q", "qd", "qdd", "qddd"};
  nb::object arrays[4];
  ArrayN views[4];
  bool present[4] = {};
  Eigen::Index n = -1, dof = -1;
  bool batched = false;

  nb::module_ numpy = nb::module_::import_("numpy");
  for (int i = 0; i < 4; ++i) {
    if (vecs[i].is_none()) continue;
    present[i] = true;
    arrays[i] = numpy.attr("asarray")(vecs[i], "float64", "C");
    if (!nb::try_cast(arrays[i], views[i], false))
      throw nb::type_error((std::string(names[i]) + " must be a numeric array").c_str());
    const size_t ndim = views[i].ndim();
    if (ndim != 1 && ndim != 2)
      throw nb::value_error((std::string(names[i]) + " must be 1D (dof,) or 2D (n, dof).").c_str());
    if (ndim == 2) {
      batched = true;
      const auto rows = static_cast<Eigen::Index>(views[i].shape(0));
      if (n < 0)
        n = rows;
      else if (n != rows)
        throw nb::value_error("Batched inputs must have the same number of samples.");
    }
    if (i > 0) {
      const auto d = static_cast<Eigen::Index>(views[i].shape(ndim - 1));
      if (dof < 0)
        dof = d;
      else if (dof != d)
        throw nb::value_error("q, qd, qdd, qddd must have matching joint counts.");
    }
  }
  if (dof < 0 && present[0]) dof = static_cast<Eigen::Index>(views[0].shape(views[0].ndim() - 1));
  if (dof < 0) throw nb::value_error("At least one of q, qd, qdd, or qddd must be provided.");

  ArrayN sView;
  const bool hasS = !sObj.is_none();
  if (hasS) {
    sView = toDoubleArray(sObj, "s");
    if (sView.ndim() == 1) {
      batched = true;
      const auto sn = static_cast<Eigen::Index>(sView.size());
      if (n < 0)
        n = sn;
      else if (n != sn)
        throw nb::value_error("s length must match the number of samples.");
    }
  }
  if (!batched) {
    n = 1;
  } else {
    for (int i = 0; i < 4; ++i)
      if (present[i] && views[i].ndim() == 1)
        throw nb::value_error("Cannot mix 1D single-sample and 2D batched inputs.");
  }

  ParsedLimitInputs out;
  out.batched = batched;
  out.s = !hasS               ? Vector::Zero(n)
          : sView.ndim() == 0 ? Vector::Constant(n, *sView.data())
                              : toVector(sView);
  Matrix* targets[4] = {&out.q, &out.qd, &out.qdd, &out.qddd};
  for (int i = 0; i < 4; ++i) {
    if (!present[i]) {
      targets[i]->setZero(dof, n);
    } else {
      const auto d = static_cast<Eigen::Index>(views[i].shape(batched ? 1 : 0));
      // Row-major (n x d) has identical memory layout to column-major (d x n).
      *targets[i] = Eigen::Map<const Matrix>(views[i].data(), d, n);
    }
  }
  return out;
}

nb::object evalConstraintRatios(const LinearConstraint& c, nb::handle sObj, nb::handle qObj,
                                nb::handle qdObj, nb::handle qddObj, nb::handle qdddObj) {
  const ParsedLimitInputs in = parseLimitInputs(sObj, qObj, qdObj, qddObj, qdddObj);
  Matrix out;
  {
    nb::gil_scoped_release release;
    c.limitRatios(in.s, in.q, in.qd, in.qdd, in.qddd, out);
    vegam::detail::hasPhysicalRatios(out, in.s.size());
  }
  if (!in.batched) return nb::cast(Vector(out.col(0)));
  return columnsToArray(out);
}

nb::object evalConstraintOnTraj(const LinearConstraint& c, const Parameterizer& traj,
                                nb::handle timesArg) {
  const ArrayN times = toDoubleArray(timesArg, "times");
  const bool scalar = times.ndim() == 0;
  const Vector ts = toVector(times);
  Matrix out;
  {
    nb::gil_scoped_release release;
    out = c.limitRatios(traj, ts);
  }
  if (scalar) return nb::cast(Vector(out.col(0)));
  return columnsToArray(out);
}

template <class T>
nb::class_<T, LinearConstraint>& addJointLimitProperties(nb::class_<T, LinearConstraint>& cls,
                                                         bool bindPositionDependent = true) {
  cls.def("limits_at", &T::limitsAt, nb::arg("s"), "(lower, upper) bounds at path position `s`.")
      .def_prop_ro("dof", &T::dof, "Number of joints.");
  if (bindPositionDependent) {
    cls.def_prop_ro("is_position_dependent", &T::isPositionDependent,
                    "Whether the limits vary with the path position.");
  }
  cls.def_prop_ro("lower", &T::lowerLimit,
                  "Constant lower bounds (None when the limits vary with the path position).")
      .def_prop_ro("upper", &T::upperLimit,
                   "Constant upper bounds (None when the limits vary with the path position).");
  return cls;
}

template <class T>
nb::class_<T, LinearConstraint> bindJointBoundsConstraint(nb::module_& m, const char* name) {
  auto cls = nb::class_<T, LinearConstraint>(m, name).def(nb::init<const constraint::Limits&>(),
                                                          nb::arg("limits"));
  addJointLimitProperties(cls);
  return cls;
}

template <class T>
nb::class_<T, LinearConstraint> bindToolComponentConstraint(nb::module_& m, const char* name,
                                                            const char* kinematicsArg) {
  return nb::class_<T, LinearConstraint>(m, name)
      .def(nb::init<typename T::Kinematics, const constraint::Limits&, typename T::Axes>(),
           nb::arg(kinematicsArg), nb::arg("limits"), nb::arg("axes") = typename T::Axes())
      .def("limits_at", &T::limitsAt, nb::arg("s"), "(lower, upper) bounds at path position `s`.")
      .def_prop_ro("count", &T::count, "Number of bounded tool components.")
      .def_prop_ro("lower", &T::lowerLimit,
                   "Constant lower bounds (None when the limits vary with the path position).")
      .def_prop_ro("upper", &T::upperLimit,
                   "Constant upper bounds (None when the limits vary with the path position).")
      .def_prop_ro("axes", &T::axes, "Indices of the bounded tool components (empty = all).");
}

template <class T, bool HasDirections = true>
nb::class_<T, LinearConstraint> bindToolNormConstraint(nb::module_& m, const char* name,
                                                       const char* kinematicsArg,
                                                       int defaultDirections = 0,
                                                       const char* directionsDoc = nullptr,
                                                       bool bindPositionDependent = true) {
  auto cls = nb::class_<T, LinearConstraint>(m, name);
  if constexpr (HasDirections) {
    cls.def(nb::init<typename T::Kinematics, value_type, typename T::Axes, int>(),
            nb::arg(kinematicsArg), nb::arg("limit"), nb::arg("axes") = typename T::Axes(),
            nb::arg("directions") = defaultDirections)
        .def(nb::init<typename T::Kinematics, constraint::ScalarLimitFn, typename T::Axes, int>(),
             nb::arg(kinematicsArg), nb::arg("limit_fn"), nb::arg("axes") = typename T::Axes(),
             nb::arg("directions") = defaultDirections)
        .def_prop_ro("directions", &T::directions, directionsDoc);
  } else {
    (void)defaultDirections;
    (void)directionsDoc;
    cls.def(nb::init<typename T::Kinematics, value_type, typename T::Axes>(),
            nb::arg(kinematicsArg), nb::arg("limit"), nb::arg("axes") = typename T::Axes())
        .def(nb::init<typename T::Kinematics, constraint::ScalarLimitFn, typename T::Axes>(),
             nb::arg(kinematicsArg), nb::arg("limit_fn"), nb::arg("axes") = typename T::Axes());
  }
  cls.def("limit_at", &T::limitAt, nb::arg("s"), "Limit at path position `s`.");
  if (bindPositionDependent) {
    cls.def_prop_ro("is_position_dependent", &T::isPositionDependent,
                    "Whether the limit varies with the path position.");
  }
  cls.def_prop_ro("limit", &T::limit,
                  "Constant limit (None when it varies with the path position).")
      .def_prop_ro("axes", &T::axes, "Indices of the tool components in the norm (empty = all).");
  return cls;
}

}  // namespace

void bindConstraints(nb::module_& m) {
  auto linearConstraint = nb::class_<LinearConstraint, PyLinearConstraint>(
      m, "LinearConstraint",
      "Use a separate constraint instance for each order.\n\n"
      "Second-order subclasses can combine the following methods.\n\n"
      "- ``compute_xbound(path, gridpoints)`` -> (N, 2) bounds on x = sd^2\n"
      "- ``compute_ubound(path, gridpoints)`` -> (N, 2) bounds on u = sdd\n"
      "- ``compute_inequalities(path, gridpoints)`` -> (a, b, c, F, g)\n\n"
      "Alternatively, implement ``compute_constraint_params(path, gridpoints)`` returning a "
      ":class:`SecondOrderParams` (or 7-tuple ``(a, b, c, F, g, ubound, xbound)``).\n\n"
      "Third-order subclasses (TOPPRA3) implement "
      "``compute_third_order_params(s, q, qs, qss, qsss)`` returning a "
      ":class:`ThirdOrderParams` (or 6-tuple ``(Fa, Fb, Fc, Fe, Fd, G)``).\n\n"
      "For physical checks, ``compute_limit_ratios(s, q, qd, qdd, qddd)`` returns "
      "one or more nonnegative ratios per sample with 1 at the bound. Omit the method "
      "or consistently return ``None`` to "
      "check the discretized model. Override ``is_position_dependent`` and "
      "``has_static_part`` as needed.");
  PyLinearConstraint::setBaseType(linearConstraint.ptr());
  linearConstraint
      .def(nb::init<std::optional<int>, Eigen::Index, Eigen::Index, bool, bool, bool>(),
           nb::kw_only(), nb::arg("order") = nb::none(), nb::arg("nb_constraints") = 0,
           nb::arg("nb_variables") = 0, nb::arg("constant_f") = false,
           nb::arg("has_ubound") = false, nb::arg("has_xbound") = false,
           "Initialize a constraint written in Python. All structural flags are optional "
           "and automatically inferred from the implemented hooks or dataclass return.")
      .def_prop_ro("order", &LinearConstraint::order,
                   "Constraint order: 2 (velocity, acceleration, torque) or 3 (jerk, torque rate).")
      .def(
          "has_static_part",
          [](const LinearConstraint& c, const GeometricPath& path, const Vector& gridpoints) {
            // The trampoline dispatches to the Python override, which may call
            // super().has_static_part: call the base implementation for Python subclasses.
            if (dynamic_cast<const PyLinearConstraint*>(&c))
              return c.LinearConstraint::hasStaticPart(path, gridpoints);
            return c.hasStaticPart(path, gridpoints);
          },
          nb::arg("path"), nb::arg("gridpoints"),
          "Whether the constraint has a motion-independent part, such as gravity, at "
          "`gridpoints` of `path`. Override it (as a method, a property or a class attribute) "
          "when the static part does not show in the canonical coefficients.")
      .def(
          "limit_ratios",
          [](const LinearConstraint& c, const Parameterizer& traj, nb::handle times) {
            return evalConstraintOnTraj(c, traj, times);
          },
          nb::arg("trajectory"), nb::arg("times"),
          "Limit ratios along `trajectory` at `times` (scalar -> (k,), 1D -> (n, k)).")
      .def(
          "limit_ratios",
          [](const LinearConstraint& c, nb::handle s, nb::handle q, nb::handle qd, nb::handle qdd,
             nb::handle qddd) { return evalConstraintRatios(c, s, q, qd, qdd, qddd); },
          nb::arg("s") = 0.0, nb::arg("q") = nb::none(), nb::arg("qd") = nb::none(),
          nb::arg("qdd") = nb::none(), nb::arg("qddd") = nb::none(),
          "Limit ratios at a single sample (1D -> (k,)) or a batch (2D -> (n, k)). "
          "Omitted derivative arrays default to zeros. A single negative ratio per sample "
          "means that the constraint has no limit ratios.")
      .def(
          "max_limit_ratio",
          [](const LinearConstraint& c, const Parameterizer& traj, int samples_per_segment) {
            nb::gil_scoped_release release;
            return c.maxLimitRatio(traj, samples_per_segment);
          },
          nb::arg("trajectory"), nb::arg("samples_per_segment") = 16,
          "Peak limit ratio along `trajectory`, sampled at `samples_per_segment` points per "
          "trajectory interval (negative if uncheckable). Narrow limit changes between samples "
          "can be missed. For other sample times, take the maximum of limit_ratios.")
      .def_prop_ro(
          "is_position_dependent",
          [](const LinearConstraint& c) {
            // As for has_static_part: super().is_position_dependent gets the base value.
            if (dynamic_cast<const PyLinearConstraint*>(&c))
              return c.LinearConstraint::isPositionDependent();
            return c.isPositionDependent();
          },
          "Whether the limits vary with path position `s`.")
      .def("__repr__", &printRepr<LinearConstraint>);

  nb::class_<constraint::Limits>(
      m, "Limits",
      "Per-component limits [lower(s), upper(s)] of a constraint: constant or varying with s.")
      .def(nb::init<const Vector&, const Vector&>(), nb::arg("lower"), nb::arg("upper"))
      .def(nb::init<Eigen::Index, constraint::BoundsLimitFn>(), nb::arg("size"),
           nb::arg("limit_fn"))
      .def(
          "scaled",
          [](const constraint::Limits& self, constraint::ScalarLimitFn scaleFn) {
            return self.scaled(std::move(scaleFn));
          },
          nb::arg("scale_fn"),
          "These constant limits multiplied by the non-negative factor `scale_fn(s)`.")
      .def(
          "scaled",
          [](const constraint::Limits& self, const Vector& positions, const Vector& factors) {
            return self.scaled(positions, factors);
          },
          nb::arg("positions"), nb::arg("factors"),
          "These constant limits multiplied by a piecewise-linear scale at `(positions, factors)`.")
      .def_prop_ro("size", &constraint::Limits::size, "Number of limited components.")
      .def_prop_ro("varies", &constraint::Limits::varies,
                   "Whether the limits vary with the path position.");
  m.def(
      "_scaled_limits_batch",
      [](const constraint::Limits& limits, constraint::ScalarLimitFn scaleFn,
         std::function<Vector(const Vector&)> batchFn) {
        return vegam::detail::LimitsAccess::scaledWithBatch(
            limits, std::move(scaleFn),
            [fn = std::move(batchFn)](const Eigen::Ref<const Vector>& s, Vector& out) {
              out = fn(s);
            });
      },
      nb::arg("limits"), nb::arg("scale_fn"), nb::arg("batch_scale_fn"));
  m.def(
      "scaled_limit",
      [](value_type nominal, constraint::ScalarLimitFn scaleFn) {
        return constraint::scaledLimit(nominal, std::move(scaleFn));
      },
      nb::arg("nominal"), nb::arg("scale_fn"),
      "The limit `nominal * scale_fn(s)` (both non-negative).");
  m.def(
      "scaled_limit",
      [](value_type nominal, const Vector& positions, const Vector& factors) {
        return constraint::scaledLimit(nominal, positions, factors);
      },
      nb::arg("nominal"), nb::arg("positions"), nb::arg("factors"),
      "The limit `nominal` scaled piecewise-linearly at `(positions, factors)`.");

  bindJointBoundsConstraint<constraint::JointVelocity>(m, "JointVelocity");
  bindJointBoundsConstraint<constraint::JointAcceleration>(m, "JointAcceleration");
  bindJointBoundsConstraint<constraint::JointJerk>(m, "JointJerk");

  {
    auto cls =
        nb::class_<constraint::JointTorque, LinearConstraint>(
            m, "JointTorque", "Joint torque bounds for tau = inverse_dynamics(q, qd, qdd).")
            .def(nb::init<constraint::JointTorque::InverseDynamics, const constraint::Limits&>(),
                 nb::arg("inverse_dynamics"), nb::arg("limits"));
    addJointLimitProperties(cls);
  }

  {
    auto cls =
        nb::class_<constraint::JointTorqueRate, LinearConstraint>(
            m, "JointTorqueRate",
            "Joint torque-rate bounds lower(s) <= d(tau)/dt <= upper(s) (requires TOPPRA3).")
            .def(
                "__init__",
                [](constraint::JointTorqueRate* self, const constraint::Limits& limits,
                   constraint::JointTorqueRate::InverseDynamicsDot inv_dyn_dot,
                   constraint::JointTorqueRate::InverseDynamics inv_dyn) {
                  if (static_cast<bool>(inv_dyn_dot) == static_cast<bool>(inv_dyn))
                    throw std::invalid_argument(
                        "JointTorqueRate: provide exactly one of inverse_dynamics_dot or "
                        "inverse_dynamics.");
                  if (inv_dyn_dot)
                    new (self) constraint::JointTorqueRate(std::move(inv_dyn_dot), limits);
                  else
                    new (self) constraint::JointTorqueRate(std::move(inv_dyn), limits);
                },
                nb::arg("limits"), nb::kw_only(), nb::arg("inverse_dynamics_dot") = nb::none(),
                nb::arg("inverse_dynamics") = nb::none())
            .def("torque_rate", &constraint::JointTorqueRate::torqueRate, nb::arg("q"),
                 nb::arg("qd"), nb::arg("qdd"), nb::arg("qddd"),
                 "d(tau)/dt at (q, qd, qdd, qddd).");
    addJointLimitProperties(cls, /*bindPositionDependent=*/false);
  }

  bindToolComponentConstraint<constraint::ToolVelocity>(m, "ToolVelocity", "tool_velocity")
      .def("tool_velocity", &constraint::ToolVelocity::toolVelocity, nb::arg("q"), nb::arg("qd"),
           "The tool velocity function at (q, qd).");
  bindToolComponentConstraint<constraint::ToolAcceleration>(m, "ToolAcceleration",
                                                            "tool_acceleration")
      .def("tool_acceleration", &constraint::ToolAcceleration::toolAcceleration, nb::arg("q"),
           nb::arg("qd"), nb::arg("qdd"), "The tool acceleration function at (q, qd, qdd).");
  bindToolComponentConstraint<constraint::ToolJerk>(m, "ToolJerk", "tool_jerk")
      .def("tool_jerk", &constraint::ToolJerk::toolJerk, nb::arg("q"), nb::arg("qd"),
           nb::arg("qdd"), nb::arg("qddd"), "The tool jerk function at (q, qd, qdd, qddd).");

  bindToolNormConstraint<constraint::ToolVelocityNorm, false>(m, "ToolVelocityNorm",
                                                              "tool_velocity")
      .def("tool_velocity", &constraint::ToolVelocityNorm::toolVelocity, nb::arg("q"),
           nb::arg("qd"), "The tool velocity function at (q, qd).");

  bindToolNormConstraint<constraint::ToolAccelerationNorm>(
      m, "ToolAccelerationNorm", "tool_acceleration", 16,
      "Number of faces of the polygon approximating the norm ball.",
      /*bindPositionDependent=*/true)
      .def("tool_acceleration", &constraint::ToolAccelerationNorm::toolAcceleration, nb::arg("q"),
           nb::arg("qd"), nb::arg("qdd"), "The tool acceleration function at (q, qd, qdd).");

  bindToolNormConstraint<constraint::ToolJerkNorm>(
      m, "ToolJerkNorm", "tool_jerk", 32,
      "Number of faces of the polytope approximating the norm ball.",
      /*bindPositionDependent=*/false)
      .def("tool_jerk", &constraint::ToolJerkNorm::toolJerk, nb::arg("q"), nb::arg("qd"),
           nb::arg("qdd"), nb::arg("qddd"), "The tool jerk function at (q, qd, qdd, qddd).");
}

}  // namespace vegam::py
