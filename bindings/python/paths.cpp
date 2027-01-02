#include "common.hpp"

#include <nanobind/trampoline.h>

#include <algorithm>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "geometric_path/path_columns.hpp"

namespace vegam::py {
namespace {

// Borrowed type pointer for GeometricPath, set during bindPaths().
PyObject* g_geometricPathType = nullptr;

// Trampoline allowing geometric paths implemented in Python: subclasses only
// implement `__call__(self, path_positions, order=0)` and `path_interval`.
class PyGeometricPath : public GeometricPath {
 public:
#if NB_VERSION_MAJOR >= 3
  NB_TRAMPOLINE(GeometricPath);
#else
  NB_TRAMPOLINE(GeometricPath, 3);
#endif

  Vector evalSingle(value_type s, int order) const override {
    nb::gil_scoped_acquire gil;
    const nb::object fn = requireCallMethod();
    nb::object result = fn(s, order);
    nb::object arr = nb::module_::import_("numpy").attr("asarray")(result, "float64", "C");
    ArrayN view;
    if (!nb::try_cast(arr, view, false))
      throw std::invalid_argument("GeometricPath.__call__ must return a numeric array.");
    const Eigen::Index dim = order == 0 ? configSize() : dof();
    const bool scalar = dim == 1 && view.ndim() == 0;
    const bool vector = view.ndim() == 1 && static_cast<Eigen::Index>(view.shape(0)) == dim;
    if (!scalar && !vector)
      throw std::invalid_argument("GeometricPath.__call__ expected shape (" + std::to_string(dim) +
                                  (dim == 1 ? ",) or a scalar." : ",)."));
    return Eigen::Map<const Vector>(view.data(), dim);
  }

  Vectors eval(const Vector& positions, int order) const override {
    nb::gil_scoped_acquire gil;
    const ArrayN view = evalBatch(positions, order);
    const Eigen::Index dim = order == 0 ? configSize() : dof();
    Vectors out;
    out.reserve(positions.size());
    for (Eigen::Index i = 0; i < positions.size(); ++i)
      out.emplace_back(Eigen::Map<const Vector>(view.data() + i * dim, dim));
    return out;
  }

  void evalColumns(const Vector& positions, int order, Eigen::Ref<Matrix> out) const override {
    checkColumns(positions, order, out);
    nb::gil_scoped_acquire gil;
    const ArrayN view = evalBatch(positions, order);
    // C-contiguous (n, dim) has the same memory layout as column-major (dim, n).
    out = Eigen::Map<const Matrix>(view.data(), out.rows(), out.cols());
  }

  bool isConstant() const override {
    nb::gil_scoped_acquire gil;
    const nb::object val = subclassAttr(nb_trampoline.base(), g_geometricPathType, "is_constant");
    return val.is_valid() && nb::cast<bool>(val);
  }

  Bound pathInterval() const override {
    nb::gil_scoped_acquire gil;
    const nb::object val = subclassAttr(nb_trampoline.base(), g_geometricPathType, "path_interval");
    if (!val.is_valid()) {
      PyErr_SetString(PyExc_NotImplementedError,
                      "GeometricPath subclass must define the path_interval property.");
      throw nb::python_error();
    }
    nb::object arr = nb::module_::import_("numpy").attr("asarray")(val, "float64", "C");
    ArrayN view;
    if (!nb::try_cast(arr, view, false) || view.size() != 2)
      throw std::invalid_argument(
          "GeometricPath.path_interval must return a 2-element sequence [start, end].");
    return Bound(view.data()[0], view.data()[1]);
  }

 private:
  nb::object requireCallMethod() const {
    const nb::object fn = subclassAttr(nb_trampoline.base(), g_geometricPathType, "__call__");
    if (!fn.is_valid()) {
      PyErr_SetString(PyExc_NotImplementedError,
                      "GeometricPath subclass must implement __call__(path_positions, order=0).");
      throw nb::python_error();
    }
    return fn;
  }

  ArrayN evalBatch(const Vector& positions, int order) const {
    const nb::object fn = requireCallMethod();
    nb::object result = fn(positions, order);
    ArrayN view;
    if (!nb::try_cast(result, view, false)) {
      nb::object arr = nb::module_::import_("numpy").attr("asarray")(result, "float64", "C");
      if (!nb::try_cast(arr, view, false))
        throw std::invalid_argument("GeometricPath.__call__ must return a numeric array.");
    }
    const Eigen::Index n = positions.size();
    const Eigen::Index dim = order == 0 ? configSize() : dof();
    const bool flat = dim == 1 && view.ndim() == 1;
    const bool matrix = view.ndim() == 2 && static_cast<Eigen::Index>(view.shape(1)) == dim;
    if ((!flat && !matrix) || static_cast<Eigen::Index>(view.shape(0)) != n) {
      std::string expected = "(" + std::to_string(n) + ", " + std::to_string(dim) + ")";
      if (dim == 1) expected += " or (" + std::to_string(n) + ",)";
      throw std::invalid_argument("GeometricPath.__call__ expected shape " + expected + ".");
    }
    return view;
  }
};

void initPiecewisePoly(nb::handle self, PiecewisePolyPath&& path) {
  if (!nb::isinstance<PiecewisePolyPath>(self))
    throw nb::type_error("Expected a PiecewisePolyPath instance.");
  // Rebuilding a live instance in place would free coefficients that a trajectory holding this
  // path (through a shared_ptr) may be reading on another thread, and could change its dof.
  if (nb::inst_ready(self))
    throw nb::type_error("This path is already initialized; create a new instance instead.");
  new (nb::inst_ptr<PiecewisePolyPath>(self)) PiecewisePolyPath(std::move(path));
  nb::inst_mark_ready(self);
}

PiecewisePolyPathPtr makeCubicSpline(const WaypointColumns& waypoints,
                                     const std::optional<Vector>& path_positions,
                                     const BoundaryCond& bc_start, const BoundaryCond& bc_end) {
  BoundaryCondFull bc{bc_start, bc_end};
  if (waypoints.isMatrix()) {
    if (path_positions)
      return vegam::detail::PathColumns::cubicSpline(waypoints.cols(), *path_positions, bc);
    return vegam::detail::PathColumns::cubicSpline(waypoints.cols(), bc);
  }
  // An empty array of positions is invalid, not a request for chord-length positions.
  if (path_positions && path_positions->size() == 0)
    throw std::invalid_argument(
        "cubicSpline: waypoints and pathPositions must have the same size (>= 2).");
  return PiecewisePolyPath::cubicSpline(waypoints.fallback, path_positions.value_or(Vector()), bc);
}

PiecewisePolyPathPtr makeBlendedWaypoints(const WaypointColumns& waypoints, const Vector& tolerance,
                                          const BlendedWaypointsOptions& options) {
  if (waypoints.isMatrix())
    return vegam::detail::PathColumns::blendedWaypoints(waypoints.cols(), tolerance, options);
  return PiecewisePolyPath::blendedWaypoints(waypoints.fallback, tolerance, options);
}

// Matches toppra's ParametrizeSpline: assigns 5 s across near-zero velocity
// intervals, and discarded gridpoints still accumulate time for subsequent ones.
// Returns the sampled waypoints.
nb::object initToppraSpline(nb::handle self, const GeometricPath& path, nb::handle gridpointsArg,
                            nb::handle velocitiesArg) {
  const ArrayN gridArr = toDoubleArray(gridpointsArg, "gridpoints");
  const ArrayN velArr = toDoubleArray(velocitiesArg, "velocities");
  if (gridArr.ndim() != 1 || velArr.ndim() != 1)
    throw std::invalid_argument(
        "gridpoints and velocities must be one-dimensional arrays of the same length.");
  const Eigen::Index n = static_cast<Eigen::Index>(gridArr.size());
  if (n < 2 || static_cast<Eigen::Index>(velArr.size()) != n)
    throw std::invalid_argument("gridpoints and velocities must have the same length (>= 2).");
  const value_type* gridpoints = gridArr.data();
  const value_type* velocities = velArr.data();

  constexpr value_type tiny = 1e-8;
  Vector times(n), positions(n);
  times[0] = 0;
  positions[0] = gridpoints[0];
  Eigen::Index kept = 1;
  value_type time = 0;
  for (Eigen::Index i = 1; i < n; ++i) {
    const value_type speed = (velocities[i - 1] + velocities[i]) / 2;
    const value_type dt = speed > tiny ? (gridpoints[i] - gridpoints[i - 1]) / speed : 5;
    time += dt;
    if (dt >= tiny) {
      positions[kept] = gridpoints[i];
      times[kept++] = time;
    }
  }
  if (kept < n) positions.conservativeResize(kept);
  RowMajorMatrix waypoints(kept, path.configSize());
  PiecewisePolyPathPtr spline;
  {
    nb::gil_scoped_release release;
    const Bound interval = path.pathInterval();
    path.evalColumns(positions, 0, waypoints.transpose());
    const BoundaryCond start(1, path.evalSingle(interval[0], 1) * velocities[0]);
    const BoundaryCond end(1, path.evalSingle(interval[1], 1) * velocities[n - 1]);
    spline = vegam::detail::PathColumns::cubicSpline(waypoints.transpose(), times.head(kept),
                                                     {start, end});
  }
  initPiecewisePoly(self, std::move(*spline));
  return nb::cast(std::move(waypoints));
}

std::string boundaryCondTypeName(BoundaryCond::Type t) {
  switch (t) {
    case BoundaryCond::NotAKnot:
      return "not-a-knot";
    case BoundaryCond::Clamped:
      return "clamped";
    case BoundaryCond::Natural:
      return "natural";
    case BoundaryCond::Manual:
      return "manual";
  }
  return "unknown";
}

}  // namespace

void bindPaths(nb::module_& m) {
  auto geometricPath = nb::class_<GeometricPath, PyGeometricPath>(
      m, "GeometricPath",
      "A path q(s) in joint space, of path position s.\n\n"
      "To write a path in Python, subclass GeometricPath, call ``super().__init__(dof)`` "
      "(or ``super().__init__(config_size, dof)``), and implement ``__call__(self, "
      "path_positions, order=0)`` and the ``path_interval`` property. Return a vector for "
      "one position and a matrix with one row per position for a batch. For one output "
      "coordinate, a scalar and a flat array of length n are also accepted, respectively.");
  g_geometricPathType = geometricPath.ptr();
  geometricPath.def(nb::init<>())
      .def(nb::init<int>(), nb::arg("dof"))
      .def(nb::init<int, int>(), nb::arg("config_size"), nb::arg("dof"));
  bindEvalMethods<GeometricPath>(
      geometricPath, "path_positions", "Evaluate the path: scalar -> (dof,), 1D array -> (n, dof).",
      "Positions at `path_positions`: scalar -> (dof,), 1D -> (n, dof).",
      "First derivatives dq/ds at `path_positions`: scalar -> (dof,), 1D -> (n, dof).",
      "Second derivatives at `path_positions`: scalar -> (dof,), 1D -> (n, dof).",
      "Third derivatives at `path_positions`: scalar -> (dof,), 1D -> (n, dof).");
  geometricPath
      .def(
          "propose_gridpoints",
          [](const GeometricPath& p, double max_err_threshold, int max_iteration,
             double max_seg_length, int min_nb_points, std::optional<Vector> initial_gridpoints) {
            return p.proposeGridpoints(
                max_err_threshold, max_iteration, max_seg_length, min_nb_points,
                initial_gridpoints ? std::move(*initial_gridpoints) : Vector());
          },
          nb::arg("max_err_threshold") = 1e-4, nb::arg("max_iteration") = 100,
          nb::arg("max_seg_length") = 0.0, nb::arg("min_nb_points") = 100,
          nb::arg("initial_gridpoints") = nb::none(),
          "Bisect `initial_gridpoints` (None: the path interval) until the interpolation "
          "error is at most `max_err_threshold` and segments are at most `max_seg_length` long "
          "(default 5% of the path interval), then halve every interval until there are at "
          "least `min_nb_points` points.")
      .def_prop_ro(
          "path_interval",
          [](const GeometricPath& p) {
            const Bound b = p.pathInterval();
            return Vector(b.transpose());
          },
          "[start, end] of the path positions.")
      .def_prop_ro("is_constant", &GeometricPath::isConstant,
                   "Set ``is_constant = True`` for a custom path that holds one configuration "
                   "over its entire interval. The planner cannot infer this from samples.")
      .def_prop_ro("length", &GeometricPath::length, "Length of the path interval (end - start).")
      .def_prop_ro("dof", &GeometricPath::dof, "Size of the derivatives of q(s).")
      .def_prop_ro("config_size", &GeometricPath::configSize, "Size of a configuration q(s).")
      .def("__repr__", [](nb::handle self) {
        const auto& p = nb::cast<const GeometricPath&>(self);
        std::ostringstream os;
        os << nb::cast<std::string>(self.type().attr("__name__")) << "(dof=" << p.dof();
        if (p.configSize() != p.dof()) os << ", config_size=" << p.configSize();
        try {
          const Bound b = p.pathInterval();
          os << ", interval=[" << b[0] << ", " << b[1] << "]";
        } catch (...) {
        }
        os << ")";
        return os.str();
      });

  nb::class_<BoundaryCond> bcClass(
      m, "BoundaryCond",
      "Boundary condition of a cubic spline: BoundaryCond.Type / 'not-a-knot' / 'clamped' / "
      "'natural', or the value of the derivative of a given order (1 or 2).");
  withIntConversion(nb::enum_<BoundaryCond::Type>(bcClass, "Type", "Kind of boundary condition.")
                        .value("NotAKnot", BoundaryCond::NotAKnot)
                        .value("Clamped", BoundaryCond::Clamped)
                        .value("Natural", BoundaryCond::Natural)
                        .value("Manual", BoundaryCond::Manual));
  bcClass.def(nb::init<>())
      .def(nb::init_implicit<BoundaryCond::Type>(), nb::arg("type"))
      .def(nb::init_implicit<const std::string&>(), nb::arg("type"))
      .def(nb::init<int, const Vector&>(), nb::arg("order"), nb::arg("values"))
      .def_ro("type", &BoundaryCond::type, "Kind of condition.")
      .def_ro("order", &BoundaryCond::order, "Order of the derivative given (Manual only).")
      .def_ro("values", &BoundaryCond::values,
              "Values of that derivative, per joint (Manual only).")
      .def(nb::self == nb::self)
      .def(nb::self != nb::self)
      .def("__repr__", [](const BoundaryCond& bc) {
        std::ostringstream os;
        if (bc.type == BoundaryCond::Manual)
          os << "BoundaryCond(order=" << bc.order << ", values=" << optVectorRepr(bc.values) << ")";
        else
          os << "BoundaryCond('" << boundaryCondTypeName(bc.type) << "')";
        return os.str();
      });

  const BlendedWaypointsOptions blendDefaults;
  auto blendOpts = nb::class_<BlendedWaypointsOptions>(
      m, "BlendedWaypointsOptions", "Options for PiecewisePolyPath.blended_waypoints.");
  blendOpts
      .def(
          "__init__",
          [](BlendedWaypointsOptions* self, std::optional<Vector> lower_bound,
             std::optional<Vector> upper_bound, value_type collinear_tolerance,
             value_type duplicate_tolerance) {
            new (self) BlendedWaypointsOptions();
            if (lower_bound) self->lower_bound = std::move(*lower_bound);
            if (upper_bound) self->upper_bound = std::move(*upper_bound);
            self->collinear_tolerance = collinear_tolerance;
            self->duplicate_tolerance = duplicate_tolerance;
          },
          nb::arg("lower_bound") = nb::none(), nb::arg("upper_bound") = nb::none(),
          nb::arg("collinear_tolerance") = blendDefaults.collinear_tolerance,
          nb::arg("duplicate_tolerance") = blendDefaults.duplicate_tolerance)
      .def(nb::init<const BlendedWaypointsOptions&>(), nb::arg("other"))
      .def_rw("collinear_tolerance", &BlendedWaypointsOptions::collinear_tolerance,
              "Collapse interior collinear corners within this distance (0 keeps all "
              "non-duplicates).")
      .def_rw("duplicate_tolerance", &BlendedWaypointsOptions::duplicate_tolerance,
              "Collapse consecutive waypoints within this fraction of total path length, capped "
              "by the minimum blend tolerance (0 collapses only within 1e-12 of total path "
              "length).")
      .def(nb::self == nb::self)
      .def(nb::self != nb::self)
      .def("__repr__", [](const BlendedWaypointsOptions& o) {
        std::ostringstream os;
        os << "BlendedWaypointsOptions(lower_bound=" << optVectorRepr(o.lower_bound)
           << ", upper_bound=" << optVectorRepr(o.upper_bound)
           << ", collinear_tolerance=" << o.collinear_tolerance
           << ", duplicate_tolerance=" << o.duplicate_tolerance << ")";
        return os.str();
      });
  bindOptionalVectorProp(blendOpts, "lower_bound", &BlendedWaypointsOptions::lower_bound,
                         "Optional per-joint lower position bounds (None or size dof).");
  bindOptionalVectorProp(blendOpts, "upper_bound", &BlendedWaypointsOptions::upper_bound,
                         "Optional per-joint upper position bounds (None or size dof).");

  {
    const PathSmoothingOptions d;
    auto smoothOpts =
        nb::class_<PathSmoothingOptions>(m, "PathSmoothingOptions", "Options for smooth_path.");
    smoothOpts
        .def(
            "__init__",
            [](PathSmoothingOptions* self, int samples, int max_iterations, value_type tolerance,
               std::optional<Vector> lower_bound, std::optional<Vector> upper_bound) {
              new (self) PathSmoothingOptions();
              self->samples = samples;
              self->max_iterations = max_iterations;
              self->tolerance = tolerance;
              if (lower_bound) self->lower_bound = std::move(*lower_bound);
              if (upper_bound) self->upper_bound = std::move(*upper_bound);
            },
            nb::arg("samples") = d.samples, nb::arg("max_iterations") = d.max_iterations,
            nb::arg("tolerance") = d.tolerance, nb::arg("lower_bound") = nb::none(),
            nb::arg("upper_bound") = nb::none())
        .def(nb::init<const PathSmoothingOptions&>(), nb::arg("other"))
        .def_rw("samples", &PathSmoothingOptions::samples,
                "Uniform intervals when no samples are given (0 = automatic).")
        .def_rw("max_iterations", &PathSmoothingOptions::max_iterations,
                "Maximum number of projected Newton iterations.")
        .def_rw("tolerance", &PathSmoothingOptions::tolerance,
                "Convergence tolerance of the solver.")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def("__repr__", [](const PathSmoothingOptions& o) {
          std::ostringstream os;
          os << "PathSmoothingOptions(samples=" << o.samples
             << ", max_iterations=" << o.max_iterations << ", tolerance=" << o.tolerance
             << ", lower_bound=" << optVectorRepr(o.lower_bound)
             << ", upper_bound=" << optVectorRepr(o.upper_bound) << ")";
          return os.str();
        });
    bindOptionalVectorProp(smoothOpts, "lower_bound", &PathSmoothingOptions::lower_bound,
                           "Optional per-joint lower position bounds (None or size dof).");
    bindOptionalVectorProp(smoothOpts, "upper_bound", &PathSmoothingOptions::upper_bound,
                           "Optional per-joint upper position bounds (None or size dof).");
  }

  nb::class_<PiecewisePolyPath, GeometricPath>(
      m, "PiecewisePolyPath",
      "A piecewise polynomial path: splines, and straight lines with blends.\n\n"
      "To write a custom path in Python, subclass ``GeometricPath`` instead; overriding "
      "``__call__`` on a ``PiecewisePolyPath`` subclass is ignored by the C++ solvers.")
      .def(
          "__init__",
          [](PiecewisePolyPath* self, const Matrices& coefficients, const Vector& breakpoints) {
            new (self) PiecewisePolyPath(
                coefficients, std::vector<value_type>(breakpoints.data(),
                                                      breakpoints.data() + breakpoints.size()));
          },
          nb::arg("coefficients"), nb::arg("breakpoints"),
          "From the coefficients of each segment (rows in scipy PPoly order, one column per "
          "joint) and the breakpoints (one more than segments, increasing).")
      .def(nb::init<const Matrices&, std::vector<value_type>, Vector>(), nb::arg("coefficients"),
           nb::arg("breakpoints"), nb::arg("waypoint_positions"))
      .def("__reduce__",
           [](nb::handle self) {
             const auto& p = nb::cast<const PiecewisePolyPath&>(self);
             auto restore = nb::module_::import_("vegam.interpolator").attr("_restore_polynomial");
             return nb::make_tuple(restore,
                                   nb::make_tuple(self.type(), vegam::detail::segmentMatrices(p),
                                                  p.breakpoints(), p.waypointPositions()),
                                   nb::getattr(self, "__dict__", nb::none()));
           })
      .def_static(
          "cubic_spline", &makeCubicSpline, nb::arg("waypoints"),
          nb::arg("path_positions") = nb::none(),
          nb::arg("bc_start").sig("BoundaryCond('not-a-knot')") = BoundaryCond("not-a-knot"),
          nb::arg("bc_end").sig("BoundaryCond('not-a-knot')") = BoundaryCond("not-a-knot"),
          "C2 cubic spline through `waypoints` at `path_positions` (defaults to normalized "
          "chord-length knots on [0, 1]).")
      .def_static("cubic_hermite_spline", &PiecewisePolyPath::cubicHermiteSpline,
                  nb::arg("waypoints"), nb::arg("derivatives"), nb::arg("path_positions"),
                  "C1 cubic Hermite spline through `waypoints` with `derivatives` dq/ds at "
                  "`path_positions`.")
      .def_static(
          "blended_waypoints",
          [](const WaypointColumns& waypoints, value_type tolerance,
             const BlendedWaypointsOptions& options) {
            return makeBlendedWaypoints(waypoints, Vector::Constant(1, tolerance), options);
          },
          nb::arg("waypoints"), nb::arg("tolerance"),
          nb::arg("options").sig("BlendedWaypointsOptions()") = BlendedWaypointsOptions(),
          "Same `tolerance` for every joint.")
      .def_static("blended_waypoints", &makeBlendedWaypoints, nb::arg("waypoints"),
                  nb::arg("tolerance"),
                  nb::arg("options").sig("BlendedWaypointsOptions()") = BlendedWaypointsOptions(),
                  "Straight lines through `waypoints` with C2 corner blends staying within "
                  "`tolerance` (strictly positive scalar or per-joint; inf = limited by segment "
                  "lengths only). Waypoint positions are available on `.waypoint_positions`.")
      .def_prop_ro("coefficients", &vegam::detail::segmentMatrices,
                   "Coefficients of each segment (rows in scipy PPoly order).")
      .def_prop_ro(
          "breakpoints",
          [](const PiecewisePolyPath& p) {
            const auto& b = p.breakpoints();
            return Vector(Eigen::Map<const Vector>(b.data(), static_cast<Eigen::Index>(b.size())));
          },
          "Path positions of the segment ends (one more than segments).")
      .def_prop_ro("waypoint_positions", &PiecewisePolyPath::waypointPositions,
                   "Path positions s of the input waypoints (empty if constructed from raw "
                   "coefficients).")
      .def_prop_ro("degree", &PiecewisePolyPath::degree, "Polynomial degree of the segments.")
      .def("segment", &PiecewisePolyPath::segment, nb::arg("s0"), nb::arg("s1"),
           "The part of the path between two path positions, with the same "
           "parameterization and the breakpoints in between.")
      .def(
          "derivative_jump",
          [](const PiecewisePolyPath& p, int order) { return p.derivativeJump(order); },
          nb::arg("order"),
          "Largest jump of the derivative of the given order at the breakpoints, "
          "relative to the magnitude of that derivative (0 when continuous).")
      .def("bounds", &PiecewisePolyPath::bounds, nb::call_guard<nb::gil_scoped_release>(),
           "Return the exact attained per-joint `(lower, upper)` position range over "
           "`path_interval` (computed analytically per segment, not sampled).")
      .def("__repr__", [](nb::handle self) {
        const auto& p = nb::cast<const PiecewisePolyPath&>(self);
        const Bound b = p.pathInterval();
        std::ostringstream os;
        os << nb::cast<std::string>(self.type().attr("__name__")) << "(dof=" << p.dof()
           << ", degree=" << p.degree() << ", segments=" << p.numSegments() << ", interval=["
           << b[0] << ", " << b[1] << "])";
        return os.str();
      });

  m.def(
      "_init_cubic_spline",
      [](nb::handle self, const WaypointColumns& waypoints,
         const std::optional<Vector>& path_positions, const BoundaryCond& bc_start,
         const BoundaryCond& bc_end) {
        auto spline = makeCubicSpline(waypoints, path_positions, bc_start, bc_end);
        initPiecewisePoly(self, std::move(*spline));
      },
      nb::arg("self"), nb::arg("waypoints"), nb::arg("path_positions").none(), nb::arg("bc_start"),
      nb::arg("bc_end"));
  m.def("_init_toppra_spline", &initToppraSpline, nb::arg("self"), nb::arg("path"),
        nb::arg("gridpoints"), nb::arg("velocities"));
  m.def(
      "_init_blended_path",
      [](nb::handle self, const WaypointColumns& waypoints, const Vector& tolerance,
         const BlendedWaypointsOptions& options) {
        auto path = makeBlendedWaypoints(waypoints, tolerance, options);
        initPiecewisePoly(self, std::move(*path));
      },
      nb::arg("self"), nb::arg("waypoints"), nb::arg("tolerance"), nb::arg("options"));

  m.def(
      "unique_waypoint_indices",
      [](const WaypointColumns& waypoints, const Vector& tolerance) {
        std::vector<std::size_t> indices;
        if (waypoints.isMatrix()) {
          indices = detail::uniqueWaypointIndices(waypoints.cols(), tolerance);
        } else {
          removeDuplicateWaypoints(waypoints.fallback, tolerance, &indices);
        }
        Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 1> out(indices.size());
        std::copy(indices.begin(), indices.end(), out.data());
        return out;
      },
      nb::arg("waypoints"), nb::arg("tolerance"),
      "Indices of the waypoints kept by remove_duplicate_waypoints (`tolerance`: size 1 or "
      "dof).");

  m.def(
      "smooth_path",
      [](const GeometricPathPtr& path, value_type tolerance, std::optional<Vector> samples,
         const PathSmoothingOptions& options) {
        return smoothPath(path, tolerance, samples ? std::move(*samples) : Vector(), options);
      },
      nb::arg("path"), nb::arg("tolerance"), nb::arg("samples") = nb::none(),
      nb::arg("options").sig("PathSmoothingOptions()") = PathSmoothingOptions());
  m.def(
      "smooth_path",
      [](const GeometricPathPtr& path, const Vector& tolerance, std::optional<Vector> samples,
         const PathSmoothingOptions& options) {
        return smoothPath(path, tolerance, samples ? std::move(*samples) : Vector(), options);
      },
      nb::arg("path"), nb::arg("tolerance"), nb::arg("samples") = nb::none(),
      nb::arg("options").sig("PathSmoothingOptions()") = PathSmoothingOptions(),
      "Smooth a path within a finite non-negative tube `tolerance` (scalar or per-joint; "
      "0 keeps a joint exact, inf is rejected). Endpoints and end derivatives are preserved.");
}

}  // namespace vegam::py
