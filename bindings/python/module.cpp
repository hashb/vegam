// Python bindings of the vegam C++ library (module vegam._vegam), written with
// nanobind. The native Python API is implemented on top of it in python/vegam.
#include "common.hpp"

NB_MODULE(_vegam, m) {
  m.doc() =
      "vegam: time-optimal path parameterization for robots with joint, tool, "
      "torque, and custom constraints up to third order (C++ core).";
  m.attr("__version__") = VEGAM_VERSION;
  // Plans and algorithms hold the Python paths, constraints and callbacks
  // they are given (std::shared_ptr, std::function), which the garbage
  // collector cannot see through: a plan result of a Python path kept in a
  // module global is a cycle that Python breaks only after nanobind's leak
  // check at exit, which would then report leaks that are not.
  nanobind::set_leak_warnings(false);

  vegam::py::bindPaths(m);
  vegam::py::bindParameterizers(m);
  vegam::py::bindConstraints(m);
  vegam::py::bindAlgorithms(m);
}
