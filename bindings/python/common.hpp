#pragma once

// Shared nanobind configuration, custom Eigen/NumPy type casters, and utilities
// for the vegam._vegam Python extension. Every translation unit in bindings/python/
// must include this header first so that all custom type_caster specializations
// are visible consistently (avoiding ODR violations).

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vegam/all.hpp>

namespace vegam::py {

namespace nb = nanobind;

using RowMajorMatrix = Eigen::Matrix<value_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ArrayN = nb::ndarray<const value_type, nb::c_contig, nb::device::cpu>;
using NumpyArray2 = nb::ndarray<nb::numpy, value_type, nb::ndim<2>>;

// View a C-contiguous 2D float64 NumPy array as a (dof, n) column matrix with
// zero copy, falling back to sequence conversion for lists/tuples/ragged input.
struct WaypointColumns {
  using Array2 = nb::ndarray<const value_type, nb::c_contig, nb::ndim<2>, nb::device::cpu>;
  Array2 view;
  Vectors fallback;

  bool isMatrix() const { return view.is_valid(); }
  Eigen::Map<const Matrix> cols() const {
    return Eigen::Map<const Matrix>(view.data(), static_cast<Eigen::Index>(view.shape(1)),
                                    static_cast<Eigen::Index>(view.shape(0)));
  }
};

}  // namespace vegam::py

// Convert vegam vectors and matrices from any numpy.asarray-compatible input
// (lists, tuples, arrays) and back to NumPy arrays. Fast-path through
// nanobind's Eigen Ref caster for objects exposing the buffer protocol/DLPack,
// falling back to numpy.asarray otherwise.
namespace nanobind::detail {

template <typename T>
struct vegam_eigen_caster {
  using Ref = Eigen::Ref<const T>;
  using RefCaster = make_caster<Ref>;
  static constexpr bool IsVector = T::IsVectorAtCompileTime;

  NB_TYPE_CASTER(T, io_name("numpy.typing.ArrayLike", "numpy.typing.NDArray[numpy.float64]"))

  bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
    if (load(src, flags, cleanup)) return true;
    if (!(flags & (uint32_t)cast_flags::convert) || src.is_none()) return false;
    // Convert Python sequences (or 1xN / Nx1 vectors) via numpy.asarray and reshape for Eigen.
    object array;
    try {
      object numpy = module_::import_("numpy");
      array = numpy.attr("asarray")(src, "float64");
      const size_t ndim = cast<size_t>(array.attr("ndim"));
      if (IsVector && ndim == 2) {
        const auto shape = cast<std::pair<size_t, size_t>>(array.attr("shape"));
        if (shape.first != 1 && shape.second != 1) return false;
        array = array.attr("reshape")(-1);
      } else if (!IsVector && ndim == 1) {
        array = array.attr("reshape")(-1, 1);  // promote 1D array to column vector
      }
    } catch (...) {  // Conversion failed; suppress the Python error so nanobind can try overloads.
      return false;
    }
    return load(array, flags, cleanup);
  }

  // Arrays returned by reference (the members of a C++ object) are views
  // that keep the object alive; large rvalue vectors are moved without copy.
  template <typename T2>
  static handle from_cpp(T2&& v, rv_policy policy, cleanup_list* cleanup) noexcept {
    if constexpr (!std::is_lvalue_reference_v<T2> &&
                  !std::is_const_v<std::remove_reference_t<T2>> && IsVector &&
                  T::SizeAtCompileTime == Eigen::Dynamic) {
      if (static_cast<size_t>(v.size()) >= 1024 / sizeof(vegam::value_type)) {
        auto* owned = new T(std::move(v));
        object owner = capsule(owned, [](void* p) noexcept { delete static_cast<T*>(p); });
        const size_t shape[1] = {static_cast<size_t>(owned->size())};
        using OutArray = ndarray<numpy, vegam::value_type, ndim<1>>;
        return make_caster<OutArray>::from_cpp(OutArray(owned->data(), 1, shape, owner),
                                               rv_policy::reference, cleanup);
      }
    }
    if constexpr (!std::is_lvalue_reference_v<T2>) {
      policy = rv_policy::copy;
    } else if (policy != rv_policy::reference && policy != rv_policy::reference_internal) {
      policy = rv_policy::copy;
    }
    return RefCaster::from_cpp(Ref(v), policy, cleanup);
  }

 private:
  bool load(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
    RefCaster caster;
    if (!caster.from_python(src, flags & ~(uint32_t)cast_flags::manual, cleanup)) return false;
    value = caster.operator Ref();
    return true;
  }
};

template <>
struct type_caster<vegam::Vector> : vegam_eigen_caster<vegam::Vector> {};
template <>
struct type_caster<vegam::Matrix> : vegam_eigen_caster<vegam::Matrix> {};
template <>
struct type_caster<vegam::Bound> : vegam_eigen_caster<vegam::Bound> {};

// Convert a whole NumPy waypoint or coefficient array in one pass. Keep
// nanobind's sequence conversion for lists, tuples and ragged inputs.
template <typename T>
struct path_array_caster : list_caster<std::vector<T>, T> {
  bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
    constexpr bool vectors = std::is_same_v<T, vegam::Vector>;
    using Array = ndarray<const vegam::value_type, c_contig, ndim<vectors ? 2 : 3>, device::cpu>;
    const uint32_t arrayFlags = flags & ~(uint32_t)cast_flags::accepts_none;
    make_caster<Array> caster;
    if (!caster.from_python(src, arrayFlags, cleanup))
      return list_caster<std::vector<T>, T>::from_python(src, flags, cleanup);

    const Array& a = caster.value;
    const size_t rows = a.shape(1);
    this->value.clear();
    this->value.reserve(a.shape(0));
    for (size_t i = 0; i < a.shape(0); ++i) {
      if constexpr (vectors) {
        this->value.emplace_back(Eigen::Map<const vegam::Vector>(a.data() + i * rows, rows));
      } else {
        const size_t cols = a.shape(2);
        this->value.emplace_back(
            Eigen::Map<const vegam::py::RowMajorMatrix>(a.data() + i * rows * cols, rows, cols));
      }
    }
    return true;
  }
};

template <>
struct type_caster<vegam::Vectors> : path_array_caster<vegam::Vector> {};
template <>
struct type_caster<vegam::Matrices> : path_array_caster<vegam::Matrix> {};

template <>
struct type_caster<vegam::py::WaypointColumns> {
  NB_TYPE_CASTER(vegam::py::WaypointColumns, const_name("numpy.typing.ArrayLike"))

  bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
    const uint32_t arrayFlags = flags & ~(uint32_t)cast_flags::accepts_none;
    make_caster<vegam::py::WaypointColumns::Array2> arrayCaster;
    if (arrayCaster.from_python(src, arrayFlags, cleanup)) {
      value.view = arrayCaster.value;
      return true;
    }
    list_caster<vegam::Vectors, vegam::Vector> listCaster;
    if (!listCaster.from_python(src, arrayFlags, cleanup)) return false;
    value.fallback = std::move(listCaster.value);
    return true;
  }
};

}  // namespace nanobind::detail

namespace vegam::py {

// Look above `baseType` in the MRO, then check instance attributes. GIL must be held.
bool hasSubclassAttr(nb::handle self, PyObject* baseType, const char* attr);
nb::object subclassAttr(nb::handle self, PyObject* baseType, const char* attr);

// Convert scalar or 1D array argument to a C-contiguous float64 ndarray view.
ArrayN toDoubleArray(nb::handle s, const char* name);
Vector toVector(const ArrayN& a);

// Vectors -> numpy array of shape (n, dof).
nb::object toArray(const Vectors& v, Eigen::Index dof);

// Column-major matrix (rows x n) -> numpy array of shape (n, rows).
nb::object columnsToArray(const Eigen::Ref<const Matrix>& m);

// Evaluate a GeometricPath or Parameterizer: scalar -> (dim,), 1D array -> (n, dim).
template <class T>
nb::object evalObject(const T& obj, nb::handle arg, int order, const char* argName) {
  auto evalScalar = [&](value_type val) {
    Vector out;
    {
      nb::gil_scoped_release release;
      out = obj.evalSingle(val, order);
    }
    return nb::cast(std::move(out));
  };
  if (PyFloat_Check(arg.ptr())) {
    const value_type val = PyFloat_AsDouble(arg.ptr());
    if (val == -1.0 && PyErr_Occurred()) nb::raise_python_error();
    return evalScalar(val);
  }
  if (PyLong_CheckExact(arg.ptr())) {
    const value_type val = PyLong_AsDouble(arg.ptr());
    if (val == -1.0 && PyErr_Occurred()) nb::raise_python_error();
    return evalScalar(val);
  }
  const ArrayN positions = toDoubleArray(arg, argName);
  if (positions.ndim() == 0) return evalScalar(*positions.data());
  const Vector ss = toVector(positions);
  RowMajorMatrix out(ss.size(), order == 0 ? obj.configSize() : obj.dof());
  {
    nb::gil_scoped_release release;
    obj.evalColumns(ss, order, out.transpose());
  }
  return nb::cast(std::move(out));
}

// Bind __call__, eval, evald, evaldd, evalddd on GeometricPath / Parameterizer.
template <class T, class Cls>
void bindEvalMethods(Cls& cls, const char* argName, const char* callDoc, const char* evalDoc,
                     const char* evaldDoc, const char* evalddDoc, const char* evaldddDoc) {
  cls.def(
         "__call__",
         [argName](const T& o, nb::handle x, int order) {
           return evalObject(o, x, order, argName);
         },
         nb::arg(argName), nb::arg("order") = 0, callDoc)
      .def(
          "eval", [argName](const T& o, nb::handle x) { return evalObject(o, x, 0, argName); },
          nb::arg(argName), evalDoc)
      .def(
          "evald", [argName](const T& o, nb::handle x) { return evalObject(o, x, 1, argName); },
          nb::arg(argName), evaldDoc)
      .def(
          "evaldd", [argName](const T& o, nb::handle x) { return evalObject(o, x, 2, argName); },
          nb::arg(argName), evalddDoc)
      .def(
          "evalddd", [argName](const T& o, nb::handle x) { return evalObject(o, x, 3, argName); },
          nb::arg(argName), evaldddDoc);
}

// Bind a Vector field that represents unset as None in Python (and empty Vector in C++).
template <class T, class Cls>
void bindOptionalVectorProp(Cls& cls, const char* name, Vector T::*member, const char* doc) {
  cls.def_prop_rw(
      name,
      [member](const T& o) -> std::optional<Vector> {
        const Vector& v = o.*member;
        if (v.size() == 0) return std::nullopt;
        return v;
      },
      [member](T& o, std::optional<Vector> v) { o.*member = v ? std::move(*v) : Vector(); }, doc);
}

template <class T>
std::string printRepr(const T& c) {
  std::ostringstream os;
  c.print(os);
  return os.str();
}

// nanobind enumerations are Python enum.Enum classes; int() and operator.index() give their value.
template <class E>
nb::enum_<E>& withIntConversion(nb::enum_<E>& e) {
  e.def("__int__", [](E v) { return static_cast<int>(v); });
  e.def("__index__", [](E v) { return static_cast<int>(v); });
  return e;
}

std::string boolStr(bool v);
std::string optVectorRepr(const Vector& v);

// Module registration entry points (called in dependency order from module.cpp).
void bindPaths(nb::module_& m);
void bindParameterizers(nb::module_& m);
void bindConstraints(nb::module_& m);
void bindAlgorithms(nb::module_& m);

}  // namespace vegam::py
