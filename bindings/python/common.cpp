#include "common.hpp"

namespace vegam::py {

bool hasSubclassAttr(nb::handle self, PyObject* baseType, const char* attr) {
  nb::handle cls = self.type();
  nb::tuple mro = nb::cast<nb::tuple>(cls.attr("__mro__"));
  for (nb::handle entry : mro) {
    if (entry.ptr() == baseType) break;
    // A class exposes __dict__ as a mappingproxy, not a PyDict.
    nb::mapping d = nb::borrow<nb::mapping>(entry.attr("__dict__"));
    if (d.contains(attr)) return true;
  }
  nb::object instDict = nb::getattr(self, "__dict__", nb::none());
  return nb::isinstance<nb::dict>(instDict) && nb::borrow<nb::dict>(instDict).contains(attr);
}

nb::object subclassAttr(nb::handle self, PyObject* baseType, const char* attr) {
  if (hasSubclassAttr(self, baseType, attr)) return nb::getattr(self, attr);
  return nb::object();
}

ArrayN toDoubleArray(nb::handle s, const char* name) {
  ArrayN out;
  if (nb::try_cast(s, out, false)) {
    if (out.ndim() <= 1) return out;
    throw nb::value_error(
        (std::string(name) + " must be a scalar or a one-dimensional array").c_str());
  }
  nb::object array;
  try {
    array = nb::module_::import_("numpy").attr("asarray")(s, "float64", "C");
  } catch (nb::python_error&) {
    throw nb::type_error(
        (std::string(name) + " must be a scalar or a one-dimensional array").c_str());
  }
  if (!nb::try_cast(array, out, false))
    throw nb::type_error(
        (std::string(name) + " must be a scalar or a one-dimensional array").c_str());
  if (out.ndim() > 1)
    throw nb::value_error(
        (std::string(name) + " must be a scalar or a one-dimensional array").c_str());
  return out;
}

Vector toVector(const ArrayN& a) {
  return Eigen::Map<const Vector>(a.data(), static_cast<Eigen::Index>(a.size()));
}

nb::object toArray(const Vectors& v, Eigen::Index dof) {
  const size_t rows = v.size(), cols = static_cast<size_t>(dof);
  auto* data = new value_type[rows * cols > 0 ? rows * cols : 1];
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<value_type*>(p); });
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) data[i * cols + j] = v[i][static_cast<Eigen::Index>(j)];
  return NumpyArray2(data, {rows, cols}, owner).cast();
}

nb::object columnsToArray(const Eigen::Ref<const Matrix>& m) {
  const size_t rows = static_cast<size_t>(m.rows()), n = static_cast<size_t>(m.cols());
  auto* data = new value_type[rows * n > 0 ? rows * n : 1];
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<value_type*>(p); });
  Eigen::Map<Matrix>(data, m.rows(), m.cols()) = m;
  return NumpyArray2(data, {n, rows}, owner).cast();
}

std::string boolStr(bool v) { return v ? "True" : "False"; }

std::string optVectorRepr(const Vector& v) {
  if (v.size() == 0) return "None";
  std::ostringstream os;
  os << "[";
  for (Eigen::Index i = 0; i < v.size(); ++i) os << (i ? ", " : "") << v[i];
  os << "]";
  return os.str();
}

}  // namespace vegam::py
