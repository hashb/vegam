#include "py_linear_constraint.hpp"

#include <stdexcept>
#include <string>

namespace vegam::py {
namespace {

// Invoke a helper in vegam._custom_constraint (GIL must be held), translating
// _ConstraintInputError into std::invalid_argument so C++ solvers report
// ERR_INVALID_INPUT while user callback exceptions propagate as ERR_UNKNOWN.
template <typename... Args>
nb::object callHelper(const char* name, Args&&... args) {
  nb::module_ mod = nb::module_::import_("vegam._custom_constraint");
  try {
    return mod.attr(name)(std::forward<Args>(args)...);
  } catch (nb::python_error& e) {
    if (e.matches(mod.attr("_ConstraintInputError")))
      throw std::invalid_argument(nb::cast<std::string>(nb::str(e.value())));
    throw;
  }
}

void unpackRows(nb::handle obj, size_t n, size_t cols, Vectors& out) {
  const auto arr = nb::cast<ArrayN>(obj);
  out.resize(n);
  for (size_t i = 0; i < n; ++i)
    out[i] = Eigen::Map<const Vector>(arr.data() + i * cols, Eigen::Index(cols));
}

}  // namespace

PyObject* PyLinearConstraint::s_baseType = nullptr;

PyLinearConstraint::PyLinearConstraint(std::optional<int> order, Eigen::Index nbConstraints,
                                       Eigen::Index nbVariables, bool constantF, bool hasUbound,
                                       bool hasXbound)
    : LinearConstraint(nbConstraints, nbVariables, constantF, hasUbound, hasXbound),
      m_explicitOrder(order),
      m_explicitStructure(nbConstraints > 0 || hasUbound || hasXbound || constantF) {
  if (order && *order != 2 && *order != 3)
    throw std::invalid_argument("LinearConstraint: order must be 2 or 3.");
  if (nbConstraints < 0 || nbVariables < 0 || (nbConstraints == 0) != (nbVariables == 0))
    throw std::invalid_argument(
        "LinearConstraint: nb_constraints and nb_variables must be both positive or both zero.");
  if (order && *order == 3 && (nbConstraints > 0 || hasUbound || hasXbound))
    throw std::invalid_argument(
        "LinearConstraint: a third-order constraint (order=3) has no second-order part "
        "(nb_constraints, has_ubound, has_xbound).");
}

int PyLinearConstraint::order() const {
  if (m_explicitOrder) return *m_explicitOrder;
  nb::gil_scoped_acquire gil;
  const bool hasThird = hasPythonMethod("compute_third_order_params");
  const bool hasSecond = hasPythonMethod("compute_constraint_params") ||
                         hasPythonMethod("compute_inequalities") ||
                         hasPythonMethod("compute_ubound") || hasPythonMethod("compute_xbound");
  return (hasThird && !hasSecond) ? 3 : 2;
}

bool PyLinearConstraint::hasLinearInequalities() const {
  if (m_k > 0) return true;
  nb::gil_scoped_acquire gil;
  return hasPythonMethod("compute_inequalities");
}

bool PyLinearConstraint::hasUbounds() const {
  if (m_hasUbounds) return true;
  nb::gil_scoped_acquire gil;
  return hasPythonMethod("compute_ubound");
}

bool PyLinearConstraint::hasXbounds() const {
  if (m_hasXbounds) return true;
  nb::gil_scoped_acquire gil;
  return hasPythonMethod("compute_xbound");
}

bool PyLinearConstraint::isPositionDependent() const {
  nb::gil_scoped_acquire gil;
  const nb::object attr = subclassAttr(nb_trampoline.base(), s_baseType, "is_position_dependent");
  if (!attr.is_valid()) return LinearConstraint::isPositionDependent();
  return nb::cast<bool>(PyCallable_Check(attr.ptr()) ? attr() : attr);
}

bool PyLinearConstraint::hasStaticPart(const GeometricPath& path, const Vector& gridpoints) const {
  nb::gil_scoped_acquire gil;
  const nb::object attr = subclassAttr(nb_trampoline.base(), s_baseType, "has_static_part");
  if (!attr.is_valid()) return LinearConstraint::hasStaticPart(path, gridpoints);
  nb::object val = PyCallable_Check(attr.ptr())
                       ? attr(nb::cast(&path, nb::rv_policy::reference), nb::cast(gridpoints))
                       : attr;
  return nb::cast<bool>(val);
}

void PyLinearConstraint::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints,
                                           Vectors& a, Vectors& b, Vectors& c, Matrices& F,
                                           Vectors& g, Bounds& ubound, Bounds& xbound) const {
  nb::gil_scoped_acquire gil;
  const nb::tuple res = nb::cast<nb::tuple>(callHelper(
      "_eval_second_order", nb_trampoline.base(), nb::cast(&path, nb::rv_policy::reference),
      gridpoints, m_k, m_m, constantF(), m_hasUbounds, m_hasXbounds, m_explicitStructure));
  const size_t N = static_cast<size_t>(gridpoints.size());

  if (!res[3].is_none()) {
    const bool constant = nb::cast<bool>(res[7]);
    const auto Fs = nb::cast<ArrayN>(res[3]);
    const auto gs = nb::cast<ArrayN>(res[4]);
    const size_t k = Fs.shape(constant ? 0 : 1);
    const size_t m = Fs.shape(constant ? 1 : 2);
    Vectors* abc[3] = {&a, &b, &c};
    for (int i = 0; i < 3; ++i) unpackRows(res[i], N, m, *abc[i]);
    const size_t nF = constant ? 1 : N;
    F.resize(nF);
    g.resize(nF);
    for (size_t j = 0; j < nF; ++j) {
      F[j] =
          Eigen::Map<const RowMajorMatrix>(Fs.data() + j * k * m, Eigen::Index(k), Eigen::Index(m));
      g[j] = Eigen::Map<const Vector>(gs.data() + j * k, Eigen::Index(k));
    }
  }

  Bounds* bounds[2] = {&ubound, &xbound};
  for (int i = 0; i < 2; ++i) {
    if (res[5 + i].is_none()) {
      bounds[i]->clear();
      continue;
    }
    const auto arr = nb::cast<ArrayN>(res[5 + i]);
    bounds[i]->resize(N);
    for (size_t j = 0; j < N; ++j)
      (*bounds[i])[j] = Bound(arr.data()[2 * j], arr.data()[2 * j + 1]);
  }
}

void PyLinearConstraint::computeThirdOrderIntervalParams(
    const GeometricPath& path, const Vector& gridpoints, const Vectors& q, const Vectors& dq,
    const Vectors& ddq, const Vectors& dddqStart, const Vectors& dddqEnd, Vectors& Fa, Vectors& Fb,
    Vectors& Fc, Vectors& Fe, Vectors& Fd, Vectors& G) const {
  if (order() != 3)
    return LinearConstraint::computeThirdOrderIntervalParams(
        path, gridpoints, q, dq, ddq, dddqStart, dddqEnd, Fa, Fb, Fc, Fe, Fd, G);
  const size_t N = gridpoints.size() > 0 ? static_cast<size_t>(gridpoints.size()) - 1 : 0;
  if (q.size() != N + 1 || dq.size() != N + 1 || ddq.size() != N + 1 || dddqStart.size() != N ||
      dddqEnd.size() != N)
    throw std::invalid_argument(
        "computeThirdOrderIntervalParams: mismatched path derivative array sizes.");
  Vector s(2 * N);
  Vectors qs(2 * N), dqs(2 * N), ddqs(2 * N), dddqs(2 * N);
  for (size_t k = 0; k < N; ++k)
    for (size_t end = 0; end < 2; ++end) {
      const size_t i = 2 * k + end, j = k + end;
      s[Eigen::Index(i)] = gridpoints[Eigen::Index(j)];
      qs[i] = q[j];
      dqs[i] = dq[j];
      ddqs[i] = ddq[j];
      dddqs[i] = end ? dddqEnd[k] : dddqStart[k];
    }
  thirdOrderParams(s, qs, dqs, ddqs, dddqs, path.configSize(), path.dof(), Fa, Fb, Fc, Fe, Fd, G);
}

void PyLinearConstraint::computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq,
                                                 const Vector& ddq, const Vector& dddq, Vector& Fa,
                                                 Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd,
                                                 Vector& G) const {
  if (order() != 3)
    return LinearConstraint::computeThirdOrderParams(s, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
  Vectors out[6];
  thirdOrderParams(Vector::Constant(1, s), Vectors{q}, Vectors{dq}, Vectors{ddq}, Vectors{dddq},
                   q.size(), dq.size(), out[0], out[1], out[2], out[3], out[4], out[5]);
  Fa = out[0][0];
  Fb = out[1][0];
  Fc = out[2][0];
  Fe = out[3][0];
  Fd = out[4][0];
  G = out[5][0];
}

void PyLinearConstraint::limitRatios(const Eigen::Ref<const Vector>& s,
                                     const Eigen::Ref<const Matrix>& q,
                                     const Eigen::Ref<const Matrix>& qd,
                                     const Eigen::Ref<const Matrix>& qdd,
                                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const {
  nb::gil_scoped_acquire gil;
  const Eigen::Index n = s.size();
  const nb::object res =
      callHelper("_eval_limit_ratios", nb_trampoline.base(), nb::cast(Vector(s)), columnsToArray(q),
                 columnsToArray(qd), columnsToArray(qdd), columnsToArray(qddd));
  if (res.is_none()) {  // The planner checks the discretized model instead.
    ratios.setConstant(1, n, -1);
    return;
  }
  const auto arr = nb::cast<ArrayN>(res);
  const Eigen::Index quantities = arr.ndim() == 1 ? 1 : static_cast<Eigen::Index>(arr.shape(1));
  ratios = Eigen::Map<const Matrix>(arr.data(), quantities, n);
}

bool PyLinearConstraint::hasPythonMethod(const char* method) const {
  return hasSubclassAttr(nb_trampoline.base(), s_baseType, method);
}

void PyLinearConstraint::thirdOrderParams(const Vector& s, const Vectors& q, const Vectors& qs,
                                          const Vectors& qss, const Vectors& qsss,
                                          Eigen::Index configSize, Eigen::Index dof, Vectors& Fa,
                                          Vectors& Fb, Vectors& Fc, Vectors& Fe, Vectors& Fd,
                                          Vectors& G) const {
  nb::gil_scoped_acquire gil;
  const nb::tuple res = nb::cast<nb::tuple>(callHelper("_eval_third_order", nb_trampoline.base(), s,
                                                       toArray(q, configSize), toArray(qs, dof),
                                                       toArray(qss, dof), toArray(qsss, dof)));
  const size_t n = static_cast<size_t>(s.size());
  const size_t rows = nb::cast<size_t>(res[6]);
  Vectors* outs[6] = {&Fa, &Fb, &Fc, &Fe, &Fd, &G};
  for (int i = 0; i < 6; ++i) {
    if (res[i].is_none()) {
      outs[i]->assign(n, Vector::Zero(Eigen::Index(rows)));
    } else {
      unpackRows(res[i], n, rows, *outs[i]);
    }
  }
}

}  // namespace vegam::py
