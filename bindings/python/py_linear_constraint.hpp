#pragma once

#include "common.hpp"

#include <nanobind/trampoline.h>

#include <optional>

namespace vegam::py {

// Trampoline allowing LinearConstraint subclasses implemented in Python.
// Hook dispatch and NumPy shape validation live in vegam._custom_constraint;
// this class copies the validated C-contiguous arrays into vegam's Eigen types.
class PyLinearConstraint : public LinearConstraint {
 public:
#if NB_VERSION_MAJOR >= 3
  NB_TRAMPOLINE(LinearConstraint);
#else
  NB_TRAMPOLINE(LinearConstraint, 1);
#endif

  static void setBaseType(PyObject* baseType) { s_baseType = baseType; }

  PyLinearConstraint(std::optional<int> order, Eigen::Index nbConstraints, Eigen::Index nbVariables,
                     bool constantF, bool hasUbound, bool hasXbound);

  int order() const override;
  bool hasLinearInequalities() const override;
  bool hasUbounds() const override;
  bool hasXbounds() const override;
  bool isPositionDependent() const override;
  bool hasStaticPart(const GeometricPath& path, const Vector& gridpoints) const override;

  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;

  void computeThirdOrderIntervalParams(const GeometricPath& path, const Vector& gridpoints,
                                       const Vectors& q, const Vectors& dq, const Vectors& ddq,
                                       const Vectors& dddqStart, const Vectors& dddqEnd,
                                       Vectors& Fa, Vectors& Fb, Vectors& Fc, Vectors& Fe,
                                       Vectors& Fd, Vectors& G) const override;

  void computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq, const Vector& ddq,
                               const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                               Vector& Fd, Vector& G) const override;

  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override;

 private:
  static PyObject* s_baseType;

  std::optional<int> m_explicitOrder;
  bool m_explicitStructure = false;

  bool hasPythonMethod(const char* method) const;
  void thirdOrderParams(const Vector& s, const Vectors& q, const Vectors& qs, const Vectors& qss,
                        const Vectors& qsss, Eigen::Index configSize, Eigen::Index dof, Vectors& Fa,
                        Vectors& Fb, Vectors& Fc, Vectors& Fe, Vectors& Fd, Vectors& G) const;
};

}  // namespace vegam::py
