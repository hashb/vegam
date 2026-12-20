// Exact scale-normalized 5-term canonical decomposition for third-order
// constraints along a geometric path.
#ifndef VEGAM_SRC_CONSTRAINT_THIRD_ORDER_DECOMP_HPP
#define VEGAM_SRC_CONSTRAINT_THIRD_ORDER_DECOMP_HPP

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vegam/vegam.hpp>

namespace vegam {
namespace constraint {

/// Decomposes a third-order vector function `f(q, qd, qdd, qddd)` along a
/// path point with configuration `q` and path derivatives `(dq, ddq, dddq)`
/// into the canonical 5-term form:
///
///     f(q, q' sd, q' sdd + q'' sd^2, q' sddd + 3 q'' sd sdd + q''' sd^3)
///       = A * sddd + B * (sd * sdd) + C * sd^3 + E * sd + D
///
/// Path derivatives are normalized by a scalar `sigma` so that `eval` is
/// always queried at O(1) arguments, keeping the decomposition invariant to
/// the units of the path position.
template <typename Eval>
inline void decomposeThirdOrder(const char* name, Eval&& eval, const Vector& q, const Vector& dq,
                                const Vector& ddq, const Vector& dddq, Vector& A, Vector& B,
                                Vector& C, Vector& E, Vector& D) {
  const Eigen::Index dof = dq.size();
  if (ddq.size() != dof || dddq.size() != dof)
    throw std::invalid_argument(std::string(name) + ": path derivative dimensions must match.");
  if (!q.allFinite() || !dq.allFinite() || !ddq.allFinite() || !dddq.allFinite())
    throw std::invalid_argument(std::string(name) +
                                ": path configuration and derivatives must be finite.");
  const Vector zero = Vector::Zero(dof);
  D = eval(q, zero, zero, zero);
  const Eigen::Index m = D.size();
  const value_type n1 = dof > 0 ? dq.lpNorm<Eigen::Infinity>() : 0;
  const value_type n2 = dof > 0 ? ddq.lpNorm<Eigen::Infinity>() : 0;
  const value_type n3 = dof > 0 ? dddq.lpNorm<Eigen::Infinity>() : 0;
  const value_type rate = std::max({n1, std::sqrt(n2), std::cbrt(n3)});
  if (!(rate > 0)) {
    A.setZero(m);
    B.setZero(m);
    C.setZero(m);
    E.setZero(m);
    return;
  }
  const value_type sigma = 1 / rate;
  const value_type sigma2 = sigma * sigma;
  const value_type sigma3 = sigma2 * sigma;
  const Vector sdq = sigma * dq;
  const Vector sddq = sigma2 * ddq;
  const Vector sdddq = sigma3 * dddq;

  // Evaluate at normalized (sd, sdd, sddd) = (0,0,1), (1,0,0), (2,0,0), (1,1,0):
  //   (0, 0, 1) -> qd = 0,     qdd = 0,         qddd = sdq              => tA
  //   (1, 0, 0) -> qd = sdq,   qdd = sddq,      qddd = sdddq            => f1 = tC + tE
  //   (2, 0, 0) -> qd = 2 sdq, qdd = 4 sddq,    qddd = 8 sdddq          => f2 = 8 tC + 2 tE
  //   (1, 1, 0) -> qd = sdq,   qdd = sdq+sddq,  qddd = 3 sddq + sdddq   => f11 = tB + tC + tE
  auto subtractStatic = [&](Vector value) {
    if (value.size() != m)
      throw std::invalid_argument(std::string(name) + ": callback output size changed.");
    value -= D;
    return value;
  };
  const Vector tA = subtractStatic(eval(q, zero, zero, sdq));
  const Vector f1 = subtractStatic(eval(q, sdq, sddq, sdddq));
  const Vector f2 = subtractStatic(eval(q, 2 * sdq, 4 * sddq, 8 * sdddq));
  const Vector f11 = subtractStatic(eval(q, sdq, sdq + sddq, 3 * sddq + sdddq));

  const Vector tC = (f2 - 2 * f1) / 6;
  const Vector tE = (8 * f1 - f2) / 6;
  const Vector tB = f11 - f1;

  const value_type rate2 = rate * rate;
  const value_type rate3 = rate2 * rate;
  A = tA * rate;
  B = tB * rate2;
  C = tC * rate3;
  E = tE * rate;
}

}  // namespace constraint
}  // namespace vegam

#endif
