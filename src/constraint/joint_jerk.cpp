#include <vegam/constraint/joint_jerk.hpp>

#include <stdexcept>

#include "bounds_helpers.hpp"
#include "exact_type.hpp"

namespace vegam {
namespace constraint {

JointJerk::JointJerk(const Limits& limits)
    : ComponentwiseConstraint(limits, "jerk", 0, 0, true, false, false) {}

unsigned JointJerk::requiredDerivatives() const {
  return detail::isExactType<JointJerk>(*this) ? kNeedQddd : kNeedAllDerivatives;
}

std::ostream& JointJerk::print(std::ostream& os) const {
  os << "JointJerk\n";
  LinearConstraint::print(os);
  if (hasVaryingLimits())
    return os << "    Path-position-dependent jerk limits (dof = " << m_count << ")\n";
  return os << "    Lower jerk limit: " << m_lower.transpose() << "\n"
            << "    Upper jerk limit: " << m_upper.transpose() << "\n";
}

namespace {

// The rows +-(q' sddd + 3 q'' sd sdd + q''' sd^3) <= (upper, -lower).
void jerkRows(const Vector& dq, const Vector& ddq, const Vector& dddq, const Vector& lower,
              const Vector& upper, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd,
              Vector& G) {
  const Eigen::Index n = lower.size();
  checkDof(n, dq.size(), "JointJerk");
  checkDof(n, ddq.size(), "JointJerk");
  checkDof(n, dddq.size(), "JointJerk");
  if (!dq.allFinite() || !ddq.allFinite() || !dddq.allFinite())
    throw std::invalid_argument("JointJerk: path derivatives must be finite.");
  Fa.resize(2 * n);
  Fb.resize(2 * n);
  Fc.resize(2 * n);
  Fe.setZero(2 * n);
  Fd.setZero(2 * n);
  G.resize(2 * n);
  Fa.head(n) = dq;
  Fa.tail(n) = -dq;
  Fb.head(n) = 3 * ddq;
  Fb.tail(n) = -3 * ddq;
  Fc.head(n) = dddq;
  Fc.tail(n) = -dddq;
  G.head(n) = upper;
  G.tail(n) = -lower;
}

}  // namespace

void JointJerk::computeThirdOrderParams(value_type s, const Vector&, const Vector& dq,
                                        const Vector& ddq, const Vector& dddq, Vector& Fa,
                                        Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd,
                                        Vector& G) const {
  if (!hasVaryingLimits()) return jerkRows(dq, ddq, dddq, m_lower, m_upper, Fa, Fb, Fc, Fe, Fd, G);
  Vector lo(m_count), hi(m_count);
  limitsInto(s, lo, hi);
  jerkRows(dq, ddq, dddq, lo, hi, Fa, Fb, Fc, Fe, Fd, G);
}

}  // namespace constraint
}  // namespace vegam
