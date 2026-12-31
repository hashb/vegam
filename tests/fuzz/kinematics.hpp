#ifndef VEGAM_FUZZ_KINEMATICS_HPP
#define VEGAM_FUZZ_KINEMATICS_HPP

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <string>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam_fuzz {

inline Eigen::Matrix3d rodrigues(const Eigen::Vector3d& axis, double angle) {
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  const double v = 1.0 - c;
  const double x = axis.x(), y = axis.y(), z = axis.z();
  Eigen::Matrix3d R;
  R << x * x * v + c, x * y * v - z * s, x * z * v + y * s, y * x * v + z * s, y * y * v + c,
      y * z * v - x * s, z * x * v - y * s, z * y * v + x * s, z * z * v + c;
  return R;
}

inline Eigen::Matrix3d rpyToRot(double r, double p, double y) {
  const double cr = std::cos(r), sr = std::sin(r);
  const double cp = std::cos(p), sp = std::sin(p);
  const double cy = std::cos(y), sy = std::sin(y);
  Eigen::Matrix3d R;
  R << cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp, sy * sp * sr + cy * cr,
      sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr;
  return R;
}

/// Exact recursive analytical FK and 1st/2nd/3rd order tool derivatives.
/// Zero heap allocations and thread-safe const methods.
class SerialChainKinematics {
 public:
  struct Joint {
    Eigen::Vector3d xyz;
    Eigen::Matrix3d R_fixed;
    Eigen::Vector3d axis;
  };

  struct ToolState {
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    Eigen::Vector3d v = Eigen::Vector3d::Zero();
    Eigen::Vector3d a = Eigen::Vector3d::Zero();
    Eigen::Vector3d j = Eigen::Vector3d::Zero();
  };

  SerialChainKinematics(std::string name, std::vector<Joint> joints, Eigen::Vector3d tool_xyz)
      : name_(std::move(name)), joints_(std::move(joints)), tool_xyz_(tool_xyz) {}

  int dof() const { return static_cast<int>(joints_.size()); }
  const std::string& name() const { return name_; }

  ToolState toolState(const vegam::Vector& q, const vegam::Vector* qd = nullptr,
                      const vegam::Vector* qdd = nullptr,
                      const vegam::Vector* qddd = nullptr) const {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    Eigen::Vector3d w = Eigen::Vector3d::Zero();
    Eigen::Vector3d alpha = Eigen::Vector3d::Zero();
    Eigen::Vector3d psi = Eigen::Vector3d::Zero();
    Eigen::Vector3d v = Eigen::Vector3d::Zero();
    Eigen::Vector3d a = Eigen::Vector3d::Zero();
    Eigen::Vector3d j = Eigen::Vector3d::Zero();

    const bool need_v = (qd != nullptr);
    const bool need_a = (qdd != nullptr);
    const bool need_j = (qddd != nullptr);

    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const Joint& jt = joints_[i];
      const Eigen::Vector3d r = R * jt.xyz;
      p += r;
      if (need_v) {
        const Eigen::Vector3d wr = w.cross(r);
        v += wr;
        if (need_a) {
          const Eigen::Vector3d ar = alpha.cross(r) + w.cross(wr);
          a += ar;
          if (need_j) {
            const Eigen::Vector3d jr = psi.cross(r) + 2.0 * alpha.cross(wr) + w.cross(ar);
            j += jr;
          }
        }
      }

      const Eigen::Matrix3d R_pre = R * jt.R_fixed;
      const Eigen::Vector3d z = R_pre * jt.axis;
      if (need_v) {
        const double qdi = (*qd)[static_cast<Eigen::Index>(i)];
        if (need_a) {
          const double qddi = (*qdd)[static_cast<Eigen::Index>(i)];
          const Eigen::Vector3d zd = w.cross(z);
          if (need_j) {
            const double qdddi = (*qddd)[static_cast<Eigen::Index>(i)];
            const Eigen::Vector3d zdd = alpha.cross(z) + w.cross(zd);
            psi += qdddi * z + (2.0 * qddi) * zd + qdi * zdd;
          }
          alpha += qddi * z + qdi * zd;
        }
        w += qdi * z;
      }
      R = R_pre * rodrigues(jt.axis, q[static_cast<Eigen::Index>(i)]);
    }

    const Eigen::Vector3d rt = R * tool_xyz_;
    p += rt;
    if (need_v) {
      const Eigen::Vector3d wrt = w.cross(rt);
      v += wrt;
      if (need_a) {
        const Eigen::Vector3d art = alpha.cross(rt) + w.cross(wrt);
        a += art;
        if (need_j) {
          const Eigen::Vector3d jrt = psi.cross(rt) + 2.0 * alpha.cross(wrt) + w.cross(art);
          j += jrt;
        }
      }
    }
    return {p, v, a, j};
  }

  void toolPoseAndJacobian(const vegam::Vector& q, Eigen::Vector3d& p_out, Eigen::Matrix3d& R_out,
                           Eigen::Matrix<double, 6, Eigen::Dynamic>& J_out) const {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const Joint& jt = joints_[i];
      p += R * jt.xyz;
      R = R * jt.R_fixed * rodrigues(jt.axis, q[static_cast<Eigen::Index>(i)]);
    }
    p_out = p + R * tool_xyz_;
    R_out = R;

    J_out.resize(6, static_cast<Eigen::Index>(joints_.size()));
    R = Eigen::Matrix3d::Identity();
    p = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const Joint& jt = joints_[i];
      p += R * jt.xyz;
      const Eigen::Matrix3d R_pre = R * jt.R_fixed;
      const Eigen::Vector3d z = R_pre * jt.axis;
      J_out.block<3, 1>(0, static_cast<Eigen::Index>(i)) = z.cross(p_out - p);
      J_out.block<3, 1>(3, static_cast<Eigen::Index>(i)) = z;
      R = R_pre * rodrigues(jt.axis, q[static_cast<Eigen::Index>(i)]);
    }
  }

  vegam::Vector toolVel(const vegam::Vector& q, const vegam::Vector& qd) const {
    return toolState(q, &qd).v;
  }
  vegam::Vector toolAcc(const vegam::Vector& q, const vegam::Vector& qd,
                        const vegam::Vector& qdd) const {
    return toolState(q, &qd, &qdd).a;
  }
  vegam::Vector toolJerk(const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd,
                         const vegam::Vector& qddd) const {
    return toolState(q, &qd, &qdd, &qddd).j;
  }

 private:
  std::string name_;
  std::vector<Joint> joints_;
  Eigen::Vector3d tool_xyz_;
};

inline SerialChainKinematics makeUr5LikeChain() {
  constexpr double kHalfPi = 1.57079632679489661923;
  return SerialChainKinematics("ur5_like_6dof",
                               {
                                   {{0.0, 0.0, 0.089159}, rpyToRot(0, 0, 0), {0, 0, 1}},
                                   {{0.0, 0.13585, 0.0}, rpyToRot(0, kHalfPi, 0), {0, 1, 0}},
                                   {{-0.425, -0.1197, 0.0}, rpyToRot(0, 0, 0), {0, 1, 0}},
                                   {{-0.39225, 0.0, 0.0}, rpyToRot(0, kHalfPi, 0), {0, 1, 0}},
                                   {{0.0, 0.093, 0.0}, rpyToRot(0, 0, 0), {0, 0, 1}},
                                   {{0.0, 0.0, -0.09465}, rpyToRot(0, 0, 0), {0, 1, 0}},
                               },
                               {0.0, 0.0823, 0.06});
}

inline SerialChainKinematics makeFr3LikeChain() {
  constexpr double kHalfPi = 1.57079632679489661923;
  return SerialChainKinematics("fr3_like_7dof",
                               {
                                   {{0.0, 0.0, 0.333}, rpyToRot(0, 0, 0), {0, 0, 1}},
                                   {{0.0, 0.0, 0.0}, rpyToRot(-kHalfPi, 0, 0), {0, 0, 1}},
                                   {{0.0, -0.316, 0.0}, rpyToRot(kHalfPi, 0, 0), {0, 0, 1}},
                                   {{0.0825, 0.0, 0.0}, rpyToRot(kHalfPi, 0, 0), {0, 0, 1}},
                                   {{-0.0825, 0.384, 0.0}, rpyToRot(-kHalfPi, 0, 0), {0, 0, 1}},
                                   {{0.0, 0.0, 0.0}, rpyToRot(kHalfPi, 0, 0), {0, 0, 1}},
                                   {{0.088, 0.0, 0.0}, rpyToRot(kHalfPi, 0, 0), {0, 0, 1}},
                               },
                               {0.0, 0.0, 0.107});
}

inline SerialChainKinematics makeSphericalWrist6DofChain() {
  return SerialChainKinematics("spherical_wrist_6dof",
                               {
                                   {{0.0, 0.0, 0.40}, Eigen::Matrix3d::Identity(), {0, 0, 1}},
                                   {{0.0, 0.0, 0.0}, Eigen::Matrix3d::Identity(), {0, 1, 0}},
                                   {{0.45, 0.0, 0.0}, Eigen::Matrix3d::Identity(), {0, 1, 0}},
                                   {{0.40, 0.0, 0.0}, Eigen::Matrix3d::Identity(), {0, 0, 1}},
                                   {{0.0, 0.0, 0.0}, Eigen::Matrix3d::Identity(), {0, 1, 0}},
                                   {{0.0, 0.0, 0.0}, Eigen::Matrix3d::Identity(), {0, 0, 1}},
                               },
                               {0.0, 0.0, 0.12});
}

inline bool solveSphericalWrist6DofIK(const Eigen::Vector3d& p_tcp, const Eigen::Matrix3d& R_tgt,
                                      int sh, int el, int wr, const vegam::Vector* q_prev,
                                      vegam::Vector& q_out) {
  constexpr double kD1 = 0.40;
  constexpr double kA2 = 0.45;
  constexpr double kA3 = 0.40;
  constexpr double kDt = 0.12;
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kPi = 3.141592653589793238462643383279;

  const Eigen::Vector3d pw = p_tcp - kDt * R_tgt.col(2);
  const double rho = std::hypot(pw.x(), pw.y());
  double q1 = 0.0;
  double r = 0.0;
  if (rho < 1e-12) {
    q1 = (q_prev != nullptr && q_prev->size() >= 6) ? (*q_prev)[0] : 0.0;
    r = 0.0;
  } else if (sh > 0) {
    q1 = std::atan2(pw.y(), pw.x());
    r = rho;
  } else {
    q1 = std::atan2(-pw.y(), -pw.x());
    r = -rho;
  }

  const double h = -(pw.z() - kD1);
  double c3 = (r * r + h * h - kA2 * kA2 - kA3 * kA3) / (2.0 * kA2 * kA3);
  if (std::abs(c3) > 1.0 + 1e-9) return false;
  c3 = std::clamp(c3, -1.0, 1.0);
  const double s3 = static_cast<double>(el) * std::sqrt(std::max(0.0, 1.0 - c3 * c3));
  const double q3 = std::atan2(s3, c3);
  const double q2 = std::atan2(h, r) - std::atan2(kA3 * s3, kA2 + kA3 * c3);

  const Eigen::Matrix3d R03 = rodrigues({0, 0, 1}, q1) * rodrigues({0, 1, 0}, q2 + q3);
  const Eigen::Matrix3d R36 = R03.transpose() * R_tgt;
  const double s5_mag = std::hypot(R36(0, 2), R36(1, 2));
  const double q5 = std::atan2(static_cast<double>(wr) * s5_mag, R36(2, 2));
  double q4 = 0.0;
  double q6 = 0.0;
  if (s5_mag > 1e-12) {
    if (wr > 0) {
      q4 = std::atan2(R36(1, 2), R36(0, 2));
      q6 = std::atan2(R36(2, 1), -R36(2, 0));
    } else {
      q4 = std::atan2(-R36(1, 2), -R36(0, 2));
      q6 = std::atan2(-R36(2, 1), R36(2, 0));
    }
  } else {
    q4 = (q_prev != nullptr && q_prev->size() >= 6) ? (*q_prev)[3] : 0.0;
    if (R36(2, 2) >= 0.0) {
      q6 = std::atan2(R36(1, 0), R36(0, 0)) - q4;
    } else {
      q6 = q4 - std::atan2(R36(1, 0), -R36(0, 0));
    }
  }

  q_out.resize(6);
  q_out << q1, q2, q3, q4, q5, q6;
  if (!q_out.allFinite()) return false;
  if (q_prev != nullptr && q_prev->size() >= 6) {
    for (int i = 0; i < 6; ++i) {
      while (q_out[i] - (*q_prev)[i] > kPi) q_out[i] -= kTwoPi;
      while (q_out[i] - (*q_prev)[i] < -kPi) q_out[i] += kTwoPi;
    }
  }
  return true;
}

inline bool solveCartesianPathDLS(const SerialChainKinematics& chain, const vegam::Vector& q_start,
                                  const std::vector<Eigen::Vector3d>& pos_targets,
                                  const std::vector<Eigen::Matrix3d>& rot_targets,
                                  vegam::Vectors& out_wps, double damping = 1e-2,
                                  double pos_tol = 1e-3) {
  if (pos_targets.empty() || pos_targets.size() != rot_targets.size()) return false;
  const int dof = chain.dof();
  if (q_start.size() != dof) return false;
  out_wps.clear();
  out_wps.reserve(pos_targets.size());
  vegam::Vector q = q_start;
  Eigen::Matrix<double, 6, Eigen::Dynamic> J;
  const Eigen::MatrixXd damp_I = (damping * damping) * Eigen::MatrixXd::Identity(dof, dof);
  for (std::size_t k = 0; k < pos_targets.size(); ++k) {
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    for (int it = 0; it < 25; ++it) {
      chain.toolPoseAndJacobian(q, p, R, J);
      const Eigen::Vector3d e_p = pos_targets[k] - p;
      const Eigen::AngleAxisd aa(rot_targets[k] * R.transpose());
      Eigen::Vector3d e_R = Eigen::Vector3d::Zero();
      if (std::abs(aa.angle()) > 1e-12) e_R = aa.angle() * aa.axis();
      if (e_p.norm() < 1e-7 && e_R.norm() < 1e-6) break;
      Eigen::Matrix<double, 6, 1> e;
      e.head<3>() = e_p;
      e.tail<3>() = e_R;
      const Eigen::MatrixXd A = J.transpose() * J + damp_I;
      vegam::Vector dq = A.ldlt().solve(J.transpose() * e);
      if (!dq.allFinite()) return false;
      const double nrm = dq.norm();
      if (nrm > 0.25) dq *= (0.25 / nrm);
      q += dq;
    }
    chain.toolPoseAndJacobian(q, p, R, J);
    if (!q.allFinite() || (pos_targets[k] - p).norm() > pos_tol) return false;
    out_wps.push_back(q);
  }
  return true;
}

/// Exact analytical recursive 2D Newton-Euler inverse dynamics & torque rate for 2/3-DOF arms.
class PlanarArmDynamics {
 public:
  explicit PlanarArmDynamics(int dof, double g = 9.81) : dof_(dof), g_(g) {
    if (dof == 2) {
      m_ = {2.4, 1.6, 0.0};
      L_ = {0.45, 0.40, 0.0};
    } else {
      m_ = {2.2, 1.5, 0.9};
      L_ = {0.40, 0.35, 0.25};
    }
    for (int k = 0; k < 3; ++k) {
      lc_[k] = 0.5 * L_[k];
      I_[k] = (1.0 / 12.0) * m_[k] * L_[k] * L_[k];
    }
  }

  int dof() const { return dof_; }

  void eval(const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd,
            const vegam::Vector* qddd, vegam::Vector& tau, vegam::Vector* tau_dot) const {
    const int n = dof_;
    std::array<double, 3> th{}, thd{}, thdd{}, thddd{}, ct{}, st{};
    std::array<double, 4> ax_j{}, ay_j{}, jx_j{}, jy_j{};
    std::array<double, 3> ax_c{}, ay_c{}, jx_c{}, jy_c{};
    ay_j[0] = g_;

    const bool need_j = (qddd != nullptr && tau_dot != nullptr);
    double s_q = 0, s_qd = 0, s_qdd = 0, s_qddd = 0;
    for (int k = 0; k < n; ++k) {
      s_q += q[k];
      s_qd += qd[k];
      s_qdd += qdd[k];
      th[k] = s_q;
      thd[k] = s_qd;
      thdd[k] = s_qdd;
      ct[k] = std::cos(s_q);
      st[k] = std::sin(s_q);
      const double c = ct[k], s = st[k], w = thd[k], al = thdd[k];
      const double ddx_u = -al * s - w * w * c;
      const double ddy_u = al * c - w * w * s;
      ax_c[k] = ax_j[k] + lc_[k] * ddx_u;
      ay_c[k] = ay_j[k] + lc_[k] * ddy_u;
      ax_j[k + 1] = ax_j[k] + L_[k] * ddx_u;
      ay_j[k + 1] = ay_j[k] + L_[k] * ddy_u;
      if (need_j) {
        s_qddd += (*qddd)[k];
        thddd[k] = s_qddd;
        const double ps = s_qddd;
        const double w3 = w * w * w;
        const double dddx_u = -ps * s - 3.0 * al * w * c + w3 * s;
        const double dddy_u = ps * c - 3.0 * al * w * s - w3 * c;
        jx_c[k] = jx_j[k] + lc_[k] * dddx_u;
        jy_c[k] = jy_j[k] + lc_[k] * dddy_u;
        jx_j[k + 1] = jx_j[k] + L_[k] * dddx_u;
        jy_j[k + 1] = jy_j[k] + L_[k] * dddy_u;
      }
    }

    tau.resize(n);
    if (need_j) tau_dot->resize(n);
    double fx_n = 0, fy_n = 0, t_n = 0;
    double dfx_n = 0, dfy_n = 0, dt_n = 0;
    for (int k = n - 1; k >= 0; --k) {
      const double c = ct[k], s = st[k], w = thd[k];
      const double fx = fx_n + m_[k] * ax_c[k];
      const double fy = fy_n + m_[k] * ay_c[k];
      const double rx_c = lc_[k] * c, ry_c = lc_[k] * s;
      const double rx_L = L_[k] * c, ry_L = L_[k] * s;
      const double tk = t_n + I_[k] * thdd[k] +
                        (rx_c * (m_[k] * ay_c[k]) - ry_c * (m_[k] * ax_c[k])) +
                        (rx_L * fy_n - ry_L * fx_n);
      tau[k] = tk;
      if (need_j) {
        const double dfx = dfx_n + m_[k] * jx_c[k];
        const double dfy = dfy_n + m_[k] * jy_c[k];
        const double drx_c = -lc_[k] * s * w, dry_c = lc_[k] * c * w;
        const double drx_L = -L_[k] * s * w, dry_L = L_[k] * c * w;
        const double dtk = dt_n + I_[k] * thddd[k] +
                           (drx_c * (m_[k] * ay_c[k]) + rx_c * (m_[k] * jy_c[k]) -
                            dry_c * (m_[k] * ax_c[k]) - ry_c * (m_[k] * jx_c[k])) +
                           (drx_L * fy_n + rx_L * dfy_n - dry_L * fx_n - ry_L * dfx_n);
        (*tau_dot)[k] = dtk;
        dfx_n = dfx;
        dfy_n = dfy;
        dt_n = dtk;
      }
      fx_n = fx;
      fy_n = fy;
      t_n = tk;
    }
  }

  vegam::Vector invDyn(const vegam::Vector& q, const vegam::Vector& qd,
                       const vegam::Vector& qdd) const {
    vegam::Vector tau;
    eval(q, qd, qdd, nullptr, tau, nullptr);
    return tau;
  }

  vegam::Vector invDynDot(const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd,
                          const vegam::Vector& qddd) const {
    vegam::Vector tau, tdot;
    eval(q, qd, qdd, &qddd, tau, &tdot);
    return tdot;
  }

  vegam::Vector gravity(const vegam::Vector& q) const {
    const vegam::Vector z = vegam::Vector::Zero(dof_);
    return invDyn(q, z, z);
  }

 private:
  int dof_ = 2;
  double g_ = 9.81;
  std::array<double, 3> m_{};
  std::array<double, 3> L_{};
  std::array<double, 3> lc_{};
  std::array<double, 3> I_{};
};

}  // namespace vegam_fuzz

#endif
