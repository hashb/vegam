#ifndef VEGAM_FUZZ_ORACLE_HPP
#define VEGAM_FUZZ_ORACLE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include <vegam/all.hpp>

#include "kinematics.hpp"

namespace vegam_fuzz {

enum class Outcome : uint8_t {
  PASS = 0,
  EXPECTED_REJECT = 1,
  SOLVER_FAIL = 2,
  ORACLE_FAIL = 3,
  EXCEPTION = 4,
};

inline const char* outcomeName(Outcome o) {
  switch (o) {
    case Outcome::PASS:
      return "PASS";
    case Outcome::EXPECTED_REJECT:
      return "EXPECTED_REJECT";
    case Outcome::SOLVER_FAIL:
      return "SOLVER_FAIL";
    case Outcome::ORACLE_FAIL:
      return "ORACLE_FAIL";
    case Outcome::EXCEPTION:
      return "EXCEPTION";
  }
  return "UNKNOWN";
}

struct ScaleProfile {
  std::vector<double> s;
  std::vector<double> v;

  bool active() const { return !s.empty() && s.size() == v.size(); }

  double eval(double x) const {
    if (s.empty()) return 1.0;
    if (x <= s.front()) return std::max(v.front(), 1e-12);
    if (x >= s.back()) return std::max(v.back(), 1e-12);
    const auto it = std::upper_bound(s.begin(), s.end(), x);
    const std::size_t i = static_cast<std::size_t>(it - s.begin());
    const double s0 = s[i - 1], s1 = s[i];
    if (s1 <= s0) return std::max(v[i], 1e-12);
    const double w = (x - s0) / (s1 - s0);
    return std::max(v[i - 1] + w * (v[i] - v[i - 1]), 1e-12);
  }
};

struct CaseSpec {
  int family_idx = 0;
  std::string family;
  uint64_t seed = 0;
  std::string algorithm = "auto";
  int dof = 0;
  int n_waypoints = 0;
  bool has_v = false, has_a = false, has_j = false;
  vegam::Vector v_lo, v_hi, a_lo, a_hi, j_lo, j_hi;
  ScaleProfile v_scale, a_scale, j_scale;
  const SerialChainKinematics* tool_chain = nullptr;
  double tool_v_lim = 0, tool_a_lim = 0, tool_j_lim = 0;
  vegam::Vector tool_v_vec, tool_a_vec, tool_j_vec;
  ScaleProfile tool_scale;
  const PlanarArmDynamics* dynamics = nullptr;
  vegam::Vector tau_lim, tau_dot_lim;
  vegam::Vector lower_bound, upper_bound;
  double target_duration = 0.0;
  double cycle_time = 0.0;
  /// Joint states at both ends. One without a velocity is at rest. Without an acceleration, any
  /// acceleration passes at a moving end.
  vegam::JointState start, end;
  /// Path positions at both ends, NaN for the ends of the path
  double s_start = std::numeric_limits<double>::quiet_NaN();
  double s_end = std::numeric_limits<double>::quiet_NaN();
  bool expect_reject = false;
  std::string expect_status;
  std::string expect_exc_type;
  std::string expect_msg_substr;
  bool expected_zero_end_accel = false;
  bool check_jerk = false;
  bool check_path_adherence = false;
  double polyline_length = 0.0;
  double max_arc_ratio = 0.0;
  double max_tv_speed_ratio = 0.0;
  bool is_blended_path = false;
  double limit_tol = 5e-3;
  double aux_tol = 2e-2;
};

struct NativeTrace {
  bool present = false;
  int joint = 0;
  std::vector<double> t, q, qd, qdd, qddd;
};

struct CaseReport {
  std::string family;
  std::string subkind;
  uint64_t seed = 0;
  Outcome outcome = Outcome::PASS;
  std::string status;
  std::string message;
  std::vector<std::string> failed_checks;
  std::string algorithm;
  int dof = 0;
  int n_waypoints = 0;
  int n_gridpoints = 0;
  double solve_ms = 0.0;
  double duration_s = std::numeric_limits<double>::quiet_NaN();
  double v_ratio = std::numeric_limits<double>::quiet_NaN();
  double a_ratio = std::numeric_limits<double>::quiet_NaN();
  double j_ratio = std::numeric_limits<double>::quiet_NaN();
  double fd_v_ratio = std::numeric_limits<double>::quiet_NaN();
  double fd_a_ratio = std::numeric_limits<double>::quiet_NaN();
  double fd_j_ratio = std::numeric_limits<double>::quiet_NaN();
  double aux_ratio = std::numeric_limits<double>::quiet_NaN();
  double end_accel_ratio = std::numeric_limits<double>::quiet_NaN();
  double arc_ratio = std::numeric_limits<double>::quiet_NaN();
  double tv_speed_ratio = std::numeric_limits<double>::quiet_NaN();
  double max_path_dev = std::numeric_limits<double>::quiet_NaN();
  double duration_ref_ratio = std::numeric_limits<double>::quiet_NaN();
  int rev_segs = 0;
  double time_scaling = 1.0;
  bool slow_trajectory = false;
  bool stationary = false;
};

struct SpecimenData {
  bool present = false;
  std::string id;
  std::string family;
  std::string subkind;
  uint64_t seed = 0;
  Outcome outcome = Outcome::PASS;
  std::string status;
  std::string message;
  std::vector<std::string> failed_checks;
  std::string algorithm;
  int dof = 0;
  int n_waypoints = 0;
  bool wasm_replayable = false;
  bool full_precision = false;
  bool outlier = false;
  std::string path_type;
  std::vector<std::vector<double>> waypoints;
  std::string bc_type;
  int bc_order = 0;
  std::vector<double> bc_start, bc_end;
  bool has_blend_tol = false;
  double blend_tolerance = 0.0;
  std::vector<double> path_positions;
  std::vector<std::vector<double>> hermite_derivatives;
  bool has_smooth_tol = false;
  double smooth_tolerance = 0.0;
  std::vector<double> lower_bound, upper_bound;
  ScaleProfile scale;
  std::string tool_chain;
  std::string tool_mode;
  std::vector<double> tool_v_lim, tool_a_lim, tool_j_lim;
  ScaleProfile tool_scale;
  int dynamics_dof = 0;
  std::vector<double> tau_lim, tau_dot_lim;
  std::vector<double> gridpoints;
  std::string output_type;
  int intervals = 0;
  double target_duration = 0.0;
  double cycle_time = 0.0;
  bool has_sym_v = false, has_sym_a = false, has_sym_j = false;
  bool has_asym_v = false, has_asym_a = false, has_asym_j = false;
  std::vector<double> vmax, amax, jmax;
  std::vector<std::array<double, 2>> vmax_asym, amax_asym, jmax_asym;
  std::string note;
  CaseReport report;
  NativeTrace trace;
};

inline bool allFinite(const vegam::Matrix& m) { return m.allFinite(); }
inline bool allFinite(const vegam::Vector& v) { return v.allFinite(); }

inline double sCurveMinTime1D(double dist, double v, double a, double j) {
  if (!(dist > 0.0)) return 0.0;
  if (!(v > 0.0 && a > 0.0 && j > 0.0)) return std::numeric_limits<double>::infinity();
  if (v * j <= a * a) {
    const double tj = std::sqrt(v / j);
    const double dv = 2.0 * v * tj;
    return dist <= dv ? 4.0 * std::cbrt(dist / (2.0 * j)) : dist / v + 2.0 * tj;
  }
  const double tj = a / j;
  const double d1 = 2.0 * a * tj * tj;
  const double d2 = v * (v / a + tj);
  if (dist <= d1) return 4.0 * std::cbrt(dist / (2.0 * j));
  if (dist >= d2) return dist / v + v / a + tj;
  return tj + std::sqrt(4.0 * dist / a + tj * tj);
}

inline double stopAtEveryWaypointTime(const vegam::Vectors& wps, const vegam::Vector& v_lo,
                                      const vegam::Vector& v_hi, const vegam::Vector& a_lo,
                                      const vegam::Vector& a_hi, const vegam::Vector& jmax,
                                      bool phase_sync = false) {
  double total = 0.0;
  for (std::size_t k = 0; k + 1 < wps.size(); ++k) {
    if (phase_sync) {
      const vegam::Vector dp = wps[k + 1] - wps[k];
      const double L = dp.norm();
      if (L > 0.0) {
        double v_s = std::numeric_limits<double>::infinity();
        double a_s = std::numeric_limits<double>::infinity();
        double j_s = std::numeric_limits<double>::infinity();
        for (Eigen::Index d = 0; d < v_hi.size(); ++d) {
          const double u_d = std::abs(dp[d]) / L;
          if (u_d > 1e-12) {
            const double v_eff = (dp[d] >= 0.0) ? v_hi[d] : -v_lo[d];
            const double a_eff = std::min(a_hi[d], -a_lo[d]);
            v_s = std::min(v_s, v_eff / u_d);
            a_s = std::min(a_s, a_eff / u_d);
            j_s = std::min(j_s, jmax[d] / u_d);
          }
        }
        total += sCurveMinTime1D(L, v_s, a_s, j_s);
      }
      continue;
    }
    double seg_t = 0.0;
    for (Eigen::Index d = 0; d < v_hi.size(); ++d) {
      const double dp = wps[k + 1][d] - wps[k][d];
      const double v_eff = (dp >= 0.0) ? v_hi[d] : -v_lo[d];
      const double a_eff = std::min(a_hi[d], -a_lo[d]);
      seg_t = std::max(seg_t, sCurveMinTime1D(std::abs(dp), v_eff, a_eff, jmax[d]));
    }
    total += seg_t;
  }
  return total;
}

inline double stopAtEveryWaypointTime(const vegam::Vectors& wps, const vegam::Vector& vmax,
                                      const vegam::Vector& amax, const vegam::Vector& jmax) {
  return stopAtEveryWaypointTime(wps, -vmax, vmax, -amax, amax, jmax);
}

inline double polylineLength(const vegam::Vectors& wps) {
  double len = 0.0;
  for (std::size_t k = 0; k + 1 < wps.size(); ++k) len += (wps[k + 1] - wps[k]).norm();
  return len;
}

inline double distanceToSegment(const vegam::Vector& p, const vegam::Vector& a,
                                const vegam::Vector& b) {
  const vegam::Vector ab = b - a;
  const double len2 = ab.squaredNorm();
  if (!(len2 > 0.0)) return (p - a).norm();
  const double u = std::clamp((p - a).dot(ab) / len2, 0.0, 1.0);
  return (p - (a + u * ab)).norm();
}

inline double computeSpeedTotalVariationRatio(const vegam::Vector& speeds) {
  if (speeds.size() < 2) return 0.0;
  const double v_peak = speeds.maxCoeff();
  if (!(v_peak > 1e-9)) return 0.0;
  double tv = 0.0;
  for (Eigen::Index i = 0; i + 1 < speeds.size(); ++i) tv += std::abs(speeds[i + 1] - speeds[i]);
  return tv / (2.0 * v_peak);
}

struct WaypointQualityMetrics {
  double arc_ratio = 1.0;
  double tv_speed_ratio = 0.0;
  double max_path_dev = 0.0;
  int rev_segs = 0;
  double worst_seg_bloat = 1.0;
};

inline WaypointQualityMetrics measureWaypointQuality(const vegam::Parameterizer& traj,
                                                     const vegam::Vectors& wps) {
  WaypointQualityMetrics m;
  if (wps.size() < 2) return m;
  const double T = traj.duration();
  if (!std::isfinite(T) || !(T > 0.0)) return m;
  const vegam::Vector wp_times = traj.waypointTimes();
  if (wp_times.size() != static_cast<Eigen::Index>(wps.size())) return m;

  const std::size_t S = wps.size() - 1;
  const Eigen::Index dof = wps[0].size();
  const double l_poly = polylineLength(wps);
  const int kSub = (S > 60) ? 6 : 12;

  std::vector<double> ts_buf;
  ts_buf.reserve(S * static_cast<std::size_t>(kSub + 1));
  std::vector<Eigen::Index> seg_start(S, 0);
  std::vector<int> seg_count(S, 0);
  for (std::size_t k = 0; k < S; ++k) {
    const double t0 = std::clamp(wp_times[static_cast<Eigen::Index>(k)], 0.0, T);
    const double t1 = std::clamp(wp_times[static_cast<Eigen::Index>(k + 1)], 0.0, T);
    if (t1 - t0 <= 1e-12) continue;
    seg_start[k] = static_cast<Eigen::Index>(ts_buf.size());
    seg_count[k] = kSub + 1;
    for (int j = 0; j <= kSub; ++j) {
      ts_buf.push_back(t0 + (t1 - t0) * static_cast<double>(j) / static_cast<double>(kSub));
    }
  }

  double l_traj = 0.0;
  if (!ts_buf.empty()) {
    const Eigen::Index ns = static_cast<Eigen::Index>(ts_buf.size());
    const vegam::Vector seg_ts = Eigen::Map<const vegam::Vector>(ts_buf.data(), ns);
    vegam::Matrix sq(dof, ns), sqd(dof, ns), sqdd(dof, ns), sqddd(dof, ns);
    traj.evalDerivatives(seg_ts, sq, sqd, sqdd, sqddd);

    for (std::size_t k = 0; k < S; ++k) {
      const int cnt = seg_count[k];
      if (cnt <= 0) continue;
      const Eigen::Index start = seg_start[k];
      const double dt_k =
          wp_times[static_cast<Eigen::Index>(k + 1)] - wp_times[static_cast<Eigen::Index>(k)];
      const vegam::Vector seg = wps[k + 1] - wps[k];
      const double seg_len = seg.norm();
      double seg_traveled = 0.0;
      for (int j = 0; j < cnt; ++j) {
        if (j > 0) seg_traveled += (sq.col(start + j) - sq.col(start + j - 1)).norm();
        m.max_path_dev =
            std::max(m.max_path_dev, distanceToSegment(sq.col(start + j), wps[k], wps[k + 1]));
      }
      l_traj += seg_traveled;
      if (seg_len > 1e-4) {
        m.worst_seg_bloat = std::max(m.worst_seg_bloat, seg_traveled / seg_len);
      }
      if (k > 0 && k + 1 < S && seg_len > 1e-4 && dt_k > 1e-12) {
        const vegam::Vector prev = wps[k] - wps[k - 1];
        const vegam::Vector next = wps[k + 2] - wps[k + 1];
        const double lp = prev.norm();
        const double ln = next.norm();
        if (lp > 1e-9 && ln > 1e-9) {
          const vegam::Vector d_prev = prev / lp;
          const vegam::Vector d_cur = seg / seg_len;
          const vegam::Vector d_next = next / ln;
          if (d_prev.dot(d_cur) > 0.85 && d_cur.dot(d_next) > 0.85) {
            const double v_tol = std::max(0.05 * (seg_len / dt_k), 1e-3);
            for (int j = 0; j < cnt; ++j) {
              if (sqd.col(start + j).dot(d_cur) < -v_tol) {
                ++m.rev_segs;
                break;
              }
            }
          }
        }
      }
    }
  }
  m.arc_ratio = (l_poly > 1e-9) ? (l_traj / l_poly) : 1.0;

  const int n_tv = std::clamp(static_cast<int>(4 * S + 1), 257, 1001);
  const vegam::Vector tv_ts = vegam::Vector::LinSpaced(n_tv, 0.0, T);
  vegam::Matrix tq(dof, n_tv), tqd(dof, n_tv), tqdd(dof, n_tv), tqddd(dof, n_tv);
  traj.evalDerivatives(tv_ts, tq, tqd, tqdd, tqddd);
  vegam::Vector speeds(n_tv);
  for (int i = 0; i < n_tv; ++i) speeds[i] = tqd.col(i).norm();
  m.tv_speed_ratio = computeSpeedTotalVariationRatio(speeds);
  return m;
}

inline std::pair<double, int> maxBoundRatio(const vegam::Matrix& vals, const vegam::Vector& lo,
                                            const vegam::Vector& hi, const vegam::Vector* s_vals,
                                            const ScaleProfile* sc) {
  const Eigen::Index dof = vals.rows();
  const Eigen::Index M = vals.cols();
  const bool use_sc = (sc != nullptr && sc->active() && s_vals != nullptr && s_vals->size() == M);
  double worst = 0.0;
  int worst_j = 0;
  for (Eigen::Index k = 0; k < M; ++k) {
    const double sf = use_sc ? sc->eval((*s_vals)[k]) : 1.0;
    for (Eigen::Index j = 0; j < dof; ++j) {
      const double v = vals(j, k);
      const double l = lo[j] * sf;
      const double h = hi[j] * sf;
      double r = 0.0;
      if (v > 0.0 && std::isfinite(h)) {
        r = (h > 0.0) ? (v / h) : std::numeric_limits<double>::infinity();
      } else if (v < 0.0 && std::isfinite(l)) {
        r = (l < 0.0) ? (v / l) : std::numeric_limits<double>::infinity();
      }
      if (l > 0.0 && v < l) r = std::numeric_limits<double>::infinity();
      if (h < 0.0 && v > h) r = std::numeric_limits<double>::infinity();
      if (r > worst) {
        worst = r;
        worst_j = static_cast<int>(j);
      }
    }
  }
  return {worst, worst_j};
}

inline void appendScaleProfileSamples(const vegam::Parameterizer& traj, double T,
                                      const ScaleProfile& prof, std::vector<double>& extra_ts) {
  if (!prof.active() || prof.s.size() < 2 || !(T > 0.0)) return;
  constexpr int kSegSamples = 64;
  for (std::size_t k = 0; k + 1 < prof.s.size(); ++k) {
    const double t0 = std::clamp(traj.timeAtPathPosition(prof.s[k]), 0.0, T);
    const double t1 = std::clamp(traj.timeAtPathPosition(prof.s[k + 1]), 0.0, T);
    if (!std::isfinite(t0)) continue;
    if (!std::isfinite(t1) || t1 <= t0) {
      extra_ts.push_back(t0);
      continue;
    }
    for (int m = 0; m < kSegSamples; ++m) {
      extra_ts.push_back(t0 + (t1 - t0) * static_cast<double>(m) / (kSegSamples - 1));
    }
  }
}

inline vegam::Vector buildEvalGrid(double T, const vegam::Vector& knot_times, int n_uniform,
                                   const std::vector<double>* extra_ts = nullptr) {
  std::vector<double> ts;
  ts.reserve(static_cast<std::size_t>(n_uniform + knot_times.size()) +
             (extra_ts ? extra_ts->size() : 0));
  for (int i = 0; i < n_uniform; ++i) {
    ts.push_back(n_uniform > 1 ? (T * i) / (n_uniform - 1) : 0.0);
  }
  for (Eigen::Index i = 0; i < knot_times.size(); ++i) {
    const double tk = std::max(0.0, std::min(T, knot_times[i]));
    if (std::isfinite(tk)) ts.push_back(tk);
  }
  if (extra_ts) {
    for (double te : *extra_ts) {
      const double tc = std::max(0.0, std::min(T, te));
      if (std::isfinite(tc)) ts.push_back(tc);
    }
  }
  std::sort(ts.begin(), ts.end());
  auto end = std::unique(ts.begin(), ts.end(),
                         [](double a, double b) { return std::abs(a - b) <= 1e-13; });
  ts.erase(end, ts.end());
  if (ts.size() < 2) {
    ts = {0.0, T};
  }
  return Eigen::Map<const vegam::Vector>(ts.data(), static_cast<Eigen::Index>(ts.size()));
}

inline NativeTrace downsampleTrace(const vegam::Vector& ts, const vegam::Matrix& q,
                                   const vegam::Matrix& qd, const vegam::Matrix& qdd,
                                   const vegam::Matrix& qddd, int joint, int max_pts = 120) {
  NativeTrace tr;
  tr.present = true;
  tr.joint = joint;
  const Eigen::Index M = ts.size();
  const Eigen::Index count = std::min<Eigen::Index>(M, max_pts);
  tr.t.reserve(count);
  tr.q.reserve(count);
  tr.qd.reserve(count);
  tr.qdd.reserve(count);
  tr.qddd.reserve(count);
  for (Eigen::Index i = 0; i < count; ++i) {
    const Eigen::Index idx = (count > 1) ? ((M - 1) * i) / (count - 1) : 0;
    const auto safe = [](double x) { return std::isfinite(x) ? x : 0.0; };
    tr.t.push_back(safe(ts[idx]));
    tr.q.push_back(safe(q(joint, idx)));
    tr.qd.push_back(safe(qd(joint, idx)));
    tr.qdd.push_back(safe(qdd(joint, idx)));
    tr.qddd.push_back(safe(qddd(joint, idx)));
  }
  return tr;
}

inline bool containsIcase(const std::string& haystack, const std::string& needle) {
  if (needle.empty()) return true;
  if (needle.size() > haystack.size()) return false;
  auto lower = [](unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + 32) : c;
  };
  for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    bool match = true;
    for (std::size_t j = 0; j < needle.size(); ++j) {
      if (lower(static_cast<unsigned char>(haystack[i + j])) !=
          lower(static_cast<unsigned char>(needle[j]))) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

inline CaseReport verifyRejection(const CaseSpec& spec, const std::string* exc_type,
                                  const std::string* exc_msg, const vegam::PlanResult* result,
                                  double solve_ms) {
  CaseReport r;
  r.family = spec.family;
  r.seed = spec.seed;
  r.algorithm = spec.algorithm;
  r.dof = spec.dof;
  r.n_waypoints = spec.n_waypoints;
  r.solve_ms = solve_ms;

  if (exc_type != nullptr) {
    r.status = *exc_type;
    r.message = exc_msg ? exc_msg->substr(0, 220) : "";
    if (r.message.empty()) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("rejection_message");
      r.message = "Rejected with empty exception message";
      return r;
    }
    if (!spec.expect_status.empty() && spec.expect_exc_type.empty()) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("unexpected_reject_exception");
      r.message = "Expected status " + spec.expect_status + ", got exception " + *exc_type + ": " +
                  r.message;
      return r;
    }
    if (!spec.expect_exc_type.empty() && *exc_type != spec.expect_exc_type) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("wrong_reject_exception");
      r.message =
          "Expected exception " + spec.expect_exc_type + ", got " + *exc_type + ": " + r.message;
      return r;
    }
    if (!spec.expect_msg_substr.empty() && !containsIcase(r.message, spec.expect_msg_substr)) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("wrong_reject_message");
      r.message = "Expected message containing '" + spec.expect_msg_substr + "', got: " + r.message;
      return r;
    }
    r.outcome = Outcome::EXPECTED_REJECT;
    return r;
  }

  if (result == nullptr) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.status = "NONE";
    r.message = "No exception and no PlanResult returned";
    r.failed_checks.push_back("rejection_missing");
    return r;
  }

  r.status = vegam::toString(result->status());
  r.message = result->data.message.substr(0, 220);
  r.n_gridpoints = static_cast<int>(result->data.gridpoints.size());

  if (result->ok()) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("expected_reject_but_ok");
    r.message = "Expected rejection, got OK";
    return r;
  }
  if (!spec.expect_exc_type.empty() && spec.expect_status.empty()) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("expected_exception_got_result");
    r.message =
        "Expected exception " + spec.expect_exc_type + ", got " + r.status + ": " + r.message;
    return r;
  }
  if (!spec.expect_status.empty() && r.status != spec.expect_status) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("wrong_reject_status");
    r.message = "Expected " + spec.expect_status + ", got " + r.status + ": " + r.message;
    return r;
  }
  if (r.message.empty()) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("empty_reject_message");
    r.message = "Rejected with empty message";
    return r;
  }
  if (!spec.expect_msg_substr.empty() && !containsIcase(r.message, spec.expect_msg_substr)) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("wrong_reject_message");
    r.message = "Expected message containing '" + spec.expect_msg_substr + "', got: " + r.message;
    return r;
  }
  r.outcome = Outcome::EXPECTED_REJECT;
  return r;
}

/// Whether position, velocity or (with `check_acc`) acceleration jump between two pieces of the
/// trajectory, which samples of the trajectory cannot see.
inline bool hasJump(const vegam::Parameterizer& traj, const CaseSpec& spec, bool check_acc) {
  const double T = traj.duration();
  const vegam::Vector& knots = traj.times();
  const Eigen::Index n = knots.size() - 2;
  if (n <= 0 || !(T > 0.0)) return false;
  const double h = 1e-9 * T;
  vegam::Vector ts(2 * n);
  for (Eigen::Index i = 0; i < n; ++i) {
    ts[2 * i] = std::max(knots[i + 1] - h, 0.0);
    ts[2 * i + 1] = std::min(knots[i + 1] + h, T);
  }
  vegam::Matrix q(spec.dof, 2 * n), qd(spec.dof, 2 * n), qdd(spec.dof, 2 * n),
      qddd(spec.dof, 2 * n);
  traj.evalDerivatives(ts, q, qd, qdd, qddd);
  // Up to twice the change at the largest rate, plus rounding errors
  auto jumps = [&](const vegam::Matrix& x, const vegam::Matrix& rate, const vegam::Vector& tol) {
    const vegam::Vector max_rate = rate.cwiseAbs().rowwise().maxCoeff();
    for (Eigen::Index i = 0; i < 2 * n; i += 2) {
      const vegam::Vector change = (x.col(i + 1) - x.col(i)).cwiseAbs();
      if (!(change.array() <= (2.0 * (ts[i + 1] - ts[i]) * max_rate + tol).array()).all())
        return true;
    }
    return false;
  };
  const vegam::Vector q_tol = vegam::Vector::Constant(spec.dof, 1e-6);
  const vegam::Vector v_tol = spec.has_v ? (1e-6 * (spec.v_hi - spec.v_lo)).eval() : q_tol;
  const vegam::Vector a_tol = spec.has_a ? (1e-6 * (spec.a_hi - spec.a_lo)).eval() : q_tol;
  return jumps(q, qd, q_tol) || jumps(qd, qdd, v_tol) || (check_acc && jumps(qdd, qddd, a_tol));
}

/// Largest velocity and acceleration at the ends of a trajectory that the case did not ask for.
struct EndErrors {
  double velocity = 0.0, acceleration = 0.0;
};
inline EndErrors endErrors(const CaseSpec& spec, const vegam::Matrix& qd,
                           const vegam::Matrix& qdd) {
  EndErrors e;
  for (const bool at_end : {false, true}) {
    const vegam::JointState& state = at_end ? spec.end : spec.start;
    const Eigen::Index i = at_end ? qd.cols() - 1 : 0;
    vegam::Vector v = qd.col(i), a = qdd.col(i);
    if (state.velocity.size() > 0) {
      v -= state.velocity;
      if (state.acceleration.size() > 0)
        a -= state.acceleration;
      else
        a.setZero();
    }
    e.velocity = std::max(e.velocity, v.cwiseAbs().maxCoeff());
    e.acceleration = std::max(e.acceleration, a.cwiseAbs().maxCoeff());
  }
  return e;
}

inline CaseReport verifyPlanResult(const vegam::GeometricPathPtr& path,
                                   const vegam::PlanResult& result, const CaseSpec& spec,
                                   double solve_ms, bool capture_trace,
                                   NativeTrace* out_trace = nullptr) {
  if (spec.expect_reject) {
    return verifyRejection(spec, nullptr, nullptr, &result, solve_ms);
  }

  CaseReport r;
  r.family = spec.family;
  r.seed = spec.seed;
  r.algorithm = spec.algorithm;
  r.dof = spec.dof;
  r.n_waypoints = spec.n_waypoints;
  r.n_gridpoints = static_cast<int>(result.data.gridpoints.size());
  r.solve_ms = solve_ms;
  r.time_scaling = std::isfinite(result.data.time_scaling) ? result.data.time_scaling : 1.0;
  r.slow_trajectory = (result.ok() && std::isfinite(r.time_scaling) && r.time_scaling > 1.05);
  r.stationary = result.data.stationary;
  r.status = vegam::toString(result.status());
  r.message = result.data.message.substr(0, 220);

  if (!result.ok() || !result.trajectory) {
    r.outcome = Outcome::SOLVER_FAIL;
    return r;
  }

  const auto& traj = *result.trajectory;
  const double T = traj.duration();
  const vegam::Bound iv = path->pathInterval();
  const double s0 = std::isfinite(spec.s_start) ? spec.s_start : iv[0];
  const double s1 = std::isfinite(spec.s_end) ? spec.s_end : iv[1];
  const double path_len = s1 - s0;

  if (!std::isfinite(T) || T < 0.0 || (!r.stationary && T == 0.0)) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("invalid_duration");
    return r;
  }
  r.duration_s = T;

  if (r.stationary) {
    const vegam::Vector q_s0 = path->evalSingle(s0, 0);
    const vegam::Vector q_s1 = path->evalSingle(s1, 0);
    const vegam::Vector q_t0 = traj.evalSingle(0.0, 0);
    if (!allFinite(q_t0) || (q_t0 - q_s0).cwiseAbs().maxCoeff() > 1e-7 ||
        (q_t0 - q_s1).cwiseAbs().maxCoeff() > 1e-7) {
      r.failed_checks.push_back("boundary_pos");
      r.outcome = Outcome::ORACLE_FAIL;
    } else {
      r.outcome = Outcome::PASS;
    }
    r.v_ratio = r.a_ratio = r.j_ratio = r.fd_v_ratio = r.fd_a_ratio = r.fd_j_ratio = 0.0;
    r.end_accel_ratio = 0.0;
    if (capture_trace && out_trace) {
      out_trace->present = true;
      out_trace->joint = 0;
      out_trace->t = {0.0, 0.0};
      out_trace->q = {q_t0[0], q_t0[0]};
      out_trace->qd = {0.0, 0.0};
      out_trace->qdd = {0.0, 0.0};
      out_trace->qddd = {0.0, 0.0};
    }
    return r;
  }

  const vegam::Vector& knot_times = traj.times();
  std::vector<double> scale_ts;
  appendScaleProfileSamples(traj, T, spec.v_scale, scale_ts);
  appendScaleProfileSamples(traj, T, spec.a_scale, scale_ts);
  appendScaleProfileSamples(traj, T, spec.j_scale, scale_ts);
  appendScaleProfileSamples(traj, T, spec.tool_scale, scale_ts);
  // Two-tier adaptive verification: fast pass first (257 uniform + knots + scale profiles),
  // escalate to 2001 if near limit
  auto evalPass = [&](int n_uniform, vegam::Vector& ts, vegam::Matrix& q, vegam::Matrix& qd,
                      vegam::Matrix& qdd, vegam::Matrix& qddd, vegam::Vector& s_arr, double& vr,
                      double& ar, double& jr, int& wj) {
    ts = buildEvalGrid(T, knot_times, n_uniform, scale_ts.empty() ? nullptr : &scale_ts);
    const Eigen::Index M = ts.size();
    q.resize(spec.dof, M);
    qd.resize(spec.dof, M);
    qdd.resize(spec.dof, M);
    qddd.resize(spec.dof, M);
    s_arr.resize(M);
    traj.evalDerivatives(ts, q, qd, qdd, qddd, &s_arr);
    if (!allFinite(q) || !allFinite(qd) || !allFinite(qdd) || !allFinite(qddd) ||
        !allFinite(s_arr)) {
      return false;
    }
    vr = ar = jr = 0.0;
    wj = 0;
    if (spec.has_v) {
      auto p = maxBoundRatio(qd, spec.v_lo, spec.v_hi, &s_arr, &spec.v_scale);
      vr = p.first;
      wj = p.second;
    }
    if (spec.has_a) {
      auto p = maxBoundRatio(qdd, spec.a_lo, spec.a_hi, &s_arr, &spec.a_scale);
      ar = p.first;
      if (ar > vr) wj = p.second;
    }
    if (spec.has_j) {
      auto p = maxBoundRatio(qddd, spec.j_lo, spec.j_hi, &s_arr, &spec.j_scale);
      jr = p.first;
      if (spec.check_jerk && jr > std::max(vr, ar)) wj = p.second;
    }
    return true;
  };

  vegam::Vector ts, s_arr;
  vegam::Matrix q, qd, qdd, qddd;
  double vr = 0, ar = 0, jr = 0;
  int worst_joint = 0;
  if (!evalPass(257, ts, q, qd, qdd, qddd, s_arr, vr, ar, jr, worst_joint)) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("non_finite_eval");
    return r;
  }
  if (vr > 0.995 || ar > 0.995 || (spec.check_jerk && jr > 0.995) || spec.tool_chain != nullptr ||
      spec.dynamics != nullptr) {
    double vr2 = 0, ar2 = 0, jr2 = 0;
    int wj2 = 0;
    if (!evalPass(2001, ts, q, qd, qdd, qddd, s_arr, vr2, ar2, jr2, wj2)) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("non_finite_eval");
      return r;
    }
    const double prev_max = std::max({vr, ar, spec.check_jerk ? jr : 0.0});
    const double new_max = std::max({vr2, ar2, spec.check_jerk ? jr2 : 0.0});
    vr = std::max(vr, vr2);
    ar = std::max(ar, ar2);
    jr = std::max(jr, jr2);
    if (new_max > prev_max) worst_joint = wj2;
  }

  // Check 2: Boundary positions
  const vegam::Vector p0 = path->evalSingle(s0, 0);
  const vegam::Vector p1 = path->evalSingle(s1, 0);
  const Eigen::Index last = ts.size() - 1;
  const double pos_err =
      std::max((q.col(0) - p0).cwiseAbs().maxCoeff(), (q.col(last) - p1).cwiseAbs().maxCoeff());
  if (pos_err > 1e-7) r.failed_checks.push_back("boundary_pos");

  // Check 3: Boundary velocities
  const EndErrors end_errors = endErrors(spec, qd, qdd);
  if (end_errors.velocity > 1e-4) r.failed_checks.push_back("boundary_vel");

  // Check 4: Boundary accelerations
  const bool moving_ends = spec.start.velocity.size() > 0 || spec.end.velocity.size() > 0;
  const double end_acc_abs = end_errors.acceleration;
  double end_acc_ratio = end_acc_abs;
  if (spec.has_a && !moving_ends) {
    end_acc_ratio = 0.0;
    for (int j = 0; j < spec.dof; ++j) {
      double ref = std::max({std::abs(spec.a_lo[j]), std::abs(spec.a_hi[j]), 1e-9});
      if (!std::isfinite(ref)) ref = 1.0;
      end_acc_ratio =
          std::max({end_acc_ratio, std::abs(qdd(j, 0)) / ref, std::abs(qdd(j, last)) / ref});
    }
  }
  r.end_accel_ratio = end_acc_ratio;
  if (spec.expected_zero_end_accel && end_acc_abs > 1e-2 && end_acc_ratio > 1e-2) {
    r.failed_checks.push_back("boundary_acc");
  }

  // Check 5: Dense kinematic limits
  if (spec.has_v) {
    r.v_ratio = vr;
    if (vr > 1.0 + spec.limit_tol) r.failed_checks.push_back("vel_limit");
  }
  if (spec.has_a) {
    r.a_ratio = ar;
    if (ar > 1.0 + spec.limit_tol) r.failed_checks.push_back("acc_limit");
  }
  if (spec.has_j) {
    r.j_ratio = jr;
    if (spec.check_jerk && jr > 1.0 + spec.limit_tol) r.failed_checks.push_back("jerk_limit");
  }

  if (hasJump(traj, spec, spec.check_jerk)) r.failed_checks.push_back("discontinuity");

  // Check 6: Controller-tick finite-difference realizability
  if (spec.cycle_time > 0.0 && T >= spec.cycle_time && T / spec.cycle_time < 50000.0) {
    try {
      const vegam::Vector tc = traj.cycleTimes(spec.cycle_time);
      if (tc.size() >= 2) {
        const Eigen::Index N = tc.size();
        vegam::Matrix qc(spec.dof, N), qdc(spec.dof, N), qddc(spec.dof, N), qdddc(spec.dof, N);
        vegam::Vector sc(N);
        traj.evalDerivatives(tc, qc, qdc, qddc, qdddc, &sc);
        if (!allFinite(qc) || !allFinite(qdc) || !allFinite(qddc) || !allFinite(sc)) {
          r.failed_checks.push_back("non_finite_cycle_eval");
        } else {
          vegam::Matrix fd_v(spec.dof, N - 1), fd_a(spec.dof, N - 1), fd_j(spec.dof, N - 1);
          vegam::Vector smid(N - 1);
          bool ok_dt = true;
          for (Eigen::Index k = 0; k < N - 1; ++k) {
            const double dt = tc[k + 1] - tc[k];
            if (!(dt > 0.0)) {
              ok_dt = false;
              break;
            }
            fd_v.col(k) = (qc.col(k + 1) - qc.col(k)) / dt;
            fd_a.col(k) = (qdc.col(k + 1) - qdc.col(k)) / dt;
            fd_j.col(k) = (qddc.col(k + 1) - qddc.col(k)) / dt;
            smid[k] = 0.5 * (sc[k] + sc[k + 1]);
          }
          if (!ok_dt) {
            r.failed_checks.push_back("non_monotonic_cycle_times");
          } else {
            if (spec.has_v) {
              r.fd_v_ratio = maxBoundRatio(fd_v, spec.v_lo, spec.v_hi, &smid, &spec.v_scale).first;
              if (r.fd_v_ratio > 1.02) r.failed_checks.push_back("fd_vel_tick");
            }
            if (spec.has_a) {
              r.fd_a_ratio = maxBoundRatio(fd_a, spec.a_lo, spec.a_hi, &smid, &spec.a_scale).first;
              if (r.fd_a_ratio > 1.02) r.failed_checks.push_back("fd_acc_tick");
            }
            if (spec.check_jerk && spec.has_j && N >= 3) {
              r.fd_j_ratio = maxBoundRatio(fd_j, spec.j_lo, spec.j_hi, &smid, &spec.j_scale).first;
              if (r.fd_j_ratio > 1.05) r.failed_checks.push_back("fd_jerk_tick");
            }
          }
        }
      }
    } catch (...) {
      r.failed_checks.push_back("sample_at_cycle_error");
    }
  } else if (T > 1e-4) {
    const double dt_u = std::min(0.004, T / 50.0);
    const int n_u = static_cast<int>(std::min(501.0, std::max(20.0, std::floor(T / dt_u) + 1.0)));
    const vegam::Vector tu = vegam::Vector::LinSpaced(n_u, 0.0, T);
    const double dt = tu[1] - tu[0];
    vegam::Matrix qu(spec.dof, n_u), qdu(spec.dof, n_u), qddu(spec.dof, n_u), qdddu(spec.dof, n_u);
    vegam::Vector su(n_u);
    traj.evalDerivatives(tu, qu, qdu, qddu, qdddu, &su);
    vegam::Vector smid = 0.5 * (su.head(n_u - 1) + su.tail(n_u - 1));
    if (spec.has_v) {
      r.fd_v_ratio = maxBoundRatio((qu.rightCols(n_u - 1) - qu.leftCols(n_u - 1)) / dt, spec.v_lo,
                                   spec.v_hi, &smid, &spec.v_scale)
                         .first;
    }
    if (spec.has_a) {
      r.fd_a_ratio = maxBoundRatio((qdu.rightCols(n_u - 1) - qdu.leftCols(n_u - 1)) / dt, spec.a_lo,
                                   spec.a_hi, &smid, &spec.a_scale)
                         .first;
    }
  }

  // Check 7: Analytical tool/torque/torque-rate & path adherence
  double aux_ratio = 0.0;
  const Eigen::Index M = ts.size();
  const Eigen::Index sub_n = std::min<Eigen::Index>(M, 121);
  if (spec.tool_chain != nullptr) {
    const Eigen::Index sub_n_tool = std::min<Eigen::Index>(M, 501);
    bool tv_fail = false, ta_fail = false, tj_fail = false;
    for (Eigen::Index k = 0; k < sub_n_tool; ++k) {
      const Eigen::Index idx = (sub_n_tool > 1) ? ((M - 1) * k) / (sub_n_tool - 1) : 0;
      const vegam::Vector qk = q.col(idx), qdk = qd.col(idx), qddk = qdd.col(idx),
                          qdddk = qddd.col(idx);
      const auto st =
          spec.tool_chain->toolState(qk, &qdk, &qddk, spec.check_jerk ? &qdddk : nullptr);
      const double sf = spec.tool_scale.active() ? spec.tool_scale.eval(s_arr[idx]) : 1.0;
      if (spec.tool_v_lim > 0.0) {
        const double ratio = st.v.norm() / (spec.tool_v_lim * sf);
        aux_ratio = std::max(aux_ratio, ratio);
        if (ratio > 1.0 + spec.aux_tol) tv_fail = true;
      } else if (spec.tool_v_vec.size() == st.v.size()) {
        for (Eigen::Index j = 0; j < st.v.size(); ++j) {
          const double ratio = std::abs(st.v[j]) / (spec.tool_v_vec[j] * sf);
          aux_ratio = std::max(aux_ratio, ratio);
          if (ratio > 1.0 + spec.aux_tol) tv_fail = true;
        }
      }
      if (spec.tool_a_lim > 0.0) {
        const double ratio = st.a.norm() / (spec.tool_a_lim * sf);
        aux_ratio = std::max(aux_ratio, ratio);
        if (ratio > 1.0 + spec.aux_tol) ta_fail = true;
      } else if (spec.tool_a_vec.size() == st.a.size()) {
        for (Eigen::Index j = 0; j < st.a.size(); ++j) {
          const double ratio = std::abs(st.a[j]) / (spec.tool_a_vec[j] * sf);
          aux_ratio = std::max(aux_ratio, ratio);
          if (ratio > 1.0 + spec.aux_tol) ta_fail = true;
        }
      }
      if (spec.check_jerk && spec.tool_j_lim > 0.0) {
        const double ratio = st.j.norm() / (spec.tool_j_lim * sf);
        aux_ratio = std::max(aux_ratio, ratio);
        if (ratio > 1.0 + spec.aux_tol) tj_fail = true;
      } else if (spec.check_jerk && spec.tool_j_vec.size() == st.j.size()) {
        for (Eigen::Index j = 0; j < st.j.size(); ++j) {
          const double ratio = std::abs(st.j[j]) / (spec.tool_j_vec[j] * sf);
          aux_ratio = std::max(aux_ratio, ratio);
          if (ratio > 1.0 + spec.aux_tol) tj_fail = true;
        }
      }
    }
    if (tv_fail) r.failed_checks.push_back("tool_vel_limit");
    if (ta_fail) r.failed_checks.push_back("tool_acc_limit");
    if (tj_fail) r.failed_checks.push_back("tool_jerk_limit");
  }
  if (spec.check_path_adherence) {
    bool adh_fail = false;
    const Eigen::Index pn = std::min<Eigen::Index>(M, 65);
    for (Eigen::Index k = 0; k < pn; ++k) {
      const Eigen::Index idx = (pn > 1) ? ((M - 1) * k) / (pn - 1) : 0;
      const vegam::Vector qp = path->evalSingle(s_arr[idx], 0);
      if ((q.col(idx) - qp).cwiseAbs().maxCoeff() > 1e-7) {
        adh_fail = true;
        break;
      }
    }
    if (adh_fail) r.failed_checks.push_back("path_adherence");
  }
  if (spec.dynamics != nullptr) {
    vegam::Vector tau, tdot;
    bool t_fail = false, td_fail = false;
    for (Eigen::Index k = 0; k < sub_n; ++k) {
      const Eigen::Index idx = (sub_n > 1) ? ((M - 1) * k) / (sub_n - 1) : 0;
      const vegam::Vector qk = q.col(idx), qdk = qd.col(idx), qddk = qdd.col(idx),
                          qdddk = qddd.col(idx);
      spec.dynamics->eval(
          qk, qdk, qddk,
          (spec.check_jerk && spec.tau_dot_lim.size() == spec.dof) ? &qdddk : nullptr, tau, &tdot);
      if (spec.tau_lim.size() == spec.dof) {
        for (int j = 0; j < spec.dof; ++j) {
          const double ratio = std::abs(tau[j]) / spec.tau_lim[j];
          if (ratio > aux_ratio) {
            aux_ratio = ratio;
            worst_joint = j;
          }
          if (ratio > 1.0 + spec.aux_tol) t_fail = true;
        }
      }
      if (spec.check_jerk && spec.tau_dot_lim.size() == spec.dof) {
        for (int j = 0; j < spec.dof; ++j) {
          const double ratio = std::abs(tdot[j]) / spec.tau_dot_lim[j];
          if (ratio > aux_ratio) {
            aux_ratio = ratio;
            worst_joint = j;
          }
          if (ratio > 1.0 + spec.aux_tol) td_fail = true;
        }
      }
    }
    if (t_fail) r.failed_checks.push_back("torque_limit");
    if (td_fail) r.failed_checks.push_back("torque_rate_limit");
  }
  if (spec.tool_chain != nullptr || spec.dynamics != nullptr) {
    r.aux_ratio = aux_ratio;
  }

  // Check 8: Joint position bounds
  if (spec.lower_bound.size() == spec.dof && spec.upper_bound.size() == spec.dof) {
    bool pos_fail = false;
    for (Eigen::Index k = 0; k < M && !pos_fail; ++k) {
      for (int j = 0; j < spec.dof; ++j) {
        if (q(j, k) < spec.lower_bound[j] - 1e-6 || q(j, k) > spec.upper_bound[j] + 1e-6) {
          pos_fail = true;
          break;
        }
      }
    }
    if (pos_fail) r.failed_checks.push_back("position_bound");
  }

  // Check 9: Monotonicity & inverse lookup round-trip
  for (Eigen::Index i = 1; i < knot_times.size(); ++i) {
    if (knot_times[i] < knot_times[i - 1] - 1e-12) {
      r.failed_checks.push_back("non_monotonic_times");
      break;
    }
  }
  for (Eigen::Index i = 1; i < s_arr.size(); ++i) {
    if (s_arr[i] < s_arr[i - 1] - 1e-9) {
      r.failed_checks.push_back("non_monotonic_s");
      break;
    }
  }
  if (path_len > 0.0) {
    const double inv_tol = std::max(1e-4 * path_len, 1e-6);
    std::vector<double> stests;
    if (auto pp = std::dynamic_pointer_cast<vegam::PiecewisePolyPath>(path)) {
      const auto& wpos = pp->waypointPositions();
      for (Eigen::Index i = 0; i < wpos.size(); ++i) {
        if (wpos[i] > s0 + 1e-9 * path_len && wpos[i] < s1 - 1e-9 * path_len) {
          stests.push_back(wpos[i]);
        }
      }
    }
    if (stests.empty()) {
      for (int i = 0; i < 6; ++i) stests.push_back(s0 + (0.1 + 0.16 * i) * path_len);
    } else if (stests.size() > 6) {
      std::vector<double> sub;
      for (int i = 0; i < 6; ++i) sub.push_back(stests[(stests.size() - 1) * i / 5]);
      stests = std::move(sub);
    }
    for (double st : stests) {
      const double t_s = traj.timeAtPathPosition(st);
      if (!std::isfinite(t_s) || t_s < -1e-9 || t_s > T + 1e-9) {
        r.failed_checks.push_back("inverse_lookup_bounds");
        break;
      }
      double s_rt = 0, sd_rt = 0, sdd_rt = 0, sddd_rt = 0;
      traj.evalPathPositionSingle(std::max(0.0, std::min(T, t_s)), s_rt, sd_rt, sdd_rt, sddd_rt);
      if (std::abs(s_rt - st) > inv_tol) {
        r.failed_checks.push_back("inverse_lookup_error");
        break;
      }
    }
  }

  // Check 10: Cycle-time & target duration
  if (spec.cycle_time > 0.0) {
    const double ticks = T / spec.cycle_time;
    if (std::abs(ticks - std::round(ticks)) > 1e-6) {
      r.failed_checks.push_back("cycle_quantize");
    }
  }
  if (spec.target_duration > 0.0) {
    if (std::abs(T - spec.target_duration) > std::max(1e-3 * spec.target_duration, 1e-4)) {
      r.failed_checks.push_back("target_duration_mismatch");
    }
  }

  // Check 11: Motion-quality & chatter metrics
  if (spec.polyline_length > 1e-9) {
    double traj_len = 0.0;
    for (Eigen::Index i = 0; i + 1 < M; ++i) {
      traj_len += (q.col(i + 1) - q.col(i)).norm();
    }
    r.arc_ratio = traj_len / spec.polyline_length;
    if (spec.max_arc_ratio > 0.0 && r.arc_ratio > spec.max_arc_ratio) {
      r.failed_checks.push_back("arc_length_bloat");
    } else if (spec.is_blended_path && r.arc_ratio > 1.03) {
      r.failed_checks.push_back("blended_arc_bloat");
    }
  }
  {
    vegam::Vector speeds(M);
    for (Eigen::Index i = 0; i < M; ++i) speeds[i] = qd.col(i).norm();
    r.tv_speed_ratio = computeSpeedTotalVariationRatio(speeds);
    if (spec.max_tv_speed_ratio > 0.0 && r.tv_speed_ratio > spec.max_tv_speed_ratio) {
      r.failed_checks.push_back("speed_chatter");
    } else if (spec.max_tv_speed_ratio == 0.0 &&
               r.tv_speed_ratio > std::max(30.0, 12.0 * std::max(spec.n_waypoints, 4))) {
      r.failed_checks.push_back("speed_chatter");
    }
  }

  r.outcome = r.failed_checks.empty() ? Outcome::PASS : Outcome::ORACLE_FAIL;
  if (capture_trace && out_trace) {
    *out_trace = downsampleTrace(ts, q, qd, qdd, qddd, worst_joint);
  }
  return r;
}

/// Fixed-bin linear histogram matching fuzz/run_fuzz.py schema.
struct LinearHistogram {
  double lo = 0.0, hi = 1.0;
  std::vector<uint64_t> counts;
  uint64_t underflow = 0, overflow = 0, total = 0;

  LinearHistogram(double lo_, double hi_, std::size_t nbins) : lo(lo_), hi(hi_), counts(nbins, 0) {}

  void add(double v) {
    if (!std::isfinite(v)) return;
    ++total;
    if (v < lo) {
      ++underflow;
      return;
    }
    if (v > hi) {
      ++overflow;
      return;
    }
    const double f = (v - lo) / (hi - lo);
    std::size_t idx = static_cast<std::size_t>(f * counts.size());
    if (idx >= counts.size()) idx = counts.size() - 1;
    ++counts[idx];
  }

  void merge(const LinearHistogram& o) {
    for (std::size_t i = 0; i < counts.size(); ++i) counts[i] += o.counts[i];
    underflow += o.underflow;
    overflow += o.overflow;
    total += o.total;
  }
};

/// Log-spaced histogram supporting exact percentile estimation in O(1) memory.
struct LogHistogram {
  double lo = 1e-3, hi = 1e5;
  double log_lo = 0.0, log_hi = 0.0;
  std::vector<uint64_t> counts;
  uint64_t underflow = 0, overflow = 0, total = 0;

  LogHistogram(double lo_, double hi_, std::size_t nbins)
      : lo(lo_), hi(hi_), log_lo(std::log(lo_)), log_hi(std::log(hi_)), counts(nbins, 0) {}

  void add(double v) {
    if (!std::isfinite(v) || v <= 0.0) return;
    ++total;
    if (v < lo) {
      ++underflow;
      return;
    }
    if (v > hi) {
      ++overflow;
      return;
    }
    const double f = (std::log(v) - log_lo) / (log_hi - log_lo);
    std::size_t idx = static_cast<std::size_t>(f * counts.size());
    if (idx >= counts.size()) idx = counts.size() - 1;
    ++counts[idx];
  }

  void merge(const LogHistogram& o) {
    for (std::size_t i = 0; i < counts.size(); ++i) counts[i] += o.counts[i];
    underflow += o.underflow;
    overflow += o.overflow;
    total += o.total;
  }

  double percentile(double q) const {
    if (total == 0) return std::numeric_limits<double>::quiet_NaN();
    const double target = (q / 100.0) * static_cast<double>(total);
    double cum = static_cast<double>(underflow);
    if (cum >= target) return lo;
    const double n = static_cast<double>(counts.size());
    for (std::size_t i = 0; i < counts.size(); ++i) {
      const double next = cum + static_cast<double>(counts[i]);
      if (next >= target) {
        const double frac = counts[i] > 0 ? (target - cum) / static_cast<double>(counts[i]) : 0.5;
        const double lv = log_lo + ((static_cast<double>(i) + frac) / n) * (log_hi - log_lo);
        return std::exp(lv);
      }
      cum = next;
    }
    return hi;
  }
};

}  // namespace vegam_fuzz

#endif
