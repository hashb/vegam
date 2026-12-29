#ifndef VEGAM_FUZZ_FAMILIES_HPP
#define VEGAM_FUZZ_FAMILIES_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <vegam/all.hpp>

#include "kinematics.hpp"
#include "oracle.hpp"

namespace vegam_fuzz {

struct FamilyDef {
  int idx;
  const char* id;
  const char* name;
  const char* description;
  bool wasm_replayable;
  int default_weight_1m;
  CaseReport (*fn)(uint64_t seed, bool force_specimen, SpecimenData* out_spec);
};

inline const SerialChainKinematics& ur5Chain() {
  static const SerialChainKinematics c = makeUr5LikeChain();
  return c;
}
inline const SerialChainKinematics& fr3Chain() {
  static const SerialChainKinematics c = makeFr3LikeChain();
  return c;
}
inline const PlanarArmDynamics& dyn2Dof() {
  static const PlanarArmDynamics d(2);
  return d;
}
inline const PlanarArmDynamics& dyn3Dof() {
  static const PlanarArmDynamics d(3);
  return d;
}

inline double uni01(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * 0x1.0p-53; }
inline double uni(std::mt19937_64& rng, double a, double b) { return a + (b - a) * uni01(rng); }
inline int randint(std::mt19937_64& rng, int a, int b_excl) {
  const uint64_t span = static_cast<uint64_t>(b_excl - a);
  const uint64_t threshold = (uint64_t{0} - span) % span;
  uint64_t r = 0;
  do {
    r = rng();
  } while (r < threshold);
  return a + static_cast<int>(r % span);
}
inline double gauss(std::mt19937_64& rng, double mu, double sd) {
  double u1 = uni01(rng);
  while (u1 <= 0.0) u1 = uni01(rng);
  const double u2 = uni01(rng);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  return mu + sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
}
inline bool bern(std::mt19937_64& rng, double p) { return uni01(rng) < p; }

inline vegam::Vector randVec(std::mt19937_64& rng, int n, double a, double b) {
  vegam::Vector v(n);
  for (int i = 0; i < n; ++i) v[i] = uni(rng, a, b);
  return v;
}

inline vegam::Vectors randWaypoints(std::mt19937_64& rng, int n_wp, int dof, double a, double b) {
  vegam::Vectors wps;
  wps.reserve(n_wp);
  for (int i = 0; i < n_wp; ++i) wps.push_back(randVec(rng, dof, a, b));
  return wps;
}

inline vegam::Vectors toVecRows(const std::vector<std::vector<double>>& rows) {
  vegam::Vectors out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    out.push_back(Eigen::Map<const vegam::Vector>(r.data(), static_cast<Eigen::Index>(r.size())));
  }
  return out;
}

inline std::vector<std::vector<double>> fromVecRows(const vegam::Vectors& rows) {
  std::vector<std::vector<double>> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    out.emplace_back(r.data(), r.data() + r.size());
  }
  return out;
}

inline std::vector<double> fromEigenVec(const vegam::Vector& v) {
  return std::vector<double>(v.data(), v.data() + v.size());
}

inline vegam::PlanResult planTimed(const vegam::GeometricPathPtr& path,
                                   const vegam::LinearConstraintPtrs& lims,
                                   const vegam::PlanOptions& opts, double& ms) {
  const auto t0 = std::chrono::steady_clock::now();
  vegam::PlanResult res = vegam::plan(path, lims, opts);
  const auto t1 = std::chrono::steady_clock::now();
  ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

inline bool& useStrictOptions() {
  static bool v = false;
  return v;
}
inline bool& skipNarrowDrops() {
  static bool v = false;
  return v;
}
inline bool& forceCertTOPP() {
  static bool v = false;
  return v;
}

inline vegam::PlanOptions makeOpts(const std::string& algo, int intervals = 0,
                                   double duration = 0.0, double cycle_time = 0.0) {
  vegam::PlanOptions opts =
      useStrictOptions() ? vegam::strictPlanOptions() : vegam::fastPlanOptions();
  if (forceCertTOPP() || algo == "certtopp")
    opts.algorithm = vegam::PlanOptions::Algorithm::CertTOPP;
  else if (algo == "toppra")
    opts.algorithm = vegam::PlanOptions::Algorithm::TOPPRA;
  else if (algo == "toppra3")
    opts.algorithm = vegam::PlanOptions::Algorithm::TOPPRA3;
  else
    opts.algorithm = vegam::PlanOptions::Algorithm::Auto;
  opts.intervals = intervals;
  opts.duration = duration;
  opts.cycle_time = cycle_time;
  return opts;
}

inline void setSymBounds(CaseSpec& spec, const vegam::Vector& v, const vegam::Vector* a,
                         const vegam::Vector* j) {
  spec.has_v = true;
  spec.v_lo = -v;
  spec.v_hi = v;
  if (a) {
    spec.has_a = true;
    spec.a_lo = -(*a);
    spec.a_hi = *a;
  }
  if (j) {
    spec.has_j = true;
    spec.j_lo = -(*j);
    spec.j_hi = *j;
  }
}

inline void setAsymBounds(CaseSpec& spec, const vegam::Vector& vlo, const vegam::Vector& vhi,
                          const vegam::Vector& alo, const vegam::Vector& ahi,
                          const vegam::Vector* jlo, const vegam::Vector* jhi) {
  spec.has_v = true;
  spec.v_lo = vlo;
  spec.v_hi = vhi;
  spec.has_a = true;
  spec.a_lo = alo;
  spec.a_hi = ahi;
  if (jlo && jhi) {
    spec.has_j = true;
    spec.j_lo = *jlo;
    spec.j_hi = *jhi;
  }
}

inline void fillSpecimen(SpecimenData& sp, const CaseSpec& spec, const CaseReport& r,
                         bool wasm_replayable, bool full_precision, const std::string& path_type,
                         const vegam::Vectors& wps, const std::string& bc_type, bool has_blend,
                         double blend_tol, const ScaleProfile* sc, int intervals,
                         const std::string& note, const NativeTrace& trace,
                         const vegam::Vector* path_pos = nullptr,
                         const vegam::Vectors* h_deriv = nullptr, bool has_smooth = false,
                         double smooth_tol = 0.0, const vegam::Vector* gridpoints = nullptr,
                         const std::string& output_type = "") {
  sp.present = true;
  sp.id = spec.family + ":" + std::to_string(spec.seed);
  sp.family = spec.family;
  sp.subkind = r.subkind;
  sp.seed = spec.seed;
  sp.outcome = r.outcome;
  sp.status = r.status;
  sp.message = r.message;
  sp.failed_checks = r.failed_checks;
  sp.algorithm = spec.algorithm;
  sp.dof = spec.dof;
  sp.n_waypoints = spec.n_waypoints;
  sp.wasm_replayable = wasm_replayable;
  sp.full_precision = full_precision;
  sp.path_type = path_type;
  sp.waypoints = fromVecRows(wps);
  sp.bc_type = bc_type;
  sp.has_blend_tol = has_blend;
  sp.blend_tolerance = blend_tol;
  if (path_pos && path_pos->size() > 0) sp.path_positions = fromEigenVec(*path_pos);
  if (h_deriv && !h_deriv->empty()) sp.hermite_derivatives = fromVecRows(*h_deriv);
  sp.has_smooth_tol = has_smooth;
  sp.smooth_tolerance = smooth_tol;
  if (spec.lower_bound.size() == spec.dof && spec.upper_bound.size() == spec.dof) {
    sp.lower_bound = fromEigenVec(spec.lower_bound);
    sp.upper_bound = fromEigenVec(spec.upper_bound);
  }
  if (sc && sc->active()) sp.scale = *sc;
  if (spec.tool_chain != nullptr) {
    sp.tool_chain = spec.tool_chain->name();
    const bool is_axis =
        (spec.tool_v_vec.size() > 0 || spec.tool_a_vec.size() > 0 || spec.tool_j_vec.size() > 0);
    sp.tool_mode = is_axis ? "axis" : "norm";
    if (is_axis) {
      if (spec.tool_v_vec.size() > 0) sp.tool_v_lim = fromEigenVec(spec.tool_v_vec);
      if (spec.tool_a_vec.size() > 0) sp.tool_a_lim = fromEigenVec(spec.tool_a_vec);
      if (spec.tool_j_vec.size() > 0) sp.tool_j_lim = fromEigenVec(spec.tool_j_vec);
    } else {
      if (spec.tool_v_lim > 0.0) sp.tool_v_lim = {spec.tool_v_lim};
      if (spec.tool_a_lim > 0.0) sp.tool_a_lim = {spec.tool_a_lim};
      if (spec.tool_j_lim > 0.0) sp.tool_j_lim = {spec.tool_j_lim};
    }
    if (spec.tool_scale.active()) sp.tool_scale = spec.tool_scale;
  }
  if (spec.dynamics != nullptr) {
    sp.dynamics_dof = spec.dynamics->dof();
    if (spec.tau_lim.size() == spec.dof) sp.tau_lim = fromEigenVec(spec.tau_lim);
    if (spec.tau_dot_lim.size() == spec.dof) sp.tau_dot_lim = fromEigenVec(spec.tau_dot_lim);
  }
  if (gridpoints && gridpoints->size() > 0) sp.gridpoints = fromEigenVec(*gridpoints);
  sp.output_type = output_type;
  sp.intervals = intervals;
  sp.target_duration = spec.target_duration;
  sp.cycle_time = spec.cycle_time;
  if (spec.has_v) {
    bool sym = (spec.v_lo + spec.v_hi).cwiseAbs().maxCoeff() < 1e-12;
    if (sym) {
      sp.has_sym_v = true;
      sp.vmax = fromEigenVec(spec.v_hi);
    } else {
      sp.has_asym_v = true;
      for (int i = 0; i < spec.dof; ++i) sp.vmax_asym.push_back({spec.v_lo[i], spec.v_hi[i]});
    }
  }
  if (spec.has_a) {
    bool sym = (spec.a_lo + spec.a_hi).cwiseAbs().maxCoeff() < 1e-12;
    if (sym) {
      sp.has_sym_a = true;
      sp.amax = fromEigenVec(spec.a_hi);
    } else {
      sp.has_asym_a = true;
      for (int i = 0; i < spec.dof; ++i) sp.amax_asym.push_back({spec.a_lo[i], spec.a_hi[i]});
    }
  }
  if (spec.has_j) {
    bool sym = (spec.j_lo + spec.j_hi).cwiseAbs().maxCoeff() < 1e-12;
    if (sym) {
      sp.has_sym_j = true;
      sp.jmax = fromEigenVec(spec.j_hi);
    } else {
      sp.has_asym_j = true;
      for (int i = 0; i < spec.dof; ++i) sp.jmax_asym.push_back({spec.j_lo[i], spec.j_hi[i]});
    }
  }
  sp.note = note;
  sp.report = r;
  sp.trace = trace;
}

inline bool shouldCapture(const CaseReport& r, bool force) {
  if (force) return true;
  if (r.outcome == Outcome::SOLVER_FAIL || r.outcome == Outcome::ORACLE_FAIL ||
      r.outcome == Outcome::EXCEPTION)
    return true;
  const double mr = std::max({std::isfinite(r.v_ratio) ? r.v_ratio : 0.0,
                              std::isfinite(r.a_ratio) ? r.a_ratio : 0.0,
                              std::isfinite(r.j_ratio) ? r.j_ratio : 0.0});
  return mr > 1.001;
}

// ---------------------------------------------------------------------------
// 1. hairpin_reversals
// ---------------------------------------------------------------------------
inline CaseReport genHairpinReversals(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 8);
  const int mode = static_cast<int>(seed % 3);
  vegam::Vectors wps;
  if (mode == 0) {
    vegam::Vector a = randVec(rng, dof, -1.5, 1.5);
    vegam::Vector step = randVec(rng, dof, -1.2, 1.2);
    if (step.norm() < 0.2) step[0] = 0.8;
    vegam::Vector b = a + step;
    wps = {a, b, a};
    if (bern(rng, 0.5)) wps.push_back(a + 0.7 * step);
  } else if (mode == 1) {
    vegam::Vector a = randVec(rng, dof, -1.5, 1.5);
    vegam::Vector d = randVec(rng, dof, -1.0, 1.0);
    d = d / std::max(d.norm(), 1e-3) * uni(rng, 0.4, 1.5);
    vegam::Vector b = a + d;
    vegam::Vector ortho(dof);
    for (int i = 0; i < dof; ++i) ortho[i] = gauss(rng, 0.0, 1.0);
    ortho -= (ortho.dot(d) / d.squaredNorm()) * d;
    ortho /= std::max(ortho.norm(), 1e-6);
    const double ang = std::pow(10.0, uni(rng, -4.0, -1.0));
    vegam::Vector c = a + ortho * (d.norm() * std::tan(ang));
    wps = {a, b, c};
  } else {
    const int n_wp = randint(rng, 4, 9);
    vegam::Vector start = randVec(rng, dof, -1.2, 1.2);
    wps.push_back(start);
    for (int i = 1; i < n_wp - 1; ++i) wps.push_back(start + randVec(rng, dof, -0.8, 0.8));
    const double sd = std::pow(10.0, uni(rng, -6.0, -2.0));
    vegam::Vector eps(dof);
    for (int i = 0; i < dof; ++i) eps[i] = gauss(rng, 0.0, sd);
    wps.push_back(start + eps);
  }

  const bool use_blend = bern(rng, 0.55);
  const std::string algo = bern(rng, 0.6) ? "toppra3" : "toppra";
  const double blend_tol = std::pow(10.0, uni(rng, -3.5, -0.8));
  static const char* kBCs[] = {"clamped", "natural", "not-a-knot"};
  const char* bc = kBCs[randint(rng, 0, 3)];
  vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, {}, {vegam::BoundaryCond(bc), vegam::BoundaryCond(bc)});

  const vegam::Vector vmax = randVec(rng, dof, 1.0, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 3.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 20.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo == "toppra3") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "hairpin_reversals";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : bc, use_blend, blend_tol, nullptr, 0, "", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 2. micro_motions
// ---------------------------------------------------------------------------
inline CaseReport genMicroMotions(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int mode = static_cast<int>(seed % 3);
  int dof = 2;
  vegam::Vectors wps;
  if (mode == 0) {
    dof = 2;
    const double amp = std::pow(10.0, uni(rng, -8.0, -4.0));
    const vegam::Vector base = randVec(rng, dof, -0.5, 0.5);
    vegam::Vector d(2);
    d << -amp, amp;
    wps = {base, base + d, base};
  } else if (mode == 1) {
    dof = 6;
    const vegam::Vector base = randVec(rng, dof, -1.5, 1.5);
    const double sc = std::pow(10.0, uni(rng, -7.5, -4.5));
    wps = {base, base + randVec(rng, dof, -sc, sc)};
  } else {
    dof = randint(rng, 1, 8);
    const int n_wp = randint(rng, 2, 7);
    const vegam::Vector base = randVec(rng, dof, -1.0, 1.0);
    const double amp = std::pow(10.0, uni(rng, -7.5, -4.0));
    for (int i = 0; i < n_wp; ++i) wps.push_back(base + randVec(rng, dof, -amp, amp));
  }

  const bool use_blend = (wps.size() >= 3 && bern(rng, 0.4));
  const double blend_tol = std::pow(10.0, uni(rng, -8.0, -5.0));
  const std::string algo = bern(rng, 0.5) ? "toppra3" : "toppra";
  vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});

  const vegam::Vector vmax = randVec(rng, dof, 0.5, 5.0);
  const vegam::Vector amax = randVec(rng, dof, 1.0, 20.0);
  const vegam::Vector jmax = randVec(rng, dof, 10.0, 200.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo == "toppra3") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "micro_motions";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, true, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : "clamped", use_blend, blend_tol, nullptr, 0, "", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 3. stationary_and_duplicates
// ---------------------------------------------------------------------------
inline CaseReport genStationaryAndDuplicates(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 8);
  const int mode = static_cast<int>(seed % 4);
  const vegam::Vector base = randVec(rng, dof, -1.5, 1.5);
  bool dedup = false;
  vegam::Vectors wps;
  if (mode == 0) {
    const int n_wp = randint(rng, 2, 6);
    for (int i = 0; i < n_wp; ++i) wps.push_back(base);
  } else if (mode == 1) {
    const int n_mid = randint(rng, 2, 5);
    vegam::Vectors mid;
    for (int i = 0; i < n_mid; ++i) mid.push_back(base + randVec(rng, dof, -1.0, 1.0));
    const int nl = randint(rng, 2, 4), nt = randint(rng, 2, 4);
    for (int i = 0; i < nl; ++i) wps.push_back(mid.front());
    for (int i = 1; i + 1 < n_mid; ++i) wps.push_back(mid[i]);
    for (int i = 0; i < nt; ++i) wps.push_back(mid.back());
  } else if (mode == 2) {
    const int n_raw = randint(rng, 3, 6);
    vegam::Vectors raw;
    for (int i = 0; i < n_raw; ++i) raw.push_back(base + randVec(rng, dof, -1.2, 1.2));
    wps.push_back(raw[0]);
    for (int i = 1; i < n_raw; ++i) {
      wps.push_back(raw[i]);
      if (bern(rng, 0.65)) {
        const double eps = bern(rng, 0.5) ? 0.0 : std::pow(10.0, uni(rng, -11.0, -6.0));
        wps.push_back(raw[i] +
                      (eps > 0.0 ? randVec(rng, dof, -eps, eps) : vegam::Vector::Zero(dof)));
      }
    }
    dedup = bern(rng, 0.5);
  } else {
    vegam::Vectors raw = {base + randVec(rng, dof, -1.0, 1.0), base + randVec(rng, dof, -1.0, 1.0),
                          base + randVec(rng, dof, -1.0, 1.0), base + randVec(rng, dof, -1.0, 1.0)};
    wps = {raw[0], raw[0] + randVec(rng, dof, -1e-7, 1e-7), raw[1],
           raw[2], raw[2] + randVec(rng, dof, -1e-8, 1e-8), raw[3]};
    dedup = true;
  }

  if (dedup) {
    wps = vegam::removeDuplicateWaypoints(wps, 1e-5);
    if (wps.size() == 1) wps.push_back(wps[0]);
  }

  const bool use_blend = bern(rng, 0.55);
  const double blend_tol = 0.02;
  const std::string algo = bern(rng, 0.5) ? "toppra3" : "toppra";
  vegam::GeometricPathPtr path;
  try {
    path = use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                     : vegam::PiecewisePolyPath::cubicSpline(
                           wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  } catch (const std::exception& exc) {
    CaseReport r;
    r.family = "stationary_and_duplicates";
    r.seed = seed;
    r.outcome = Outcome::EXCEPTION;
    r.status = "std::exception";
    r.message = std::string(exc.what()).substr(0, 220);
    r.failed_checks = {"cpp_exception"};
    r.algorithm = algo;
    r.dof = dof;
    r.n_waypoints = static_cast<int>(wps.size());
    if (out_spec && shouldCapture(r, force)) {
      CaseSpec spec;
      spec.family = "stationary_and_duplicates";
      spec.seed = seed;
      spec.algorithm = algo;
      spec.dof = dof;
      spec.n_waypoints = static_cast<int>(wps.size());
      fillSpecimen(*out_spec, spec, r, false, true, use_blend ? "blended" : "spline", wps,
                   use_blend ? "" : "clamped", use_blend, blend_tol, nullptr, 0,
                   dedup ? "deduped" : "raw duplicates", NativeTrace{});
    }
    return r;
  }

  const vegam::Vector vmax = randVec(rng, dof, 1.0, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 3.0, 10.0);
  const vegam::Vector jmax = randVec(rng, dof, 20.0, 100.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo == "toppra3") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "stationary_and_duplicates";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, true, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : "clamped", use_blend, blend_tol, nullptr, 0,
                 dedup ? "deduped" : "raw duplicates", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 4. singularity_jumps
// ---------------------------------------------------------------------------
inline CaseReport genSingularityJumps(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = bern(rng, 0.5) ? 6 : 7;
  const int mode = static_cast<int>(seed % 2);
  const int n_wp = randint(rng, 12, 32);
  vegam::Vectors wps;
  wps.reserve(n_wp);
  if (mode == 0) {
    vegam::Vector q = randVec(rng, dof, -1.0, 1.0);
    wps.push_back(q);
    const int jump_idx = randint(rng, 3, n_wp - 3);
    const int wj = dof - 2;
    for (int i = 1; i < n_wp; ++i) {
      if (i == jump_idx) {
        q[wj] += (bern(rng, 0.5) ? 1.0 : -1.0) * uni(rng, 0.6, 2.2);
        q[wj - 1] += uni(rng, -0.8, 0.8);
      } else {
        q += randVec(rng, dof, -1e-3, 1e-3);
      }
      wps.push_back(q);
    }
  } else {
    vegam::Vector q = randVec(rng, dof, -1.2, 1.2);
    wps.push_back(q);
    for (int i = 1; i < n_wp; ++i) {
      vegam::Vector step = randVec(rng, dof, -0.7, 0.7);
      if (wps.size() > 1 && bern(rng, 0.4)) {
        step = -0.8 * (wps[wps.size() - 1] - wps[wps.size() - 2]) + randVec(rng, dof, -0.2, 0.2);
      }
      q += step;
      wps.push_back(q);
    }
  }

  const bool use_blend = bern(rng, 0.65);
  const double blend_tol = std::pow(10.0, uni(rng, -2.5, -0.9));
  const char* bc = bern(rng, 0.5) ? "clamped" : "natural";
  const std::string algo = bern(rng, 0.55) ? "toppra3" : "toppra";
  vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, {}, {vegam::BoundaryCond(bc), vegam::BoundaryCond(bc)});

  const vegam::Vector vmax = randVec(rng, dof, 1.2, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 150.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo == "toppra3") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "singularity_jumps";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : bc, use_blend, blend_tol, nullptr, 0, "", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 5. dense_smooth_knots
// ---------------------------------------------------------------------------
inline CaseReport genDenseSmoothKnots(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int mode = static_cast<int>(seed % 6);
  int dof = 1, n_wp = 100, intervals = 0;
  std::string subkind;
  vegam::Vectors wps;
  constexpr double kPi = 3.14159265358979323846;

  if (mode == 0) {
    dof = 1;
    n_wp = randint(rng, 100, 320);
    wps.reserve(n_wp);
    const double amp = uni(rng, -0.02, 0.02);
    for (int i = 0; i < n_wp; ++i) {
      const double s = static_cast<double>(i) / (n_wp - 1);
      vegam::Vector q(1);
      q[0] = -2.0 * kPi + 4.0 * kPi * s + amp * std::sin(6.0 * kPi * s);
      wps.push_back(q);
    }
    static const int kInts[] = {0, 400, 800, 1000};
    intervals = kInts[randint(rng, 0, 4)];
  } else if (mode == 1) {
    dof = randint(rng, 3, 8);
    n_wp = randint(rng, 60, 220);
    vegam::Vector f1 = randVec(rng, dof, 0.5, 2.5), f2 = randVec(rng, dof, 1.0, 4.0);
    vegam::Vector a1 = randVec(rng, dof, 0.3, 1.2), a2 = randVec(rng, dof, 0.05, 0.3);
    vegam::Vector p1 = randVec(rng, dof, 0.0, 6.28), p2 = randVec(rng, dof, 0.0, 6.28);
    wps.reserve(n_wp);
    for (int i = 0; i < n_wp; ++i) {
      const double t = static_cast<double>(i) / (n_wp - 1);
      vegam::Vector q(dof);
      for (int j = 0; j < dof; ++j) {
        q[j] = a1[j] * std::sin(2.0 * kPi * f1[j] * t + p1[j]) +
               a2[j] * std::cos(2.0 * kPi * f2[j] * t + p2[j]);
      }
      wps.push_back(q);
    }
  } else if (mode == 2) {
    dof = randint(rng, 2, 7);
    n_wp = randint(rng, 60, 160);
    vegam::Vector amp = randVec(rng, dof, -1.5, 1.5);
    vegam::Vector freq = randVec(rng, dof, 0.8, 2.2);
    vegam::Vector ph = randVec(rng, dof, 0.0, 3.14);
    wps.reserve(n_wp);
    for (int i = 0; i < n_wp; ++i) {
      const double t = static_cast<double>(i) / (n_wp - 1);
      vegam::Vector q(dof);
      for (int j = 0; j < dof; ++j) q[j] = amp[j] * std::sin(kPi * t * freq[j] + ph[j]);
      wps.push_back(q);
    }
  } else {
    dof = randint(rng, 3, 7);
    n_wp = randint(rng, 6, 14);
    wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  }

  const bool explicit_grid = (mode >= 3);
  const std::string algo =
      explicit_grid
          ? (bern(rng, 0.5) ? "toppra3" : "toppra")
          : (((mode != 0 && bern(rng, 0.4)) || (mode == 0 && intervals <= 400 && bern(rng, 0.4)))
                 ? "toppra3"
                 : "toppra");
  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  const vegam::Bound iv = path->pathInterval();
  const double s0 = iv[0], s1 = iv[1], L = s1 - s0;
  vegam::Vector explicit_gp;
  ScaleProfile prof;
  if (mode == 3) {
    subkind = "gridpoints_uniform";
    const int ng = randint(rng, 40, 120);
    explicit_gp = vegam::Vector::LinSpaced(ng + 1, s0, s1);
  } else if (mode == 4) {
    subkind = "gridpoints_uneven";
    const int ng = randint(rng, 40, 120);
    std::vector<double> gs;
    gs.reserve(ng + 1);
    gs.push_back(s0);
    for (int i = 1; i < ng; ++i) {
      const double u = static_cast<double>(i) / ng;
      // Cluster near start/end and mid-path smoothly and strictly monotonically
      const double warped = 0.5 - 0.5 * std::cos(kPi * u);
      const double jitter = (uni(rng, -0.15, 0.15)) / ng;
      gs.push_back(std::max(gs.back() + 1e-6 * L,
                            std::min(s1 - 1e-6 * L * (ng - i), s0 + (warped + jitter) * L)));
    }
    gs.push_back(s1);
    std::sort(gs.begin(), gs.end());
    explicit_gp = Eigen::Map<const vegam::Vector>(gs.data(), static_cast<Eigen::Index>(gs.size()));
  } else if (mode == 5) {
    subkind = "gridpoints_kink_aligned";
    const double low = uni(rng, 0.2, 0.5);
    const double k1 = s0 + 0.25 * L, k2 = s0 + 0.35 * L, k3 = s0 + 0.65 * L, k4 = s0 + 0.75 * L;
    prof.s = {s0, k1, k2, k3, k4, s1};
    prof.v = {1.0, 1.0, low, low, 1.0, 1.0};
    std::vector<double> gs;
    const int ng = randint(rng, 40, 100);
    for (int i = 0; i <= ng; ++i) gs.push_back(s0 + (L * i) / ng);
    for (double kp : {k1, k2, k3, k4}) gs.push_back(kp);
    std::sort(gs.begin(), gs.end());
    auto end = std::unique(gs.begin(), gs.end(),
                           [L](double a, double b) { return std::abs(b - a) < 1e-9 * L; });
    gs.erase(end, gs.end());
    gs.front() = s0;
    gs.back() = s1;
    explicit_gp = Eigen::Map<const vegam::Vector>(gs.data(), static_cast<Eigen::Index>(gs.size()));
  }

  const vegam::Vector vmax = randVec(rng, dof, 1.5, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 14.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 180.0);
  vegam::LinearConstraintPtrs lims;
  if (prof.active()) {
    auto sfn = [prof](double s) { return prof.eval(s); };
    lims.push_back(std::make_shared<vegam::constraint::JointVelocity>(
        vegam::constraint::Limits(vmax).scaled(sfn)));
    lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(
        vegam::constraint::Limits(amax).scaled(sfn)));
    if (algo == "toppra3") {
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(
          vegam::constraint::Limits(jmax).scaled(sfn)));
    }
  } else {
    lims.push_back(std::make_shared<vegam::constraint::JointVelocity>(vmax));
    lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(amax));
    if (algo == "toppra3") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
  }

  auto opts = makeOpts(algo, intervals);
  if (explicit_grid) opts.gridpoints = explicit_gp;
  double ms = 0.0;
  auto res = planTimed(path, lims, opts, ms);
  CaseSpec spec;
  spec.family = "dense_smooth_knots";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  if (prof.active()) {
    spec.v_scale = prof;
    spec.a_scale = prof;
    spec.j_scale = prof;
  }
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  r.subkind = subkind;
  if (out_spec && shouldCapture(r, force)) {
    std::string note =
        std::to_string(n_wp) + " knots, " +
        (explicit_grid ? subkind
                       : ("intervals=" + (intervals ? std::to_string(intervals) : "auto")));
    fillSpecimen(*out_spec, spec, r, (!explicit_grid && n_wp <= 160), true, "spline", wps,
                 "clamped", false, 0.0, prof.active() ? &prof : nullptr, intervals, note, tr,
                 nullptr, nullptr, false, 0.0, explicit_grid ? &explicit_gp : nullptr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 6. limit_overshoot_enforcement
// ---------------------------------------------------------------------------
inline CaseReport genLimitOvershoot(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int mode = static_cast<int>(seed % 3);
  const int dof = (mode == 1) ? randint(rng, 2, 11) : randint(rng, 3, 8);
  const int n_wp = randint(rng, 5, 16);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.8, 1.8);
  static const int kInts[] = {20, 35, 50, 80};
  const int intervals = kInts[randint(rng, 0, 4)];
  const bool asym = bern(rng, 0.5);
  std::string algo = bern(rng, 0.55) ? "toppra3" : "toppra";

  vegam::GeometricPathPtr path;
  std::string path_type = "spline";
  vegam::Vector path_pos;
  vegam::Vectors h_deriv;
  if (mode == 1) {
    algo = "toppra";  // C1 Hermite spline (toppra#198) is 2nd-order only
    path_type = "hermite";
    std::vector<double> sv(n_wp);
    sv[0] = 0.0;
    const double scale = uni(rng, 1.0, 10.0);
    for (int i = 1; i < n_wp - 1; ++i) sv[i] = uni(rng, 0.05, 0.95);
    sv[n_wp - 1] = 1.0;
    std::sort(sv.begin() + 1, sv.end() - 1);
    for (double& x : sv) x *= scale;
    for (int i = 1; i < n_wp; ++i) {
      if (sv[i] <= sv[i - 1] + 1e-2) sv[i] = sv[i - 1] + 0.05;
    }
    path_pos = Eigen::Map<const vegam::Vector>(sv.data(), n_wp);
    h_deriv = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
    path = vegam::PiecewisePolyPath::cubicHermiteSpline(wps, h_deriv, path_pos);
  } else {
    path = vegam::PiecewisePolyPath::cubicSpline(
        wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  }

  CaseSpec spec;
  spec.family = "limit_overshoot_enforcement";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  vegam::LinearConstraintPtrs lims;
  if (asym) {
    const vegam::Vector vhi = randVec(rng, dof, 0.8, 3.0), vlo = -randVec(rng, dof, 0.4, 2.5);
    const vegam::Vector ahi = randVec(rng, dof, 1.5, 12.0), alo = -randVec(rng, dof, 0.8, 8.0);
    lims.push_back(
        std::make_shared<vegam::constraint::JointVelocity>(vegam::constraint::Limits(vlo, vhi)));
    lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(
        vegam::constraint::Limits(alo, ahi)));
    if (algo == "toppra3") {
      const vegam::Vector jhi = randVec(rng, dof, 20.0, 150.0),
                          jlo = -randVec(rng, dof, 15.0, 100.0);
      lims.push_back(
          std::make_shared<vegam::constraint::JointJerk>(vegam::constraint::Limits(jlo, jhi)));
      setAsymBounds(spec, vlo, vhi, alo, ahi, &jlo, &jhi);
    } else {
      setAsymBounds(spec, vlo, vhi, alo, ahi, nullptr, nullptr);
    }
  } else {
    const vegam::Vector vmax = randVec(rng, dof, 0.5, 3.5);
    const vegam::Vector amax = randVec(rng, dof, 0.5, 10.0);
    const vegam::Vector jmax = randVec(rng, dof, 15.0, 120.0);
    lims.push_back(std::make_shared<vegam::constraint::JointVelocity>(vmax));
    lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(amax));
    if (algo == "toppra3") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
    setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  }

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo, intervals), ms);
  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, !asym, false, path_type, wps,
                 path_type == "spline" ? "clamped" : "", false, 0.0, nullptr, intervals,
                 std::string(asym ? "asymmetric, " : "symmetric, ") + path_type +
                     ", intervals=" + std::to_string(intervals),
                 tr, path_type == "hermite" ? &path_pos : nullptr,
                 path_type == "hermite" ? &h_deriv : nullptr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 7. scaling_and_stiff_ratios
// ---------------------------------------------------------------------------
inline CaseReport genScalingAndStiff(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 7);
  const int n_wp = randint(rng, 3, 8);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const int mode = static_cast<int>(seed % 4);
  const std::string algo = "toppra3";
  vegam::Vector vmax(dof), amax(dof), jmax(dof);
  vegam::GeometricPathPtr path;
  double k_check = 0.0;
  vegam::Vector path_pos;
  std::string note;

  if (mode == 0) {
    vmax = randVec(rng, dof, 0.5, 5.0);
    amax = randVec(rng, dof, 1.0, 20.0);
    jmax = amax.array().square() / vmax.array();
    path = vegam::PiecewisePolyPath::cubicSpline(
        wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
    note = "critical a^2/j == v";
  } else if (mode == 1) {
    vmax = randVec(rng, dof, 1.0, 5.0);
    amax = randVec(rng, dof, 5.0, 30.0);
    jmax = vegam::Vector::Constant(dof, std::pow(10.0, uni(rng, 4.0, 5.7)));
    path = vegam::PiecewisePolyPath::cubicSpline(
        wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
    note = "extreme jerk " + std::to_string(static_cast<long long>(jmax[0]));
  } else if (mode == 2) {
    k_check = std::pow(10.0, uni(rng, -3.0, -1.0));
    vmax = randVec(rng, dof, 1.0, 3.0) * k_check;
    amax = randVec(rng, dof, 3.0, 10.0) * (k_check * k_check);
    jmax = randVec(rng, dof, 20.0, 100.0) * (k_check * k_check * k_check);
    path = vegam::PiecewisePolyPath::cubicSpline(
        wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
    note = "tiny limit scale";
  } else {
    const double L = std::pow(10.0, uni(rng, -4.0, 4.0));
    vmax = randVec(rng, dof, 1.0, 3.0);
    amax = randVec(rng, dof, 3.0, 10.0);
    jmax = randVec(rng, dof, 20.0, 100.0);
    path_pos = vegam::Vector::LinSpaced(n_wp, 0.0, L);
    path = vegam::PiecewisePolyPath::cubicSpline(
        wps, path_pos, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
    note = "path length scaling";
  }

  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
      std::make_shared<vegam::constraint::JointJerk>(jmax),
  };
  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "scaling_and_stiff_ratios";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (mode == 2 && r.outcome == Outcome::PASS && k_check > 0.0) {
    vegam::LinearConstraintPtrs base{
        std::make_shared<vegam::constraint::JointVelocity>(vmax / k_check),
        std::make_shared<vegam::constraint::JointAcceleration>(amax / (k_check * k_check)),
        std::make_shared<vegam::constraint::JointJerk>(jmax / (k_check * k_check * k_check)),
    };
    auto rb = vegam::plan(path, base, makeOpts(algo));
    if (rb.ok() && rb.trajectory && rb.trajectory->duration() > 0.0) {
      const double expected_T = rb.trajectory->duration() / k_check;
      const double rel_err = std::abs(r.duration_s - expected_T) / expected_T;
      if (rel_err > 5e-3) {
        r.failed_checks.push_back("scaling_invariance");
        r.outcome = Outcome::ORACLE_FAIL;
        r.message = "Scaling invariance rel_err=" + std::to_string(rel_err);
      }
    }
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, mode != 3, false, "spline", wps, "clamped", false, 0.0,
                 nullptr, 0, note, tr, mode == 3 ? &path_pos : nullptr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 8. boundary_acceleration_vibration
// ---------------------------------------------------------------------------
inline CaseReport genBoundaryAccel(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 8);
  const int mode = static_cast<int>(seed % 4);
  const int n_wp = (mode == 0) ? 2 : randint(rng, 3, 9);
  vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  vegam::BoundaryCondFull bcs{vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped};
  std::string bc_label = "clamped";
  int bc_order = 0;
  vegam::Vector bc_start_vec, bc_end_vec;
  if (mode == 0) {
    wps[1] = wps[0] + randVec(rng, dof, -0.12, 0.12);
  } else if (mode == 1) {
    bcs = {vegam::BoundaryCond::Natural, vegam::BoundaryCond::Natural};
    bc_label = "natural";
  } else if (mode == 2) {
    bcs = {vegam::BoundaryCond::NotAKnot, vegam::BoundaryCond::NotAKnot};
    bc_label = "not-a-knot";
  } else {
    bc_order = bern(rng, 0.5) ? 1 : 2;
    bc_start_vec = randVec(rng, dof, -1.0, 1.0);
    bc_end_vec = randVec(rng, dof, -1.0, 1.0);
    bcs = {vegam::BoundaryCond(bc_order, bc_start_vec), vegam::BoundaryCond(bc_order, bc_end_vec)};
    bc_label = "manual_order_" + std::to_string(bc_order);
  }

  auto path = vegam::PiecewisePolyPath::cubicSpline(wps, {}, bcs);
  const vegam::Vector vmax = randVec(rng, dof, 1.5, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 3.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 20.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
      std::make_shared<vegam::constraint::JointJerk>(jmax),
  };
  auto opts = makeOpts("toppra3");
  opts.toppra3.zero_end_acceleration = true;
  double ms = 0.0;
  auto res = planTimed(path, lims, opts, ms);

  CaseSpec spec;
  spec.family = "boundary_acceleration_vibration";
  spec.seed = seed;
  spec.algorithm = "toppra3";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, mode != 3, false, "spline", wps, mode != 3 ? bc_label : "",
                 false, 0.0, nullptr, 0, "bc=" + bc_label, tr);
    if (bc_order > 0) {
      out_spec->bc_order = bc_order;
      out_spec->bc_start.assign(bc_start_vec.data(), bc_start_vec.data() + bc_start_vec.size());
      out_spec->bc_end.assign(bc_end_vec.data(), bc_end_vec.data() + bc_end_vec.size());
    }
  }
  return r;
}

// ---------------------------------------------------------------------------
// 9. franka_1khz_cycle_quantize
// ---------------------------------------------------------------------------
inline CaseReport genFranka1kHz(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  static const double kV[7] = {2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61};
  static const double kA[7] = {15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0};
  static const double kJ[7] = {7500.0, 3750.0, 5000.0, 6250.0, 7500.0, 10000.0, 10000.0};
  const int dof = 7;
  const int n_wp = randint(rng, 3, 12);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const double sc = uni(rng, 0.15, 1.0);
  const vegam::Vector vmax = Eigen::Map<const vegam::Vector>(kV, 7) * sc;
  const vegam::Vector amax = Eigen::Map<const vegam::Vector>(kA, 7) * sc;
  const vegam::Vector jmax = bern(rng, 0.5) ? (Eigen::Map<const vegam::Vector>(kJ, 7) * sc).eval()
                                            : randVec(rng, 7, 50.0, 500.0);
  const double ct = bern(rng, 0.5) ? 0.001 : 0.004;
  const bool use_blend = bern(rng, 0.55);
  const double blend_tol = uni(rng, 0.005, 0.08);
  vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});

  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
      std::make_shared<vegam::constraint::JointJerk>(jmax),
  };
  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts("toppra3", 0, 0.0, ct), ms);
  CaseSpec spec;
  spec.family = "franka_1khz_cycle_quantize";
  spec.seed = seed;
  spec.algorithm = "toppra3";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  spec.cycle_time = ct;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : "clamped", use_blend, blend_tol, nullptr, 0,
                 "FR3 dt=" + std::to_string(static_cast<int>(ct * 1000)) + "ms", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 10. path_varying_limits
// ---------------------------------------------------------------------------
inline CaseReport genPathVarying(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 3, 8);
  const int n_wp = randint(rng, 4, 10);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const bool use_blend = bern(rng, 0.5);
  const double blend_tol = 0.03;
  vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  const vegam::Bound iv = path->pathInterval();
  const double s0 = iv[0], L = iv[1] - iv[0];
  const double low = uni(rng, 0.12, 0.45);
  std::string subkind;
  ScaleProfile prof;
  const int mode = skipNarrowDrops() ? static_cast<int>(seed % 2) : static_cast<int>(seed % 3);
  if (mode == 0) {
    prof.s = {s0, s0 + 0.25 * L, s0 + 0.30 * L, s0 + 0.70 * L, s0 + 0.75 * L, iv[1]};
    prof.v = {1.0, 1.0, low, low, 1.0, 1.0};
  } else if (mode == 1) {
    prof.s = {s0, s0 + 0.15 * L, s0 + 0.50 * L, s0 + 0.85 * L, iv[1]};
    prof.v = {low, 1.0, 1.0, low, low};
  } else {
    subkind = "narrow_limit_drop";
    const double drop_frac = std::pow(10.0, uni(rng, -3.0, std::log10(0.05)));
    const double center = uni(rng, 0.15, 0.85);
    const double a = std::max(0.01, center - 0.5 * drop_frac);
    const double b = std::min(0.99, a + drop_frac);
    const double ramp = std::max(1e-5, 0.15 * (b - a));
    prof.s = {s0,         s0 + std::max(1e-6, a - ramp) * L,       s0 + a * L,
              s0 + b * L, s0 + std::min(1.0 - 1e-6, b + ramp) * L, iv[1]};
    prof.v = {1.0, 1.0, low, low, 1.0, 1.0};
  }
  auto scale_fn = [prof](double s) { return prof.eval(s); };
  const std::string algo = bern(rng, 0.6) ? "toppra3" : "toppra";
  const vegam::Vector vmax = randVec(rng, dof, 1.5, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(
          vegam::constraint::Limits(vmax).scaled(scale_fn)),
      std::make_shared<vegam::constraint::JointAcceleration>(
          vegam::constraint::Limits(amax).scaled(scale_fn)),
  };
  if (algo == "toppra3") {
    lims.push_back(std::make_shared<vegam::constraint::JointJerk>(
        vegam::constraint::Limits(jmax).scaled(scale_fn)));
  }

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "path_varying_limits";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.v_scale = prof;
  spec.a_scale = prof;
  spec.j_scale = prof;
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  r.subkind = subkind;
  if (out_spec && shouldCapture(r, force)) {
    std::string note = "slowdown factor=" + std::to_string(low).substr(0, 4);
    if (!subkind.empty()) note += " (" + subkind + ")";
    fillSpecimen(*out_spec, spec, r, true, true, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : "clamped", use_blend, blend_tol, &prof, 0, note, tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 11. cartesian_tool_and_redundant
// ---------------------------------------------------------------------------
inline CaseReport genCartesianTool(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const bool use_fr3 = (seed % 2 == 1);
  const bool use_axis = (((seed / 2) % 2) == 1);
  const SerialChainKinematics& chain = use_fr3 ? fr3Chain() : ur5Chain();
  const int dof = chain.dof();
  const int n_wp = randint(rng, 3, 7);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.1, 1.1);
  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  const vegam::Bound iv = path->pathInterval();
  const double s0 = iv[0], L = iv[1] - iv[0];

  const std::string algo = bern(rng, 0.55) ? "toppra3" : "toppra";
  const vegam::Vector vmax = vegam::Vector::Constant(dof, 2.5);
  const vegam::Vector amax = vegam::Vector::Constant(dof, 8.0);
  const vegam::Vector jmax = vegam::Vector::Constant(dof, 80.0);
  const double tv_lim = uni(rng, 0.25, 1.2);
  const double ta_lim = uni(rng, 1.5, 6.0);
  const double tj_lim = uni(rng, 20.0, 100.0);
  const vegam::Vector tv_vec = randVec(rng, 3, 0.25, 1.2);
  const vegam::Vector ta_vec = randVec(rng, 3, 1.5, 6.0);
  const vegam::Vector tj_vec = randVec(rng, 3, 20.0, 100.0);
  const bool use_sc = bern(rng, 0.4);
  ScaleProfile tprof;
  if (use_sc) {
    tprof.s = {s0, s0 + 0.35 * L, s0 + 0.65 * L, iv[1]};
    tprof.v = {1.0, 0.5, 0.5, 1.0};
  }

  const SerialChainKinematics* cptr = &chain;
  auto tv_fn = [cptr](const vegam::Vector& q, const vegam::Vector& qd) {
    return cptr->toolVel(q, qd);
  };
  auto ta_fn = [cptr](const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd) {
    return cptr->toolAcc(q, qd, qdd);
  };
  auto tj_fn = [cptr](const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd,
                      const vegam::Vector& qddd) { return cptr->toolJerk(q, qd, qdd, qddd); };

  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (use_axis) {
    if (use_sc) {
      auto sfn = [tprof](double s) { return tprof.eval(s); };
      lims.push_back(std::make_shared<vegam::constraint::ToolVelocity>(
          tv_fn, vegam::constraint::Limits(tv_vec).scaled(sfn)));
      lims.push_back(std::make_shared<vegam::constraint::ToolAcceleration>(
          ta_fn, vegam::constraint::Limits(ta_vec).scaled(sfn)));
      if (algo == "toppra3") {
        lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
        lims.push_back(std::make_shared<vegam::constraint::ToolJerk>(
            tj_fn, vegam::constraint::Limits(tj_vec).scaled(sfn)));
      }
    } else {
      lims.push_back(std::make_shared<vegam::constraint::ToolVelocity>(tv_fn, tv_vec));
      lims.push_back(std::make_shared<vegam::constraint::ToolAcceleration>(ta_fn, ta_vec));
      if (algo == "toppra3") {
        lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
        lims.push_back(std::make_shared<vegam::constraint::ToolJerk>(tj_fn, tj_vec));
      }
    }
  } else if (use_sc) {
    auto sfn = [tprof](double s) { return tprof.eval(s); };
    lims.push_back(std::make_shared<vegam::constraint::ToolVelocityNorm>(
        tv_fn, vegam::constraint::scaledLimit(tv_lim, sfn)));
    lims.push_back(std::make_shared<vegam::constraint::ToolAccelerationNorm>(
        ta_fn, vegam::constraint::scaledLimit(ta_lim, sfn)));
    if (algo == "toppra3") {
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
      lims.push_back(std::make_shared<vegam::constraint::ToolJerkNorm>(
          tj_fn, vegam::constraint::scaledLimit(tj_lim, sfn)));
    }
  } else {
    lims.push_back(std::make_shared<vegam::constraint::ToolVelocityNorm>(tv_fn, tv_lim));
    lims.push_back(std::make_shared<vegam::constraint::ToolAccelerationNorm>(ta_fn, ta_lim));
    if (algo == "toppra3") {
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
      lims.push_back(std::make_shared<vegam::constraint::ToolJerkNorm>(tj_fn, tj_lim));
    }
  }

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "cartesian_tool_and_redundant";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.tool_chain = cptr;
  if (use_axis) {
    spec.tool_v_vec = tv_vec;
    spec.tool_a_vec = ta_vec;
    if (algo == "toppra3") spec.tool_j_vec = tj_vec;
  } else {
    spec.tool_v_lim = tv_lim;
    spec.tool_a_lim = ta_lim;
    spec.tool_j_lim = (algo == "toppra3") ? tj_lim : 0.0;
  }
  spec.tool_scale = tprof;
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");
  spec.check_path_adherence = use_fr3;
  spec.aux_tol = 2e-2;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  r.subkind = use_axis ? "tool_per_axis" : "tool_norm";
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, "spline", wps, "clamped", false, 0.0, nullptr, 0,
                 chain.name() + (use_axis ? " per-axis" : " norm") + (use_sc ? " (scaled)" : ""),
                 tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 12. dynamic_torque_and_rate
// ---------------------------------------------------------------------------
inline CaseReport genDynamicTorque(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const PlanarArmDynamics& dyn = (seed % 2 == 1) ? dyn3Dof() : dyn2Dof();
  const int dof = dyn.dof();
  const int n_wp = randint(rng, 3, 7);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});

  vegam::Vector g_peaks = vegam::Vector::Zero(dof);
  for (int i = 0; i <= 80; ++i) {
    const vegam::Vector q = path->evalSingle(static_cast<double>(i) / 80.0, 0);
    const vegam::Vector gv = dyn.gravity(q).cwiseAbs();
    g_peaks = g_peaks.cwiseMax(gv);
  }
  const double margin_mult = uni(rng, 1.6, 3.2);
  const vegam::Vector tau_lim = (g_peaks * margin_mult).cwiseMax(vegam::Vector::Constant(dof, 2.0));
  const std::string algo = bern(rng, 0.55) ? "toppra3" : "toppra";
  const vegam::Vector vmax = vegam::Vector::Constant(dof, 3.0);
  const vegam::Vector tau_dot_lim = tau_lim * uni(rng, 8.0, 25.0);

  const PlanarArmDynamics* dptr = &dyn;
  auto id_fn = [dptr](const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd) {
    return dptr->invDyn(q, qd, qdd);
  };
  auto idd_fn = [dptr](const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd,
                       const vegam::Vector& qddd) { return dptr->invDynDot(q, qd, qdd, qddd); };

  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointTorque>(id_fn, tau_lim),
  };
  if (algo == "toppra3")
    lims.push_back(std::make_shared<vegam::constraint::JointTorqueRate>(idd_fn, tau_dot_lim));

  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo), ms);
  CaseSpec spec;
  spec.family = "dynamic_torque_and_rate";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, nullptr, nullptr);
  spec.dynamics = dptr;
  spec.tau_lim = tau_lim;
  if (algo == "toppra3") spec.tau_dot_lim = tau_dot_lim;
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = false;
  spec.aux_tol = 2e-2;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, "spline", wps, "clamped", false, 0.0, nullptr, 0,
                 std::to_string(dof) + "-DOF planar ID", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 13. target_duration_sd
// ---------------------------------------------------------------------------
inline CaseReport genTargetDuration(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 7);
  const int n_wp = randint(rng, 3, 9);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const std::string algo = bern(rng, 0.55) ? "toppra3" : "toppra";
  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  const vegam::Vector vmax = randVec(rng, dof, 1.0, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 3.0, 10.0);
  const vegam::Vector jmax = randVec(rng, dof, 25.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo == "toppra3") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  auto r_min = vegam::plan(path, lims, makeOpts(algo));
  CaseSpec spec;
  spec.family = "target_duration_sd";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.check_jerk = (algo == "toppra3");

  NativeTrace tr;
  if (!r_min.ok() || !r_min.trajectory || r_min.trajectory->duration() <= 1e-4) {
    CaseReport r = verifyPlanResult(path, r_min, spec, r_min.data.compute_time * 1000.0,
                                    out_spec != nullptr, &tr);
    if (out_spec && shouldCapture(r, force)) {
      fillSpecimen(*out_spec, spec, r, true, false, "spline", wps, "clamped", false, 0.0, nullptr,
                   0, "", tr);
    }
    return r;
  }

  const double t_min = r_min.trajectory->duration();
  const bool feasible = (seed % 4 != 0);
  const double factor = feasible ? uni(rng, 1.15, 3.8) : uni(rng, 0.35, 0.72);
  const double t_target = t_min * factor;
  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts(algo, 0, t_target), ms);
  spec.target_duration = t_target;
  spec.expect_reject = !feasible;
  if (!feasible) spec.expect_status = "ERR_TARGET_DURATION";
  spec.expected_zero_end_accel = (algo == "toppra3");

  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, "spline", wps, "clamped", false, 0.0, nullptr, 0,
                 "factor=" + std::to_string(factor).substr(0, 4) + "x", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 14. bimanual_and_action_chunks
// ---------------------------------------------------------------------------
inline CaseReport genBimanual(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  constexpr double kPi = 3.14159265358979323846;
  const int mode = static_cast<int>(seed % 2);
  int dof = 14, n_wp = 20;
  vegam::Vectors wps;
  vegam::GeometricPathPtr path;
  std::string path_type;
  bool has_blend = false, has_smooth = false;
  double blend_tol = 0.0, smooth_tol = 0.0;
  std::string note;

  if (mode == 0) {
    dof = 14;
    n_wp = randint(rng, 15, 38);
    wps.assign(n_wp, vegam::Vector::Zero(dof));
    for (int j = 0; j < 6; ++j) {
      const double a1 = uni(rng, -1.0, 1.0), f1 = uni(rng, 0.5, 2.0), p1 = uni(rng, 0, 3.14);
      const double a2 = uni(rng, -1.0, 1.0), f2 = uni(rng, 0.5, 2.0), p2 = uni(rng, 0, 3.14);
      for (int i = 0; i < n_wp; ++i) {
        const double t = static_cast<double>(i) / (n_wp - 1);
        wps[i][j] = a1 * std::sin(kPi * t * f1 + p1);
        wps[i][j + 7] = a2 * std::cos(kPi * t * f2 + p2);
      }
    }
    const int g1 = randint(rng, 3, n_wp - 3), g2 = randint(rng, 3, n_wp - 3);
    for (int i = g1; i < n_wp; ++i) wps[i][6] = 1.0;
    for (int i = g2; i < n_wp; ++i) wps[i][13] = 1.0;
    blend_tol = uni(rng, 0.02, 0.08);
    has_blend = true;
    path_type = "blended";
    path = vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol);
    note = "14-DOF bimanual + gripper steps";
  } else {
    dof = bern(rng, 0.5) ? 6 : 7;
    n_wp = randint(rng, 18, 36);
    const double nsd = uni(rng, 0.005, 0.03);
    wps.assign(n_wp, vegam::Vector::Zero(dof));
    for (int j = 0; j < dof; ++j) {
      const double a = uni(rng, -1.0, 1.0), f = uni(rng, 0.5, 1.8), p = uni(rng, 0, 3.14);
      for (int i = 0; i < n_wp; ++i) {
        const double t = static_cast<double>(i) / (n_wp - 1);
        wps[i][j] = a * std::sin(kPi * t * f + p) + gauss(rng, 0.0, nsd);
      }
    }
    auto raw = vegam::PiecewisePolyPath::cubicSpline(
        wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
    smooth_tol = uni(rng, 0.02, 0.08);
    has_smooth = true;
    path_type = "spline_smoothed";
    path = vegam::smoothPath(raw, smooth_tol);
    note = "noisy action chunk " + std::to_string(n_wp) + " pts";
  }

  const vegam::Vector vmax = randVec(rng, dof, 1.5, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 10.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
      std::make_shared<vegam::constraint::JointJerk>(jmax),
  };
  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts("toppra3"), ms);
  CaseSpec spec;
  spec.family = "bimanual_and_action_chunks";
  spec.seed = seed;
  spec.algorithm = "toppra3";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, true, path_type, wps,
                 path_type == "spline_smoothed" ? "clamped" : "", has_blend, blend_tol, nullptr, 0,
                 note, tr, nullptr, nullptr, has_smooth, smooth_tol);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 15. position_bounded_blending
// ---------------------------------------------------------------------------
inline CaseReport genPositionBounded(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const bool is_long = (seed % 50 == 49);
  const int dof = is_long ? randint(rng, 4, 7) : randint(rng, 3, 8);
  const int n_wp = is_long ? randint(rng, 300, 2001) : randint(rng, 4, 10);
  const vegam::Vector lb = -randVec(rng, dof, 1.0, 2.0);
  const vegam::Vector ub = randVec(rng, dof, 1.0, 2.0);
  vegam::Vectors wps;
  wps.reserve(n_wp);
  if (is_long) {
    // Smooth bounded random walk so 300-2000 waypoint blended paths stay well-conditioned
    vegam::Vector q(dof);
    for (int j = 0; j < dof; ++j) q[j] = uni(rng, 0.5 * lb[j], 0.5 * ub[j]);
    wps.push_back(q);
    for (int i = 1; i < n_wp; ++i) {
      for (int j = 0; j < dof; ++j) {
        double next = q[j] + uni(rng, -0.12, 0.12);
        next = std::max(lb[j] + 0.02, std::min(ub[j] - 0.02, next));
        q[j] = next;
      }
      wps.push_back(q);
    }
  } else {
    for (int i = 0; i < n_wp; ++i) {
      vegam::Vector q(dof);
      for (int j = 0; j < dof; ++j) q[j] = uni(rng, lb[j], ub[j]);
      wps.push_back(q);
    }
    for (int k = 0; k < std::max(1, n_wp / 2); ++k) {
      const int wi = randint(rng, 0, n_wp), ji = randint(rng, 0, dof);
      const double margin = uni(rng, 0.0, 0.04);
      wps[wi][ji] = bern(rng, 0.5) ? (lb[ji] + margin) : (ub[ji] - margin);
    }
  }

  vegam::GeometricPathPtr path;
  std::string path_type;
  std::string subkind;
  bool has_blend = false;
  double blend_tol = 0.0;
  bool has_smooth = false;
  double smooth_tol = 0.0;
  std::string note;
  if (is_long || seed % 2 == 0) {
    blend_tol = is_long ? uni(rng, 0.01, 0.05) : uni(rng, 0.01, 0.15);
    has_blend = true;
    vegam::BlendedWaypointsOptions opts;
    opts.lower_bound = lb;
    opts.upper_bound = ub;
    path = vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol, opts);
    path_type = "blended";
    if (is_long) {
      subkind = "long_blended_path";
      note = "BlendedPath bounded long (" + std::to_string(n_wp) + " wps)";
    } else {
      note = "BlendedPath bounded";
    }
  } else {
    vegam::Matrices coeffs;
    std::vector<double> bps(n_wp);
    for (int i = 0; i < n_wp; ++i) bps[i] = static_cast<double>(i);
    for (int i = 0; i < n_wp - 1; ++i) {
      vegam::Matrix c(2, dof);
      c.row(0) = (wps[i + 1] - wps[i]).transpose();
      c.row(1) = wps[i].transpose();
      coeffs.push_back(c);
    }
    auto raw = std::make_shared<vegam::PiecewisePolyPath>(coeffs, bps);
    smooth_tol = uni(rng, 0.01, 0.1);
    has_smooth = true;
    vegam::PathSmoothingOptions sopts;
    sopts.lower_bound = lb;
    sopts.upper_bound = ub;
    path = vegam::smoothPath(raw, smooth_tol, vegam::Vector(), sopts);
    path_type = "linear_smoothed";
    note = "smoothPath(linear) bounded";
  }

  const vegam::Vector vmax = randVec(rng, dof, 1.2, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
      std::make_shared<vegam::constraint::JointJerk>(jmax),
  };
  double ms = 0.0;
  auto res = planTimed(path, lims, makeOpts("toppra3"), ms);
  CaseSpec spec;
  spec.family = "position_bounded_blending";
  spec.seed = seed;
  spec.algorithm = "toppra3";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.lower_bound = lb;
  spec.upper_bound = ub;
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  r.subkind = subkind;
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, path_type, wps, "", has_blend, blend_tol, nullptr,
                 0, note, tr, nullptr, nullptr, has_smooth, smooth_tol);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 16. monotonicity_and_invariance
// ---------------------------------------------------------------------------
inline CaseReport genMonotonicity(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 3, 8);
  const int n_wp = randint(rng, 4, 10);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const int mode = static_cast<int>(seed % 3);
  const std::string algo = (mode == 0 || bern(rng, 0.5)) ? "toppra3" : "toppra";

  const vegam::Vector vmax = randVec(rng, dof, 1.5, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 120.0);
  vegam::LinearConstraintPtrs lims_base{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo == "toppra3") lims_base.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  double ms = 0.0;
  auto res_base = planTimed(path, lims_base, makeOpts(algo), ms);

  CaseSpec spec;
  spec.family = "monotonicity_and_invariance";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo == "toppra3" ? &jmax : nullptr);
  spec.check_jerk = (algo == "toppra3");
  spec.expected_zero_end_accel = (algo == "toppra3");

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, res_base, spec, ms, out_spec != nullptr, &tr);
  std::string note;
  if (r.outcome == Outcome::PASS) {
    const double t_base = r.duration_s;
    if (mode == 0) {
      note = "limit-halving monotonicity";
      vegam::LinearConstraintPtrs tight{
          std::make_shared<vegam::constraint::JointVelocity>(0.5 * vmax),
          std::make_shared<vegam::constraint::JointAcceleration>(0.5 * amax),
      };
      if (algo == "toppra3")
        tight.push_back(std::make_shared<vegam::constraint::JointJerk>(0.5 * jmax));
      auto r2 = vegam::plan(path, tight, makeOpts(algo));
      if (!r2.ok() || !r2.trajectory) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(r2.status());
        r.message = "Tightened solve failed: " + r2.data.message;
      } else if (r2.trajectory->duration() < t_base * (1.0 - 2e-3)) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("limit_monotonicity");
      }
    } else if (mode == 1) {
      const double alpha = std::pow(10.0, uni(rng, -3.0, 3.0));
      note = "s-reparam";
      vegam::Vector s_sc = path->waypointPositions() * alpha;
      bool bad_s = (s_sc.size() != n_wp);
      for (Eigen::Index i = 1; i < s_sc.size() && !bad_s; ++i) {
        if (s_sc[i] <= s_sc[i - 1]) bad_s = true;
      }
      if (bad_s) s_sc = vegam::Vector::LinSpaced(n_wp, 0.0, alpha);
      auto path2 = vegam::PiecewisePolyPath::cubicSpline(
          wps, s_sc, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
      auto r2 = vegam::plan(path2, lims_base, makeOpts(algo));
      if (!r2.ok() || !r2.trajectory) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(r2.status());
        r.message = "Reparam solve failed: " + r2.data.message;
      } else if (std::abs(r2.trajectory->duration() - t_base) > std::max(3e-3 * t_base, 1e-4)) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("reparam_invariance");
      }
    } else {
      note = "ConstAccel vs QuinticSpline";
      vegam::LinearConstraintPtrs lims2{lims_base[0], lims_base[1]};
      double t_ref = t_base;
      vegam::Vector q_c0, q_c1;
      if (algo == "toppra3") {
        auto rb2 = vegam::plan(path, lims2, makeOpts("toppra"));
        if (rb2.ok() && rb2.trajectory) {
          t_ref = rb2.trajectory->duration();
          q_c0 = rb2.trajectory->evalSingle(0.0, 0);
          q_c1 = rb2.trajectory->evalSingle(t_ref, 0);
        } else {
          q_c0 = res_base.trajectory->evalSingle(0.0, 0);
          q_c1 = res_base.trajectory->evalSingle(t_base, 0);
        }
      } else {
        q_c0 = res_base.trajectory->evalSingle(0.0, 0);
        q_c1 = res_base.trajectory->evalSingle(t_base, 0);
      }
      auto opts2 = makeOpts("toppra");
      opts2.output = vegam::OutputType::QuinticSpline;
      auto r2 = vegam::plan(path, lims2, opts2);
      if (!r2.ok() || !r2.trajectory) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(r2.status());
        r.message = "QuinticSpline failed: " + r2.data.message;
      } else {
        const vegam::Vector q_s0 = r2.trajectory->evalSingle(0.0, 0);
        const vegam::Vector q_s1 = r2.trajectory->evalSingle(r2.trajectory->duration(), 0);
        if (std::max((q_c0 - q_s0).cwiseAbs().maxCoeff(), (q_c1 - q_s1).cwiseAbs().maxCoeff()) >
            1e-6) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("output_type_endpoints");
        } else if (std::abs(r2.trajectory->duration() - t_ref) > std::max(5e-2 * t_ref, 5e-3)) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("output_type_duration");
        }
      }
    }
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, "spline", wps, "clamped", false, 0.0, nullptr, 0,
                 note, tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 17. adversarial_invalid_inputs
// ---------------------------------------------------------------------------
inline CaseReport genAdversarialInvalid(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int mode = static_cast<int>(seed % 10);
  const int dof = randint(rng, 2, 7);
  vegam::Vectors wps = randWaypoints(rng, 4, dof, -1.0, 1.0);
  if ((wps[1] - wps[0]).norm() < 0.05) wps[1][0] += 0.5;
  static const char* kNotes[10] = {
      "negative velocity limit",
      "crossed asymmetric bounds",
      "NaN in velocity limit",
      "Inf in waypoints",
      "zero velocity limit on moving joint",
      "mismatched constraint DOF",
      "discontinuous C0 piecewise-linear path",
      "non-monotonic gridpoints",
      "negative target duration",
      "negative cycle_time",
  };
  struct ExpectReject {
    const char* status;
    const char* exc_type;
    const char* msg_substr;
  };
  static const ExpectReject kExpect[10] = {
      {"", "std::invalid_argument", "non-negative"},
      {"", "std::invalid_argument", "lower"},
      {"", "std::invalid_argument", "non-negative"},
      {"", "std::invalid_argument", "finite"},
      {"ERR_FAIL_CONTROLLABLE", "", "zero limit"},
      {"ERR_INVALID_INPUT", "", "dof mismatch"},
      {"ERR_INVALID_INPUT", "", "discontinuous"},
      {"ERR_INVALID_INPUT", "", "strictly increasing"},
      {"ERR_INVALID_INPUT", "", "target duration"},
      {"ERR_INVALID_INPUT", "", "cycle time"},
  };
  CaseSpec spec;
  spec.family = "adversarial_invalid_inputs";
  spec.seed = seed;
  spec.algorithm = "auto";
  spec.dof = dof;
  spec.n_waypoints = 4;
  spec.expect_reject = true;
  spec.expect_status = kExpect[mode].status;
  spec.expect_exc_type = kExpect[mode].exc_type;
  spec.expect_msg_substr = kExpect[mode].msg_substr;

  const auto t0 = std::chrono::steady_clock::now();
  CaseReport r;
  try {
    vegam::PlanResult res;
    const vegam::PlanOptions baseOpts = makeOpts("auto");
    if (mode == 0) {
      vegam::Vector v = vegam::Vector::Ones(dof);
      v[randint(rng, 0, dof)] = -uni(rng, 0.1, 5.0);
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(v),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          baseOpts);
    } else if (mode == 1) {
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      vegam::constraint::Limits bad(vegam::Vector::Constant(dof, 2.0),
                                    vegam::Vector::Constant(dof, -2.0));
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(bad),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          baseOpts);
    } else if (mode == 2) {
      vegam::Vector v = vegam::Vector::Ones(dof);
      v[0] = std::numeric_limits<double>::quiet_NaN();
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(v),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          baseOpts);
    } else if (mode == 3) {
      wps[1][0] = std::numeric_limits<double>::infinity();
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(vegam::Vector::Ones(dof)),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          baseOpts);
    } else if (mode == 4) {
      wps[0][0] = 0.0;
      wps[1][0] = 0.5;
      wps[2][0] = 1.0;
      wps[3][0] = 1.5;
      vegam::Vector v = vegam::Vector::Ones(dof);
      v[0] = 0.0;
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(v),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          baseOpts);
    } else if (mode == 5) {
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(vegam::Vector::Ones(dof + 1)),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          baseOpts);
    } else if (mode == 6) {
      vegam::Matrices coeffs;
      for (int i = 0; i < 3; ++i) {
        vegam::Matrix c(2, dof);
        c.row(0) = (wps[i + 1] - wps[i]).transpose();
        c.row(1) = wps[i].transpose();
        coeffs.push_back(c);
      }
      auto path =
          std::make_shared<vegam::PiecewisePolyPath>(coeffs, std::vector<double>{0, 1, 2, 3});
      res =
          vegam::plan(path,
                      {std::make_shared<vegam::constraint::JointVelocity>(vegam::Vector::Ones(dof)),
                       std::make_shared<vegam::constraint::JointAcceleration>(
                           vegam::Vector::Constant(dof, 5.0))},
                      baseOpts);
    } else if (mode == 7) {
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      vegam::PlanOptions opts = baseOpts;
      opts.gridpoints = (vegam::Vector(4) << 0.0, 0.5, 0.4, 1.0).finished();
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(vegam::Vector::Ones(dof)),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          opts);
    } else if (mode == 8) {
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      vegam::PlanOptions opts = baseOpts;
      opts.duration = -0.5;
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(vegam::Vector::Ones(dof)),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          opts);
    } else {
      auto path = vegam::PiecewisePolyPath::cubicSpline(wps);
      vegam::PlanOptions opts = baseOpts;
      opts.cycle_time = -0.004;
      res = vegam::plan(
          path,
          {std::make_shared<vegam::constraint::JointVelocity>(vegam::Vector::Ones(dof)),
           std::make_shared<vegam::constraint::JointAcceleration>(vegam::Vector::Ones(dof))},
          opts);
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    r = verifyRejection(spec, nullptr, nullptr, &res, ms);
  } catch (const std::invalid_argument& exc) {
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string et = "std::invalid_argument";
    const std::string em = exc.what();
    r = verifyRejection(spec, &et, &em, nullptr, ms);
  } catch (const std::domain_error& exc) {
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string et = "std::domain_error";
    const std::string em = exc.what();
    r = verifyRejection(spec, &et, &em, nullptr, ms);
  } catch (const std::runtime_error& exc) {
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string et = "std::runtime_error";
    const std::string em = exc.what();
    r = verifyRejection(spec, &et, &em, nullptr, ms);
  } catch (const std::exception& exc) {
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string et = "std::exception";
    const std::string em = exc.what();
    r = verifyRejection(spec, &et, &em, nullptr, ms);
  }
  if (out_spec && shouldCapture(r, force)) {
    for (auto& w : wps)
      for (Eigen::Index j = 0; j < w.size(); ++j)
        if (!std::isfinite(w[j])) w[j] = 0.0;
    NativeTrace tr;
    fillSpecimen(*out_spec, spec, r, false, false, "invalid", wps, "", false, 0.0, nullptr, 0,
                 kNotes[mode], tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 18. toppra_vs_toppra3_parity
// ---------------------------------------------------------------------------
inline CaseReport genParity(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 3, 8);
  const int n_wp = randint(rng, 4, 11);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.6, 1.6);
  const bool use_blend = bern(rng, 0.5);
  const double blend_tol = uni(rng, 0.01, 0.1);
  vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});

  const vegam::Vector vmax = randVec(rng, dof, 1.2, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 3.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 20.0, 150.0);
  vegam::LinearConstraintPtrs lims2{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  vegam::LinearConstraintPtrs lims3 = lims2;
  lims3.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms2 = 0.0, ms3 = 0.0;
  auto opts2 = makeOpts("toppra");
  opts2.algorithm = vegam::PlanOptions::Algorithm::TOPPRA;
  auto r2 = planTimed(path, lims2, opts2, ms2);
  auto r3 = planTimed(path, lims3, makeOpts("toppra3"), ms3);

  CaseSpec spec;
  spec.family = "toppra_vs_toppra3_parity";
  spec.seed = seed;
  spec.algorithm = forceCertTOPP() ? "certtopp" : "toppra3";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = verifyPlanResult(path, r3, spec, ms3, out_spec != nullptr, &tr);
  std::string note;
  if (!r2.ok() || !r2.trajectory) {
    r.outcome = Outcome::SOLVER_FAIL;
    r.status = std::string("TOPPRA:") + vegam::toString(r2.status());
    r.message = "TOPPRA baseline failed: " + r2.data.message;
  } else if (r.outcome == Outcome::PASS) {
    const double t2 = r2.trajectory->duration();
    const double t3 = r.duration_s;
    note = "T3/T2=" + std::to_string(t3 / std::max(t2, 1e-9)).substr(0, 5) + "x";
    if (t3 < t2 * (1.0 - 2e-3)) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("toppra3_faster_than_toppra");
    }
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : "clamped", use_blend, blend_tol, nullptr, 0, note, tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 19. waypoint_solver
// ---------------------------------------------------------------------------
inline CaseReport genWaypointSolver(uint64_t seed, bool force, SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 7);
  const int n_wp = randint(rng, 3, 9);
  vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.2, 1.2);
  for (int i = 1; i < n_wp; ++i) {
    if ((wps[i] - wps[i - 1]).norm() < 0.05) wps[i][0] += 0.3;
  }
  const vegam::Vector vmax = randVec(rng, dof, 1.2, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 120.0);

  CaseSpec spec;
  spec.family = "waypoint_solver";
  spec.seed = seed;
  spec.algorithm = "waypoint_solver";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  CaseReport r;
  r.family = spec.family;
  r.seed = seed;
  r.algorithm = spec.algorithm;
  r.dof = dof;
  r.n_waypoints = n_wp;
  r.subkind = "waypoint_solver";

  NativeTrace tr;
  const auto t0 = std::chrono::steady_clock::now();
  try {
    vegam::algorithm::WaypointSolver solver;
    auto res = solver.solve(wps, vmax, amax, jmax);
    r.solve_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!res.trajectory) {
      r.outcome = Outcome::SOLVER_FAIL;
      r.status = "NULL_TRAJ";
      r.message = "WaypointSolver returned null trajectory";
    } else if (res.waypoint_times.size() != n_wp) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.status = "OK";
      r.failed_checks.push_back("waypoint_times_size");
    } else {
      const auto& traj = *res.trajectory;
      const double T = traj.duration();
      r.duration_s = T;
      r.status = "OK";
      r.n_gridpoints = static_cast<int>(traj.times().size());
      if (!std::isfinite(T) || T <= 0.0) {
        r.failed_checks.push_back("invalid_duration");
      } else {
        for (int i = 0; i < n_wp; ++i) {
          const double ti = res.waypoint_times[i];
          if (!std::isfinite(ti) || ti < -1e-9 || ti > T + 1e-9) {
            r.failed_checks.push_back("waypoint_time_bounds");
            break;
          }
          const vegam::Vector qi = traj.evalSingle(std::max(0.0, std::min(T, ti)), 0);
          if ((qi - wps[i]).cwiseAbs().maxCoeff() > 1e-6) {
            r.failed_checks.push_back("waypoint_interpolation");
            break;
          }
        }
        const vegam::Vector ts = vegam::Vector::LinSpaced(501, 0.0, T);
        vegam::Matrix q(dof, ts.size()), qd(dof, ts.size()), qdd(dof, ts.size()),
            qddd(dof, ts.size());
        traj.evalDerivatives(ts, q, qd, qdd, qddd);
        if (!allFinite(q) || !allFinite(qd) || !allFinite(qdd) || !allFinite(qddd)) {
          r.failed_checks.push_back("non_finite_eval");
        } else {
          auto [vr, wv] = maxBoundRatio(qd, -vmax, vmax, nullptr, nullptr);
          auto [ar, wa] = maxBoundRatio(qdd, -amax, amax, nullptr, nullptr);
          auto [jr, wj] = maxBoundRatio(qddd, -jmax, jmax, nullptr, nullptr);
          (void)wv;
          (void)wa;
          r.v_ratio = vr;
          r.a_ratio = ar;
          r.j_ratio = jr;
          if (vr > 1.0 + spec.limit_tol) r.failed_checks.push_back("vel_limit");
          if (ar > 1.0 + spec.limit_tol) r.failed_checks.push_back("acc_limit");
          if (jr > 1.0 + spec.limit_tol) r.failed_checks.push_back("jerk_limit");
          const double v_end = std::max(qd.col(0).cwiseAbs().maxCoeff(),
                                        qd.col(ts.size() - 1).cwiseAbs().maxCoeff());
          if (v_end > 1e-4) r.failed_checks.push_back("boundary_vel");
          const double a_end = std::max(qdd.col(0).cwiseAbs().maxCoeff(),
                                        qdd.col(ts.size() - 1).cwiseAbs().maxCoeff());
          if (a_end > 1e-2) r.failed_checks.push_back("boundary_accel");
          if (out_spec != nullptr) tr = downsampleTrace(ts, q, qd, qdd, qddd, wj);
        }
      }
      r.outcome = r.failed_checks.empty() ? Outcome::PASS : Outcome::ORACLE_FAIL;
    }
  } catch (const std::exception& exc) {
    r.solve_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    r.outcome = Outcome::EXCEPTION;
    r.status = "std::exception";
    r.message = std::string(exc.what()).substr(0, 220);
    r.failed_checks.push_back("waypoint_solver_exception");
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, "waypoint_solver", wps, "", false, 0.0, nullptr,
                 0, "WaypointSolver exact interpolation", tr);
  }
  return r;
}

inline const std::vector<FamilyDef>& allFamilies() {
  static const std::vector<FamilyDef> kFams = {
      {0, "hairpin_reversals", "Hairpin reversals",
       "Exact 180° foldbacks, near-180° hairpins, and return-to-start loops across blended and "
       "spline paths.",
       true, 70000, genHairpinReversals},
      {1, "micro_motions", "Micro motions",
       "Tiny 1e-8 to 1e-4 rad displacements and mixed-magnitude gripper moves that trigger LP NaNs "
       "or clamping.",
       true, 75000, genMicroMotions},
      {2, "stationary_and_duplicates", "Stationary & duplicates",
       "Pure stationary paths, GCS flat terminal runs, and repeated/near-duplicate waypoints (raw "
       "and deduplicated).",
       true, 75000, genStationaryAndDuplicates},
      {3, "singularity_jumps", "Singularity IK jumps",
       "Sub-millimeter steps interrupted by sudden 0.6–2.2 rad wrist flips and jagged RRT-Connect "
       "zig-zags.",
       true, 30000, genSingularityJumps},
      {4, "dense_smooth_knots", "Dense smooth knots",
       "60–320 knot C2 splines including 1-DOF ±2π sweeps, dense N=400–1000 grids, and explicit "
       "gridpoints.",
       true, 20000, genDenseSmoothKnots},
      {5, "limit_overshoot_enforcement", "Limit overshoot",
       "2–10 DOF sharp splines and C1 Hermite paths with symmetric and asymmetric bounds on coarse "
       "grids.",
       true, 85000, genLimitOvershoot},
      {6, "scaling_and_stiff_ratios", "Scaling & stiff ratios",
       "Critical a²/j==v boundary, extreme jerk >1e5, tiny limit scales, and path length scaling "
       "invariance.",
       true, 75000, genScalingAndStiff},
      {7, "boundary_acceleration_vibration", "Boundary acceleration",
       "Short triangular profiles and manual/clamped/natural BCs checking zero start/end velocity "
       "and acceleration.",
       true, 75000, genBoundaryAccel},
      {8, "franka_1khz_cycle_quantize", "FR3 1 kHz quantization",
       "7-DOF Franka FR3 limits quantized to 1 ms and 4 ms ticks with finite-difference "
       "realizability checks.",
       true, 70000, genFranka1kHz},
      {9, "path_varying_limits", "Path-varying limits",
       "Piecewise-linear, step-like, and narrow (0.1%–5%) scale(s) profiles across velocity, "
       "accel, and jerk.",
       true, 70000, genPathVarying},
      {10, "cartesian_tool_and_redundant", "Cartesian tool & 7-DOF",
       "Analytical 6-DOF UR5-like and 7-DOF FR3-like tool velocity/accel/jerk norms and per-axis "
       "limits plus adherence.",
       false, 25000, genCartesianTool},
      {11, "dynamic_torque_and_rate", "Torque & torque rate",
       "Analytical 2-DOF and 3-DOF rigid-body inverse dynamics with JointTorque and "
       "JointTorqueRate limits.",
       false, 30000, genDynamicTorque},
      {12, "target_duration_sd", "Target duration (SD)",
       "Feasible stretched durations (1.15–3.8× T_min) and infeasible short targets expecting "
       "ERR_TARGET_DURATION.",
       true, 75000, genTargetDuration},
      {13, "bimanual_and_action_chunks", "Bimanual & action chunks",
       "14-DOF bimanual moves with step-like gripper channels and noisy 18–36 step policy chunks.",
       true, 5000, genBimanual},
      {14, "position_bounded_blending", "Position-bounded blending",
       "Waypoints placed on or near joint bounds using BlendedPath (including 300–2000 wp paths) "
       "and smooth_path.",
       false, 30000, genPositionBounded},
      {15, "monotonicity_and_invariance", "Metamorphic invariance",
       "Halving limits must not shorten duration; s-reparameterization invariance; ConstAccel vs "
       "QuinticSpline.",
       true, 60000, genMonotonicity},
      {16, "adversarial_invalid_inputs", "Adversarial invalid inputs",
       "Negative/crossed/NaN/Inf limits, zero moving-joint limits, C0 paths, bad grids, and "
       "negative durations.",
       false, 60000, genAdversarialInvalid},
      {17, "toppra_vs_toppra3_parity", "TOPPRA vs TOPPRA3",
       "Paired 2nd-order vs 3rd-order solves checking duration ordering, jerk enforcement, and "
       "runtime overhead.",
       true, 60000, genParity},
      {18, "waypoint_solver", "WaypointSolver",
       "Exact waypoint interpolation and arrival-time optimization via WaypointSolver.", false,
       10000, genWaypointSolver},
  };
  return kFams;
}

}  // namespace vegam_fuzz

#endif
