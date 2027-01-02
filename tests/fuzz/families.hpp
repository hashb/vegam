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

/// A problem of a fuzz family. plan() follows `path`, planWaypoints() only passes `wps`.
struct Problem {
  vegam::GeometricPathPtr path;
  vegam::Vectors wps;
  vegam::LinearConstraintPtrs lims;
  vegam::PlanOptions opts;
  vegam::Vector lower_bound{}, upper_bound{};  ///< Joint positions (the path has them built in)
};

/// The planner that a fuzz family tests, and the checks of its trajectories.
class Planner {
 public:
  virtual ~Planner() = default;
  /// The algorithm of a case, for which the family has randomly drawn `drawn`. All but "toppra"
  /// limit the jerk.
  virtual std::string algorithm(const std::string& drawn) const = 0;
  /// Whether the trajectory stays on the path, instead of only passing the waypoints.
  virtual bool followsPath() const = 0;
  virtual vegam::PlanResult plan(const Problem& problem) const = 0;
  virtual CaseReport verify(const vegam::GeometricPathPtr& path, const vegam::Vectors& wps,
                            const vegam::PlanResult& result, const CaseSpec& spec, double solve_ms,
                            bool capture_trace, NativeTrace* out_trace) const = 0;

  vegam::PlanResult planTimed(const Problem& problem, double& ms) const {
    const auto t0 = std::chrono::steady_clock::now();
    vegam::PlanResult res = plan(problem);
    const auto t1 = std::chrono::steady_clock::now();
    ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
  }

  /// Path positions of `n` waypoints for limits that vary along the path (empty: automatic).
  vegam::Vector waypointPositions(int n) const {
    if (followsPath()) return {};
    return vegam::Vector::LinSpaced(n, 0.0, 1.0);
  }
};

/// Which planners can run a family.
enum class Runs {
  All,         ///< Any planner
  PathOnly,    ///< plan() only
  ZuegigOnly,  ///< planWaypoints() only
  Specified,   ///< The family itself decides what it calls
};

struct FamilyDef {
  int idx;
  const char* id;
  const char* name;
  const char* description;
  bool wasm_replayable;
  int default_weight_1m;
  CaseReport (*fn)(const Planner& planner, uint64_t seed, bool force_specimen,
                   SpecimenData* out_spec);
  Runs runs;
};

inline const SerialChainKinematics& ur5Chain() {
  static const SerialChainKinematics c = makeUr5LikeChain();
  return c;
}
inline const SerialChainKinematics& fr3Chain() {
  static const SerialChainKinematics c = makeFr3LikeChain();
  return c;
}
inline const SerialChainKinematics& sphericalWristChain() {
  static const SerialChainKinematics c = makeSphericalWrist6DofChain();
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

inline vegam::PlanOptions makeOpts(const std::string& algo, int intervals = 0,
                                   double duration = 0.0, double cycle_time = 0.0) {
  vegam::PlanOptions opts =
      useStrictOptions() ? vegam::strictPlanOptions() : vegam::fastPlanOptions();
  if (algo == "toppra")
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

/// plan(), with the algorithm that the family draws or always with TOPPRA3.
class PathPlanner : public Planner {
 public:
  explicit PathPlanner(bool toppra3_only = false) : m_toppra3_only(toppra3_only) {}
  std::string algorithm(const std::string& drawn) const override {
    return m_toppra3_only ? "toppra3" : drawn;
  }
  bool followsPath() const override { return true; }
  vegam::PlanResult plan(const Problem& problem) const override {
    return vegam::plan(problem.path, problem.lims, problem.opts);
  }
  CaseReport verify(const vegam::GeometricPathPtr& path, const vegam::Vectors& /*wps*/,
                    const vegam::PlanResult& result, const CaseSpec& spec, double solve_ms,
                    bool capture_trace, NativeTrace* out_trace) const override {
    return verifyPlanResult(path, result, spec, solve_ms, capture_trace, out_trace);
  }

 private:
  bool m_toppra3_only;
};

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
  if (spec.algorithm == "zuegig") {
    sp.wasm_replayable = false;
    sp.path_type = "zuegig";
    sp.bc_type.clear();
    sp.has_blend_tol = false;
  }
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
  if (r.rev_segs > 0) return true;
  if (std::isfinite(r.duration_ref_ratio) && r.duration_ref_ratio > 2.5) return true;
  if (std::isfinite(r.tv_speed_ratio) && r.tv_speed_ratio > 20.0) return true;
  return mr > 1.001;
}

// ---------------------------------------------------------------------------
// 1. hairpin_reversals
// ---------------------------------------------------------------------------
inline CaseReport genHairpinReversals(const Planner& planner, uint64_t seed, bool force,
                                      SpecimenData* out_spec) {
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
  const std::string algo = planner.algorithm(bern(rng, 0.6) ? "toppra3" : "toppra");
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
  if (algo != "toppra") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
  CaseSpec spec;
  spec.family = "hairpin_reversals";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.polyline_length = polylineLength(wps);
  spec.is_blended_path = use_blend;
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : bc, use_blend, blend_tol, nullptr, 0, "", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 2. micro_motions
// ---------------------------------------------------------------------------
inline CaseReport genMicroMotions(const Planner& planner, uint64_t seed, bool force,
                                  SpecimenData* out_spec) {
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
  const std::string algo = planner.algorithm(bern(rng, 0.5) ? "toppra3" : "toppra");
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
  if (algo != "toppra") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
  CaseSpec spec;
  spec.family = "micro_motions";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, true, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : "clamped", use_blend, blend_tol, nullptr, 0, "", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 3. stationary_and_duplicates
// ---------------------------------------------------------------------------
inline CaseReport genStationaryAndDuplicates(const Planner& planner, uint64_t seed, bool force,
                                             SpecimenData* out_spec) {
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
  const std::string algo = planner.algorithm(bern(rng, 0.5) ? "toppra3" : "toppra");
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
  if (algo != "toppra") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
  CaseSpec spec;
  spec.family = "stationary_and_duplicates";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genSingularityJumps(const Planner& planner, uint64_t seed, bool force,
                                      SpecimenData* out_spec) {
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
  const std::string algo = planner.algorithm(bern(rng, 0.55) ? "toppra3" : "toppra");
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
  if (algo != "toppra") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
  CaseSpec spec;
  spec.family = "singularity_jumps";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.polyline_length = polylineLength(wps);
  spec.is_blended_path = use_blend;
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : bc, use_blend, blend_tol, nullptr, 0, "", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 5. dense_smooth_knots
// ---------------------------------------------------------------------------
inline CaseReport genDenseSmoothKnots(const Planner& planner, uint64_t seed, bool force,
                                      SpecimenData* out_spec) {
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
  const bool jerk = explicit_grid ? bern(rng, 0.5)
                                  : ((mode != 0 && bern(rng, 0.4)) ||
                                     (mode == 0 && intervals <= 400 && bern(rng, 0.4)));
  const std::string algo = planner.algorithm(jerk ? "toppra3" : "toppra");
  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, planner.waypointPositions(n_wp),
      {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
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
    if (algo != "toppra") {
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(
          vegam::constraint::Limits(jmax).scaled(sfn)));
    }
  } else {
    lims.push_back(std::make_shared<vegam::constraint::JointVelocity>(vmax));
    lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(amax));
    if (algo != "toppra") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
  }

  auto opts = makeOpts(algo, intervals);
  if (explicit_grid) opts.gridpoints = explicit_gp;
  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, opts}, ms);
  CaseSpec spec;
  spec.family = "dense_smooth_knots";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  if (prof.active()) {
    spec.v_scale = prof;
    spec.a_scale = prof;
    spec.j_scale = prof;
  }
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");
  spec.polyline_length = polylineLength(wps);

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genLimitOvershoot(const Planner& planner, uint64_t seed, bool force,
                                    SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int mode = static_cast<int>(seed % 3);
  const int dof = (mode == 1) ? randint(rng, 2, 11) : randint(rng, 3, 8);
  const int n_wp = randint(rng, 5, 16);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.8, 1.8);
  static const int kInts[] = {20, 35, 50, 80};
  const int intervals = kInts[randint(rng, 0, 4)];
  const bool asym = bern(rng, 0.5);
  const bool jerk = bern(rng, 0.55);
  // A C1 Hermite spline (toppra#198) works only with TOPPRA
  const bool hermite = (mode == 1 && planner.algorithm("toppra") == "toppra");
  const std::string algo = hermite ? "toppra" : planner.algorithm(jerk ? "toppra3" : "toppra");

  vegam::GeometricPathPtr path;
  std::string path_type = "spline";
  vegam::Vector path_pos;
  vegam::Vectors h_deriv;
  if (hermite) {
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
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");

  vegam::LinearConstraintPtrs lims;
  if (asym) {
    const vegam::Vector vhi = randVec(rng, dof, 0.8, 3.0), vlo = -randVec(rng, dof, 0.4, 2.5);
    const vegam::Vector ahi = randVec(rng, dof, 1.5, 12.0), alo = -randVec(rng, dof, 0.8, 8.0);
    lims.push_back(
        std::make_shared<vegam::constraint::JointVelocity>(vegam::constraint::Limits(vlo, vhi)));
    lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(
        vegam::constraint::Limits(alo, ahi)));
    if (algo != "toppra") {
      const vegam::Vector jhi = randVec(rng, dof, 20.0, 150.0);
      vegam::Vector jlo = -randVec(rng, dof, 15.0, 100.0);
      if (algo == "zuegig") jlo = -jhi;  // It supports only symmetric jerk limits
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
    if (algo != "toppra") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
    setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  }

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo, intervals)}, ms);
  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genScalingAndStiff(const Planner& planner, uint64_t seed, bool force,
                                     SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 7);
  const int n_wp = randint(rng, 3, 8);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const int mode = static_cast<int>(seed % 4);
  const std::string algo = planner.algorithm("toppra3");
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
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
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
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
  if (mode == 2 && r.outcome == Outcome::PASS && k_check > 0.0) {
    vegam::LinearConstraintPtrs base{
        std::make_shared<vegam::constraint::JointVelocity>(vmax / k_check),
        std::make_shared<vegam::constraint::JointAcceleration>(amax / (k_check * k_check)),
        std::make_shared<vegam::constraint::JointJerk>(jmax / (k_check * k_check * k_check)),
    };
    auto rb = planner.plan({path, wps, base, makeOpts(algo)});
    if (rb.ok() && rb.trajectory && rb.trajectory->duration() > 0.0) {
      const double expected_T = rb.trajectory->duration() / k_check;
      const double rel_err = std::abs(r.duration_s - expected_T) / expected_T;
      // zuegig finds a local optimum, and rounding errors can lead it to another one
      const double tol = algo == "zuegig" ? 5e-2 : 5e-3;
      if (rel_err > tol) {
        r.failed_checks.push_back("scaling_invariance");
        r.outcome = Outcome::ORACLE_FAIL;
        r.message = "Scaling invariance rel_err=" + std::to_string(rel_err);
      }
    } else {
      r.failed_checks.push_back("baseline_failed");
      r.outcome = Outcome::ORACLE_FAIL;
      r.message = "Scaling baseline failed: " + rb.data.message;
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
inline CaseReport genBoundaryAccel(const Planner& planner, uint64_t seed, bool force,
                                   SpecimenData* out_spec) {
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
  auto res = planner.planTimed({path, wps, lims, opts}, ms);

  CaseSpec spec;
  spec.family = "boundary_acceleration_vibration";
  spec.seed = seed;
  spec.algorithm = planner.algorithm("toppra3");
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genFranka1kHz(const Planner& planner, uint64_t seed, bool force,
                                SpecimenData* out_spec) {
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
  auto res = planner.planTimed({path, wps, lims, makeOpts("toppra3", 0, 0.0, ct)}, ms);
  CaseSpec spec;
  spec.family = "franka_1khz_cycle_quantize";
  spec.seed = seed;
  spec.algorithm = planner.algorithm("toppra3");
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  spec.cycle_time = ct;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genPathVarying(const Planner& planner, uint64_t seed, bool force,
                                 SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 3, 8);
  const int n_wp = randint(rng, 4, 10);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const bool use_blend = bern(rng, 0.5) && planner.followsPath();
  const double blend_tol = 0.03;
  vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, planner.waypointPositions(n_wp),
                      {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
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
  const std::string algo = planner.algorithm(bern(rng, 0.6) ? "toppra3" : "toppra");
  const vegam::Vector vmax = randVec(rng, dof, 1.5, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(
          vegam::constraint::Limits(vmax).scaled(scale_fn)),
      std::make_shared<vegam::constraint::JointAcceleration>(
          vegam::constraint::Limits(amax).scaled(scale_fn)),
  };
  if (algo != "toppra") {
    lims.push_back(std::make_shared<vegam::constraint::JointJerk>(
        vegam::constraint::Limits(jmax).scaled(scale_fn)));
  }

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
  CaseSpec spec;
  spec.family = "path_varying_limits";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.v_scale = prof;
  spec.a_scale = prof;
  spec.j_scale = prof;
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");
  spec.polyline_length = polylineLength(wps);

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genCartesianTool(const Planner& planner, uint64_t seed, bool force,
                                   SpecimenData* out_spec) {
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

  const std::string algo = planner.algorithm(bern(rng, 0.55) ? "toppra3" : "toppra");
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
      if (algo != "toppra") {
        lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
        lims.push_back(std::make_shared<vegam::constraint::ToolJerk>(
            tj_fn, vegam::constraint::Limits(tj_vec).scaled(sfn)));
      }
    } else {
      lims.push_back(std::make_shared<vegam::constraint::ToolVelocity>(tv_fn, tv_vec));
      lims.push_back(std::make_shared<vegam::constraint::ToolAcceleration>(ta_fn, ta_vec));
      if (algo != "toppra") {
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
    if (algo != "toppra") {
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
      lims.push_back(std::make_shared<vegam::constraint::ToolJerkNorm>(
          tj_fn, vegam::constraint::scaledLimit(tj_lim, sfn)));
    }
  } else {
    lims.push_back(std::make_shared<vegam::constraint::ToolVelocityNorm>(tv_fn, tv_lim));
    lims.push_back(std::make_shared<vegam::constraint::ToolAccelerationNorm>(ta_fn, ta_lim));
    if (algo != "toppra") {
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
      lims.push_back(std::make_shared<vegam::constraint::ToolJerkNorm>(tj_fn, tj_lim));
    }
  }

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
  CaseSpec spec;
  spec.family = "cartesian_tool_and_redundant";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.tool_chain = cptr;
  if (use_axis) {
    spec.tool_v_vec = tv_vec;
    spec.tool_a_vec = ta_vec;
    if (algo != "toppra") spec.tool_j_vec = tj_vec;
  } else {
    spec.tool_v_lim = tv_lim;
    spec.tool_a_lim = ta_lim;
    spec.tool_j_lim = (algo != "toppra") ? tj_lim : 0.0;
  }
  spec.tool_scale = tprof;
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");
  spec.check_path_adherence = use_fr3;
  spec.aux_tol = 2e-2;

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genDynamicTorque(const Planner& planner, uint64_t seed, bool force,
                                   SpecimenData* out_spec) {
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
  const std::string algo = planner.algorithm(bern(rng, 0.55) ? "toppra3" : "toppra");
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
  if (algo != "toppra")
    lims.push_back(std::make_shared<vegam::constraint::JointTorqueRate>(idd_fn, tau_dot_lim));

  double ms = 0.0;
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo)}, ms);
  CaseSpec spec;
  spec.family = "dynamic_torque_and_rate";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, nullptr, nullptr);
  spec.dynamics = dptr;
  spec.tau_lim = tau_lim;
  if (algo != "toppra") spec.tau_dot_lim = tau_dot_lim;
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = false;
  spec.aux_tol = 2e-2;

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, "spline", wps, "clamped", false, 0.0, nullptr, 0,
                 std::to_string(dof) + "-DOF planar ID", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 13. target_duration_sd
// ---------------------------------------------------------------------------
inline CaseReport genTargetDuration(const Planner& planner, uint64_t seed, bool force,
                                    SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 2, 7);
  const int n_wp = randint(rng, 3, 9);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  const std::string algo = planner.algorithm(bern(rng, 0.55) ? "toppra3" : "toppra");
  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  const vegam::Vector vmax = randVec(rng, dof, 1.0, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 3.0, 10.0);
  const vegam::Vector jmax = randVec(rng, dof, 25.0, 120.0);
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo != "toppra") lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  auto r_min = planner.plan({path, wps, lims, makeOpts(algo)});
  CaseSpec spec;
  spec.family = "target_duration_sd";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.check_jerk = (algo != "toppra");

  NativeTrace tr;
  if (!r_min.ok() || !r_min.trajectory || r_min.trajectory->duration() <= 1e-4) {
    CaseReport r = planner.verify(path, wps, r_min, spec, r_min.data.compute_time * 1000.0,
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
  auto res = planner.planTimed({path, wps, lims, makeOpts(algo, 0, t_target)}, ms);
  spec.target_duration = t_target;
  spec.expect_reject = !feasible;
  if (!feasible) spec.expect_status = "ERR_TARGET_DURATION";
  spec.expected_zero_end_accel = (algo != "toppra");

  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, "spline", wps, "clamped", false, 0.0, nullptr, 0,
                 "factor=" + std::to_string(factor).substr(0, 4) + "x", tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 14. bimanual_and_action_chunks
// ---------------------------------------------------------------------------
inline CaseReport genBimanual(const Planner& planner, uint64_t seed, bool force,
                              SpecimenData* out_spec) {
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
  auto res = planner.planTimed({path, wps, lims, makeOpts("toppra3")}, ms);
  CaseSpec spec;
  spec.family = "bimanual_and_action_chunks";
  spec.seed = seed;
  spec.algorithm = planner.algorithm("toppra3");
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genPositionBounded(const Planner& planner, uint64_t seed, bool force,
                                     SpecimenData* out_spec) {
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
  auto res = planner.planTimed({path, wps, lims, makeOpts("toppra3"), lb, ub}, ms);
  CaseSpec spec;
  spec.family = "position_bounded_blending";
  spec.seed = seed;
  spec.algorithm = planner.algorithm("toppra3");
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.lower_bound = lb;
  spec.upper_bound = ub;
  spec.polyline_length = polylineLength(wps);
  spec.is_blended_path = has_blend;
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res, spec, ms, out_spec != nullptr, &tr);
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
inline CaseReport genMonotonicity(const Planner& planner, uint64_t seed, bool force,
                                  SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 3, 8);
  const int n_wp = randint(rng, 4, 10);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  // The other modes need the same path for different waypoints or solver outputs
  const int mode = planner.followsPath() ? static_cast<int>(seed % 4) : 0;
  const std::string algo = planner.algorithm((mode == 0 || bern(rng, 0.5)) ? "toppra3" : "toppra");

  const vegam::Vector vmax = randVec(rng, dof, 1.5, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 4.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 30.0, 120.0);
  vegam::LinearConstraintPtrs lims_base{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (algo != "toppra") lims_base.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));

  auto path = vegam::PiecewisePolyPath::cubicSpline(
      wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
  double ms = 0.0;
  auto res_base = planner.planTimed({path, wps, lims_base, makeOpts(algo)}, ms);

  CaseSpec spec;
  spec.family = "monotonicity_and_invariance";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, algo != "toppra" ? &jmax : nullptr);
  spec.polyline_length = polylineLength(wps);
  spec.check_jerk = (algo != "toppra");
  spec.expected_zero_end_accel = (algo != "toppra");

  NativeTrace tr;
  CaseReport r = planner.verify(path, wps, res_base, spec, ms, out_spec != nullptr, &tr);
  std::string note;
  if (r.outcome == Outcome::PASS) {
    const double t_base = r.duration_s;
    if (mode == 0) {
      r.subkind = "limit_monotonicity";
      note = "limit-halving monotonicity";
      vegam::LinearConstraintPtrs tight{
          std::make_shared<vegam::constraint::JointVelocity>(0.5 * vmax),
          std::make_shared<vegam::constraint::JointAcceleration>(0.5 * amax),
      };
      if (algo != "toppra")
        tight.push_back(std::make_shared<vegam::constraint::JointJerk>(0.5 * jmax));
      auto r2 = planner.plan({path, wps, tight, makeOpts(algo)});
      if (!r2.ok() || !r2.trajectory) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(r2.status());
        r.message = "Tightened solve failed: " + r2.data.message;
      } else if (r2.trajectory->duration() < t_base * (1.0 - 2e-3)) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("limit_monotonicity");
      }
    } else if (mode == 1) {
      r.subkind = "s_reparam";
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
      auto r2 = planner.plan({path2, wps, lims_base, makeOpts(algo)});
      if (!r2.ok() || !r2.trajectory) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(r2.status());
        r.message = "Reparam solve failed: " + r2.data.message;
      } else if (std::abs(r2.trajectory->duration() - t_base) > std::max(3e-3 * t_base, 1e-4)) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("reparam_invariance");
      }
    } else if (mode == 2) {
      r.subkind = "output_type_parity";
      note = "ConstAccel vs QuinticSpline";
      vegam::LinearConstraintPtrs lims2{lims_base[0], lims_base[1]};
      double t_ref = t_base;
      vegam::Vector q_c0, q_c1;
      if (algo != "toppra") {
        auto rb2 = vegam::plan(path, lims2, makeOpts("toppra"));
        if (rb2.ok() && rb2.trajectory) {
          t_ref = rb2.trajectory->duration();
          q_c0 = rb2.trajectory->evalSingle(0.0, 0);
          q_c1 = rb2.trajectory->evalSingle(t_ref, 0);
        } else {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("baseline_toppra_failed");
          r.message = "Baseline TOPPRA failed: " + rb2.data.message;
        }
      } else {
        q_c0 = res_base.trajectory->evalSingle(0.0, 0);
        q_c1 = res_base.trajectory->evalSingle(t_base, 0);
      }
      if (r.outcome == Outcome::PASS) {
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
    } else {
      r.subkind = "curve_resampling_invariance";
      const int n_dense = randint(rng, 40, 121);
      note = "curve resampling N=" + std::to_string(n_dense);
      const vegam::Bound iv = path->pathInterval();
      vegam::Vectors wps_dense;
      wps_dense.reserve(static_cast<std::size_t>(n_dense));
      for (int i = 0; i < n_dense; ++i) {
        const double s =
            iv[0] + (iv[1] - iv[0]) * static_cast<double>(i) / static_cast<double>(n_dense - 1);
        wps_dense.push_back(path->evalSingle(s, 0));
      }
      const vegam::Vector s_dense = vegam::Vector::LinSpaced(n_dense, iv[0], iv[1]);
      auto path_dense = vegam::PiecewisePolyPath::cubicSpline(
          wps_dense, s_dense, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
      double ms_d = 0.0;
      auto r2 = planner.planTimed({path_dense, wps_dense, lims_base, makeOpts(algo)}, ms_d);
      if (!r2.ok() || !r2.trajectory) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(r2.status());
        r.message = "Resampled solve failed: " + r2.data.message;
      } else {
        CaseSpec spec_d = spec;
        spec_d.n_waypoints = n_dense;
        spec_d.polyline_length = polylineLength(wps_dense);
        const CaseReport rd =
            planner.verify(path_dense, wps_dense, r2, spec_d, ms_d, false, nullptr);
        const double t_dense = rd.duration_s;
        const double tv_base = std::isfinite(r.tv_speed_ratio) ? r.tv_speed_ratio : 0.0;
        const double tv_dense = std::isfinite(rd.tv_speed_ratio) ? rd.tv_speed_ratio : 0.0;
        r.duration_ref_ratio = t_dense / std::max(t_base, 1e-9);
        r.tv_speed_ratio = std::max(tv_base, tv_dense);
        if (rd.outcome != Outcome::PASS) {
          r.outcome = rd.outcome;
          for (const auto& fc : rd.failed_checks) r.failed_checks.push_back("dense_" + fc);
        }
        if (std::abs(t_dense - t_base) > std::max(0.08 * t_base, 5e-3)) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("resampling_invariance");
        }
        if (tv_dense > std::max(2.5 * tv_base, 10.0)) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("resampling_chatter");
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
inline CaseReport genAdversarialInvalid(const Planner& planner, uint64_t seed, bool force,
                                        SpecimenData* out_spec) {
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
inline CaseReport genParity(const Planner& planner, uint64_t seed, bool force,
                            SpecimenData* out_spec) {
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
  spec.algorithm = "toppra3";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.polyline_length = polylineLength(wps);
  spec.is_blended_path = use_blend;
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
    r.duration_ref_ratio = t3 / std::max(t2, 1e-9);
    note = "T3/T2=" + std::to_string(r.duration_ref_ratio).substr(0, 5) + "x";
    if (t3 < t2 * (1.0 - 2e-3)) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("toppra3_faster_than_toppra");
    }
    const double tau_j = (amax.cwiseQuotient(jmax)).maxCoeff();
    if (t3 > 3.0 * t2 + static_cast<double>(n_wp) * tau_j + 0.5) {
      r.outcome = Outcome::ORACLE_FAIL;
      r.failed_checks.push_back("toppra3_slowdown");
    }
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, true, false, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : "clamped", use_blend, blend_tol, nullptr, 0, note, tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 19. zuegig
// ---------------------------------------------------------------------------
inline vegam::Vectors resamplePolylineUniform(const vegam::Vectors& verts, int total_pts,
                                              bool jitter, std::mt19937_64& rng) {
  vegam::Vectors out;
  if (verts.empty() || total_pts <= 0) return out;
  if (verts.size() == 1 || total_pts == 1) {
    out.assign(static_cast<std::size_t>(std::max(total_pts, 1)), verts.front());
    return out;
  }
  std::vector<double> cum(verts.size(), 0.0);
  for (std::size_t i = 1; i < verts.size(); ++i) {
    cum[i] = cum[i - 1] + (verts[i] - verts[i - 1]).norm();
  }
  const double total_len = cum.back();
  if (!(total_len > 1e-12)) {
    out.assign(static_cast<std::size_t>(total_pts), verts.front());
    return out;
  }
  std::vector<double> us(static_cast<std::size_t>(total_pts), 0.0);
  for (int i = 0; i < total_pts; ++i) {
    us[static_cast<std::size_t>(i)] = static_cast<double>(i) / static_cast<double>(total_pts - 1);
  }
  if (jitter && total_pts > 2) {
    const double step = 1.0 / static_cast<double>(total_pts - 1);
    for (int i = 1; i + 1 < total_pts; ++i) {
      us[static_cast<std::size_t>(i)] += uni(rng, -0.35 * step, 0.35 * step);
    }
    std::sort(us.begin() + 1, us.end() - 1);
    for (int i = 1; i + 1 < total_pts; ++i) {
      const double lo = us[static_cast<std::size_t>(i - 1)] + 0.05 * step;
      const double hi = 1.0 - 0.05 * step * static_cast<double>(total_pts - 1 - i);
      us[static_cast<std::size_t>(i)] = std::clamp(us[static_cast<std::size_t>(i)], lo, hi);
    }
  }
  out.reserve(static_cast<std::size_t>(total_pts));
  std::size_t seg = 0;
  for (double u : us) {
    const double target = u * total_len;
    while (seg + 2 < verts.size() && cum[seg + 1] < target) ++seg;
    const double seg_len = cum[seg + 1] - cum[seg];
    const double alpha = seg_len > 0.0 ? std::clamp((target - cum[seg]) / seg_len, 0.0, 1.0) : 0.0;
    out.push_back(verts[seg] + alpha * (verts[seg + 1] - verts[seg]));
  }
  return out;
}

inline CaseReport verifyZuegigCase(const vegam::Vectors& wps, const vegam::PlanResult& res,
                                   const CaseSpec& spec, double solve_ms,
                                   const vegam::ZuegigOptions& opts,
                                   const std::vector<double>* seg_scales, bool check_stop_all,
                                   bool capture_trace, NativeTrace* out_trace) {
  CaseReport r;
  r.family = spec.family;
  r.seed = spec.seed;
  r.algorithm = spec.algorithm;
  r.dof = spec.dof;
  r.n_waypoints = static_cast<int>(wps.size());
  r.solve_ms = solve_ms;

  if (!res.ok() || !res.trajectory) {
    r.outcome = Outcome::SOLVER_FAIL;
    r.status = vegam::toString(res.status());
    r.message = res.data.message.substr(0, 220);
    return r;
  }
  const auto& traj = *res.trajectory;
  const int n_wp = static_cast<int>(wps.size());
  r.status = "OK";
  r.n_gridpoints = static_cast<int>(traj.times().size());
  if (traj.waypointTimes().size() != n_wp) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("waypoint_times_size");
    return r;
  }

  const vegam::Vector wp_times = traj.waypointTimes();
  const double T = traj.duration();
  r.duration_s = T;
  if (!std::isfinite(T) || T <= 0.0) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("invalid_duration");
    return r;
  }

  for (int i = 0; i < n_wp; ++i) {
    const double ti = wp_times[i];
    if (!std::isfinite(ti) || ti < -1e-9 || ti > T + 1e-9) {
      r.failed_checks.push_back("waypoint_time_bounds");
      break;
    }
    const vegam::Vector qi = traj.evalSingle(std::clamp(ti, 0.0, T), 0);
    if ((qi - wps[static_cast<std::size_t>(i)]).cwiseAbs().maxCoeff() > 1e-6) {
      r.failed_checks.push_back("waypoint_interpolation");
      break;
    }
  }

  if (hasJump(traj, spec, /*check_acc=*/true)) r.failed_checks.push_back("discontinuity");

  const int n_uniform = std::max(501, 4 * n_wp);
  const vegam::Vector& knots = traj.times();
  std::vector<double> extra_ts;
  if (knots.size() >= 2) {
    extra_ts.reserve(static_cast<std::size_t>(knots.size() - 1));
    for (Eigen::Index i = 0; i + 1 < knots.size(); ++i) {
      extra_ts.push_back(0.5 * (knots[i] + knots[i + 1]));
    }
  }
  const vegam::Vector ts =
      buildEvalGrid(T, knots, n_uniform, extra_ts.empty() ? nullptr : &extra_ts);
  const Eigen::Index n_eval = ts.size();
  vegam::Matrix q(spec.dof, n_eval), qd(spec.dof, n_eval), qdd(spec.dof, n_eval),
      qddd(spec.dof, n_eval);
  traj.evalDerivatives(ts, q, qd, qdd, qddd);
  if (!allFinite(q) || !allFinite(qd) || !allFinite(qdd) || !allFinite(qddd)) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("non_finite_eval");
    return r;
  }

  double vr = 0.0, ar = 0.0, jr = 0.0;
  int wj = 0;
  if (seg_scales != nullptr && seg_scales->size() == static_cast<std::size_t>(n_wp - 1)) {
    for (Eigen::Index i = 0; i < n_eval; ++i) {
      const double t = ts[i];
      const auto it = std::upper_bound(wp_times.data(), wp_times.data() + n_wp - 1, t);
      const std::size_t seg = static_cast<std::size_t>(
          std::clamp<std::ptrdiff_t>((it - wp_times.data()) - 1, 0, n_wp - 2));
      const double sc = (*seg_scales)[seg];
      for (int d = 0; d < spec.dof; ++d) {
        const double v = qd(d, i);
        const double a = qdd(d, i);
        const double j = qddd(d, i);
        const double vlo = spec.v_lo[d] * sc, vhi = spec.v_hi[d] * sc;
        const double alo = spec.a_lo[d] * sc, ahi = spec.a_hi[d] * sc;
        const double jlo = spec.j_lo[d] * sc, jhi = spec.j_hi[d] * sc;
        if (v > 0.0) vr = std::max(vr, v / vhi);
        if (v < 0.0) vr = std::max(vr, v / vlo);
        if (a > 0.0) ar = std::max(ar, a / ahi);
        if (a < 0.0) ar = std::max(ar, a / alo);
        const double rj = j >= 0.0 ? (j / jhi) : (j / jlo);
        if (rj > jr) {
          jr = rj;
          wj = d;
        }
      }
    }
  } else {
    vr = maxBoundRatio(qd, spec.v_lo, spec.v_hi, nullptr, nullptr).first;
    ar = maxBoundRatio(qdd, spec.a_lo, spec.a_hi, nullptr, nullptr).first;
    auto pj = maxBoundRatio(qddd, spec.j_lo, spec.j_hi, nullptr, nullptr);
    jr = pj.first;
    wj = pj.second;
  }
  r.v_ratio = vr;
  r.a_ratio = ar;
  r.j_ratio = jr;
  if (vr > 1.0 + spec.limit_tol) r.failed_checks.push_back("vel_limit");
  if (ar > 1.0 + spec.limit_tol) r.failed_checks.push_back("acc_limit");
  if (jr > 1.0 + spec.limit_tol) r.failed_checks.push_back("jerk_limit");

  const EndErrors end_errors = endErrors(spec, qd, qdd);
  if (end_errors.velocity > 1e-4) r.failed_checks.push_back("boundary_vel");
  if (end_errors.acceleration > 1e-2) r.failed_checks.push_back("boundary_accel");

  if (opts.lower_bound.size() == spec.dof && opts.upper_bound.size() == spec.dof) {
    bool pos_fail = false;
    for (Eigen::Index i = 0; i < n_eval && !pos_fail; ++i) {
      for (int d = 0; d < spec.dof; ++d) {
        if (q(d, i) < opts.lower_bound[d] - 1e-5 || q(d, i) > opts.upper_bound[d] + 1e-5) {
          pos_fail = true;
          break;
        }
      }
    }
    if (pos_fail) r.failed_checks.push_back("position_bound");
  }

  const WaypointQualityMetrics qm = measureWaypointQuality(traj, wps);
  r.arc_ratio = qm.arc_ratio;
  r.tv_speed_ratio = qm.tv_speed_ratio;
  r.max_path_dev = qm.max_path_dev;
  r.rev_segs = qm.rev_segs;

  if (std::isfinite(opts.max_path_deviation) && r.max_path_dev > opts.max_path_deviation + 2e-6) {
    r.failed_checks.push_back("path_deviation_limit");
  }
  if (opts.cycle_time > 0.0) {
    const double ticks = T / opts.cycle_time;
    if (std::abs(ticks - std::round(ticks)) > 1e-6) {
      r.failed_checks.push_back("cycle_quantize");
    }
  }
  if (opts.duration > 0.0) {
    const double expected_T =
        opts.cycle_time > 0.0
            ? std::max(1.0, std::ceil(opts.duration / opts.cycle_time -
                                      std::max(1e-9, 1e-12 * (opts.duration / opts.cycle_time)))) *
                  opts.cycle_time
            : opts.duration;
    if (std::abs(T - expected_T) > std::max(1e-3 * expected_T, 1e-4)) {
      r.failed_checks.push_back("target_duration_mismatch");
    }
  }
  if (check_stop_all && opts.duration == 0.0 && opts.cycle_time == 0.0 && seg_scales == nullptr) {
    const double t_stop =
        stopAtEveryWaypointTime(wps, spec.v_lo, spec.v_hi, spec.a_lo, spec.a_hi, spec.j_hi,
                                /*phase_sync=*/std::isfinite(opts.max_path_deviation));
    if (T > 1.10 * t_stop + 1e-2) {
      r.failed_checks.push_back("slower_than_stop_all");
    }
  }
  if (capture_trace && out_trace) {
    *out_trace = downsampleTrace(ts, q, qd, qdd, qddd, wj);
  }
  r.outcome = r.failed_checks.empty() ? Outcome::PASS : Outcome::ORACLE_FAIL;
  return r;
}

/// planWaypoints(): only the waypoints, limits, duration, cycle time and position bounds of a
/// problem apply.
class WaypointPlanner : public Planner {
 public:
  std::string algorithm(const std::string& /*drawn*/) const override { return "zuegig"; }
  bool followsPath() const override { return false; }
  vegam::PlanResult plan(const Problem& problem) const override {
    vegam::ZuegigOptions opts;
    opts.lower_bound = problem.lower_bound;
    opts.upper_bound = problem.upper_bound;
    opts.duration = problem.opts.duration;
    opts.cycle_time = problem.opts.cycle_time;
    return vegam::planWaypoints(problem.wps, problem.lims, opts);
  }
  CaseReport verify(const vegam::GeometricPathPtr& path, const vegam::Vectors& wps,
                    const vegam::PlanResult& result, const CaseSpec& spec, double solve_ms,
                    bool capture_trace, NativeTrace* out_trace) const override {
    if (spec.expect_reject || (result.ok() && result.data.stationary))
      return verifyPlanResult(path, result, spec, solve_ms, capture_trace, out_trace);
    vegam::ZuegigOptions opts;
    opts.lower_bound = spec.lower_bound;
    opts.upper_bound = spec.upper_bound;
    opts.duration = spec.target_duration;
    opts.cycle_time = spec.cycle_time;
    // The tightest limit within each segment applies to all of it
    std::vector<double> seg_scales;
    if (spec.v_scale.active()) {
      const auto& prof = spec.v_scale;
      const double n = static_cast<double>(wps.size() - 1);
      for (std::size_t k = 0; k + 1 < wps.size(); ++k) {
        const double s0 = static_cast<double>(k) / n, s1 = static_cast<double>(k + 1) / n;
        double scale = std::min(prof.eval(s0), prof.eval(s1));
        for (std::size_t i = 0; i < prof.s.size(); ++i)
          if (prof.s[i] > s0 && prof.s[i] < s1) scale = std::min(scale, prof.v[i]);
        seg_scales.push_back(scale);
      }
    }
    return verifyZuegigCase(wps, result, spec, solve_ms, opts,
                            seg_scales.empty() ? nullptr : &seg_scales, /*check_stop_all=*/true,
                            capture_trace, out_trace);
  }
};

inline CaseReport genZuegig(const Planner& planner, uint64_t seed, bool force,
                            SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int mode = static_cast<int>(seed % 6);
  CaseSpec spec;
  spec.family = "zuegig";
  spec.seed = seed;
  spec.algorithm = "zuegig";
  spec.check_jerk = true;
  spec.expected_zero_end_accel = true;

  vegam::Vectors wps;
  vegam::ZuegigOptions opts;
  std::string subkind;
  std::string note;
  bool asym = false;
  bool has_seg_scales = false;
  std::vector<double> seg_scales;
  double t_opt_line = 0.0;
  double line_len = 0.0;
  double t_poly_corners = 0.0;
  bool is_polygon = false;
  double blend_tol = 0.0;
  vegam::Vector vmax, amax, jmax, v_lo, v_hi, a_lo, a_hi;
  int dof = 2;

  auto makeLimits = [&]() {
    vegam::LinearConstraintPtrs lims;
    if (has_seg_scales) {
      vegam::Vector ks, kv;
      if (seg_scales.empty()) {
        ks = (vegam::Vector(6) << 0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0).finished();
        const double lo_sc = uni(rng, 0.3, 0.6);
        kv = (vegam::Vector(6) << lo_sc, lo_sc, 1.0, 1.0, lo_sc, lo_sc).finished();
        const std::size_t S = wps.size() - 1;
        seg_scales.resize(S);
        for (std::size_t k = 0; k < S; ++k) {
          seg_scales[k] = (k >= S / 3 && k < (2 * S) / 3) ? 1.0 : lo_sc;
        }
      } else {
        const Eigen::Index S = static_cast<Eigen::Index>(seg_scales.size());
        ks.resize(2 * S);
        kv.resize(2 * S);
        for (Eigen::Index k = 0; k < S; ++k) {
          ks[2 * k] = static_cast<double>(k) / static_cast<double>(S);
          ks[2 * k + 1] = static_cast<double>(k + 1) / static_cast<double>(S);
          kv[2 * k] = kv[2 * k + 1] = seg_scales[static_cast<std::size_t>(k)];
        }
      }
      lims.push_back(std::make_shared<vegam::constraint::JointVelocity>(
          vegam::constraint::Limits(vmax).scaled(ks, kv)));
      lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(
          vegam::constraint::Limits(amax).scaled(ks, kv)));
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(
          vegam::constraint::Limits(jmax).scaled(ks, kv)));
    } else if (asym) {
      lims.push_back(std::make_shared<vegam::constraint::JointVelocity>(
          vegam::constraint::Limits(v_lo, v_hi)));
      lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(
          vegam::constraint::Limits(a_lo, a_hi)));
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
    } else {
      lims.push_back(std::make_shared<vegam::constraint::JointVelocity>(vmax));
      lims.push_back(std::make_shared<vegam::constraint::JointAcceleration>(amax));
      lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
    }
    return lims;
  };

  if (mode == 0) {
    subkind = "zuegig_sparse";
    dof = randint(rng, 1, 11);
    const int n_wp = randint(rng, 2, 11);
    wps = randWaypoints(rng, n_wp, dof, -1.2, 1.2);
    for (int i = 1; i < n_wp; ++i) {
      if ((wps[static_cast<std::size_t>(i)] - wps[static_cast<std::size_t>(i - 1)]).norm() < 0.05) {
        wps[static_cast<std::size_t>(i)][0] += 0.3;
      }
    }
    asym = bern(rng, 0.35);
    if (asym) {
      v_lo = -randVec(rng, dof, 0.8, 3.0);
      v_hi = randVec(rng, dof, 0.8, 3.0);
      a_lo = -randVec(rng, dof, 3.0, 12.0);
      a_hi = randVec(rng, dof, 3.0, 12.0);
    } else {
      vmax = randVec(rng, dof, 1.2, 3.0);
      amax = randVec(rng, dof, 4.0, 12.0);
    }
    jmax = randVec(rng, dof, 30.0, 120.0);
    if (bern(rng, 0.3)) {
      opts.max_path_deviation = uni(rng, 0.02, 0.15);
    } else if (bern(rng, 0.3)) {
      vegam::Vector lb = wps[0], ub = wps[0];
      for (const auto& q : wps) {
        lb = lb.cwiseMin(q);
        ub = ub.cwiseMax(q);
      }
      const double pad = uni(rng, 0.05, 0.3);
      opts.lower_bound = lb - vegam::Vector::Constant(dof, pad);
      opts.upper_bound = ub + vegam::Vector::Constant(dof, pad);
    }
    note = "Zuegig sparse";
  } else if (mode == 1) {
    subkind = "zuegig_dense_collinear";
    dof = randint(rng, 1, 7);
    const int n_wp = randint(rng, 20, 161);
    const vegam::Vector start = randVec(rng, dof, -1.0, 1.0);
    vegam::Vector delta = randVec(rng, dof, -1.5, 1.5);
    if (delta.norm() < 0.8) delta[0] = bern(rng, 0.5) ? 2.5 : -2.5;
    const vegam::Vector end = start + delta;
    line_len = delta.norm();
    const bool jitter = bern(rng, 0.5);
    wps = resamplePolylineUniform({start, end}, n_wp, jitter, rng);
    vmax = randVec(rng, dof, 0.8, 3.0);
    amax = randVec(rng, dof, 2.0, 10.0);
    jmax = randVec(rng, dof, 5.0, 80.0);
    const vegam::Vector u = delta / line_len;
    double v_s = std::numeric_limits<double>::infinity();
    double a_s = std::numeric_limits<double>::infinity();
    double j_s = std::numeric_limits<double>::infinity();
    for (int d = 0; d < dof; ++d) {
      const double au = std::abs(u[d]);
      if (au > 1e-12) {
        v_s = std::min(v_s, vmax[d] / au);
        a_s = std::min(a_s, amax[d] / au);
        j_s = std::min(j_s, jmax[d] / au);
      }
    }
    t_opt_line = sCurveMinTime1D(line_len, v_s, a_s, j_s);
    note = jitter ? "Zuegig dense collinear jittered" : "Zuegig dense collinear uniform";
  } else if (mode == 2) {
    subkind = "zuegig_dense_shapes";
    const int shape = randint(rng, 0, 3);
    const int n_wp = randint(rng, 40, 201);
    if (shape == 0) {
      dof = 2;
      is_polygon = true;
      const bool tri = bern(rng, 0.5);
      vegam::Vectors verts;
      if (tri) {
        verts.resize(4, vegam::Vector(2));
        const double sx = uni(rng, 0.6, 1.5), sy = uni(rng, 0.6, 1.5);
        verts[0] << -sx, -0.5 * sy;
        verts[1] << sx, -0.5 * sy;
        verts[2] << 0.0, sy;
        verts[3] << -sx, -0.5 * sy;
      } else {
        verts.resize(5, vegam::Vector(2));
        const double sx = uni(rng, 0.7, 1.8), sy = uni(rng, 0.5, 1.4);
        verts[0] << -sx, -sy;
        verts[1] << sx, -sy;
        verts[2] << sx, sy;
        verts[3] << -sx, sy;
        verts[4] << -sx, -sy;
      }
      wps = resamplePolylineUniform(verts, n_wp, bern(rng, 0.2), rng);
      vmax = vegam::Vector::Constant(dof, uni(rng, 0.8, 2.5));
      amax = vegam::Vector::Constant(dof, uni(rng, 2.0, 8.0));
      jmax = vegam::Vector::Constant(dof, uni(rng, 5.0, 40.0));
      t_poly_corners = stopAtEveryWaypointTime(verts, vmax, amax, jmax);
      note = tri ? "Zuegig dense triangle" : "Zuegig dense rectangle";
    } else if (shape == 1) {
      dof = bern(rng, 0.5) ? 2 : 3;
      const double turns = uni(rng, 1.5, 3.0);
      constexpr int kDense = 1000;
      constexpr double kTwoPi = 6.283185307179586476925286766559;
      vegam::Vectors curve;
      curve.reserve(kDense + 1);
      for (int i = 0; i <= kDense; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(kDense);
        const double th = kTwoPi * turns * u;
        vegam::Vector q(dof);
        if (dof == 2) {
          q << u * std::cos(th), u * std::sin(th);
        } else {
          q << 0.8 * std::cos(th), 0.8 * std::sin(th), 1.5 * u;
        }
        curve.push_back(q);
      }
      wps = resamplePolylineUniform(curve, n_wp, false, rng);
      vmax = vegam::Vector::Constant(dof, uni(rng, 0.8, 2.5));
      amax = vegam::Vector::Constant(dof, uni(rng, 2.0, 8.0));
      jmax = vegam::Vector::Constant(dof, uni(rng, 5.0, 40.0));
      note = (dof == 2) ? "Zuegig dense spiral" : "Zuegig dense helix";
    } else {
      dof = randint(rng, 2, 5);
      const vegam::Vector amp = randVec(rng, dof, 0.4, 1.2);
      const vegam::Vector freq = randVec(rng, dof, 0.5, 1.5);
      const vegam::Vector ph = randVec(rng, dof, 0.0, 3.14);
      wps.reserve(static_cast<std::size_t>(n_wp));
      for (int i = 0; i < n_wp; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
        vegam::Vector q(dof);
        for (int d = 0; d < dof; ++d)
          q[d] = amp[d] * std::sin(3.141592653589793 * u * freq[d] + ph[d]);
        wps.push_back(q);
      }
      vmax = randVec(rng, dof, 1.0, 3.0);
      amax = randVec(rng, dof, 2.0, 10.0);
      jmax = randVec(rng, dof, 8.0, 60.0);
      note = "Zuegig dense sinusoid";
    }
    if (bern(rng, 0.5)) opts.max_path_deviation = uni(rng, 0.02, 0.1);
  } else if (mode == 3) {
    subkind = "zuegig_metamorphic_resample";
    dof = randint(rng, 2, 7);
    const int n_sparse = randint(rng, 2, 7);
    wps = randWaypoints(rng, n_sparse, dof, -1.2, 1.2);
    for (int i = 1; i < n_sparse; ++i) {
      if ((wps[static_cast<std::size_t>(i)] - wps[static_cast<std::size_t>(i - 1)]).norm() < 0.1) {
        wps[static_cast<std::size_t>(i)][0] += 0.4;
      }
    }
    vmax = randVec(rng, dof, 1.0, 3.0);
    amax = randVec(rng, dof, 3.0, 10.0);
    jmax = randVec(rng, dof, 20.0, 100.0);
    note = "Zuegig metamorphic resample";
  } else if (mode == 4) {
    subkind = "zuegig_vs_toppra3";
    dof = randint(rng, 2, 7);
    const int n_wp = randint(rng, 30, 121);
    blend_tol = uni(rng, 0.02, 0.1);
    opts.max_path_deviation = blend_tol;
    if (bern(rng, 0.5)) {
      const int n_v = randint(rng, 4, 7);
      vegam::Vectors verts = randWaypoints(rng, n_v, dof, -1.2, 1.2);
      for (int i = 1; i < n_v; ++i) {
        if ((verts[static_cast<std::size_t>(i)] - verts[static_cast<std::size_t>(i - 1)]).norm() <
            0.25) {
          verts[static_cast<std::size_t>(i)][0] += 0.5;
        }
      }
      wps = resamplePolylineUniform(verts, n_wp, false, rng);
    } else {
      const vegam::Vector amp = randVec(rng, dof, 0.4, 1.2);
      const vegam::Vector freq = randVec(rng, dof, 0.6, 1.6);
      const vegam::Vector ph = randVec(rng, dof, 0.0, 3.14);
      wps.reserve(static_cast<std::size_t>(n_wp));
      for (int i = 0; i < n_wp; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
        vegam::Vector q(dof);
        for (int d = 0; d < dof; ++d)
          q[d] = amp[d] * std::sin(3.141592653589793 * u * freq[d] + ph[d]);
        wps.push_back(q);
      }
    }
    vmax = randVec(rng, dof, 1.0, 3.0);
    amax = randVec(rng, dof, 3.0, 10.0);
    jmax = randVec(rng, dof, 15.0, 80.0);
    note = "Zuegig vs TOPPRA3(BlendedPath)";
  } else {
    subkind = "zuegig_stepped_and_timed";
    dof = randint(rng, 2, 7);
    const bool stepped = bern(rng, 0.5);
    const int n_segs = stepped ? (3 * randint(rng, 2, 13)) : randint(rng, 5, 39);
    const int n_wp = n_segs + 1;
    const vegam::Vector amp = randVec(rng, dof, 0.3, 1.1);
    wps.reserve(static_cast<std::size_t>(n_wp));
    for (int i = 0; i < n_wp; ++i) {
      const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
      vegam::Vector q(dof);
      for (int d = 0; d < dof; ++d) q[d] = amp[d] * std::sin(3.141592653589793 * u + 0.4 * d);
      wps.push_back(q);
    }
    vmax = randVec(rng, dof, 1.0, 3.0);
    amax = randVec(rng, dof, 3.0, 10.0);
    jmax = randVec(rng, dof, 20.0, 100.0);
    if (stepped) {
      has_seg_scales = true;
      note = "Zuegig stepped limits";
      if (bern(rng, 0.5)) {
        // Jagged random walk with a random limit step at every waypoint
        note = "Zuegig stepped limits, random walk";
        dof = randint(rng, 1, 4);
        const int n_walk = randint(rng, 4, 17);
        const double lo_sc = uni(rng, 0.1, 0.5);
        wps.assign(1, vegam::Vector::Zero(dof));
        while (static_cast<int>(wps.size()) < n_walk) {
          wps.push_back(wps.back() + randVec(rng, dof, -0.5, 0.5));
          seg_scales.push_back(bern(rng, 0.5) ? 1.0 : lo_sc);
        }
        vmax = randVec(rng, dof, 0.5, 3.0);
        amax = randVec(rng, dof, 1.0, 20.0);
        jmax = randVec(rng, dof, 10.0, 500.0);
      }
    } else {
      vegam::Vector lb = wps[0], ub = wps[0];
      for (const auto& q : wps) {
        lb = lb.cwiseMin(q);
        ub = ub.cwiseMax(q);
      }
      opts.lower_bound = lb - vegam::Vector::Constant(dof, 0.25);
      opts.upper_bound = ub + vegam::Vector::Constant(dof, 0.25);
      opts.cycle_time = bern(rng, 0.5) ? 0.002 : 0.004;
      note = "Zuegig timed + pos bounded";
    }
  }

  spec.dof = dof;
  spec.n_waypoints = static_cast<int>(wps.size());
  if (asym) {
    const vegam::Vector jlo = -jmax;
    setAsymBounds(spec, v_lo, v_hi, a_lo, a_hi, &jlo, &jmax);
  } else {
    setSymBounds(spec, vmax, &amax, &jmax);
  }

  NativeTrace tr;
  CaseReport r;
  r.family = spec.family;
  r.seed = seed;
  r.algorithm = spec.algorithm;
  r.dof = dof;
  r.n_waypoints = spec.n_waypoints;
  r.subkind = subkind;

  try {
    const vegam::LinearConstraintPtrs lims = makeLimits();
    if (mode == 3) {
      const auto t0 = std::chrono::steady_clock::now();
      const vegam::PlanResult base_res = vegam::planWaypoints(wps, lims);
      if (!base_res.ok() || !base_res.trajectory || !(base_res.trajectory->duration() > 0.0)) {
        r.solve_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(base_res.status());
        r.message = "Sparse base failed: " + base_res.data.message.substr(0, 200);
      } else {
        const double t_base = base_res.trajectory->duration();
        const int n_dense = randint(rng, 25, 101);
        vegam::Vectors wps_dense;
        wps_dense.reserve(static_cast<std::size_t>(n_dense));
        for (int i = 0; i < n_dense; ++i) {
          const double t = t_base * static_cast<double>(i) / static_cast<double>(n_dense - 1);
          wps_dense.push_back(base_res.trajectory->evalSingle(t, 0));
        }
        const auto t1 = std::chrono::steady_clock::now();
        const vegam::PlanResult res_d = vegam::planWaypoints(wps_dense, lims);
        const double ms_d =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1)
                .count();
        spec.n_waypoints = n_dense;
        r = verifyZuegigCase(wps_dense, res_d, spec, ms_d, opts, nullptr, false,
                             out_spec != nullptr, &tr);
        r.subkind = subkind;
        if (r.outcome == Outcome::PASS || std::isfinite(r.duration_s)) {
          r.duration_ref_ratio = r.duration_s / std::max(t_base, 1e-9);
          if (r.duration_s > 1.30 * t_base + 2e-2) {
            r.outcome = Outcome::ORACLE_FAIL;
            r.failed_checks.push_back("zuegig_resample_slowdown");
          }
          if (r.rev_segs > 0) {
            r.outcome = Outcome::ORACLE_FAIL;
            r.failed_checks.push_back("zuegig_resample_reversal");
          }
          if (std::isfinite(r.arc_ratio) && r.arc_ratio > 1.15) {
            r.outcome = Outcome::ORACLE_FAIL;
            r.failed_checks.push_back("arc_length_bloat");
          }
        }
        wps = std::move(wps_dense);
      }
    } else if (mode == 4) {
      auto blended = vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol);
      const vegam::PlanResult t3_res = vegam::plan(blended, lims, makeOpts("toppra3"));
      const auto t0 = std::chrono::steady_clock::now();
      const vegam::PlanResult z_res = vegam::planWaypoints(wps, lims, opts);
      const double ms_z =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      r = verifyZuegigCase(wps, z_res, spec, ms_z, opts, nullptr, false, out_spec != nullptr, &tr);
      r.subkind = subkind;
      if (!t3_res.ok() || !t3_res.trajectory || !(t3_res.trajectory->duration() > 0.0)) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = std::string("TOPPRA3:") + vegam::toString(t3_res.status());
        r.message = "TOPPRA3 baseline failed: " + t3_res.data.message.substr(0, 200);
      } else if (std::isfinite(r.duration_s)) {
        const double t3_dur = t3_res.trajectory->duration();
        r.duration_ref_ratio = r.duration_s / std::max(t3_dur, 1e-9);
        if (r.duration_s > 1.65 * t3_dur + 0.1) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("zuegig_vs_toppra3_slowdown");
        }
        if (r.rev_segs > 0) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("dense_reversal");
        }
        if (std::isfinite(r.arc_ratio) && r.arc_ratio > 1.25) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("arc_length_bloat");
        }
      }
    } else if (mode == 5 && !has_seg_scales) {
      const vegam::PlanResult base_res = vegam::planWaypoints(wps, lims);
      if (!base_res.ok() || !base_res.trajectory) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = vegam::toString(base_res.status());
        r.message = base_res.data.message.substr(0, 220);
      } else {
        opts.duration = base_res.trajectory->duration() * uni(rng, 1.15, 2.0);
        const auto t0 = std::chrono::steady_clock::now();
        const vegam::PlanResult res = vegam::planWaypoints(wps, lims, opts);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        r = verifyZuegigCase(wps, res, spec, ms, opts, nullptr, false, out_spec != nullptr, &tr);
        r.subkind = subkind;
      }
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      const vegam::PlanResult res = vegam::planWaypoints(wps, lims, opts);
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const bool check_stop_all = !asym && !has_seg_scales;
      r = verifyZuegigCase(wps, res, spec, ms, opts, has_seg_scales ? &seg_scales : nullptr,
                           check_stop_all, out_spec != nullptr, &tr);
      r.subkind = subkind;
      if (mode == 1 && std::isfinite(r.duration_s) && t_opt_line > 0.0) {
        r.duration_ref_ratio = r.duration_s / t_opt_line;
        if (r.rev_segs > 0) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("collinear_reversal");
        }
        if (std::isfinite(r.arc_ratio) && r.arc_ratio > 1.02) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("arc_length_bloat");
        }
        // Without a limit, the joints may leave the line if this is faster than the best motion on it
        const bool faster = !std::isfinite(opts.max_path_deviation) && r.duration_ref_ratio < 0.999;
        if (!faster && std::isfinite(r.max_path_dev) && r.max_path_dev > 1e-3 * line_len + 1e-4) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("collinear_deviation");
        }
        if (std::isfinite(r.tv_speed_ratio) && r.tv_speed_ratio > 1.5) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("speed_chatter");
        }
        if (r.duration_s > 1.15 * t_opt_line + 5e-3) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("collinear_slowdown");
        }
      } else if (mode == 2 && std::isfinite(r.duration_s)) {
        if (r.rev_segs > 0) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("dense_reversal");
        }
        if (std::isfinite(r.arc_ratio) && r.arc_ratio > 1.25) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("arc_length_bloat");
        }
        if (is_polygon && t_poly_corners > 0.0) {
          r.duration_ref_ratio = r.duration_s / t_poly_corners;
          if (r.duration_s > 1.30 * t_poly_corners + 0.05) {
            r.outcome = Outcome::ORACLE_FAIL;
            r.failed_checks.push_back("polygon_slowdown");
          }
        }
      }
    }
  } catch (const std::exception& exc) {
    r.outcome = Outcome::EXCEPTION;
    r.status = "std::exception";
    r.message = std::string(exc.what()).substr(0, 220);
    r.failed_checks.push_back("zuegig_exception");
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, "zuegig", wps, "", false, 0.0, nullptr, 0, note,
                 tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 20. cartesian_6dof_flips
// ---------------------------------------------------------------------------
inline double measureToolArcRatio(const SerialChainKinematics& chain,
                                  const vegam::Parameterizer& traj, const vegam::Vectors& wps) {
  if (wps.size() < 2) return 1.0;
  const double T = traj.duration();
  if (!std::isfinite(T) || !(T > 0.0)) return 1.0;
  double l_poly = 0.0;
  Eigen::Vector3d prev_p = chain.toolState(wps[0]).p;
  for (std::size_t k = 1; k < wps.size(); ++k) {
    const Eigen::Vector3d p = chain.toolState(wps[k]).p;
    l_poly += (p - prev_p).norm();
    prev_p = p;
  }
  if (!(l_poly > 1e-9)) return 1.0;
  const int n_samp = std::clamp(static_cast<int>(4 * wps.size() + 1), 257, 601);
  const vegam::Vector ts = vegam::Vector::LinSpaced(n_samp, 0.0, T);
  const Eigen::Index dof = wps[0].size();
  vegam::Matrix q(dof, n_samp), qd(dof, n_samp), qdd(dof, n_samp), qddd(dof, n_samp);
  traj.evalDerivatives(ts, q, qd, qdd, qddd);
  double l_traj = 0.0;
  prev_p = chain.toolState(q.col(0)).p;
  for (int i = 1; i < n_samp; ++i) {
    const Eigen::Vector3d p = chain.toolState(q.col(i)).p;
    l_traj += (p - prev_p).norm();
    prev_p = p;
  }
  return l_traj / l_poly;
}

inline vegam::Vectors buildWristSingularityPath(std::mt19937_64& rng, int n_wp) {
  constexpr double kPi = 3.141592653589793238462643383279;
  const double r_w = uni(rng, 0.32, 0.56);
  const double z_w = uni(rng, 0.35, 0.62);
  const double phi = uni(rng, -kPi, kPi);
  const double half_l = uni(rng, 0.10, 0.22);
  const double eps = (bern(rng, 0.5) ? 1.0 : -1.0) * uni(rng, 0.015, 0.14);
  const double alpha = uni(rng, 0.35, 0.85);
  const int sh = bern(rng, 0.5) ? 1 : -1;
  const int el = bern(rng, 0.5) ? 1 : -1;
  const int wr = bern(rng, 0.5) ? 1 : -1;
  const Eigen::Matrix3d Rz = rodrigues({0, 0, 1}, phi);
  const Eigen::Vector3d pw_mid = Rz * Eigen::Vector3d(r_w, 0.0, z_w);
  vegam::Vector q_mid;
  if (!solveSphericalWrist6DofIK(pw_mid + Eigen::Vector3d(0.0, 0.0, 0.12),
                                 Eigen::Matrix3d::Identity(), sh, el, wr, nullptr, q_mid)) {
    return {};
  }
  const Eigen::Matrix3d R03_mid =
      rodrigues({0, 0, 1}, q_mid[0]) * rodrigues({0, 1, 0}, q_mid[1] + q_mid[2]);
  const Eigen::Matrix3d Rx_eps = rodrigues({1, 0, 0}, eps);
  vegam::Vectors wps;
  wps.reserve(static_cast<std::size_t>(n_wp));
  for (int i = 0; i < n_wp; ++i) {
    const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
    const Eigen::Vector3d pw = Rz * Eigen::Vector3d(r_w, half_l * (2.0 * u - 1.0), z_w);
    const Eigen::Matrix3d R_tgt = R03_mid * Rx_eps * rodrigues({0, 1, 0}, alpha * (2.0 * u - 1.0));
    const Eigen::Vector3d p_tcp = pw + 0.12 * R_tgt.col(2);
    vegam::Vector q;
    if (!solveSphericalWrist6DofIK(p_tcp, R_tgt, sh, el, wr, wps.empty() ? nullptr : &wps.back(),
                                   q)) {
      return {};
    }
    wps.push_back(q);
  }
  return wps;
}

inline vegam::Vectors buildShoulderSingularityPath(std::mt19937_64& rng, int n_wp) {
  constexpr double kPi = 3.141592653589793238462643383279;
  const double z0 = uni(rng, 0.58, 0.82);
  const double half_l = uni(rng, 0.18, 0.32);
  const double eps = (bern(rng, 0.5) ? 1.0 : -1.0) * uni(rng, 0.025, 0.12);
  const double phi = uni(rng, -kPi, kPi);
  const int sh = bern(rng, 0.5) ? 1 : -1;
  const int el = bern(rng, 0.5) ? 1 : -1;
  const int wr = bern(rng, 0.5) ? 1 : -1;
  const Eigen::Matrix3d Rz = rodrigues({0, 0, 1}, phi);
  const Eigen::Matrix3d R_tgt = Rz * rodrigues({0, 1, 0}, 0.5 * kPi);
  vegam::Vectors wps;
  wps.reserve(static_cast<std::size_t>(n_wp));
  for (int i = 0; i < n_wp; ++i) {
    const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
    const Eigen::Vector3d pw = Rz * Eigen::Vector3d(half_l * (2.0 * u - 1.0), eps, z0);
    const Eigen::Vector3d p_tcp = pw + 0.12 * R_tgt.col(2);
    vegam::Vector q;
    if (!solveSphericalWrist6DofIK(p_tcp, R_tgt, sh, el, wr, wps.empty() ? nullptr : &wps.back(),
                                   q)) {
      return {};
    }
    wps.push_back(q);
  }
  return wps;
}

inline vegam::Vectors buildElbowSingularityPath(std::mt19937_64& rng, int n_wp) {
  constexpr double kPi = 3.141592653589793238462643383279;
  const double eps = uni(rng, 0.003, 0.04);
  const double z_off = uni(rng, -0.08, 0.08);
  const double r_max_lim = (1.0 - eps) * 0.85;
  const double r_peak = std::sqrt(std::max(0.0, r_max_lim * r_max_lim - z_off * z_off));
  const double r_end = std::min(uni(rng, 0.55, 0.70), r_peak - 0.05);
  const double phi0 = uni(rng, -kPi, kPi);
  const double dphi = uni(rng, -0.5, 0.5);
  const int sh = bern(rng, 0.5) ? 1 : -1;
  const int el = bern(rng, 0.5) ? 1 : -1;
  const int wr = bern(rng, 0.5) ? 1 : -1;
  const Eigen::Matrix3d R_tgt = rodrigues({0, 0, 1}, phi0) * rodrigues({1, 0, 0}, 0.85);
  vegam::Vectors wps;
  wps.reserve(static_cast<std::size_t>(n_wp));
  for (int i = 0; i < n_wp; ++i) {
    const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
    const double r = r_end + (r_peak - r_end) * std::sin(kPi * u);
    const double phi = phi0 + dphi * (u - 0.5);
    const Eigen::Vector3d pw(r * std::cos(phi), r * std::sin(phi), 0.40 + z_off);
    const Eigen::Vector3d p_tcp = pw + 0.12 * R_tgt.col(2);
    vegam::Vector q;
    if (!solveSphericalWrist6DofIK(p_tcp, R_tgt, sh, el, wr, wps.empty() ? nullptr : &wps.back(),
                                   q)) {
      return {};
    }
    wps.push_back(q);
  }
  return wps;
}

inline vegam::Vectors buildSphericalCirclePath(std::mt19937_64& rng, int n_wp) {
  constexpr double kPi = 3.141592653589793238462643383279;
  const double r_c = uni(rng, 0.36, 0.52);
  const double z_c = uni(rng, 0.38, 0.58);
  const double rad = uni(rng, 0.08, 0.16);
  const double phi = uni(rng, -kPi, kPi);
  const int sh = bern(rng, 0.5) ? 1 : -1;
  const int el = bern(rng, 0.5) ? 1 : -1;
  const int wr = bern(rng, 0.5) ? 1 : -1;
  const Eigen::Matrix3d Rz = rodrigues({0, 0, 1}, phi);
  const Eigen::Matrix3d R_tgt = Rz * rodrigues({0, 1, 0}, 0.55);
  vegam::Vectors wps;
  wps.reserve(static_cast<std::size_t>(n_wp));
  for (int i = 0; i < n_wp; ++i) {
    const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
    const double th = 2.0 * kPi * u;
    const Eigen::Vector3d pw =
        Rz * Eigen::Vector3d(r_c, rad * std::cos(th), z_c + rad * std::sin(th));
    const Eigen::Vector3d p_tcp = pw + 0.12 * R_tgt.col(2);
    vegam::Vector q;
    if (!solveSphericalWrist6DofIK(p_tcp, R_tgt, sh, el, wr, wps.empty() ? nullptr : &wps.back(),
                                   q)) {
      return {};
    }
    wps.push_back(q);
  }
  return wps;
}

inline vegam::Vectors buildIkBranchFlipPath(std::mt19937_64& rng, int n_wp) {
  constexpr double kPi = 3.141592653589793238462643383279;
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const double r_w = uni(rng, 0.35, 0.52);
  const double z_w = uni(rng, 0.35, 0.58);
  const double phi = uni(rng, -kPi, kPi);
  const double half_l = uni(rng, 0.12, 0.22);
  int sh = bern(rng, 0.5) ? 1 : -1;
  int el = bern(rng, 0.5) ? 1 : -1;
  int wr = bern(rng, 0.5) ? 1 : -1;
  const int flip_kind = randint(rng, 0, 4);
  const int flip_idx = randint(rng, n_wp / 3, (2 * n_wp) / 3);
  const int wrap_joint = randint(rng, 0, 6);
  const double wrap_sign = bern(rng, 0.5) ? 1.0 : -1.0;

  const Eigen::Matrix3d Rz = rodrigues({0, 0, 1}, phi);
  const Eigen::Vector3d pw_mid = Rz * Eigen::Vector3d(r_w, 0.0, z_w);
  vegam::Vector q_mid;
  if (!solveSphericalWrist6DofIK(pw_mid + Eigen::Vector3d(0.0, 0.0, 0.12),
                                 Eigen::Matrix3d::Identity(), sh, el, wr, nullptr, q_mid)) {
    return {};
  }
  const Eigen::Matrix3d R03_mid =
      rodrigues({0, 0, 1}, q_mid[0]) * rodrigues({0, 1, 0}, q_mid[1] + q_mid[2]);
  const Eigen::Matrix3d R_tgt = R03_mid * rodrigues({0, 1, 0}, 0.55);

  vegam::Vectors wps;
  wps.reserve(static_cast<std::size_t>(n_wp));
  for (int i = 0; i < n_wp; ++i) {
    if (i == flip_idx) {
      if (flip_kind == 0)
        wr = -wr;
      else if (flip_kind == 1)
        el = -el;
      else if (flip_kind == 2)
        sh = -sh;
    }
    const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
    const Eigen::Vector3d pw = Rz * Eigen::Vector3d(r_w, half_l * (2.0 * u - 1.0), z_w);
    const Eigen::Vector3d p_tcp = pw + 0.12 * R_tgt.col(2);
    const vegam::Vector* q_prev = (i == 0 || i == flip_idx) ? nullptr : &wps.back();
    vegam::Vector q;
    if (!solveSphericalWrist6DofIK(p_tcp, R_tgt, sh, el, wr, q_prev, q)) return {};
    if (flip_kind == 3 && i >= flip_idx) q[wrap_joint] += wrap_sign * kTwoPi;
    wps.push_back(q);
  }
  return wps;
}

inline vegam::Vectors buildUr5CartesianShape(std::mt19937_64& rng, int n_wp, int shape_kind,
                                             std::string& out_desc) {
  constexpr double kPi = 3.141592653589793238462643383279;
  const SerialChainKinematics& ur5 = ur5Chain();
  vegam::Vector q0(6);
  q0 << 0.2, -1.1, 1.2, -1.6, -1.5, 0.3;
  q0 += randVec(rng, 6, -0.25, 0.25);
  Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R0 = Eigen::Matrix3d::Identity();
  Eigen::Matrix<double, 6, Eigen::Dynamic> J0;
  ur5.toolPoseAndJacobian(q0, p0, R0, J0);

  const Eigen::Vector3d dir = randVec(rng, 3, -1.0, 1.0).normalized();
  const Eigen::Vector3d axis_r = randVec(rng, 3, -1.0, 1.0).normalized();
  const double line_len = uni(rng, 0.12, 0.30);
  const double rot_amp = uni(rng, 0.15, 0.5);
  const double sx = uni(rng, 0.06, 0.14);
  const double sy = uni(rng, 0.06, 0.14);
  const double rad = uni(rng, 0.06, 0.14);
  const double arc_ang = uni(rng, 0.5 * kPi, 1.8 * kPi);

  for (double sc : {1.0, 0.5, 0.25}) {
    std::vector<Eigen::Vector3d> pts;
    std::vector<Eigen::Matrix3d> rots;
    pts.reserve(static_cast<std::size_t>(n_wp));
    rots.reserve(static_cast<std::size_t>(n_wp));
    if (shape_kind == 0) {
      out_desc = "ur5_line_rot";
      for (int i = 0; i < n_wp; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
        pts.push_back(p0 + (sc * line_len * (u - 0.5)) * dir);
        rots.push_back(rodrigues(axis_r, sc * rot_amp * (2.0 * u - 1.0)) * R0);
      }
    } else if (shape_kind == 1) {
      out_desc = "ur5_rect3d";
      vegam::Vectors verts(5, vegam::Vector(3));
      verts[0] << -sc * sx, -sc * sy, 0.0;
      verts[1] << sc * sx, -sc * sy, 0.0;
      verts[2] << sc * sx, sc * sy, 0.04 * sc;
      verts[3] << -sc * sx, sc * sy, -0.04 * sc;
      verts[4] << -sc * sx, -sc * sy, 0.0;
      const vegam::Vectors sampled = resamplePolylineUniform(verts, n_wp, false, rng);
      for (const auto& dv : sampled) {
        pts.push_back(p0 + R0 * dv);
        rots.push_back(R0);
      }
    } else {
      out_desc = "ur5_circle3d";
      for (int i = 0; i < n_wp; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
        const double th = arc_ang * u;
        pts.push_back(p0 + R0 * Eigen::Vector3d(sc * rad * (std::cos(th) - 1.0),
                                                sc * rad * std::sin(th), 0.03 * sc * std::sin(th)));
        rots.push_back(R0);
      }
    }
    vegam::Vectors wps;
    if (solveCartesianPathDLS(ur5, q0, pts, rots, wps)) return wps;
  }
  return {};
}

inline CaseReport genCartesian6DofFlips(const Planner& planner, uint64_t seed, bool force,
                                        SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int mode = static_cast<int>(seed % 6);
  const int dof = 6;
  CaseSpec spec;
  spec.family = "cartesian_6dof_flips";
  spec.seed = seed;
  spec.dof = dof;

  const SerialChainKinematics* chain = &sphericalWristChain();
  vegam::Vectors wps;
  std::string subkind;
  std::string note;
  bool check_tool_arc = true;
  bool use_zuegig = false;
  bool is_paired = (mode == 5);

  if (mode == 0) {
    subkind = "wrist_singularity_flip";
    note = "6-DOF spherical wrist singularity flip";
    wps = buildWristSingularityPath(rng, randint(rng, 35, 81));
    use_zuegig = bern(rng, 0.5);
  } else if (mode == 1) {
    subkind = "shoulder_singularity_sweep";
    note = "6-DOF shoulder singularity sweep";
    wps = buildShoulderSingularityPath(rng, randint(rng, 35, 81));
    use_zuegig = bern(rng, 0.5);
  } else if (mode == 2) {
    subkind = "elbow_singularity_graze";
    note = "6-DOF elbow singularity graze";
    wps = buildElbowSingularityPath(rng, randint(rng, 35, 81));
    use_zuegig = bern(rng, 0.5);
  } else if (mode == 3) {
    subkind = "ik_branch_flip";
    note = "6-DOF discrete IK branch/wrap flip";
    wps = buildIkBranchFlipPath(rng, randint(rng, 18, 46));
    use_zuegig = bern(rng, 0.5);
    check_tool_arc = false;
  } else if (mode == 4) {
    chain = &ur5Chain();
    subkind = "ur5_cartesian_shapes";
    wps = buildUr5CartesianShape(rng, randint(rng, 25, 65), randint(rng, 0, 3), note);
    use_zuegig = false;
  } else {
    subkind = "cartesian_6dof_zuegig_vs_toppra3";
    const int pick = randint(rng, 0, 4);
    if (pick == 0) {
      wps = buildWristSingularityPath(rng, randint(rng, 35, 71));
      note = "Paired wrist singularity";
    } else if (pick == 1) {
      wps = buildShoulderSingularityPath(rng, randint(rng, 35, 71));
      note = "Paired shoulder singularity";
    } else if (pick == 2) {
      chain = &ur5Chain();
      wps = buildUr5CartesianShape(rng, randint(rng, 30, 61), 1, note);
    } else {
      wps = buildSphericalCirclePath(rng, randint(rng, 35, 71));
      note = "Paired spherical 3D circle";
    }
    use_zuegig = true;
  }

  CaseReport r;
  r.family = spec.family;
  r.seed = seed;
  r.dof = dof;
  r.subkind = subkind;
  if (wps.size() < 2) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.status = "IK_GEN_FAIL";
    r.message = "Failed to generate valid 6-DOF Cartesian IK path";
    r.failed_checks.push_back("ik_gen_fail");
    return r;
  }

  const vegam::Vector vmax = randVec(rng, dof, 3.0, 4.5);
  const vegam::Vector amax = randVec(rng, dof, 10.0, 18.0);
  const vegam::Vector jmax = randVec(rng, dof, 80.0, 200.0);
  setSymBounds(spec, vmax, &amax, &jmax);
  spec.n_waypoints = static_cast<int>(wps.size());

  const bool use_axis = bern(rng, 0.5);
  const double tv_lim = uni(rng, 0.35, 1.5);
  const double ta_lim = uni(rng, 2.0, 8.0);
  const double tj_lim = uni(rng, 25.0, 140.0);
  const vegam::Vector tv_vec = randVec(rng, 3, 0.35, 1.5);
  const vegam::Vector ta_vec = randVec(rng, 3, 2.0, 8.0);
  const vegam::Vector tj_vec = randVec(rng, 3, 25.0, 140.0);
  const double blend_tol = uni(rng, 0.02, 0.1);

  auto makeJointLimits = [&](bool include_jerk) {
    vegam::LinearConstraintPtrs lims{
        std::make_shared<vegam::constraint::JointVelocity>(vmax),
        std::make_shared<vegam::constraint::JointAcceleration>(amax),
    };
    if (include_jerk) lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
    return lims;
  };
  auto makeJointAndToolLimits = [&](bool include_jerk) {
    vegam::LinearConstraintPtrs lims = makeJointLimits(include_jerk);
    const SerialChainKinematics* cptr = chain;
    auto tv_fn = [cptr](const vegam::Vector& q, const vegam::Vector& qd) {
      return cptr->toolVel(q, qd);
    };
    auto ta_fn = [cptr](const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd) {
      return cptr->toolAcc(q, qd, qdd);
    };
    auto tj_fn = [cptr](const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd,
                        const vegam::Vector& qddd) { return cptr->toolJerk(q, qd, qdd, qddd); };
    if (use_axis) {
      lims.push_back(std::make_shared<vegam::constraint::ToolVelocity>(tv_fn, tv_vec));
      lims.push_back(std::make_shared<vegam::constraint::ToolAcceleration>(ta_fn, ta_vec));
      if (include_jerk) {
        lims.push_back(std::make_shared<vegam::constraint::ToolJerk>(tj_fn, tj_vec));
      }
    } else {
      lims.push_back(std::make_shared<vegam::constraint::ToolVelocityNorm>(tv_fn, tv_lim));
      lims.push_back(std::make_shared<vegam::constraint::ToolAccelerationNorm>(ta_fn, ta_lim));
      if (include_jerk) {
        lims.push_back(std::make_shared<vegam::constraint::ToolJerkNorm>(tj_fn, tj_lim));
      }
    }
    return lims;
  };

  NativeTrace tr;
  try {
    if (use_zuegig) {
      spec.algorithm = "zuegig";
      vegam::ZuegigOptions zopts;
      if (is_paired || bern(rng, 0.5)) zopts.max_path_deviation = blend_tol;
      const vegam::LinearConstraintPtrs lims = makeJointLimits(true);
      auto blended = vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol);
      const vegam::PlanResult t3_res = vegam::plan(blended, lims, makeOpts("toppra3"));
      const auto t0 = std::chrono::steady_clock::now();
      const vegam::PlanResult z_res = vegam::planWaypoints(wps, lims, zopts);
      const double ms_z =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const bool check_stop_all = (mode == 3);
      r = verifyZuegigCase(wps, z_res, spec, ms_z, zopts, nullptr, check_stop_all,
                           out_spec != nullptr, &tr);
      r.subkind = subkind;
      if (!t3_res.ok() || !t3_res.trajectory || !(t3_res.trajectory->duration() > 0.0)) {
        r.outcome = Outcome::SOLVER_FAIL;
        r.status = std::string("TOPPRA3:") + vegam::toString(t3_res.status());
        r.message = "TOPPRA3 baseline failed: " + t3_res.data.message.substr(0, 200);
      } else if (z_res.ok() && z_res.trajectory && std::isfinite(r.duration_s)) {
        const double t3_dur = t3_res.trajectory->duration();
        r.duration_ref_ratio = r.duration_s / std::max(t3_dur, 1e-9);
        if (r.duration_s > 1.65 * t3_dur + 0.1) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("zuegig_vs_toppra3_slowdown");
        }
        if (r.rev_segs > 0) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("dense_reversal");
        }
        if (std::isfinite(r.arc_ratio) && r.arc_ratio > 1.25) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("arc_length_bloat");
        }
        if (check_tool_arc && measureToolArcRatio(*chain, *z_res.trajectory, wps) > 1.25) {
          r.outcome = Outcome::ORACLE_FAIL;
          r.failed_checks.push_back("tool_arc_bloat");
        }
      }
      if (out_spec && shouldCapture(r, force)) {
        fillSpecimen(*out_spec, spec, r, false, true, "zuegig", wps, "", false, 0.0, nullptr, 0,
                     note, tr);
      }
      return r;
    }

    const std::string algo = bern(rng, 0.55) ? "toppra3" : "toppra";
    const bool use_blend = bern(rng, 0.5);
    const bool include_jerk = (algo == "toppra3");
    spec.algorithm = algo;
    if (!include_jerk) spec.has_j = false;
    spec.tool_chain = chain;
    if (use_axis) {
      spec.tool_v_vec = tv_vec;
      spec.tool_a_vec = ta_vec;
      if (include_jerk) spec.tool_j_vec = tj_vec;
    } else {
      spec.tool_v_lim = tv_lim;
      spec.tool_a_lim = ta_lim;
      spec.tool_j_lim = include_jerk ? tj_lim : 0.0;
    }
    spec.polyline_length = polylineLength(wps);
    spec.is_blended_path = use_blend;
    spec.check_jerk = include_jerk;
    spec.expected_zero_end_accel = include_jerk;
    spec.check_path_adherence = (mode != 3);
    spec.aux_tol = 2e-2;

    const char* bc = "clamped";
    vegam::GeometricPathPtr path =
        use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                  : vegam::PiecewisePolyPath::cubicSpline(
                        wps, {}, {vegam::BoundaryCond::Clamped, vegam::BoundaryCond::Clamped});
    const vegam::LinearConstraintPtrs lims = makeJointAndToolLimits(include_jerk);
    double ms = 0.0;
    const vegam::PlanResult res = planTimed(path, lims, makeOpts(algo), ms);
    r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
    r.subkind = subkind;
    if (check_tool_arc && res.ok() && res.trajectory && !r.stationary) {
      const double tool_arc = measureToolArcRatio(*chain, *res.trajectory, wps);
      const double lim = use_blend ? 1.15 : 1.25;
      if (tool_arc > lim) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("tool_arc_bloat");
      }
    }
    if (out_spec && shouldCapture(r, force)) {
      fillSpecimen(*out_spec, spec, r, false, true, use_blend ? "blended" : "spline", wps,
                   use_blend ? "" : bc, use_blend, blend_tol, nullptr, 0,
                   note + (use_axis ? " (per-axis)" : " (norm)"), tr);
    }
  } catch (const std::exception& exc) {
    r.outcome = Outcome::EXCEPTION;
    r.status = "std::exception";
    r.message = std::string(exc.what()).substr(0, 220);
    r.failed_checks.push_back("cart6_exception");
  }
  return r;
}

// ---------------------------------------------------------------------------
// 21. moving_path_states
// ---------------------------------------------------------------------------

/// Joint state of a path state. Only with `with_acceleration`, the trajectory has to start or end
/// with its acceleration.
inline vegam::JointState jointStateOnPath(const vegam::GeometricPath& path, double s,
                                          const vegam::PathState& state, bool with_acceleration) {
  vegam::JointState out;
  const vegam::Vector qs = path.evalSingle(s, 1);
  out.position = path.evalSingle(s, 0);
  out.velocity = qs * state.velocity;
  if (with_acceleration)
    out.acceleration =
        path.evalSingle(s, 2) * state.velocity * state.velocity + qs * state.acceleration;
  return out;
}

inline bool sameTrajectory(const vegam::PlanResult& a, const vegam::PlanResult& b) {
  if (a.status() != b.status() || a.ok() != b.ok()) return false;
  if (!a.ok()) return true;
  const double T = a.trajectory->duration();
  if (b.trajectory->duration() != T) return false;
  for (const double f : {0.0, 0.3, 0.5, 0.9, 1.0}) {
    for (int order = 0; order < 3; ++order)
      if (a.trajectory->evalSingle(f * T, order) != b.trajectory->evalSingle(f * T, order))
        return false;
  }
  return true;
}

/// Outcome of a case in which the limits may exclude the states. `outside` is whether a state is
/// clearly outside of the limits itself.
inline CaseReport verifyRejectedState(const CaseSpec& spec, const vegam::PlanResult& res, double ms,
                                      bool outside) {
  using RC = vegam::ReturnCode;
  CaseReport r;
  r.family = spec.family;
  r.seed = spec.seed;
  r.algorithm = spec.algorithm;
  r.dof = spec.dof;
  r.n_waypoints = spec.n_waypoints;
  r.solve_ms = ms;
  r.status = vegam::toString(res.status());
  r.message = res.data.message.substr(0, 220);
  const RC status = res.status();
  const bool expected =
      outside ? status == RC::ERR_INVALID_INPUT
              : (status == RC::ERR_INVALID_INPUT || status == RC::ERR_FAIL_FORWARD_PASS ||
                 status == RC::ERR_FAIL_CONTROLLABLE || status == RC::ERR_FAIL_FEASIBLE ||
                 status == RC::ERR_FAIL_JERK_REFINEMENT || status == RC::ERR_LIMITS_NOT_SATISFIED);
  if (!expected) r.failed_checks.push_back("unexpected_status");
  if (res.data.message.empty()) r.failed_checks.push_back("empty_message");
  if (res.trajectory && status != RC::ERR_LIMITS_NOT_SATISFIED)
    r.failed_checks.push_back("rejected_with_trajectory");
  r.outcome = r.failed_checks.empty() ? Outcome::EXPECTED_REJECT : Outcome::ORACLE_FAIL;
  return r;
}

inline CaseReport genMovingPathStates(const Planner& planner, uint64_t seed, bool force,
                                      SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const bool torque = bern(rng, 0.1);
  const int dof = torque ? randint(rng, 2, 4) : randint(rng, 1, 8);
  const int n_wp = randint(rng, 2, 9);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.5, 1.5);
  static const char* kBCs[] = {"clamped", "natural", "not-a-knot"};
  const char* bc = kBCs[randint(rng, 0, 3)];
  const bool use_blend = bern(rng, 0.25);
  const double blend_tol = std::pow(10.0, uni(rng, -3.0, -0.8));
  const vegam::GeometricPathPtr path =
      use_blend ? vegam::PiecewisePolyPath::blendedWaypoints(wps, blend_tol)
                : vegam::PiecewisePolyPath::cubicSpline(
                      wps, {}, {vegam::BoundaryCond(bc), vegam::BoundaryCond(bc)});

  static const char* kAlgos[] = {"toppra", "toppra3", "auto"};
  const std::string algo = planner.algorithm(kAlgos[randint(rng, 0, 3)]);
  const bool jerk = algo != "toppra";
  const vegam::Vector vmax = randVec(rng, dof, 0.8, 3.5);
  const vegam::Vector amax = randVec(rng, dof, 2.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 10.0, 120.0);
  CaseSpec spec;
  spec.family = "moving_path_states";
  spec.seed = seed;
  spec.algorithm = algo;
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  spec.check_jerk = jerk;
  spec.expected_zero_end_accel = jerk;
  vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
  };
  if (jerk) lims.push_back(std::make_shared<vegam::constraint::JointJerk>(jmax));
  if (torque) {
    const PlanarArmDynamics& dyn = dof == 2 ? dyn2Dof() : dyn3Dof();
    spec.dynamics = &dyn;
    vegam::Vector gravity = vegam::Vector::Zero(dof);
    const vegam::Bound interval = path->pathInterval();
    for (const double s : vegam::Vector::LinSpaced(81, interval[0], interval[1]))
      gravity = gravity.cwiseMax(dyn.gravity(path->evalSingle(s, 0)).cwiseAbs());
    spec.tau_lim = (gravity * uni(rng, 1.6, 3.2)).cwiseMax(vegam::Vector::Constant(dof, 2.0));
    lims.push_back(std::make_shared<vegam::constraint::JointTorque>(
        [&dyn](const vegam::Vector& q, const vegam::Vector& qd, const vegam::Vector& qdd) {
          return dyn.invDyn(q, qd, qdd);
        },
        spec.tau_lim));
  }
  setSymBounds(spec, vmax, &amax, jerk ? &jmax : nullptr);
  const vegam::PlanOptions opts = makeOpts(algo);

  double ms = 0.0;
  vegam::PlanResult res = planTimed(path, lims, opts, ms);
  const double s0 = path->pathInterval()[0], s1 = path->pathInterval()[1];
  vegam::PathState start, end;
  const int mode = static_cast<int>(seed % 5);
  double reference = 0.0;  // duration of an earlier motion between the same states
  bool outside = false;
  std::string note;
  NativeTrace tr;
  CaseReport r;
  const auto replan = [&] {
    spec.s_start = start.position.value_or(s0);
    spec.s_end = end.position.value_or(s1);
    spec.start = spec.end = {};
    const auto moves = [](const vegam::PathState& s) {
      return s.velocity > 0 || s.acceleration != 0;
    };
    if (moves(start)) spec.start = jointStateOnPath(*path, spec.s_start, start, jerk);
    if (moves(end)) spec.end = jointStateOnPath(*path, spec.s_end, end, jerk);
    const auto t0 = std::chrono::steady_clock::now();
    res = vegam::plan(path, lims, start, end, opts);
    const auto t1 = std::chrono::steady_clock::now();
    ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  if (!res.ok()) {
    note = "rest to rest";
    r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
  } else if (mode == 4) {
    // Any states, also ones that the limits exclude
    r.subkind = note = "random states";
    const auto randomState = [&](double a, double b) {
      vegam::PathState state;
      if (bern(rng, 0.2)) return state;
      if (bern(rng, 0.6)) state.position = uni(rng, a, b);
      const double s = state.position.value_or(a < 0.5 * (s0 + s1) ? s0 : s1);
      const vegam::Vector qs = path->evalSingle(s, 1).cwiseAbs();
      const double fastest = (vmax.array() / qs.array().max(1e-6)).minCoeff();
      state.velocity = fastest * (bern(rng, 0.1) ? uni(rng, 1.0, 1.5) : uni(rng, 0.0, 1.0));
      if (bern(rng, 0.5)) state.acceleration = uni(rng, -1.0, 1.0) * fastest * fastest;
      const vegam::JointState q = jointStateOnPath(*path, s, state, true);
      outside = outside || (q.velocity.cwiseAbs().array() > 1.01 * vmax.array()).any() ||
                (jerk && (q.acceleration.cwiseAbs().array() > 1.01 * amax.array()).any());
      return state;
    };
    start = randomState(s0, s0 + 0.45 * (s1 - s0));
    end = randomState(s0 + 0.55 * (s1 - s0), s1);
    replan();
    if (res.ok()) {
      r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
      if (outside) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("accepted_state_outside_limits");
      }
    } else {
      r = verifyRejectedState(spec, res, ms, outside);
    }
    r.subkind = note;
  } else {
    // States of an earlier motion: a new motion between them has to exist, and be as fast
    const bool from = mode != 1, to = mode == 1 || mode == 2;
    const int rounds = mode == 3 ? randint(rng, 3, 9) : 1;
    note = mode == 3   ? "replans in a row"
           : mode == 0 ? "moving start"
           : mode == 1 ? "moving end"
                       : "moving start and end";
    double max_ratio = 0.0;
    for (int k = 0; k < rounds; ++k) {
      const vegam::Parameterizer& last = *res.trajectory;
      const double T = last.duration();
      const double t0 = from ? uni(rng, 0.02, mode == 3 ? 0.3 : 0.6) * T : 0.0;
      const double t1 = to ? uni(rng, 0.65, 0.98) * T : T;
      if (from) start = last.pathState(t0);
      if (to) end = last.pathState(t1);
      reference = t1 - t0;
      replan();
      r = verifyPlanResult(path, res, spec, ms, out_spec != nullptr, &tr);
      if (r.outcome != Outcome::PASS) break;
      const double ratio = r.duration_s / reference;
      max_ratio = std::max(max_ratio, ratio);
      r.duration_ref_ratio = max_ratio;
      if (ratio > 1.1) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("slower_than_earlier_motion");
        break;
      }
    }
    r.subkind = note;
  }
  if (r.outcome == Outcome::PASS && seed % 16 == 0 &&
      !sameTrajectory(vegam::plan(path, lims, opts), vegam::plan(path, lims, {}, {}, opts))) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("rest_states_change_result");
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, use_blend ? "blended" : "spline", wps,
                 use_blend ? "" : bc, use_blend, blend_tol, nullptr, 0, note, tr);
  }
  return r;
}

// ---------------------------------------------------------------------------
// 22. moving_joint_states
// ---------------------------------------------------------------------------
inline CaseReport genMovingJointStates(const Planner& /*planner*/, uint64_t seed, bool force,
                                       SpecimenData* out_spec) {
  std::mt19937_64 rng(seed);
  const int dof = randint(rng, 1, 8);
  const int n_wp = bern(rng, 0.1) ? randint(rng, 9, 40) : randint(rng, 2, 9);
  const vegam::Vectors wps = randWaypoints(rng, n_wp, dof, -1.2, 1.2);
  const vegam::Vector vmax = randVec(rng, dof, 0.5, 3.0);
  const vegam::Vector amax = randVec(rng, dof, 1.0, 12.0);
  const vegam::Vector jmax = randVec(rng, dof, 5.0, 120.0);
  const vegam::LinearConstraintPtrs lims{
      std::make_shared<vegam::constraint::JointVelocity>(vmax),
      std::make_shared<vegam::constraint::JointAcceleration>(amax),
      std::make_shared<vegam::constraint::JointJerk>(jmax)};
  const int mode = static_cast<int>(seed % 5);
  vegam::ZuegigOptions opts;
  const bool bounded = bern(rng, 0.2);
  if (bounded) {
    opts.lower_bound = opts.upper_bound = wps[0];
    for (const auto& q : wps) {
      opts.lower_bound = opts.lower_bound.cwiseMin(q);
      opts.upper_bound = opts.upper_bound.cwiseMax(q);
    }
    const double pad = uni(rng, 0.05, 0.5);
    opts.lower_bound.array() -= pad;
    opts.upper_bound.array() += pad;
  }
  CaseSpec spec;
  spec.family = "moving_joint_states";
  spec.seed = seed;
  spec.algorithm = "zuegig";
  spec.dof = dof;
  spec.n_waypoints = n_wp;
  spec.check_jerk = true;
  setSymBounds(spec, vmax, &amax, &jmax);

  double ms = 0.0;
  vegam::Vectors points = wps;  // all points that the trajectory has to pass
  vegam::PlanResult res;
  const auto planBetween = [&](const vegam::Vectors& between) {
    points = between;
    if (spec.start.position.size() > 0 || spec.end.position.size() > 0) {
      const auto same = [&](const vegam::Vector& q, const vegam::Vector& position) {
        if (q.size() != position.size()) return false;
        const double tol = std::min(opts.duplicate_tolerance, opts.max_path_deviation);
        return ((q - position).array().abs() <= (1e-9 * position.array().abs().max(1.0)).max(tol))
            .all();
      };
      if (spec.start.position.size() > 0) {
        const bool replace = !points.empty() && same(points.front(), spec.start.position);
        if (replace) points.front() = spec.start.position;
        if (!replace || (points.size() == 1 && spec.end.position.size() == 0))
          points.insert(points.begin(), spec.start.position);
      }
      if (spec.end.position.size() > 0) {
        const bool replace = !points.empty() && same(points.back(), spec.end.position);
        if (replace && (points.size() > 1 || spec.start.position.size() == 0))
          points.back() = spec.end.position;
        if (!replace || points.size() == 1) points.push_back(spec.end.position);
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    res = vegam::planWaypoints(between, lims, spec.start, spec.end, opts);
    const auto t1 = std::chrono::steady_clock::now();
    ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  planBetween(wps);
  NativeTrace tr;
  const auto verify = [&] {
    return verifyZuegigCase(points, res, spec, ms, opts, nullptr, /*check_stop_all=*/false,
                            out_spec != nullptr, &tr);
  };
  CaseReport r = verify();
  std::string note = "rest to rest";
  if (r.outcome == Outcome::PASS && mode == 4) {
    note = "random states";
    bool outside = false, inside = true;
    const auto randomState = [&](double direction) {
      vegam::JointState state;
      if (bern(rng, 0.2)) return state;
      if (bern(rng, 0.5)) {
        state.position = randVec(rng, dof, -1.2, 1.2);
        if (bounded)
          state.position =
              state.position.cwiseMax(opts.lower_bound).cwiseMin(opts.upper_bound).eval();
      }
      const double f = bern(rng, 0.1) ? 1.3 : 1.0;
      state.velocity = f * randVec(rng, dof, -1.0, 1.0).cwiseProduct(vmax);
      if (bern(rng, 0.6)) state.acceleration = f * randVec(rng, dof, -1.0, 1.0).cwiseProduct(amax);
      if (f == 1.0 && state.acceleration.size() > 0) {
        // Leave enough room to reduce the acceleration to zero
        for (int d = 0; d < dof; ++d) {
          const double a = state.acceleration[d];
          const double change = direction * a * std::abs(a) / (2.0 * jmax[d]);
          if (std::abs(state.velocity[d] + change) > vmax[d]) state.acceleration[d] = 0.0;
        }
      }
      bool vel_peak_outside = false;
      if (state.acceleration.size() > 0) {
        for (int d = 0; d < dof; ++d) {
          const double a = state.acceleration[d];
          const double change = direction * a * std::abs(a) / (2.0 * jmax[d]);
          if (std::abs(state.velocity[d] + change) > 1.01 * vmax[d]) {
            vel_peak_outside = true;
            break;
          }
        }
      }
      inside = inside && f == 1.0;
      outside = outside || vel_peak_outside ||
                (state.velocity.cwiseAbs().array() > 1.01 * vmax.array()).any() ||
                (state.acceleration.size() > 0 &&
                 (state.acceleration.cwiseAbs().array() > 1.01 * amax.array()).any());
      return state;
    };
    spec.start = randomState(1.0);
    spec.end = randomState(-1.0);
    planBetween(wps);
    // All states within the limits have a motion, unless the position bounds are in the way
    const bool may_fail = !inside || bounded;
    if (!res.ok() && (may_fail || res.status() == vegam::ReturnCode::ERR_INVALID_INPUT)) {
      r = verifyRejectedState(spec, res, ms, outside);
      if (!may_fail) {
        r.failed_checks.push_back("rejected_state_within_limits");
        r.outcome = Outcome::ORACLE_FAIL;
      }
    } else {
      // A state acceleration that is not given is zero
      for (vegam::JointState* state : {&spec.start, &spec.end})
        if (state->velocity.size() > 0 && state->acceleration.size() == 0)
          state->acceleration = vegam::Vector::Zero(dof);
      r = verify();
      if (outside && res.ok()) {
        r.outcome = Outcome::ORACLE_FAIL;
        r.failed_checks.push_back("accepted_state_outside_limits");
      }
    }
  } else if (r.outcome == Outcome::PASS) {
    const bool from = mode != 1, to = mode == 1 || mode == 2;
    const int rounds = mode == 3 ? randint(rng, 3, 9) : 1;
    note = mode == 3   ? "replans in a row"
           : mode == 0 ? "moving start"
           : mode == 1 ? "moving end"
                       : "moving start and end";
    double max_ratio = 0.0;
    for (int k = 0; k < rounds; ++k) {
      const vegam::Parameterizer& last = *res.trajectory;
      const double T = last.duration();
      const double t0 = from ? uni(rng, 0.02, mode == 3 ? 0.3 : 0.6) * T : 0.0;
      const double t1 = to ? uni(rng, 0.65, 0.98) * T : T;
      const vegam::Vector times = last.waypointTimes();
      vegam::Vectors between;
      for (Eigen::Index i = 0; i < times.size(); ++i)
        if ((!from || times[i] > t0 + 1e-6) && (!to || times[i] < t1 - 1e-6))
          between.push_back(points[static_cast<std::size_t>(i)]);
      const vegam::JointState start = last.jointState(t0), end = last.jointState(t1);
      spec.start = from ? start : vegam::JointState{};
      spec.end = to ? end : vegam::JointState{};
      planBetween(between);
      r = verify();
      // The solver does not always find the way back from a state close to a position bound
      if (bounded && res.status() == vegam::ReturnCode::ERR_FAIL_FEASIBLE)
        r = verifyRejectedState(spec, res, ms, /*outside=*/false);
      if (r.outcome != Outcome::PASS) break;
      max_ratio = std::max(max_ratio, r.duration_s / (t1 - t0));
      r.duration_ref_ratio = max_ratio;
    }
  }
  r.subkind = note;
  if (r.outcome == Outcome::PASS && seed % 16 == 0 &&
      !sameTrajectory(vegam::planWaypoints(wps, lims, opts),
                      vegam::planWaypoints(wps, lims, {}, {}, opts))) {
    r.outcome = Outcome::ORACLE_FAIL;
    r.failed_checks.push_back("rest_states_change_result");
  }
  if (out_spec && shouldCapture(r, force)) {
    fillSpecimen(*out_spec, spec, r, false, true, "zuegig", points, "", false, 0.0, nullptr, 0,
                 note, tr);
  }
  return r;
}

inline const std::vector<FamilyDef>& allFamilies() {
  static const std::vector<FamilyDef> kFams = {
      {0, "hairpin_reversals", "Hairpin reversals",
       "Exact 180° foldbacks, near-180° hairpins, and return-to-start loops across blended and "
       "spline paths.",
       true, 70000, genHairpinReversals, Runs::All},
      {1, "micro_motions", "Micro motions",
       "Tiny 1e-8 to 1e-4 rad displacements and mixed-magnitude gripper moves that trigger LP NaNs "
       "or clamping.",
       true, 75000, genMicroMotions, Runs::All},
      {2, "stationary_and_duplicates", "Stationary & duplicates",
       "Pure stationary paths, GCS flat terminal runs, and repeated/near-duplicate waypoints (raw "
       "and deduplicated).",
       true, 75000, genStationaryAndDuplicates, Runs::All},
      {3, "singularity_jumps", "Singularity IK jumps",
       "Sub-millimeter steps interrupted by sudden 0.6–2.2 rad wrist flips and jagged RRT-Connect "
       "zig-zags.",
       true, 30000, genSingularityJumps, Runs::All},
      {4, "dense_smooth_knots", "Dense smooth knots",
       "60–320 knot C2 splines including 1-DOF ±2π sweeps, dense N=400–1000 grids, and explicit "
       "gridpoints.",
       true, 20000, genDenseSmoothKnots, Runs::All},
      {5, "limit_overshoot_enforcement", "Limit overshoot",
       "2–10 DOF sharp splines and C1 Hermite paths with symmetric and asymmetric bounds on coarse "
       "grids.",
       true, 85000, genLimitOvershoot, Runs::All},
      {6, "scaling_and_stiff_ratios", "Scaling & stiff ratios",
       "Critical a²/j==v boundary, extreme jerk >1e5, tiny limit scales, and path length scaling "
       "invariance.",
       true, 75000, genScalingAndStiff, Runs::All},
      {7, "boundary_acceleration_vibration", "Boundary acceleration",
       "Short triangular profiles and manual/clamped/natural BCs checking zero start/end velocity "
       "and acceleration.",
       true, 75000, genBoundaryAccel, Runs::All},
      {8, "franka_1khz_cycle_quantize", "FR3 1 kHz quantization",
       "7-DOF Franka FR3 limits quantized to 1 ms and 4 ms ticks with finite-difference "
       "realizability checks.",
       true, 70000, genFranka1kHz, Runs::All},
      {9, "path_varying_limits", "Path-varying limits",
       "Piecewise-linear, step-like, and narrow (0.1%–5%) scale(s) profiles across velocity, "
       "accel, and jerk.",
       true, 70000, genPathVarying, Runs::All},
      {10, "cartesian_tool_and_redundant", "Cartesian tool & 7-DOF",
       "Analytical 6-DOF UR5-like and 7-DOF FR3-like tool velocity/accel/jerk norms and per-axis "
       "limits plus adherence.",
       false, 25000, genCartesianTool, Runs::PathOnly},
      {11, "dynamic_torque_and_rate", "Torque & torque rate",
       "Analytical 2-DOF and 3-DOF rigid-body inverse dynamics with JointTorque and "
       "JointTorqueRate limits.",
       false, 30000, genDynamicTorque, Runs::PathOnly},
      {12, "target_duration_sd", "Target duration (SD)",
       "Feasible stretched durations (1.15–3.8× T_min) and infeasible short targets expecting "
       "ERR_TARGET_DURATION.",
       true, 75000, genTargetDuration, Runs::All},
      {13, "bimanual_and_action_chunks", "Bimanual & action chunks",
       "14-DOF bimanual moves with step-like gripper channels and noisy 18–36 step policy chunks.",
       true, 5000, genBimanual, Runs::All},
      {14, "position_bounded_blending", "Position-bounded blending",
       "Waypoints placed on or near joint bounds using BlendedPath (including 300–2000 wp paths) "
       "and smooth_path.",
       false, 30000, genPositionBounded, Runs::All},
      {15, "monotonicity_and_invariance", "Metamorphic invariance",
       "Halving limits must not shorten duration; s-reparameterization invariance; ConstAccel vs "
       "QuinticSpline.",
       true, 60000, genMonotonicity, Runs::All},
      {16, "adversarial_invalid_inputs", "Adversarial invalid inputs",
       "Negative/crossed/NaN/Inf limits, zero moving-joint limits, C0 paths, bad grids, and "
       "negative durations.",
       false, 60000, genAdversarialInvalid, Runs::Specified},
      {17, "toppra_vs_toppra3_parity", "TOPPRA vs TOPPRA3",
       "Paired 2nd-order vs 3rd-order solves checking duration ordering, jerk enforcement, and "
       "runtime overhead.",
       true, 60000, genParity, Runs::Specified},
      {18, "zuegig", "Zuegig",
       "Exact waypoint interpolation, dense shapes, metamorphic resampling, and TOPPRA3 "
       "differential checks via zuegig.",
       false, 25000, genZuegig, Runs::ZuegigOnly},
      {19, "cartesian_6dof_flips", "6-DOF Cartesian & flips",
       "6-DOF IK Cartesian paths with wrist/shoulder/elbow singularities, IK branch flips, tool "
       "limits, and zuegig vs TOPPRA3 checks.",
       false, 30000, genCartesian6DofFlips, Runs::Specified},
      {20, "moving_path_states", "Moving path states",
       "plan() between moving states on the path: from earlier motions, which have to be as fast, "
       "and random ones.",
       false, 60000, genMovingPathStates, Runs::PathOnly},
      {21, "moving_joint_states", "Moving joint states",
       "planWaypoints() between moving joint states of earlier motions and random ones.", false,
       60000, genMovingJointStates, Runs::ZuegigOnly},
  };
  return kFams;
}

}  // namespace vegam_fuzz

#endif
