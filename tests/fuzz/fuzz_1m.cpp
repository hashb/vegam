#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "families.hpp"

#if !defined(_WIN32)
#include <sys/utsname.h>
#endif

#ifndef VEGAM_VERSION
#define VEGAM_VERSION "0.0.10"
#endif

namespace fs = std::filesystem;
using namespace vegam_fuzz;

namespace {

std::string detectPlatform() {
#if defined(_WIN32)
#if defined(_M_ARM64) || defined(__aarch64__)
  return "Windows arm64";
#elif defined(_M_X64) || defined(__x86_64__)
  return "Windows x86_64";
#else
  return "Windows";
#endif
#else
  struct utsname u {};
  if (uname(&u) == 0) {
    std::string sys = u.sysname;
    if (sys == "Darwin") sys = "macOS";
    return sys + " " + u.machine;
  }
#if defined(__APPLE__)
  std::string sys = "macOS";
#elif defined(__linux__)
  std::string sys = "Linux";
#else
  std::string sys = "POSIX";
#endif
#if defined(__aarch64__) || defined(__arm64__)
  return sys + " arm64";
#elif defined(__x86_64__)
  return sys + " x86_64";
#else
  return sys;
#endif
#endif
}

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

void writeNum(std::ostream& os, double v, int prec = 6) {
  if (!std::isfinite(v))
    os << "null";
  else {
    std::ostringstream ss;
    ss << std::setprecision(prec) << v;
    os << ss.str();
  }
}

void writeStrArr(std::ostream& os, const std::vector<std::string>& arr) {
  os << '[';
  for (std::size_t i = 0; i < arr.size(); ++i) {
    if (i) os << ',';
    os << '"' << jsonEscape(arr[i]) << '"';
  }
  os << ']';
}

void writeDoubleArr(std::ostream& os, const std::vector<double>& arr, int prec) {
  os << '[';
  for (std::size_t i = 0; i < arr.size(); ++i) {
    if (i) os << ',';
    writeNum(os, arr[i], prec);
  }
  os << ']';
}

void writeMatrixArr(std::ostream& os, const std::vector<std::vector<double>>& mat, int prec) {
  os << '[';
  for (std::size_t i = 0; i < mat.size(); ++i) {
    if (i) os << ',';
    writeDoubleArr(os, mat[i], prec);
  }
  os << ']';
}

void writeHistJson(std::ostream& os, const LinearHistogram& h) {
  os << "{\"edges\":[";
  for (std::size_t i = 0; i <= h.counts.size(); ++i) {
    if (i) os << ',';
    const double e = h.lo + (h.hi - h.lo) * (static_cast<double>(i) / h.counts.size());
    writeNum(os, e, 6);
  }
  os << "],\"counts\":[";
  for (std::size_t i = 0; i < h.counts.size(); ++i) {
    if (i) os << ',';
    os << h.counts[i];
  }
  os << "],\"underflow\":" << h.underflow << ",\"overflow\":" << h.overflow
     << ",\"total\":" << h.total << '}';
}

void writeLogHistJson(std::ostream& os, const LogHistogram& h) {
  os << "{\"edges\":[";
  for (std::size_t i = 0; i <= h.counts.size(); ++i) {
    if (i) os << ',';
    const double lv = h.log_lo + (h.log_hi - h.log_lo) * (static_cast<double>(i) / h.counts.size());
    writeNum(os, std::exp(lv), 6);
  }
  os << "],\"counts\":[";
  for (std::size_t i = 0; i < h.counts.size(); ++i) {
    if (i) os << ',';
    os << h.counts[i];
  }
  os << "],\"underflow\":" << h.underflow << ",\"overflow\":" << h.overflow
     << ",\"total\":" << h.total << '}';
}

void writeSpecimenJson(std::ostream& os, const SpecimenData& s) {
  const int wp_prec = s.full_precision ? 17 : 10;
  const int param_prec = s.full_precision ? 17 : 12;
  os << "{\"id\":\"" << jsonEscape(s.id) << "\"" << ",\"family\":\"" << jsonEscape(s.family) << "\""
     << ",\"seed\":" << s.seed;
  if (!s.subkind.empty()) os << ",\"subkind\":\"" << jsonEscape(s.subkind) << "\"";
  os << ",\"outcome\":\"" << outcomeName(s.outcome) << "\"" << ",\"status\":\""
     << jsonEscape(s.status) << "\"" << ",\"message\":\"" << jsonEscape(s.message) << "\""
     << ",\"failed_checks\":";
  writeStrArr(os, s.failed_checks);
  os << ",\"algorithm\":\"" << jsonEscape(s.algorithm) << "\"" << ",\"dof\":" << s.dof
     << ",\"n_waypoints\":" << s.n_waypoints
     << ",\"wasm_replayable\":" << (s.wasm_replayable ? "true" : "false")
     << ",\"outlier\":" << (s.outlier ? "true" : "false") << ",\"path_type\":\""
     << jsonEscape(s.path_type) << "\"" << ",\"waypoints\":";
  writeMatrixArr(os, s.waypoints, wp_prec);
  if (!s.bc_type.empty()) os << ",\"bc_type\":\"" << jsonEscape(s.bc_type) << "\"";
  if (s.bc_order > 0) {
    os << ",\"bc_order\":" << s.bc_order << ",\"bc_start\":";
    writeDoubleArr(os, s.bc_start, wp_prec);
    os << ",\"bc_end\":";
    writeDoubleArr(os, s.bc_end, wp_prec);
  }
  if (s.has_blend_tol) {
    os << ",\"blend_tolerance\":";
    writeNum(os, s.blend_tolerance, wp_prec);
  }
  if (!s.path_positions.empty()) {
    os << ",\"path_positions\":";
    writeDoubleArr(os, s.path_positions, wp_prec);
  }
  if (!s.hermite_derivatives.empty()) {
    os << ",\"hermite_derivatives\":";
    writeMatrixArr(os, s.hermite_derivatives, wp_prec);
  }
  if (s.has_smooth_tol) {
    os << ",\"smooth_tolerance\":";
    writeNum(os, s.smooth_tolerance, param_prec);
  }
  if (!s.lower_bound.empty()) {
    os << ",\"lower_bound\":";
    writeDoubleArr(os, s.lower_bound, param_prec);
  }
  if (!s.upper_bound.empty()) {
    os << ",\"upper_bound\":";
    writeDoubleArr(os, s.upper_bound, param_prec);
  }
  if (s.scale.active()) {
    os << ",\"scale\":{\"s\":";
    writeDoubleArr(os, s.scale.s, param_prec);
    os << ",\"v\":";
    writeDoubleArr(os, s.scale.v, param_prec);
    os << '}';
  }
  if (!s.tool_chain.empty()) {
    os << ",\"tool_chain\":\"" << jsonEscape(s.tool_chain) << "\"" << ",\"tool_mode\":\""
       << jsonEscape(s.tool_mode) << "\"";
    if (!s.tool_v_lim.empty()) {
      os << ",\"tool_v_lim\":";
      writeDoubleArr(os, s.tool_v_lim, param_prec);
    }
    if (!s.tool_a_lim.empty()) {
      os << ",\"tool_a_lim\":";
      writeDoubleArr(os, s.tool_a_lim, param_prec);
    }
    if (!s.tool_j_lim.empty()) {
      os << ",\"tool_j_lim\":";
      writeDoubleArr(os, s.tool_j_lim, param_prec);
    }
    if (s.tool_scale.active()) {
      os << ",\"tool_scale\":{\"s\":";
      writeDoubleArr(os, s.tool_scale.s, param_prec);
      os << ",\"v\":";
      writeDoubleArr(os, s.tool_scale.v, param_prec);
      os << '}';
    }
  }
  if (s.dynamics_dof > 0) {
    os << ",\"dynamics_dof\":" << s.dynamics_dof;
    if (!s.tau_lim.empty()) {
      os << ",\"tau_lim\":";
      writeDoubleArr(os, s.tau_lim, param_prec);
    }
    if (!s.tau_dot_lim.empty()) {
      os << ",\"tau_dot_lim\":";
      writeDoubleArr(os, s.tau_dot_lim, param_prec);
    }
  }
  if (!s.gridpoints.empty()) {
    os << ",\"gridpoints\":";
    writeDoubleArr(os, s.gridpoints, wp_prec);
  }
  os << ",\"options\":{\"algorithm\":\"" << jsonEscape(s.algorithm) << "\""
     << ",\"intervals\":" << s.intervals << ",\"duration\":";
  writeNum(os, s.target_duration, param_prec);
  os << ",\"cycle_time\":";
  writeNum(os, s.cycle_time, param_prec);
  if (!s.output_type.empty()) os << ",\"output\":\"" << jsonEscape(s.output_type) << "\"";
  os << ",\"enforcement\":true,\"strict\":" << (useStrictOptions() ? "true" : "false") << '}';
  if (s.has_sym_v) {
    os << ",\"vmax\":";
    writeDoubleArr(os, s.vmax, param_prec);
  } else if (s.has_asym_v) {
    os << ",\"vmax_asym\":[";
    for (std::size_t i = 0; i < s.vmax_asym.size(); ++i) {
      if (i) os << ',';
      os << '[';
      writeNum(os, s.vmax_asym[i][0], param_prec);
      os << ',';
      writeNum(os, s.vmax_asym[i][1], param_prec);
      os << ']';
    }
    os << ']';
  }
  if (s.has_sym_a) {
    os << ",\"amax\":";
    writeDoubleArr(os, s.amax, param_prec);
  } else if (s.has_asym_a) {
    os << ",\"amax_asym\":[";
    for (std::size_t i = 0; i < s.amax_asym.size(); ++i) {
      if (i) os << ',';
      os << '[';
      writeNum(os, s.amax_asym[i][0], param_prec);
      os << ',';
      writeNum(os, s.amax_asym[i][1], param_prec);
      os << ']';
    }
    os << ']';
  }
  if (s.has_sym_j) {
    os << ",\"jmax\":";
    writeDoubleArr(os, s.jmax, param_prec);
  } else if (s.has_asym_j) {
    os << ",\"jmax_asym\":[";
    for (std::size_t i = 0; i < s.jmax_asym.size(); ++i) {
      if (i) os << ',';
      os << '[';
      writeNum(os, s.jmax_asym[i][0], param_prec);
      os << ',';
      writeNum(os, s.jmax_asym[i][1], param_prec);
      os << ']';
    }
    os << ']';
  }
  if (!s.note.empty()) os << ",\"note\":\"" << jsonEscape(s.note) << "\"";
  os << ",\"native\":{\"solve_ms\":";
  writeNum(os, s.report.solve_ms, 5);
  os << ",\"duration_s\":";
  writeNum(os, s.report.duration_s, 9);
  os << ",\"n_gridpoints\":" << s.report.n_gridpoints;
  os << ",\"v_ratio\":";
  writeNum(os, s.report.v_ratio, 6);
  os << ",\"a_ratio\":";
  writeNum(os, s.report.a_ratio, 6);
  os << ",\"j_ratio\":";
  writeNum(os, s.report.j_ratio, 6);
  os << ",\"fd_a_ratio\":";
  writeNum(os, s.report.fd_a_ratio, 6);
  os << ",\"aux_ratio\":";
  writeNum(os, s.report.aux_ratio, 6);
  os << ",\"end_accel_ratio\":";
  writeNum(os, s.report.end_accel_ratio, 5);
  os << ",\"arc_ratio\":";
  writeNum(os, s.report.arc_ratio, 6);
  os << ",\"tv_speed_ratio\":";
  writeNum(os, s.report.tv_speed_ratio, 6);
  os << ",\"max_path_dev\":";
  writeNum(os, s.report.max_path_dev, 6);
  os << ",\"duration_ref_ratio\":";
  writeNum(os, s.report.duration_ref_ratio, 6);
  os << ",\"rev_segs\":" << s.report.rev_segs;
  os << ",\"time_scaling\":";
  writeNum(os, s.report.time_scaling, 6);
  os << ",\"stationary\":" << (s.report.stationary ? "true" : "false") << '}';
  if (s.trace.present) {
    os << ",\"native_trace\":{\"joint\":" << s.trace.joint << ",\"t\":";
    writeDoubleArr(os, s.trace.t, 6);
    os << ",\"q\":";
    writeDoubleArr(os, s.trace.q, 6);
    os << ",\"qd\":";
    writeDoubleArr(os, s.trace.qd, 6);
    os << ",\"qdd\":";
    writeDoubleArr(os, s.trace.qdd, 6);
    os << ",\"qddd\":";
    writeDoubleArr(os, s.trace.qddd, 6);
    os << '}';
  }
  os << '}';
}

struct ScatterPt {
  std::string family;
  uint64_t seed = 0;
  int dof = 0;
  int n_waypoints = 0;
  double solve_ms = 0;
  double duration_s = std::numeric_limits<double>::quiet_NaN();
  double v_ratio = std::numeric_limits<double>::quiet_NaN();
  double a_ratio = std::numeric_limits<double>::quiet_NaN();
  double j_ratio = std::numeric_limits<double>::quiet_NaN();
  Outcome outcome = Outcome::PASS;
  std::string status;
  std::string specimen_id;
};

struct FamilyStats {
  uint64_t cases = 0;
  uint64_t passed = 0, expected_reject = 0, solver_fail = 0, oracle_fail = 0, exception = 0;
  uint64_t slow_count = 0;
  uint64_t rev_seg_cases = 0;
  double worst_v = 0, worst_a = 0, worst_j = 0, worst_aux = 0, max_ms = 0;
  double worst_arc_ratio = 0, worst_tv_speed = 0, worst_ref_ratio = 0;
  double worst_time_scaling = 0;
  uint64_t worst_slow_seed = 0;
  LogHistogram ms_hist{1e-3, 1e5, 256};
  std::unordered_map<std::string, uint64_t> failure_reasons;

  void add(const CaseReport& r) {
    ++cases;
    if (r.outcome == Outcome::PASS)
      ++passed;
    else if (r.outcome == Outcome::EXPECTED_REJECT)
      ++expected_reject;
    else if (r.outcome == Outcome::SOLVER_FAIL)
      ++solver_fail;
    else if (r.outcome == Outcome::ORACLE_FAIL)
      ++oracle_fail;
    else
      ++exception;

    if (std::isfinite(r.v_ratio) && r.v_ratio > worst_v) worst_v = r.v_ratio;
    if (std::isfinite(r.a_ratio) && r.a_ratio > worst_a) worst_a = r.a_ratio;
    if (std::isfinite(r.j_ratio) && r.j_ratio > worst_j) worst_j = r.j_ratio;
    if (std::isfinite(r.aux_ratio) && r.aux_ratio > worst_aux) worst_aux = r.aux_ratio;
    if (std::isfinite(r.arc_ratio) && r.arc_ratio > worst_arc_ratio) worst_arc_ratio = r.arc_ratio;
    if (std::isfinite(r.tv_speed_ratio) && r.tv_speed_ratio > worst_tv_speed)
      worst_tv_speed = r.tv_speed_ratio;
    if (std::isfinite(r.duration_ref_ratio) && r.duration_ref_ratio > worst_ref_ratio)
      worst_ref_ratio = r.duration_ref_ratio;
    if (r.rev_segs > 0) ++rev_seg_cases;
    if (r.slow_trajectory) {
      ++slow_count;
      if (std::isfinite(r.time_scaling) && r.time_scaling > worst_time_scaling) {
        worst_time_scaling = r.time_scaling;
        worst_slow_seed = r.seed;
      }
    }
    if (std::isfinite(r.solve_ms)) {
      if (r.solve_ms > max_ms) max_ms = r.solve_ms;
      if (r.solve_ms > 0.0) ms_hist.add(r.solve_ms);
    }
    if (r.outcome == Outcome::SOLVER_FAIL || r.outcome == Outcome::ORACLE_FAIL ||
        r.outcome == Outcome::EXCEPTION) {
      std::string tag = std::string(outcomeName(r.outcome)) + ":";
      if (!r.failed_checks.empty()) {
        for (std::size_t i = 0; i < r.failed_checks.size(); ++i) {
          if (i) tag += ",";
          tag += r.failed_checks[i];
        }
      } else {
        tag += r.status;
      }
      ++failure_reasons[tag];
    }
  }

  void merge(const FamilyStats& o) {
    cases += o.cases;
    passed += o.passed;
    expected_reject += o.expected_reject;
    solver_fail += o.solver_fail;
    oracle_fail += o.oracle_fail;
    exception += o.exception;
    slow_count += o.slow_count;
    rev_seg_cases += o.rev_seg_cases;
    worst_v = std::max(worst_v, o.worst_v);
    worst_a = std::max(worst_a, o.worst_a);
    worst_j = std::max(worst_j, o.worst_j);
    worst_aux = std::max(worst_aux, o.worst_aux);
    worst_arc_ratio = std::max(worst_arc_ratio, o.worst_arc_ratio);
    worst_tv_speed = std::max(worst_tv_speed, o.worst_tv_speed);
    worst_ref_ratio = std::max(worst_ref_ratio, o.worst_ref_ratio);
    if (o.worst_time_scaling > worst_time_scaling) {
      worst_time_scaling = o.worst_time_scaling;
      worst_slow_seed = o.worst_slow_seed;
    }
    max_ms = std::max(max_ms, o.max_ms);
    ms_hist.merge(o.ms_hist);
    for (const auto& kv : o.failure_reasons) failure_reasons[kv.first] += kv.second;
  }
};

struct WorkerAccum {
  std::vector<FamilyStats> fams;
  std::unordered_map<std::string, uint64_t> status_counts;
  std::unordered_map<std::string, uint64_t> subkind_counts;
  LinearHistogram v_zoom{0.95, 1.02, 28}, v_full{0.0, 1.2, 24};
  LinearHistogram a_zoom{0.95, 1.02, 28}, a_full{0.0, 1.2, 24};
  LinearHistogram j_zoom{0.95, 1.02, 28}, j_full{0.0, 1.2, 24};
  LogHistogram ms_plot{0.02, 500.0, 25};
  LogHistogram ms_all{1e-3, 1e5, 256};
  double worst_v = 0, worst_a = 0, worst_j = 0, worst_fda = 0, max_ms = 0;
  std::vector<std::vector<SpecimenData>> fail_specs;
  std::vector<std::vector<SpecimenData>> outlier_specs;
  std::vector<std::vector<SpecimenData>> rep_specs;
  std::vector<CaseReport> all_failures;
  std::vector<ScatterPt> scatter_pass;

  explicit WorkerAccum(std::size_t nf)
      : fams(nf), fail_specs(nf), outlier_specs(nf), rep_specs(nf) {}
};

struct TaskItem {
  int fam_slot;
  uint64_t seed;
  bool force_spec;
};

std::string utcNow() {
  std::time_t now = std::time(nullptr);
  std::tm g{};
  gmtime_r(&now, &g);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &g);
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t total_cases = 1000000;
  uint64_t base_seed = 20261221ULL;
  int num_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (num_threads <= 0) num_threads = 4;
  std::string out_dir = "build/fuzz/extended-1m";
  std::string fam_filter;
  std::string single_case;
  std::string planner_name = "mixed";

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--total" && i + 1 < argc)
      total_cases = std::stoull(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc)
      base_seed = std::stoull(argv[++i]);
    else if (arg == "--threads" && i + 1 < argc)
      num_threads = std::max(1, std::stoi(argv[++i]));
    else if (arg == "--output-dir" && i + 1 < argc)
      out_dir = argv[++i];
    else if (arg == "--families" && i + 1 < argc)
      fam_filter = argv[++i];
    else if (arg == "--planner" && i + 1 < argc)
      planner_name = argv[++i];
    else if (arg == "--case" && i + 1 < argc)
      single_case = argv[++i];
    else if (arg == "--strict")
      useStrictOptions() = true;
    else if (arg == "--fast")
      useStrictOptions() = false;
    else if (arg == "--skip-narrow-drops")
      skipNarrowDrops() = true;
    else if (arg == "--help") {
      std::cout << "Usage: vegam_fuzz_1m [--total N] [--seed S] [--threads T] [--output-dir DIR] "
                   "[--families csv] [--planner mixed|toppra3|zuegig] "
                   "[--case family:seed] [--strict|--fast] [--skip-narrow-drops]\n"
                   "--planner: 'mixed' runs all families, with TOPPRA or TOPPRA3 at random where "
                   "both fit;\n           'toppra3' and 'zuegig' run the families that fit them "
                   "with this solver only.\n";
      return 0;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 2;
    }
  }

  std::unique_ptr<const Planner> planner;
  if (planner_name == "mixed" || planner_name == "toppra3") {
    planner = std::make_unique<PathPlanner>(planner_name == "toppra3");
  } else if (planner_name == "zuegig") {
    planner = std::make_unique<WaypointPlanner>();
  } else {
    std::cerr << "Unknown planner: " << planner_name << "\n";
    return 2;
  }

  std::vector<FamilyDef> all_fams;
  for (const auto& f : allFamilies()) {
    if (f.runs == Runs::All || planner_name == "mixed" ||
        (f.runs == Runs::PathOnly && planner->followsPath()) ||
        (f.runs == Runs::ZuegigOnly && planner_name == "zuegig"))
      all_fams.push_back(f);
  }
  if (!single_case.empty()) {
    const std::size_t sep = single_case.rfind(':');
    if (sep == std::string::npos || sep == 0 || sep + 1 >= single_case.size()) {
      std::cerr << "{\"error\":\"Invalid --case format; expected family:seed\"}\n";
      return 2;
    }
    const std::string fam_id = single_case.substr(0, sep);
    const std::string seed_str = single_case.substr(sep + 1);
    uint64_t seed = 0;
    try {
      std::size_t pos = 0;
      seed = std::stoull(seed_str, &pos);
      if (pos != seed_str.size()) {
        std::cerr << "{\"error\":\"Invalid seed in --case\"}\n";
        return 2;
      }
    } catch (const std::exception&) {
      std::cerr << "{\"error\":\"Invalid seed in --case\"}\n";
      return 2;
    }
    const FamilyDef* fam = nullptr;
    for (const auto& f : all_fams) {
      if (f.id == fam_id) {
        fam = &f;
        break;
      }
    }
    if (!fam) {
      std::cerr << "{\"error\":\"Unknown family for this planner: " << jsonEscape(fam_id)
                << "\"}\n";
      return 2;
    }
    SpecimenData sp;
    CaseReport r;
    bool caught = false;
    try {
      r = fam->fn(*planner, seed, true, &sp);
    } catch (const std::exception& exc) {
      caught = true;
      r.family = fam_id;
      r.seed = seed;
      r.outcome = Outcome::EXCEPTION;
      r.status = "std::exception";
      r.message = std::string(exc.what()).substr(0, 220);
      r.failed_checks = {"cpp_exception"};
    } catch (...) {
      caught = true;
      r.family = fam_id;
      r.seed = seed;
      r.outcome = Outcome::EXCEPTION;
      r.status = "unknown_exception";
      r.message = "Non-std exception thrown";
      r.failed_checks = {"cpp_exception"};
    }
    if (!sp.present || caught) {
      sp.present = true;
      sp.id = fam_id + ":" + std::to_string(seed);
      sp.family = fam_id;
      sp.seed = seed;
      sp.outcome = r.outcome;
      sp.status = r.status;
      sp.message = r.message;
      sp.failed_checks = r.failed_checks;
      sp.algorithm = r.algorithm.empty() ? "auto" : r.algorithm;
      sp.dof = r.dof;
      sp.n_waypoints = r.n_waypoints;
      sp.wasm_replayable = false;
      sp.path_type = "invalid";
      sp.report = r;
    }
    writeSpecimenJson(std::cout, sp);
    std::cout << '\n';
    return 0;
  }
  std::vector<const FamilyDef*> selected;
  if (!fam_filter.empty()) {
    std::stringstream ss(fam_filter);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      bool found = false;
      for (const auto& f : all_fams) {
        if (tok == f.id) {
          selected.push_back(&f);
          found = true;
          break;
        }
      }
      if (!found && !tok.empty()) {
        std::cerr << "Unknown family for this planner: " << tok << "\n";
        return 2;
      }
    }
  } else {
    for (const auto& f : all_fams) selected.push_back(&f);
  }
  if (selected.empty()) return 2;

  // Allocate exact case counts per family summing strictly to total_cases
  uint64_t weight_sum = 0;
  for (const auto* f : selected) weight_sum += static_cast<uint64_t>(f->default_weight_1m);
  std::vector<uint64_t> counts(selected.size(), 0);
  uint64_t assigned = 0;
  for (std::size_t i = 0; i < selected.size(); ++i) {
    counts[i] = (total_cases * static_cast<uint64_t>(selected[i]->default_weight_1m)) / weight_sum;
    if (counts[i] == 0 && total_cases >= selected.size()) counts[i] = 1;
    assigned += counts[i];
  }
  // Distribute rounding remainder cleanly
  std::size_t ri = 0;
  while (assigned < total_cases) {
    ++counts[ri % selected.size()];
    ++assigned;
    ++ri;
  }
  while (assigned > total_cases) {
    auto it = std::max_element(counts.begin(), counts.end());
    --(*it);
    --assigned;
  }

  std::vector<TaskItem> tasks;
  tasks.reserve(total_cases);
  for (std::size_t fi = 0; fi < selected.size(); ++fi) {
    const uint64_t fseed = base_seed + static_cast<uint64_t>(selected[fi]->idx) * 10000000ULL;
    for (uint64_t k = 0; k < counts[fi]; ++k) {
      tasks.push_back({static_cast<int>(fi), fseed + k, k < 3});
    }
  }
  // Interleave tasks deterministically across families so progress ETAs are rock-steady
  {
    std::mt19937_64 shuf_rng(base_seed + 42ULL);
    for (std::size_t i = tasks.size(); i > 1; --i) {
      const std::size_t j = static_cast<std::size_t>(randint(shuf_rng, 0, static_cast<int>(i)));
      std::swap(tasks[i - 1], tasks[j]);
    }
  }

  fs::create_directories(out_dir);
  std::cout << "Running " << tasks.size() << " fuzz cases across " << selected.size()
            << " families (" << num_threads << " threads, C++17 native)...\n"
            << std::flush;

  const auto t_start = std::chrono::steady_clock::now();
  std::atomic<std::size_t> next_idx{0};
  std::atomic<uint64_t> done_count{0};
  std::atomic<uint64_t> fail_count{0};
  std::mutex log_mtx;
  uint64_t next_log =
      (tasks.size() >= 100000) ? 25000 : std::max<uint64_t>(1000, tasks.size() / 10);
  const uint64_t log_step = next_log;

  std::vector<WorkerAccum> accums;
  accums.reserve(num_threads);
  for (int t = 0; t < num_threads; ++t) accums.emplace_back(selected.size());

  const std::size_t chunk_size = 64;
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int tid = 0; tid < num_threads; ++tid) {
    threads.emplace_back([&, tid]() {
      auto& acc = accums[tid];
      const uint64_t sample_mod = std::max<uint64_t>(1, tasks.size() / 900);
      while (true) {
        const std::size_t begin = next_idx.fetch_add(chunk_size, std::memory_order_relaxed);
        if (begin >= tasks.size()) break;
        const std::size_t end = std::min(begin + chunk_size, tasks.size());
        uint64_t local_fails = 0;
        for (std::size_t i = begin; i < end; ++i) {
          const TaskItem& tk = tasks[i];
          const FamilyDef& fam = *selected[tk.fam_slot];
          SpecimenData sp;
          const bool want_sp = tk.force_spec || acc.fail_specs[tk.fam_slot].size() < 4 ||
                               acc.outlier_specs[tk.fam_slot].size() < 2;
          CaseReport r;
          try {
            r = fam.fn(*planner, tk.seed, tk.force_spec, want_sp ? &sp : nullptr);
          } catch (const std::exception& exc) {
            r.family = fam.id;
            r.seed = tk.seed;
            r.outcome = Outcome::EXCEPTION;
            r.status = "std::exception";
            r.message = std::string(exc.what()).substr(0, 220);
            r.failed_checks = {"cpp_exception"};
          } catch (...) {
            r.family = fam.id;
            r.seed = tk.seed;
            r.outcome = Outcome::EXCEPTION;
            r.status = "unknown_exception";
            r.message = "Non-std exception thrown";
            r.failed_checks = {"cpp_exception"};
          }

          acc.fams[tk.fam_slot].add(r);
          ++acc.status_counts[r.status];
          if (!r.subkind.empty()) ++acc.subkind_counts[r.subkind];
          if (std::isfinite(r.v_ratio)) {
            acc.v_zoom.add(r.v_ratio);
            acc.v_full.add(r.v_ratio);
            acc.worst_v = std::max(acc.worst_v, r.v_ratio);
          }
          if (std::isfinite(r.a_ratio)) {
            acc.a_zoom.add(r.a_ratio);
            acc.a_full.add(r.a_ratio);
            acc.worst_a = std::max(acc.worst_a, r.a_ratio);
          }
          if (std::isfinite(r.j_ratio)) {
            acc.j_zoom.add(r.j_ratio);
            acc.j_full.add(r.j_ratio);
            acc.worst_j = std::max(acc.worst_j, r.j_ratio);
          }
          if (std::isfinite(r.fd_a_ratio)) acc.worst_fda = std::max(acc.worst_fda, r.fd_a_ratio);
          if (std::isfinite(r.solve_ms) && r.solve_ms > 0.0) {
            acc.ms_plot.add(r.solve_ms);
            acc.ms_all.add(r.solve_ms);
            acc.max_ms = std::max(acc.max_ms, r.solve_ms);
          }

          const bool is_fail =
              (r.outcome == Outcome::SOLVER_FAIL || r.outcome == Outcome::ORACLE_FAIL ||
               r.outcome == Outcome::EXCEPTION);
          if (is_fail) {
            ++local_fails;
            if (acc.all_failures.size() < 2000) acc.all_failures.push_back(r);
            if (sp.present && acc.fail_specs[tk.fam_slot].size() < 4) {
              acc.fail_specs[tk.fam_slot].push_back(std::move(sp));
            }
          } else if (sp.present) {
            if (tk.force_spec && acc.rep_specs[tk.fam_slot].size() < 2) {
              acc.rep_specs[tk.fam_slot].push_back(std::move(sp));
            } else if (!tk.force_spec && acc.outlier_specs[tk.fam_slot].size() < 2) {
              sp.outlier = true;
              acc.outlier_specs[tk.fam_slot].push_back(std::move(sp));
            }
          }

          if (!is_fail && (i % sample_mod == 0) && acc.scatter_pass.size() < 120) {
            acc.scatter_pass.push_back({r.family, r.seed, r.dof, r.n_waypoints, r.solve_ms,
                                        r.duration_s, r.v_ratio, r.a_ratio, r.j_ratio, r.outcome,
                                        r.status, ""});
          }
        }
        const uint64_t f_now =
            fail_count.fetch_add(local_fails, std::memory_order_relaxed) + local_fails;
        const uint64_t d_now =
            done_count.fetch_add(end - begin, std::memory_order_relaxed) + (end - begin);
        if (d_now >= next_log || d_now == tasks.size()) {
          std::lock_guard<std::mutex> lk(log_mtx);
          if (d_now >= next_log || d_now == tasks.size()) {
            const double el =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::cout << "  [" << std::setw(7) << d_now << '/' << tasks.size() << "] " << std::fixed
                      << std::setprecision(1) << std::setw(6) << el << "s (" << std::setprecision(0)
                      << (d_now / std::max(el, 1e-6)) << " cases/s) · fails: " << f_now << '\n'
                      << std::flush;
            while (next_log <= d_now) next_log += log_step;
          }
        }
      }
    });
  }
  for (auto& th : threads) th.join();

  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  // Merge worker accumulators
  WorkerAccum total(selected.size());
  for (const auto& a : accums) {
    for (std::size_t fi = 0; fi < selected.size(); ++fi) {
      total.fams[fi].merge(a.fams[fi]);
      for (const auto& sp : a.fail_specs[fi])
        if (total.fail_specs[fi].size() < 8) total.fail_specs[fi].push_back(sp);
      for (const auto& sp : a.outlier_specs[fi])
        if (total.outlier_specs[fi].size() < 4) total.outlier_specs[fi].push_back(sp);
      for (const auto& sp : a.rep_specs[fi])
        if (total.rep_specs[fi].size() < 2) total.rep_specs[fi].push_back(sp);
    }
    for (const auto& kv : a.status_counts) total.status_counts[kv.first] += kv.second;
    for (const auto& kv : a.subkind_counts) total.subkind_counts[kv.first] += kv.second;
    total.v_zoom.merge(a.v_zoom);
    total.v_full.merge(a.v_full);
    total.a_zoom.merge(a.a_zoom);
    total.a_full.merge(a.a_full);
    total.j_zoom.merge(a.j_zoom);
    total.j_full.merge(a.j_full);
    total.ms_plot.merge(a.ms_plot);
    total.ms_all.merge(a.ms_all);
    total.worst_v = std::max(total.worst_v, a.worst_v);
    total.worst_a = std::max(total.worst_a, a.worst_a);
    total.worst_j = std::max(total.worst_j, a.worst_j);
    total.worst_fda = std::max(total.worst_fda, a.worst_fda);
    total.max_ms = std::max(total.max_ms, a.max_ms);
    for (const auto& fr : a.all_failures) total.all_failures.push_back(fr);
    for (const auto& sp : a.scatter_pass) total.scatter_pass.push_back(sp);
  }

  // Curate specimens.json (round-robin failures + top outliers + 2 reps/family)
  std::vector<SpecimenData> specimens;
  std::map<std::pair<std::string, uint64_t>, std::string> spec_id_map;
  const std::size_t max_fails = 48;
  std::size_t round_idx = 0;
  while (specimens.size() < max_fails) {
    bool added = false;
    for (std::size_t fi = 0; fi < selected.size() && specimens.size() < max_fails; ++fi) {
      if (round_idx < total.fail_specs[fi].size()) {
        const auto& sp = total.fail_specs[fi][round_idx];
        auto key = std::make_pair(sp.family, sp.seed);
        if (!spec_id_map.count(key)) {
          spec_id_map[key] = sp.id;
          specimens.push_back(sp);
          added = true;
        }
      }
    }
    if (!added) break;
    ++round_idx;
  }
  std::vector<SpecimenData> all_outliers;
  for (const auto& lst : total.outlier_specs)
    for (const auto& sp : lst) all_outliers.push_back(sp);
  std::sort(all_outliers.begin(), all_outliers.end(),
            [](const SpecimenData& a, const SpecimenData& b) {
              auto score = [](const SpecimenData& s) {
                return std::max({std::isfinite(s.report.v_ratio) ? s.report.v_ratio : 0.0,
                                 std::isfinite(s.report.a_ratio) ? s.report.a_ratio : 0.0,
                                 std::isfinite(s.report.j_ratio) ? s.report.j_ratio : 0.0});
              };
              return score(a) > score(b);
            });
  int out_added = 0;
  for (const auto& sp : all_outliers) {
    if (out_added >= 14) break;
    auto key = std::make_pair(sp.family, sp.seed);
    if (!spec_id_map.count(key)) {
      spec_id_map[key] = sp.id;
      specimens.push_back(sp);
      ++out_added;
    }
  }
  for (std::size_t fi = 0; fi < selected.size(); ++fi) {
    for (const auto& sp : total.rep_specs[fi]) {
      auto key = std::make_pair(sp.family, sp.seed);
      if (!spec_id_map.count(key)) {
        spec_id_map[key] = sp.id;
        specimens.push_back(sp);
      }
    }
  }

  // Write failures.jsonl (capped at 20,000 lines for disk sanity)
  {
    std::ofstream ff(fs::path(out_dir) / "failures.jsonl");
    const std::size_t cap = std::min<std::size_t>(total.all_failures.size(), 20000);
    for (std::size_t i = 0; i < cap; ++i) {
      const auto& r = total.all_failures[i];
      ff << "{\"family\":\"" << jsonEscape(r.family) << "\",\"seed\":" << r.seed
         << ",\"outcome\":\"" << outcomeName(r.outcome) << "\",\"status\":\""
         << jsonEscape(r.status) << "\",\"algorithm\":\"" << jsonEscape(r.algorithm)
         << "\",\"dof\":" << r.dof << ",\"n_waypoints\":" << r.n_waypoints
         << ",\"n_gridpoints\":" << r.n_gridpoints << ",\"solve_ms\":";
      writeNum(ff, r.solve_ms, 5);
      ff << ",\"v_ratio\":";
      writeNum(ff, r.v_ratio, 6);
      ff << ",\"a_ratio\":";
      writeNum(ff, r.a_ratio, 6);
      ff << ",\"j_ratio\":";
      writeNum(ff, r.j_ratio, 6);
      ff << ",\"fd_v_ratio\":";
      writeNum(ff, r.fd_v_ratio, 6);
      ff << ",\"fd_a_ratio\":";
      writeNum(ff, r.fd_a_ratio, 6);
      ff << ",\"arc_ratio\":";
      writeNum(ff, r.arc_ratio, 6);
      ff << ",\"tv_speed_ratio\":";
      writeNum(ff, r.tv_speed_ratio, 6);
      ff << ",\"max_path_dev\":";
      writeNum(ff, r.max_path_dev, 6);
      ff << ",\"duration_ref_ratio\":";
      writeNum(ff, r.duration_ref_ratio, 6);
      ff << ",\"rev_segs\":" << r.rev_segs;
      ff << ",\"failed_checks\":";
      writeStrArr(ff, r.failed_checks);
      ff << ",\"message\":\"" << jsonEscape(r.message) << "\"}\n";
    }
  }

  // Build scatter sample (all curated specimens + up to ~1000 passing points + sample of failures)
  std::vector<ScatterPt> scatter;
  for (const auto& sp : specimens) {
    scatter.push_back({sp.family, sp.seed, sp.dof, sp.n_waypoints, sp.report.solve_ms,
                       sp.report.duration_s, sp.report.v_ratio, sp.report.a_ratio,
                       sp.report.j_ratio, sp.outcome, sp.status, sp.id});
  }
  const std::size_t fail_sc_cap = std::min<std::size_t>(total.all_failures.size(), 400);
  if (fail_sc_cap > 0) {
    for (std::size_t i = 0; i < fail_sc_cap; ++i) {
      const auto& r = total.all_failures[(total.all_failures.size() * i) / fail_sc_cap];
      auto key = std::make_pair(r.family, r.seed);
      if (spec_id_map.count(key)) continue;
      scatter.push_back({r.family, r.seed, r.dof, r.n_waypoints, r.solve_ms, r.duration_s,
                         r.v_ratio, r.a_ratio, r.j_ratio, r.outcome, r.status, ""});
    }
  }
  const std::size_t pass_sc_cap = std::min<std::size_t>(total.scatter_pass.size(), 900);
  for (std::size_t i = 0; i < pass_sc_cap; ++i) {
    const auto& pt = total.scatter_pass[(total.scatter_pass.size() * i) / pass_sc_cap];
    scatter.push_back(pt);
  }

  // Global totals
  uint64_t g_pass = 0, g_rej = 0, g_sf = 0, g_of = 0, g_ex = 0, g_slow = 0, g_rev = 0;
  double g_worst_ts = 0.0, g_worst_arc = 0.0, g_worst_tv = 0.0, g_worst_ref = 0.0;
  uint64_t g_worst_slow_seed = 0;
  for (const auto& fs_ : total.fams) {
    g_pass += fs_.passed;
    g_rej += fs_.expected_reject;
    g_sf += fs_.solver_fail;
    g_of += fs_.oracle_fail;
    g_ex += fs_.exception;
    g_slow += fs_.slow_count;
    g_rev += fs_.rev_seg_cases;
    g_worst_arc = std::max(g_worst_arc, fs_.worst_arc_ratio);
    g_worst_tv = std::max(g_worst_tv, fs_.worst_tv_speed);
    g_worst_ref = std::max(g_worst_ref, fs_.worst_ref_ratio);
    if (fs_.worst_time_scaling > g_worst_ts) {
      g_worst_ts = fs_.worst_time_scaling;
      g_worst_slow_seed = fs_.worst_slow_seed;
    }
  }
  const double pass_rate =
      100.0 * static_cast<double>(g_pass + g_rej) / std::max<uint64_t>(1, tasks.size());
  const std::string ts_utc = utcNow();
  const std::string platform_str = detectPlatform();

  // Write raw_summary.json
  {
    std::ofstream out(fs::path(out_dir) / "raw_summary.json");
    out << "{\n\"meta\":{" << "\"vegam_version\":\"" VEGAM_VERSION "\""
        << ",\"engine\":\"C++17 native\"" << ",\"preset\":\""
        << (useStrictOptions() ? "strict" : "fast") << "\"" << ",\"timestamp_utc\":\"" << ts_utc
        << "\"" << ",\"platform\":\"" << jsonEscape(platform_str) << "\""
        << ",\"python_version\":\"C++17\"" << ",\"workers\":" << num_threads
        << ",\"base_seed\":" << base_seed << ",\"total_cases\":" << tasks.size()
        << ",\"total_families\":" << selected.size() << ",\"elapsed_s\":";
    writeNum(out, elapsed, 4);
    out << ",\"cases_per_sec\":";
    writeNum(out, tasks.size() / std::max(elapsed, 1e-6), 5);
    out << "},\n\"totals\":{" << "\"passed\":" << g_pass << ",\"expected_reject\":" << g_rej
        << ",\"solver_fail\":" << g_sf << ",\"oracle_fail\":" << g_of << ",\"exception\":" << g_ex
        << ",\"pass_rate_pct\":";
    writeNum(out, pass_rate, 6);
    out << ",\"median_solve_ms\":";
    writeNum(out, total.ms_all.percentile(50.0), 5);
    out << ",\"p95_solve_ms\":";
    writeNum(out, total.ms_all.percentile(95.0), 5);
    out << ",\"p99_solve_ms\":";
    writeNum(out, total.ms_all.percentile(99.0), 5);
    out << ",\"max_solve_ms\":";
    writeNum(out, total.max_ms, 5);
    out << ",\"worst_v_ratio\":";
    writeNum(out, total.worst_v, 6);
    out << ",\"worst_a_ratio\":";
    writeNum(out, total.worst_a, 6);
    out << ",\"worst_j_ratio\":";
    writeNum(out, total.worst_j, 6);
    out << ",\"worst_fd_a_ratio\":";
    writeNum(out, total.worst_fda, 6);
    out << ",\"worst_arc_ratio\":";
    writeNum(out, g_worst_arc > 0 ? g_worst_arc : std::numeric_limits<double>::quiet_NaN(), 6);
    out << ",\"worst_tv_speed\":";
    writeNum(out, g_worst_tv > 0 ? g_worst_tv : std::numeric_limits<double>::quiet_NaN(), 6);
    out << ",\"worst_ref_ratio\":";
    writeNum(out, g_worst_ref > 0 ? g_worst_ref : std::numeric_limits<double>::quiet_NaN(), 6);
    out << ",\"rev_seg_cases\":" << g_rev;
    out << ",\"slow_count\":" << g_slow;
    out << ",\"worst_time_scaling\":";
    writeNum(out, g_slow > 0 ? g_worst_ts : std::numeric_limits<double>::quiet_NaN(), 6);
    out << ",\"worst_slow_seed\":" << g_worst_slow_seed;
    out << "},\n\"status_counts\":{";
    std::vector<std::pair<std::string, uint64_t>> sc_vec(total.status_counts.begin(),
                                                         total.status_counts.end());
    std::sort(sc_vec.begin(), sc_vec.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    for (std::size_t i = 0; i < sc_vec.size(); ++i) {
      if (i) out << ',';
      out << '"' << jsonEscape(sc_vec[i].first) << "\":" << sc_vec[i].second;
    }
    out << "},\n\"subkind_counts\":{";
    std::vector<std::pair<std::string, uint64_t>> sk_vec(total.subkind_counts.begin(),
                                                         total.subkind_counts.end());
    std::sort(sk_vec.begin(), sk_vec.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (std::size_t i = 0; i < sk_vec.size(); ++i) {
      if (i) out << ',';
      out << '"' << jsonEscape(sk_vec[i].first) << "\":" << sk_vec[i].second;
    }
    out << "},\n\"families\":[\n";
    for (std::size_t fi = 0; fi < selected.size(); ++fi) {
      if (fi) out << ",\n";
      const auto& fam = *selected[fi];
      const auto& st = total.fams[fi];
      const double fpr = 100.0 * static_cast<double>(st.passed + st.expected_reject) /
                         std::max<uint64_t>(1, st.cases);
      std::vector<std::pair<std::string, uint64_t>> reasons(st.failure_reasons.begin(),
                                                            st.failure_reasons.end());
      std::sort(reasons.begin(), reasons.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
      if (reasons.size() > 6) reasons.resize(6);

      out << "{\"id\":\"" << fam.id << "\",\"name\":\"" << jsonEscape(fam.name)
          << "\",\"description\":\"" << jsonEscape(fam.description)
          << "\",\"wasm_replayable\":" << (fam.wasm_replayable ? "true" : "false")
          << ",\"cases\":" << st.cases << ",\"passed\":" << st.passed
          << ",\"expected_reject\":" << st.expected_reject << ",\"solver_fail\":" << st.solver_fail
          << ",\"oracle_fail\":" << st.oracle_fail << ",\"exception\":" << st.exception
          << ",\"pass_rate_pct\":";
      writeNum(out, fpr, 6);
      out << ",\"p50_ms\":";
      writeNum(out, st.ms_hist.percentile(50.0), 5);
      out << ",\"p95_ms\":";
      writeNum(out, st.ms_hist.percentile(95.0), 5);
      out << ",\"max_ms\":";
      writeNum(out, st.max_ms, 5);
      out << ",\"worst_v_ratio\":";
      writeNum(out, st.worst_v > 0 ? st.worst_v : std::numeric_limits<double>::quiet_NaN(), 6);
      out << ",\"worst_a_ratio\":";
      writeNum(out, st.worst_a > 0 ? st.worst_a : std::numeric_limits<double>::quiet_NaN(), 6);
      out << ",\"worst_j_ratio\":";
      writeNum(out, st.worst_j > 0 ? st.worst_j : std::numeric_limits<double>::quiet_NaN(), 6);
      out << ",\"worst_aux_ratio\":";
      writeNum(out, st.worst_aux > 0 ? st.worst_aux : std::numeric_limits<double>::quiet_NaN(), 6);
      out << ",\"worst_arc_ratio\":";
      writeNum(
          out,
          st.worst_arc_ratio > 0 ? st.worst_arc_ratio : std::numeric_limits<double>::quiet_NaN(),
          6);
      out << ",\"worst_tv_speed\":";
      writeNum(out,
               st.worst_tv_speed > 0 ? st.worst_tv_speed : std::numeric_limits<double>::quiet_NaN(),
               6);
      out << ",\"worst_ref_ratio\":";
      writeNum(
          out,
          st.worst_ref_ratio > 0 ? st.worst_ref_ratio : std::numeric_limits<double>::quiet_NaN(),
          6);
      out << ",\"rev_seg_cases\":" << st.rev_seg_cases;
      out << ",\"slow_count\":" << st.slow_count;
      out << ",\"worst_time_scaling\":";
      writeNum(out,
               st.slow_count > 0 ? st.worst_time_scaling : std::numeric_limits<double>::quiet_NaN(),
               6);
      out << ",\"worst_slow_seed\":" << st.worst_slow_seed;
      out << ",\"top_failure_reasons\":[";
      for (std::size_t k = 0; k < reasons.size(); ++k) {
        if (k) out << ',';
        out << "{\"reason\":\"" << jsonEscape(reasons[k].first)
            << "\",\"count\":" << reasons[k].second << '}';
      }
      out << "]}";
    }
    out << "],\n\"histograms\":{\"v_ratio\":{\"zoom\":";
    writeHistJson(out, total.v_zoom);
    out << ",\"full\":";
    writeHistJson(out, total.v_full);
    out << "},\"a_ratio\":{\"zoom\":";
    writeHistJson(out, total.a_zoom);
    out << ",\"full\":";
    writeHistJson(out, total.a_full);
    out << "},\"j_ratio\":{\"zoom\":";
    writeHistJson(out, total.j_zoom);
    out << ",\"full\":";
    writeHistJson(out, total.j_full);
    out << "},\"solve_ms\":";
    writeLogHistJson(out, total.ms_plot);
    out << "},\n\"scatter_sample\":[\n";
    for (std::size_t i = 0; i < scatter.size(); ++i) {
      if (i) out << ",\n";
      const auto& p = scatter[i];
      out << "{\"family\":\"" << p.family << "\",\"seed\":" << p.seed << ",\"dof\":" << p.dof
          << ",\"n_waypoints\":" << p.n_waypoints << ",\"solve_ms\":";
      writeNum(out, p.solve_ms, 5);
      out << ",\"duration_s\":";
      writeNum(out, p.duration_s, 6);
      out << ",\"v_ratio\":";
      writeNum(out, p.v_ratio, 6);
      out << ",\"a_ratio\":";
      writeNum(out, p.a_ratio, 6);
      out << ",\"j_ratio\":";
      writeNum(out, p.j_ratio, 6);
      out << ",\"outcome\":\"" << outcomeName(p.outcome) << "\",\"status\":\""
          << jsonEscape(p.status) << "\"";
      if (!p.specimen_id.empty()) out << ",\"specimen_id\":\"" << jsonEscape(p.specimen_id) << "\"";
      out << '}';
    }
    out << "]}\n";
  }

  // Write specimens.json
  {
    std::ofstream sf(fs::path(out_dir) / "specimens.json");
    sf << "{\"meta\":{\"vegam_version\":\"" VEGAM_VERSION
          "\",\"engine\":\"C++17 native\",\"total_cases\":"
       << tasks.size() << ",\"timestamp_utc\":\"" << ts_utc << "\"},\"specimens\":[\n";
    for (std::size_t i = 0; i < specimens.size(); ++i) {
      if (i) sf << ",\n";
      writeSpecimenJson(sf, specimens[i]);
    }
    sf << "]}\n";
  }

  // Print clean summary table
  std::cout << "\n================================================================================="
               "==============================================\n"
            << std::left << std::setw(32) << "Family" << std::right << std::setw(8) << "N"
            << std::setw(8) << "Pass%" << std::setw(6) << "SF" << std::setw(6) << "OF"
            << std::setw(5) << "EX" << std::setw(8) << "p50ms" << std::setw(8) << "p95ms"
            << std::setw(8) << "maxV" << std::setw(8) << "maxA" << std::setw(8) << "maxJ"
            << std::setw(6) << "Slow" << std::setw(8) << "maxTS" << "\n"
            << "-----------------------------------------------------------------------------------"
               "--------------------------------------------\n";
  for (std::size_t fi = 0; fi < selected.size(); ++fi) {
    const auto& fam = *selected[fi];
    const auto& st = total.fams[fi];
    const double fpr = 100.0 * static_cast<double>(st.passed + st.expected_reject) /
                       std::max<uint64_t>(1, st.cases);
    auto fmt = [](double v, int p) {
      if (!(v > 0) || !std::isfinite(v)) return std::string("—");
      std::ostringstream ss;
      ss << std::fixed << std::setprecision(p) << v;
      return ss.str();
    };
    std::cout << std::left << std::setw(32) << fam.id << std::right << std::setw(8) << st.cases
              << std::setw(7) << std::fixed << std::setprecision(2) << fpr << '%' << std::setw(6)
              << st.solver_fail << std::setw(6) << st.oracle_fail << std::setw(5) << st.exception
              << std::setw(8) << fmt(st.ms_hist.percentile(50.0), 2) << std::setw(8)
              << fmt(st.ms_hist.percentile(95.0), 2) << std::setw(8) << fmt(st.worst_v, 3)
              << std::setw(8) << fmt(st.worst_a, 3) << std::setw(8) << fmt(st.worst_j, 3)
              << std::setw(6) << st.slow_count << std::setw(8)
              << fmt(st.slow_count > 0 ? st.worst_time_scaling : 0.0, 3) << '\n';
  }
  std::cout << "-----------------------------------------------------------------------------------"
               "--------------------------------------------\n"
            << std::left << std::setw(32) << "TOTAL" << std::right << std::setw(8) << tasks.size()
            << std::setw(7) << std::fixed << std::setprecision(2) << pass_rate << '%'
            << std::setw(6) << g_sf << std::setw(6) << g_of << std::setw(5) << g_ex << std::setw(8)
            << std::fixed << std::setprecision(2) << total.ms_all.percentile(50.0) << std::setw(8)
            << std::fixed << std::setprecision(2) << total.ms_all.percentile(95.0) << std::setw(8)
            << std::fixed << std::setprecision(3) << total.worst_v << std::setw(8) << std::fixed
            << std::setprecision(3) << total.worst_a << std::setw(8) << std::fixed
            << std::setprecision(3) << total.worst_j << std::setw(6) << g_slow << std::setw(8)
            << std::fixed << std::setprecision(3) << (g_slow > 0 ? g_worst_ts : 0.0) << '\n';
  if (g_slow > 0) {
    std::cout << "Slow (time_scaling > 1.05): " << g_slow << " · worst:";
    bool first = true;
    for (std::size_t fi = 0; fi < selected.size(); ++fi) {
      const auto& st = total.fams[fi];
      if (st.slow_count > 0) {
        std::cout << (first ? " " : ", ") << selected[fi]->id << ':' << st.worst_slow_seed << " ("
                  << std::fixed << std::setprecision(3) << st.worst_time_scaling << "x)";
        first = false;
      }
    }
    std::cout << '\n';
  }
  if (g_worst_arc > 0.0 || g_worst_tv > 0.0 || g_worst_ref > 0.0 || g_rev > 0) {
    std::cout << "Quality: max_arc=" << std::fixed << std::setprecision(3) << g_worst_arc
              << " · max_tv_speed=" << g_worst_tv << " · max_ref_ratio=" << g_worst_ref
              << " · rev_seg_cases=" << g_rev << '\n';
  }
  if (!total.subkind_counts.empty()) {
    std::vector<std::pair<std::string, uint64_t>> sk_vec(total.subkind_counts.begin(),
                                                         total.subkind_counts.end());
    std::sort(sk_vec.begin(), sk_vec.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::cout << "Subkinds:";
    for (std::size_t i = 0; i < sk_vec.size(); ++i) {
      std::cout << (i ? ", " : " ") << sk_vec[i].first << '=' << sk_vec[i].second;
    }
    std::cout << '\n';
  }
  std::cout << "Elapsed: " << std::fixed << std::setprecision(2) << elapsed << "s ("
            << std::setprecision(0) << (tasks.size() / std::max(elapsed, 1e-6))
            << " cases/s) · Specimens: " << specimens.size()
            << " · Failures logged: " << total.all_failures.size() << "\n"
            << "Output: " << out_dir << "\n";
  return ((g_sf + g_of + g_ex) > 0) ? 1 : 0;
}
