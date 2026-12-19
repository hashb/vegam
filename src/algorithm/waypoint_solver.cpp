#include <vegam/algorithm/waypoint_solver.hpp>

#include "solver/banded_lp.hpp"

#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/stationary.hpp>
#include <vegam/planner.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vegam {
namespace algorithm {
namespace {
using Eigen::Index;
using solver::BandedLP;

// Affine function of consecutive free B-spline controls. Eliminating one control
// at a waypoint replaces it with its two neighbors, preserving the bandwidth
// after packing. Jerk uses at most four controls and a jump uses five.
struct Row {
  double offset = 0;
  Index start = 0;
  int width = 0;
  std::array<double, BandedLP::kCostWidth> c{};

  double eval(const Vector& x) const {
    double y = offset;
    for (int i = 0; i < width; ++i) y += c[i] * x[start + i];
    return y;
  }
};

Row combine(double a, const Row& l, double b, const Row& r) {
  Row out;
  out.offset = a * l.offset + b * r.offset;
  out.start = l.width && r.width ? std::min(l.start, r.start) : (l.width ? l.start : r.start);
  auto add = [&](const Row& row, double weight) {
    if (!row.width) return;
    const int shift = static_cast<int>(row.start - out.start);
    out.width = std::max(out.width, shift + row.width);
    if (out.width > BandedLP::kCostWidth) throw std::logic_error("Waypoint cost bandwidth");
    for (int i = 0; i < row.width; ++i) out.c[i + shift] += weight * row.c[i];
  };
  add(l, a);
  add(r, b);
  return out;
}

struct Grid {
  Vector t;
  int spans;
  Grid(const Vector& durations, int count) : t(durations.size() * count + 1), spans(count) {
    t[0] = 0;
    for (Index i = 0; i < durations.size(); ++i)
      for (int k = 1; k <= count; ++k)
        t[i * count + k] = t[i * count] + durations[i] * (double(k) / count);
    if (!t.allFinite() || (t.tail(t.size() - 1) - t.head(t.size() - 1)).minCoeff() <= 0)
      throw std::runtime_error("Waypoint times cannot be represented.");
  }

  // Repeated end knots of the clamped cubic basis.
  double knot(Index i) const { return t[std::clamp<Index>(i, 0, t.size() - 1)]; }
};

struct Axis {
  Vector poses;
  double origin, scale;
  std::array<double, 3> limits;
};

// For fixed durations all derivative controls are affine. Bounding these
// controls bounds the corresponding splines over the entire closed interval.
class AxisProblem {
 public:
  // With `output`, write the coefficients of the verified solution. `smooth` adds the
  // L1 jerk-jump objective; without it any verified feasible point is accepted.
  bool solve(const Grid& grid, const Axis& axis, Matrices* output, Index joint, bool smooth = true,
             BandedLP::WarmStart* warm = nullptr) {
    const Index n = grid.t.size() - 1;
    const auto t = [&](Index i) { return grid.knot(i); };
    auto& p = controls[0];
    p.assign(n + 3, Row{});
    // The first and last three controls coincide to enforce rest.
    for (int i = 0; i < 3; ++i) {
      p[i].offset = axis.poses[0];
      p[n + 2 - i].offset = axis.poses[axis.poses.size() - 1];
    }
    Index variables = 0;
    for (Index i = 3; i < n; ++i) {
      if ((i - 1) % grid.spans == 0) continue;
      p[i].start = variables++;
      p[i].width = 1;
      // Optimize corrections about a polyline. Scale each column by the
      // motion available over a span to condition widely varying durations.
      const Index section = (i - 1) / grid.spans;
      const double u = double((i - 1) % grid.spans) / grid.spans;
      p[i].offset = (1 - u) * axis.poses[section] + u * axis.poses[section + 1];
      const double dt = t(i) - t(i - 1);
      p[i].c[0] = dt * std::min({axis.limits[0], dt * axis.limits[1], dt * dt * axis.limits[2]});
    }
    // At knot i only P_i, P_{i+1}, P_{i+2} contribute. Solve for the
    // center control exactly, also when the adjacent span lengths differ.
    for (Index i = grid.spans; i < n; i += grid.spans) {
      double h = t(i) - t(i - 1), k = t(i + 1) - t(i);
      double l = k / (h + k) * k / (t(i + 1) - t(i - 2)),
             r = h / (h + k) * h / (t(i + 2) - t(i - 1));
      double mid = 1 - l - r;
      p[i + 1] = combine(-l / mid, p[i], -r / mid, p[i + 2]);
      p[i + 1].offset += axis.poses[i / grid.spans] / mid;
    }

    lp.reset(variables);
    for (int d = 1; d <= 3; ++d) {
      auto& prev = controls[d - 1];
      auto& rows = controls[d];
      rows.resize(prev.size() - 1);
      for (Index i = 0; i < static_cast<Index>(rows.size()); ++i) {
        const double factor = (4 - d) / (t(i + 1) - t(i + d - 3));
        Row& row = rows[i];
        row = combine(-factor, prev[i], factor, prev[i + 1]);
        if (row.width > BandedLP::kWidth) throw std::logic_error("Waypoint constraint bandwidth");
        if (!row.width) continue;  // Constant zero endpoint derivatives.
        std::array<double, BandedLP::kWidth> coeff{};
        for (double sign : {1., -1.}) {
          const double s = sign / axis.limits[d - 1];
          for (int w = 0; w < row.width; ++w) coeff[w] = s * row.c[w];
          lp.addRow(row.start, coeff.data(), 1. - s * row.offset);
        }
      }
    }
    const bool polish = output && smooth;
    if (polish) {
      Row prev;
      for (Index i = 0; i <= n; ++i) {
        Row current = i < n ? controls[3][i] : Row{};
        Row jump = combine(1, current, -1, prev);
        if (jump.width) {
          for (double& c : jump.c) c /= axis.limits[2];
          lp.addAbsoluteCost(jump.start, jump.c.data(), -jump.offset / axis.limits[2], 1.,
                             jump.width);
        }
        prev = current;
      }
    }
    Vector x = (warm && warm->x.size() == variables) ? warm->x : Vector::Zero(variables);
    lp.options().tolerance = output ? 1e-8 : 1e-6;
    lp.options().max_iterations = output ? 70 : 24;
    lp.options().max_correctors = output ? 2 : 0;
    const auto status = lp.solve(Vector::Zero(variables), x, warm);
    if (polish && status != BandedLP::Status::Optimal) return false;
    // Timing trials only need a feasible point. Independently validate
    // every derivative control, including constant rows, in both modes.
    if (!x.allFinite()) return false;
    for (int d = 1; d <= 3; ++d)
      for (const Row& row : controls[d])
        if (!(std::abs(row.eval(x)) <= axis.limits[d - 1] * (1 + lp.options().tolerance)))
          return false;
    if (!output) return true;

    // The first derivative at a knot is a weighted mean of the two
    // quadratic velocity controls. Integrating the quadratic back to the
    // left knot gives the position coefficient in the local power basis.
    for (Index i = 0; i < n; ++i) {
      const double h = t(i) - t(i - 1), k = t(i + 1) - t(i);
      double left = controls[1][i].eval(x), right = controls[1][i + 1].eval(x);
      double q = p[i + 1].eval(x) + (h * h * right - k * k * left) / (3 * (h + k));
      (*output)[i].col(joint) << axis.scale * controls[3][i].eval(x) / 6,
          axis.scale * controls[2][i].eval(x) / 2, axis.scale * (k * left + h * right) / (h + k),
          axis.origin + axis.scale * q;
    }
    return true;
  }

 private:
  std::array<std::vector<Row>, 4> controls;
  BandedLP lp;
};

// Section durations of TOPPRA3 on a clamped cubic spline through the poses,
// or an empty vector if that fails.
Vector splineSeed(const Vectors& poses, Index n, const Vector& v, const Vector& a,
                  const Vector& j) {
  auto path = PiecewisePolyPath::cubicSpline(poses, Vector::LinSpaced(n + 1, 0, 1),
                                             {BoundaryCond::Clamped, BoundaryCond::Clamped});
  auto seed = plan(path, {std::make_shared<constraint::JointVelocity>(v),
                          std::make_shared<constraint::JointAcceleration>(a),
                          std::make_shared<constraint::JointJerk>(j)});
  if (seed.ok()) {
    Vector times = seed.trajectory->timesAtPathPositions(path->waypointPositions());
    Vector h = times.tail(n) - times.head(n);
    if (h.allFinite() && h.minCoeff() > 0) return h;
  }
  return {};
}

// Sections up to which the cheap per-section estimate seeds the timing search.
// For short moves the TOPPRA3 seed costs most of the solve time (5 of 5.5 ms for
// one UR5e section) and the search ends within 0.25% of the same duration from
// either seed. Longer moves converge to shorter trajectories from the TOPPRA3 seed.
constexpr Index kCheapSeedSections = 3;

Vector seedDurations(const Vectors& poses, const Vector& v, const Vector& a, const Vector& j) {
  const Index n = static_cast<Index>(poses.size()) - 1;
  if (n > kCheapSeedSections) {
    if (auto h = splineSeed(poses, n, v, a, j); h.size() == n) return h;
  }
  // Short moves, or a failed fixed-path solve (which need not rule out waypoint
  // motion), start from a per-section lower-bound estimate.
  Vector h(n);
  for (Index i = 0; i < n; ++i) {
    const Vector delta = (poses[i + 1] - poses[i]).cwiseAbs();
    h[i] =
        std::max({delta.cwiseQuotient(v).maxCoeff(), std::sqrt(delta.cwiseQuotient(a).maxCoeff()),
                  std::cbrt(delta.cwiseQuotient(j).maxCoeff())});
  }
  return h;
}

void optimizeTiming(Vector& h, const Vectors& poses, const Vector& velocity,
                    const std::vector<Axis>& axes, std::vector<Index>& active, AxisProblem& problem,
                    std::vector<BandedLP::WarmStart>& warmStarts, const WaypointOptions& options) {
  auto feasible = [&](const Vector& dt) {
    Grid grid(dt, options.spans_per_section);
    for (auto it = active.begin(); it != active.end(); ++it)
      if (!problem.solve(grid, axes[*it], nullptr, *it, true, &warmStarts[*it])) {
        // Try the last limiting joint first on the next timing trial.
        std::iter_swap(active.begin(), it);
        return false;
      }
    return true;
  };

  Vector lower(h.size());
  for (Index i = 0; i < h.size(); ++i)
    lower[i] = (poses[i + 1] - poses[i]).cwiseAbs().cwiseQuotient(velocity).maxCoeff();
  // Uniformly stretching time preserves feasibility. Bracket the shortest
  // feasible uniform scaling, then try reducing individual sections.
  double lo = lower.cwiseQuotient(h).maxCoeff(), hi = std::max(1., lo);
  while (!feasible(hi * h)) {
    lo = hi;
    hi *= 1.1;
    if (hi > 16) throw std::runtime_error("Cannot find feasible waypoint timing.");
  }
  while (hi - lo > options.time_tolerance * hi) {
    const double mid = (lo + hi) / 2;
    if (feasible(mid * h))
      hi = mid;
    else
      lo = mid;
  }
  h *= hi;
  if (h.size() > 1) {
    for (Index i = 0; i < h.size(); ++i) {
      // Probe a small reduction first since the uniform search usually
      // leaves several sections close to their minimum.
      hi = h[i];
      lo = std::max(lower[i], hi * 0.95);
      h[i] = lo;
      if (feasible(h)) {
        hi = lo;
        lo = lower[i];
      }
      while (hi - lo > options.time_tolerance * hi) {
        h[i] = (lo + hi) / 2;
        if (feasible(h))
          hi = h[i];
        else
          lo = h[i];
      }
      h[i] = hi;
    }
  }

  // Coarse and fine exchanges move an arrival time while giving back
  // 60% of the saving to the other section. Keep only feasible reductions.
  for (double fraction : {0.12, 0.04}) {
    for (Index i = 1; i < h.size(); ++i) {
      const double step = fraction * std::min(h[i - 1], h[i]);
      for (int dir : {-1, 1}) {
        const Index from = dir < 0 ? i - 1 : i, to = dir < 0 ? i : i - 1;
        if (h[from] - step < lower[from]) continue;
        Vector trial = h;
        trial[from] -= step;
        trial[to] += step * 0.6;
        if (feasible(trial)) {
          h = trial;
          break;
        }
      }
    }
  }
}

}  // namespace

WaypointSolver::WaypointSolver(WaypointOptions options) : m_options(options) {
  if (options.spans_per_section < 4 ||
      !(options.time_tolerance >= 1e-6 && options.time_tolerance < 1) ||
      !std::isfinite(options.smoothing) || options.smoothing < 0)
    throw std::invalid_argument("Invalid waypoint solver options.");
}

WaypointResult WaypointSolver::solve(const Vectors& waypoints, const Vector& velocity,
                                     const Vector& acceleration, const Vector& jerk) const {
  const Index dof = velocity.size();
  if (waypoints.size() < 2 || dof == 0)
    throw std::invalid_argument("Need at least two nonempty poses.");
  for (const auto* limit : {&velocity, &acceleration, &jerk})
    if (limit->size() != dof || !limit->allFinite() || limit->minCoeff() <= 0)
      throw std::invalid_argument("Expected a positive finite limit per joint.");
  Vectors poses;
  std::vector<Index> indices;
  for (const auto& q : waypoints) {
    if (q.size() != dof || !q.allFinite()) throw std::invalid_argument("Invalid waypoint.");
    if (poses.empty() || q != poses.back()) poses.push_back(q);
    indices.push_back(static_cast<Index>(poses.size()) - 1);
  }
  Vector times = Vector::Zero(waypoints.size());
  if (poses.size() == 1) {
    auto path = PiecewisePolyPath::cubicSpline(waypoints, {},
                                               {BoundaryCond::Clamped, BoundaryCond::Clamped});
    return {std::make_shared<parameterizer::Stationary>(path), times};
  }
  std::vector<Axis> axes(dof);
  std::vector<Index> active;
  for (Index d = 0; d < dof; ++d) {
    auto& axis = axes[d];
    axis.origin = poses.front()[d];
    axis.poses.resize(poses.size());
    for (Index i = 0; i < axis.poses.size(); ++i) axis.poses[i] = poses[i][d] - axis.origin;
    axis.scale = axis.poses.cwiseAbs().maxCoeff();
    if (axis.scale == 0) continue;
    if (!std::isfinite(axis.scale)) throw std::runtime_error("Waypoint displacement overflow.");
    axis.poses /= axis.scale;
    axis.limits = {velocity[d] / axis.scale, acceleration[d] / axis.scale, jerk[d] / axis.scale};
    for (double limit : axis.limits)
      if (!(limit > 0) || !std::isfinite(limit))
        throw std::runtime_error("Waypoint limit cannot be normalized.");
    active.push_back(d);
  }
  const int spans = m_options.spans_per_section;
  AxisProblem problem;
  std::vector<BandedLP::WarmStart> warmStarts(dof);
  Vector h = seedDurations(poses, velocity, acceleration, jerk);
  optimizeTiming(h, poses, velocity, axes, active, problem, warmStarts, m_options);

  // Re-solve at the chosen times with an L1 jerk-jump objective. Leave a
  // small numerical margin even when the requested smoothing budget is zero.
  h *= 1 + m_options.smoothing + 2e-6;
  for (int retry = 0; retry < 4; ++retry, h *= 1.005) {
    Grid grid(h, spans);
    Matrices coeff(grid.t.size() - 1, Matrix::Zero(4, dof));
    bool success = true;
    for (Index d = 0; d < dof; ++d) {
      if (axes[d].scale == 0) {
        for (auto& c : coeff) c(3, d) = poses[0][d];
        continue;
      }
      // The smoothing objective can stall the interior-point solver on long
      // problems. Any verified feasible point still meets every limit.
      if (!problem.solve(grid, axes[d], &coeff, d) &&
          !problem.solve(grid, axes[d], &coeff, d, /*smooth=*/false)) {
        success = false;
        break;
      }
    }
    if (!success) continue;
    for (Index i = 0; i < times.size(); ++i) times[i] = grid.t[indices[i] * spans];
    std::vector<double> knots(grid.t.data(), grid.t.data() + grid.t.size());
    auto path = std::make_shared<PiecewisePolyPath>(coeff, std::move(knots), times);
    // Time is the path position s = t, so ds/dt = 1 everywhere.
    auto traj =
        std::make_shared<parameterizer::ConstAccel>(path, grid.t, Vector::Ones(grid.t.size()));
    return {traj, times};
  }
  throw std::runtime_error("Waypoint smoothing failed to meet joint derivative limits.");
}
}  // namespace algorithm
}  // namespace vegam
