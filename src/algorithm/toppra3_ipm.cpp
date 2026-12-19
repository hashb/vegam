// Direct banded primal-dual interior point method for the TOPPRA3 model.
//
// Instead of sequential linear programming, this solves the nonlinear model
// (interval durations, collocated third-order rows, velocity hulls, interior and
// gridpoint second-order rows) with one barrier method, following the structure of
// Chen and Ding, "Fast Jerk-Limited Time-Optimal Path Parameterization with Global
// Optimality Certificates" (arXiv 2612.21150): a strictly feasible start obtained
// by slowing the second-order profile down uniformly, a reduced Newton system in
// the primal variables that stays banded because every row couples at most four
// consecutive variables, and a backtracking line search on the true constraints.
//
// Differences from the paper: the variables are vegam's interleaved (x_k, a_k), the
// constraint curvature is left out of the Newton matrix (the model evaluation is the
// expensive part, and the rows are only available with their gradients; adding it
// by differencing the gradients cost four more evaluations per iteration and did not
// reduce the iteration count), and the L1 smoothness terms are smoothed.
//
// Experimental: see TOPPRA3Options::Method. On the benchmark of the pull request
// that added it, it is 3-35x slower than SLP.

#include "algorithm/toppra3_core.hpp"

#include "log_internal.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "toppra3_model_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace vegam {
namespace algorithm {

namespace {

// Symmetric banded matrix with half bandwidth kBand, stored by column:
// band[d * n + j] = A(j + d, j).
constexpr int kBand = 5;

class BandedSystem {
 public:
  explicit BandedSystem(Eigen::Index n) : m_n(n), m_band((kBand + 1) * n, 0.0) {}
  void add(Eigen::Index i, Eigen::Index j, value_type v) {
    if (i < j) std::swap(i, j);
    m_band[static_cast<std::size_t>((i - j) * m_n + j)] += v;
  }
  value_type& diag(Eigen::Index j) { return m_band[static_cast<std::size_t>(j)]; }
  value_type maxAbsRowSum() const {
    std::vector<value_type> sums(static_cast<std::size_t>(m_n), 0.0);
    for (Eigen::Index d = 0; d <= kBand; ++d)
      for (Eigen::Index j = 0; j + d < m_n; ++j) {
        const value_type v = std::abs(m_band[static_cast<std::size_t>(d * m_n + j)]);
        sums[static_cast<std::size_t>(j)] += v;
        if (d > 0) sums[static_cast<std::size_t>(j + d)] += v;
      }
    return sums.empty() ? 0.0 : *std::max_element(sums.begin(), sums.end());
  }
  // Solve (A + delta I) x = b by banded Cholesky; false if not positive definite.
  bool solve(value_type delta, const Vector& b, Vector& x) const {
    const Eigen::Index n = m_n;
    std::vector<value_type> L(m_band);
    auto at = [&](Eigen::Index i, Eigen::Index j) -> value_type& {
      return L[static_cast<std::size_t>((i - j) * n + j)];
    };
    for (Eigen::Index j = 0; j < n; ++j) at(j, j) += delta;
    for (Eigen::Index j = 0; j < n; ++j) {
      const Eigen::Index k0 = std::max<Eigen::Index>(0, j - kBand);
      value_type d = at(j, j);
      for (Eigen::Index k = k0; k < j; ++k) d -= at(j, k) * at(j, k);
      if (!(d > 0) || !std::isfinite(d)) return false;
      d = std::sqrt(d);
      at(j, j) = d;
      const Eigen::Index i1 = std::min(n - 1, j + kBand);
      for (Eigen::Index i = j + 1; i <= i1; ++i) {
        value_type v = at(i, j);
        for (Eigen::Index k = std::max(k0, i - kBand); k < j; ++k) v -= at(i, k) * at(j, k);
        at(i, j) = v / d;
      }
    }
    x = b;
    for (Eigen::Index i = 0; i < n; ++i) {
      value_type v = x[i];
      for (Eigen::Index k = std::max<Eigen::Index>(0, i - kBand); k < i; ++k) v -= at(i, k) * x[k];
      x[i] = v / at(i, i);
    }
    for (Eigen::Index i = n - 1; i >= 0; --i) {
      value_type v = x[i];
      for (Eigen::Index k = i + 1; k <= std::min(n - 1, i + kBand); ++k) v -= at(k, i) * x[k];
      x[i] = v / at(i, i);
    }
    return x.allFinite();
  }

 private:
  Eigen::Index m_n;
  std::vector<value_type> m_band;
};

// Interval duration and its gradient over (x0, a0, x1, a1), as in linearizeInterval.
void durationGradient(value_type D, value_type x0, value_type a0, value_type x1, value_type a1,
                      value_type& T, std::array<value_type, 4>& g) {
  const value_type v0 = std::sqrt(x0), v1 = std::sqrt(x1);
  const value_type beta = 0.5 * (v0 + v1);
  const value_type alpha = (a0 - a1) / 12;
  const value_type disc = beta * beta + 4 * alpha * D;
  value_type dT_dbeta, dT_dalpha = 0;
  if (disc > 0 && beta + std::sqrt(disc) > 0) {
    const value_type R = std::sqrt(disc), den = beta + R;
    T = 2 * D / den;
    dT_dbeta = -2 * D / (den * den) * (1 + beta / R);
    dT_dalpha = -2 * D / (den * den) * (2 * D / R);
  } else {
    T = 2 * D / beta;
    dT_dbeta = -2 * D / (beta * beta);
  }
  g = {dT_dbeta / (4 * v0), dT_dalpha / 12, dT_dbeta / (4 * v1), -dT_dalpha / 12};
}

}  // namespace

struct Toppra3Core::IpmModel {
  value_type T = 0;
  Vector grad;                                    // gradient of T over columns
  std::vector<std::array<value_type, 16>> hessT;  // per interval over (x_k, a_k, x_k+1, a_k+1)
  std::vector<ModelRow> rows;
  std::vector<RegularizationTerm> terms;  // interleaved indices, see regularizationTerms
};

bool Toppra3Core::evaluateIpmModel(const Vector& x, const Vector& a, IpmModel& model) {
  const Eigen::Index N = m_N;
  Subproblem sp{x, a, SubproblemParams{1.0, 1.0, 0.0}};
  sp.N = N;
  sp.ncols = static_cast<Eigen::Index>(
      std::count_if(m_colOf.begin(), m_colOf.end(), [](Eigen::Index c) { return c >= 0; }));
  sp.wj = m_jerkRegularization;
  sp.wa = m_accelerationRegularization;
  const bool regularize = sp.wj > 0 || sp.wa > 0;
  if (regularize) {
    const std::size_t n = static_cast<std::size_t>(N);
    m_pathJerkStart.resize(n);
    m_pathJerkEnd.resize(n);
    m_ripple.resize(n);
  }
  prepareInteriorCache(x, a, true, true);
  m_f.setZero(sp.ncols);
  model.rows.clear();
  model.T = 0;
  model.hessT.assign(static_cast<std::size_t>(N), {});
  m_rowSink = &model.rows;
  const bool hasJointJerk = !m_jointJerkConstraints.empty();
  const bool hasGeneral = !m_thirdOrderParams.empty();
  for (Eigen::Index k = 0; k < N; ++k) {
    const IntervalModel m = linearizeInterval(sp, k);
    model.T += m.T;
    // Duration Hessian by central differences of the closed-form gradient.
    std::array<value_type, 4> z{flooredX(x, k), a[k], flooredX(x, k + 1), a[k + 1]};
    auto& H = model.hessT[static_cast<std::size_t>(k)];
    for (int w = 0; w < 4; ++w) {
      if (m_colOf[2 * k + w] < 0) continue;
      const value_type h =
          1e-5 * (w % 2 == 0 ? z[w] : std::max(std::abs(z[w]), 1e-3 * (z[0] + z[2]) / m.D));
      if (!(h > 0)) continue;
      std::array<value_type, 4> zp = z, zm = z, gp, gm;
      zp[w] += h;
      zm[w] -= h;
      value_type Tp, Tm;
      durationGradient(m.D, zp[0], zp[1], zp[2], zp[3], Tp, gp);
      durationGradient(m.D, zm[0], zm[1], zm[2], zm[3], Tm, gm);
      for (int i = 0; i < 4; ++i)
        if (m_colOf[2 * k + i] >= 0) H[4 * i + w] = (gp[i] - gm[i]) / (2 * h);
    }
    for (int i = 0; i < 4; ++i)  // symmetrize
      for (int w = 0; w < i; ++w) H[4 * i + w] = H[4 * w + i] = 0.5 * (H[4 * i + w] + H[4 * w + i]);
    if (regularize) setPathJerkModels(k, m);
    addVelocityHullRows(sp, k, m);
    for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p) {
      const SampleModel s = sampleModel(k, p, m);
      if (s.interior) addInteriorRows(sp, k, s, m);
      if (hasJointJerk) addJointJerkRows(sp, k, s, m);
      if (hasGeneral) addThirdOrderRows(sp, k, s, m);
    }
  }
  addKnotRows(sp);
  m_rowSink = nullptr;
  model.grad = m_f;
  if (regularize)
    regularizationTerms(sp, model.terms);
  else
    model.terms.clear();
  // Bounds on the free squared path velocities.
  for (Eigen::Index k = 0; k <= N; ++k) {
    const Eigen::Index col = m_colOf[2 * k];
    if (col < 0) continue;
    const value_type scale = std::max(x[k], xFloor(x, k));
    model.rows.push_back({col, {-1, 0, 0, 0}, std::max(m_xBounds[k][0], 0.0) - x[k], scale});
    if (std::isfinite(m_xUpperAtGridpoints[k]))
      model.rows.push_back({col, {1, 0, 0, 0}, x[k] - m_xUpperAtGridpoints[k], scale});
  }
  return !sp.infeasible && std::isfinite(model.T);
}

ReturnCode Toppra3Core::runInteriorPoint(RefinementState& st, value_type tolT) {
  constexpr value_type kXi = 0.995;        // fraction to the boundary
  constexpr value_type kSmoothing = 1e-3;  // smoothing of the L1 terms, in their units
  constexpr int kMaxIterations = 200;
  constexpr value_type kRelax = 1e-8;
  // Initial barrier parameter relative to the duration per row: a far start (the
  // slowed-down second-order profile) needs a larger one to stay centered.
  const value_type kGamma0 = m_options.method == TOPPRA3Options::Method::InteriorPoint ? 0.1 : 0.01;
  const Eigen::Index N = m_N;
  const Eigen::Index n = static_cast<Eigen::Index>(
      std::count_if(m_colOf.begin(), m_colOf.end(), [](Eigen::Index c) { return c >= 0; }));
  Vector x = st.xbest, a = st.abest;
  IpmModel model, trial;

  // Strictly feasible start: slow down further until every slack is positive.
  bool feasible = false;
  for (int it = 0; it < 30 && !feasible; ++it) {
    if (evaluateIpmModel(x, a, model)) {
      feasible = true;
      for (const ModelRow& r : model.rows) feasible = feasible && r.value <= 0;
    }
    if (!feasible) {
      x *= 0.97;
      a *= 0.97;
    }
  }
  if (!feasible) {
    VEGAM_LOG_DEBUG("interior point: no strictly feasible start");
    return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
  }
  const std::size_t K = model.rows.size();

  // Fixed normalizations of the rows and columns (from the start).
  std::vector<value_type> rowNorm(K);
  Vector sigma(n);
  value_type amax = 0;
  for (Eigen::Index k = 0; k <= N; ++k) amax = std::max(amax, std::abs(a[k]));
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
    const Eigen::Index col = m_colOf[g], k = g / 2;
    if (col < 0) continue;
    sigma[col] = g % 2 == 0 ? std::max(x[k], xFloor(x, k))
                            : std::max(std::abs(a[k]), 0.1 * std::max(amax, 1e-300));
  }
  for (std::size_t r = 0; r < K; ++r) {
    const ModelRow& row = model.rows[r];
    value_type norm = 0;
    for (int w = 0; w < 4; ++w)
      if (row.coef[w] != 0) norm = std::max(norm, std::abs(row.coef[w]) * sigma[row.start + w]);
    rowNorm[r] = norm > 0 ? norm : 1;
  }
  const value_type T0 = model.T;
  const value_type regTime = m_regularizationTime;

  // Smoothed L1 terms (scaled by 1 / T0) with gradient and Gauss-Newton Hessian over
  // scaled columns.
  auto evalReg = [&](const IpmModel& m, const Vector& xv, const Vector& av, Vector* grad,
                     BandedSystem* H) {
    value_type F = 0;
    for (const RegularizationTerm& t : m.terms) {
      if (t.w <= 0) continue;
      value_type r = t.c0;
      for (int i = 0; i < 6; ++i) {
        const Eigen::Index g = t.g0 + i;
        if (t.c[i] != 0 && g < 2 * (N + 1)) r += t.c[i] * (g % 2 == 0 ? xv[g / 2] : av[g / 2]);
      }
      const value_type q = std::sqrt(r * r + kSmoothing * kSmoothing);
      const value_type wt = regTime * t.w / T0;
      F += wt * (q - kSmoothing);
      if (!grad) continue;
      const value_type d1 = wt * r / q, d2 = wt * kSmoothing * kSmoothing / (q * q * q);
      for (int i = 0; i < 6; ++i) {
        const Eigen::Index gi = t.g0 + i;
        if (t.c[i] == 0 || gi >= 2 * (N + 1) || m_colOf[gi] < 0) continue;
        const Eigen::Index ci = m_colOf[gi];
        (*grad)[ci] += d1 * t.c[i] * sigma[ci];
        for (int j = 0; j <= i; ++j) {
          const Eigen::Index gj = t.g0 + j;
          if (t.c[j] == 0 || gj >= 2 * (N + 1) || m_colOf[gj] < 0) continue;
          const Eigen::Index cj = m_colOf[gj];
          H->add(ci, cj, d2 * t.c[i] * t.c[j] * sigma[ci] * sigma[cj]);
        }
      }
    }
    return F;
  };
  auto slacksOf = [&](const IpmModel& m, std::vector<value_type>& s) {
    if (m.rows.size() != K) return false;
    s.resize(K);
    for (std::size_t r = 0; r < K; ++r) {
      // Relax every row slightly (as IPOPT relaxes bounds) so rows that vanish
      // identically at the start, such as hulls at a rest endpoint, have a slack.
      s[r] = kRelax - m.rows[r].value / rowNorm[r];
      if (!(s[r] > 0)) return false;
    }
    return true;
  };
  auto barrier = [&](const IpmModel& m, const Vector& xv, const Vector& av, value_type mu,
                     std::vector<value_type>& s) {
    if (!slacksOf(m, s)) return infty;
    value_type f = m.T / T0 + evalReg(m, xv, av, nullptr, nullptr);
    for (value_type v : s) f -= mu * std::log(v);
    return f;
  };

  std::vector<value_type> s, sTrial, z(K), dz(K), ds(K);
  slacksOf(model, s);
  const value_type F0 = model.T / T0 + evalReg(model, x, a, nullptr, nullptr);
  const value_type eps = tolT;
  value_type mu = std::max(kGamma0 * F0 / static_cast<value_type>(K), 1e-14);
  const value_type muMin = 0.1 * eps * F0 / static_cast<value_type>(K);
  for (std::size_t r = 0; r < K; ++r) z[r] = mu / s[r];

  Vector grad(n), dy(n), xn(N + 1), an(N + 1);
  int it = 0;
  for (; it < kMaxIterations; ++it) {
    ++m_ipmIterations;
    BandedSystem H(n);
    grad.setZero();
    for (Eigen::Index c = 0; c < n; ++c) grad[c] = model.grad[c] * sigma[c] / T0;
    const value_type F = model.T / T0 + evalReg(model, x, a, &grad, &H);
    for (Eigen::Index k = 0; k < N; ++k) {
      const auto& Hk = model.hessT[static_cast<std::size_t>(k)];
      for (int i = 0; i < 4; ++i) {
        const Eigen::Index ci = m_colOf[2 * k + i];
        if (ci < 0) continue;
        for (int j = 0; j <= i; ++j) {
          const Eigen::Index cj = m_colOf[2 * k + j];
          if (cj < 0) continue;
          H.add(ci, cj, Hk[4 * i + j] * sigma[ci] * sigma[cj] / T0);
        }
      }
    }
    for (std::size_t r = 0; r < K; ++r) {
      const ModelRow& row = model.rows[r];
      std::array<value_type, 4> d;
      for (int w = 0; w < 4; ++w)
        d[w] = row.coef[w] != 0 ? row.coef[w] * sigma[row.start + w] / rowNorm[r] : 0.0;
      const value_type wgt = z[r] / s[r], gm = mu / s[r];
      for (int i = 0; i < 4; ++i) {
        if (d[i] == 0) continue;
        grad[row.start + i] += gm * d[i];
        for (int j = 0; j <= i; ++j)
          if (d[j] != 0) H.add(row.start + i, row.start + j, wgt * d[i] * d[j]);
      }
    }
    // Regularize with the smallest delta that factors (nonconvex rows).
    const value_type hnorm = std::max(H.maxAbsRowSum(), 1e-300);
    value_type delta = 0;
    bool factored = H.solve(0, -grad, dy);
    for (int tries = 0; tries < 12 && !factored; ++tries) {
      delta = delta == 0 ? 1e-8 * hnorm : 10 * delta;
      factored = H.solve(delta, -grad, dy);
    }
    if (!factored) break;
    const value_type deltaUsed = delta;
    const value_type dec = -grad.dot(dy);
    const value_type Kmu = static_cast<value_type>(K) * mu;
    if (Kmu <= eps * F && dec <= eps * F) break;
    if (dec <= 1e-2 * Kmu && Kmu > eps * F && deltaUsed <= 1e-4 * hnorm) {
      mu = std::max(muMin, 0.2 * mu);
      continue;
    }
    // Slack and multiplier steps from the linearized rows.
    value_type amaxStep = 1, az = 1;
    for (std::size_t r = 0; r < K; ++r) {
      const ModelRow& row = model.rows[r];
      value_type dc = 0;
      for (int w = 0; w < 4; ++w)
        if (row.coef[w] != 0)
          dc += row.coef[w] * sigma[row.start + w] / rowNorm[r] * dy[row.start + w];
      ds[r] = -dc;
      dz[r] = (mu - s[r] * z[r] + z[r] * dc) / s[r];
      if (ds[r] < 0) amaxStep = std::min(amaxStep, -kXi * s[r] / ds[r]);
      if (dz[r] < 0) az = std::min(az, -kXi * z[r] / dz[r]);
    }
    const value_type f0 = barrier(model, x, a, mu, s);
    value_type step = 0.97 * amaxStep;
    bool accepted = false;
    for (int bt = 0; bt < 30; ++bt, step *= 0.5) {
      xn = x;
      an = a;
      for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
        const Eigen::Index col = m_colOf[g];
        if (col < 0) continue;
        (g % 2 == 0 ? xn : an)[g / 2] += step * sigma[col] * dy[col];
      }
      if (!evaluateIpmModel(xn, an, trial)) continue;
      const value_type f1 = barrier(trial, xn, an, mu, sTrial);
      if (f1 <= f0 - 1e-4 * step * dec) {
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      VEGAM_LOG_DEBUG("interior point: line search failed at iteration " << it);
      break;
    }
    x.swap(xn);
    a.swap(an);
    std::swap(model, trial);
    s.swap(sTrial);
    for (std::size_t r = 0; r < K; ++r) z[r] = std::max(z[r] + az * dz[r], 1e-300);
  }
  VEGAM_LOG_DEBUG("interior point: " << it << " iterations, T " << model.T << " mu " << mu
                                     << " rows " << K << " columns " << n);
  st.xbest = x;
  st.abest = a;
  st.Cbest = objective(x, a);
  st.Vbest = modelViolation(x, a, true);
  st.it += it;
  if (st.Vbest <= kFeasibilityTolerance && st.Cbest <= st.Cfeas) {
    st.xfeas = x;
    st.afeas = a;
    st.Cfeas = st.Cbest;
  }
  st.converged = true;
  return ReturnCode::OK;
}

}  // namespace algorithm
}  // namespace vegam
