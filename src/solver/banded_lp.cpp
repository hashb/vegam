#include "solver/banded_lp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Rows are grouped by start column in SoA layout for SIMD vectorization (see docs/design.md).
namespace vegam {
namespace solver {

namespace {
constexpr int W = BandedLP::kWidth;
constexpr int B = BandedLP::kCostWidth;
static_assert(W <= B, "the kernels pad the problem to kCostWidth columns");
static_assert(W == detail::kKernelWidth && B == detail::kKernelCostWidth,
              "BandedLP bandwidth must match Eigen-free kernel constants");
}  // namespace

void BandedLP::setKernelIsa(detail::KernelIsa isa) { m_ops = &detail::kernelOpsFor(isa); }

void BandedLP::reset(Eigen::Index n) {
  m_n = n;
  m_rows.clear();
  m_absCosts.clear();
  m_hasBounds = false;
}

void BandedLP::setVariableBounds(const Vector& lb, const Vector& ub) {
  if (lb.size() != m_n || ub.size() != m_n || !lb.allFinite() || !ub.allFinite() ||
      !(lb.array() <= ub.array()).all())
    throw std::invalid_argument("BandedLP: invalid variable bounds.");
  m_lb = lb;
  m_ub = ub;
  m_hasBounds = m_n > 0;
}

void BandedLP::addAbsoluteCost(Eigen::Index start, const value_type* coefs, value_type target,
                               value_type weight, int width) {
  if (start < 0 || start >= m_n || width < 1 || width > B || !std::isfinite(weight) || weight < 0 ||
      !std::isfinite(target))
    throw std::invalid_argument("BandedLP: invalid absolute-value cost.");
  if (weight == 0) return;
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index s = std::min(start, nn - B);
  const Eigen::Index offset = start - s;
  AbsoluteCost cost{s, {}, target, weight, B};
  for (int w = 0; w < B; ++w) {
    const Eigen::Index src = w - offset;
    const value_type c = (src >= 0 && src < width) ? coefs[src] : 0.0;
    if (!std::isfinite(c))
      throw std::invalid_argument("BandedLP: non-finite absolute-value cost coefficient.");
    cost.coef[w] = c;
  }
  cost.width = (cost.coef[4] == 0 && cost.coef[5] == 0) ? W : B;
  m_absCosts.push_back(cost);
}

void BandedLP::addRow(Eigen::Index start, const value_type* coefs, value_type rhs) {
  const Eigen::Index nn = nbInternalVars();
  if (start >= 0 && start <= nn - W) {
    m_rows.push_back({start, {coefs[0], coefs[1], coefs[2], coefs[3]}, rhs});
    return;
  }
  const Eigen::Index s = std::min(std::max<Eigen::Index>(start, 0), nn - W);
  const Eigen::Index offset = start - s;
  Row row{s, {}, rhs};
  for (int w = 0; w < W; ++w) {
    const Eigen::Index src = w - offset;
    row.coef[w] = (src >= 0 && src < W) ? coefs[src] : 0.0;
  }
  m_rows.push_back(row);
}

void BandedLP::groupRows() {
  // Counting sort of the rows by start column (stable, O(rows + n)).
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index mBase = m + 2 * K;
  const Eigen::Index mTotal = mBase + (m_hasBounds ? 2 * m_n : 0);
  const Eigen::Index groups = nn - W + 1;
  m_groupBegin.assign(groups + 1, 0);
  for (const Row& row : m_rows) ++m_groupBegin[row.start + 1];
  for (Eigen::Index g = 0; g < groups; ++g) m_groupBegin[g + 1] += m_groupBegin[g];
  m_next.assign(m_groupBegin.begin(), m_groupBegin.end() - 1);
  for (int w = 0; w < W; ++w) m_a[w].resize(m);
  m_b.resize(mTotal);
  for (const Row& row : m_rows) {
    const Eigen::Index dst = m_next[row.start]++;
    for (int w = 0; w < W; ++w) m_a[w][dst] = row.coef[w];
    m_b[dst] = row.rhs;
  }
  // Rows c^T x - t <= d and -c^T x - t <= -d of each absolute-value cost.
  for (Eigen::Index k = 0; k < K; ++k) {
    m_b[m + 2 * k] = m_absCosts[k].target;
    m_b[m + 2 * k + 1] = -m_absCosts[k].target;
  }
  if (m_hasBounds) {
    value_type* bd = m_b.data() + mBase;
    const value_type* lbd = m_lb.data();
    const value_type* ubd = m_ub.data();
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      bd[j] = ubd[j];
      bd[m_n + j] = -lbd[j];
    }
  }
}

void BandedLP::multiply(const Vector& x, Vector& out) const {
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index nn = nbInternalVars();
  out.resize(m + 2 * K + (m_hasBounds ? 2 * m_n : 0));
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  m_ops->multiply(nn, m, K, m_n, m_hasBounds, groups, m_groupBegin.data(), m_a[0].data(),
                  m_a[1].data(), m_a[2].data(), m_a[3].data(), m_absCosts.data(), x.data(),
                  out.data());
}

void BandedLP::multiplyTransposed(const Vector& y, Vector& out) const {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  out.setZero(nn + K);
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  m_ops->multiplyTransposed(nn, m, K, m_n, m_hasBounds, groups, m_groupBegin.data(), m_a[0].data(),
                            m_a[1].data(), m_a[2].data(), m_a[3].data(), m_absCosts.data(),
                            y.data(), out.data());
}

bool BandedLP::factorNormalMatrix(const Vector& d, const Vector& tmp, Vector& rhs) {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const bool hasAbs = K > 0;
  const int Band = hasAbs ? B : W;
  const int Sub = Band - 1;
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  m_L.assign(static_cast<std::size_t>(nn) * Band, 0.0);
  m_invD.resize(static_cast<std::size_t>(nn));
  m_U.resize(static_cast<std::size_t>(nn) * Sub);
  rhs.setZero(nn + (hasAbs ? K : 0));
  if (hasAbs) {
    m_absInvDiag.resize(static_cast<std::size_t>(K));
    m_absOff.resize(static_cast<std::size_t>(K));
    m_absRatio.resize(static_cast<std::size_t>(K));
    return m_ops->factorNormal6(nn, m, K, m_n, m_hasBounds, groups, m_groupBegin.data(),
                                m_a[0].data(), m_a[1].data(), m_a[2].data(), m_a[3].data(),
                                m_absCosts.data(), d.data(), tmp.data(), m_L.data(), m_invD.data(),
                                m_U.data(), m_absInvDiag.data(), m_absOff.data(), m_absRatio.data(),
                                rhs.data());
  }
  return m_ops->factorNormal4(nn, m, 0, m_n, m_hasBounds, groups, m_groupBegin.data(),
                              m_a[0].data(), m_a[1].data(), m_a[2].data(), m_a[3].data(), nullptr,
                              d.data(), tmp.data(), m_L.data(), m_invD.data(), m_U.data(), nullptr,
                              nullptr, nullptr, rhs.data());
}

void BandedLP::solveNormal(Vector& rhs) {
  const Eigen::Index nn = nbInternalVars();
  if (m_absCosts.empty())
    m_ops->solveNormal4(nn, 0, nullptr, nullptr, nullptr, nullptr, m_L.data(), m_U.data(),
                        m_invD.data(), rhs.data());
  else
    m_ops->solveNormal6(nn, nbAbsoluteCosts(), m_absCosts.data(), m_absInvDiag.data(),
                        m_absOff.data(), m_absRatio.data(), m_L.data(), m_U.data(), m_invD.data(),
                        rhs.data());
}

void BandedLP::fusedCorrectorRhsMultiplyTransposed(value_type smu, Vector& out) {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  out.setZero(nn + K);
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  m_ops->fusedCorrectorRhs(nn, m, K, m_n, m_hasBounds, groups, m_groupBegin.data(), m_a[0].data(),
                           m_a[1].data(), m_a[2].data(), m_a[3].data(), m_absCosts.data(),
                           m_ds.data(), m_dy.data(), m_s.data(), m_y.data(), m_tmp.data(),
                           m_z.data(), out.data(), smu);
}

// Gondzio multiple centrality correctors reusing the factored band m_L.
void BandedLP::improveCentrality(value_type mu, value_type sigma, value_type& ap, value_type& ad) {
  const Eigen::Index m = m_s.size();
  const value_type* sd = m_s.data();
  const value_type* yd = m_y.data();
  const value_type* Dd = m_scaling.data();
  value_type* dsd = m_ds.data();
  value_type* dyd = m_dy.data();
  value_type* Adxd = m_Adx.data();
  value_type* tmpd = m_tmp.data();
  constexpr value_type kBetaMin = 0.1;
  constexpr value_type kBetaMax = 10.0;
  const value_type lo_t = kBetaMin * std::max(sigma, 1e-4) * mu;
  for (int corr = 0; corr < m_options.max_correctors; ++corr) {
    const value_type ap_t = std::min(1.0, 1.15 * ap + 0.15);
    const value_type ad_t = std::min(1.0, 1.15 * ad + 0.15);
    const value_type mu_hi = std::max(sigma, 1.0 - 0.5 * (ap_t + ad_t)) * mu;
    const value_type hi_t = kBetaMax * mu_hi;
    const value_type tmax =
        m_ops->centralityTarget(m, sd, yd, dsd, dyd, tmpd, ap_t, ad_t, lo_t, hi_t);
    if (!(tmax > 0) || !std::isfinite(tmax)) break;
    multiplyTransposed(m_tmp, m_ddx);
    m_ddx = -m_ddx;
    solveNormal(m_ddx);
    if (!m_ddx.allFinite()) break;
    multiply(m_ddx, m_Addx);
    const value_type* Addxd = m_Addx.data();
    value_type ap_try, ad_try;
    m_ops->centralityStep(m, Addxd, sd, yd, dsd, dyd, Dd, tmpd, ap_try, ad_try);
    if (!std::isfinite(ap_try) || !std::isfinite(ad_try)) break;
    const value_type min_cur = std::min(ap, ad);
    const value_type min_new = std::min(ap_try, ad_try);
    if (!(min_new >= std::max(1.05 * min_cur, min_cur + 0.02) && ap_try >= 0.95 * ap &&
          ad_try >= 0.95 * ad))
      break;
    m_dx += m_ddx;
#pragma omp simd
    for (Eigen::Index i = 0; i < m; ++i) {
      const value_type a = Addxd[i];
      Adxd[i] += a;
      dsd[i] -= a;
      dyd[i] += Dd[i] * a + tmpd[i];
    }
    ap = ap_try;
    ad = ad_try;
    if (std::min(ap, ad) >= 0.80) break;
  }
}

BandedLP::Status BandedLP::solve(const Vector& f_in, Vector& x_out, WarmStart* warm) {
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index m = nbRows() + 2 * K + (m_hasBounds ? 2 * m_n : 0);
  m_iterations = 0;
  if (m_n == 0) return Status::Optimal;
  if (m == 0) return Status::NumericalFailure;
  groupRows();
  const Eigen::Index nn = nbInternalVars();
  const Vector& b = m_b;
  m_f.setZero(nn + K);
  m_x.setZero(nn + K);
  Vector& f = m_f;
  Vector& x = m_x;
  f.head(m_n) = f_in;
  const bool useWarm =
      warm != nullptr && warm->valid() && warm->x.size() == m_n && warm->s.size() == m;
  if (useWarm)
    x.head(m_n) = warm->x;
  else if (x_out.size() == m_n)
    x.head(m_n) = x_out;
  for (Eigen::Index k = 0; k < K; ++k) {
    const value_type* c = m_absCosts[k].coef.data();
    value_type v = -m_absCosts[k].target;
    for (int w = 0; w < B; ++w) v += c[w] * x[m_absCosts[k].start + w];
    const value_type w = m_absCosts[k].weight;
    x[nn + k] = std::abs(v) + std::min(1.0, std::max(1e-4, 2e-2 / w));
    f[nn + k] = w;
  }

  multiply(x, m_Ax);
  if (useWarm) {
    // Shifted primal-dual warm start (HALO-LP / ODYN-style): preserve active-set
    // scaling while shifting s, y away from zero by the initial residual magnitude
    // so the normal equations stay well-conditioned.
    value_type rp0 = 0;
    for (Eigen::Index i = 0; i < m; ++i) rp0 = std::max(rp0, m_Ax[i] - b[i]);
    m_y.resize(m);
    for (Eigen::Index i = 0; i < m; ++i) m_y[i] = std::max(warm->y[i], 0.0);
    multiplyTransposed(m_y, m_rd);
    m_rd += f;
    const value_type rd0 = m_rd.cwiseAbs().maxCoeff();
    const value_type tau = std::min<value_type>(1.0, std::max<value_type>({1e-4, rp0, rd0}));
    m_s.resize(m);
    for (Eigen::Index i = 0; i < m; ++i) {
      value_type si = std::max(b[i] - m_Ax[i], tau);
      value_type yi = std::max(warm->y[i], tau);
      // Bound initial D_i = y_i / s_i to keep the first LDL^T well-conditioned.
      if (yi > 1e6 * si) si = yi * 1e-6;
      if (si > 1e6 * yi) yi = si * 1e-6;
      m_s[i] = si;
      m_y[i] = yi;
    }
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type w = m_absCosts[k].weight;
      const Eigen::Index i1 = nbRows() + 2 * k, i2 = i1 + 1;
      const value_type y1 = std::min(std::max(warm->y[i1], 0.05 * w), 0.95 * w);
      m_y[i1] = y1;
      m_y[i2] = w - y1;
    }
  } else {
    m_s = (b - m_Ax).cwiseMax(1e-2);
    m_y.resize(m);
    const Eigen::Index mRows = nbRows();
    const Eigen::Index mBase = mRows + 2 * K;
    for (Eigen::Index i = 0; i < mRows; ++i)
      m_y[i] = std::min<value_type>(1.0, std::max<value_type>(1e-3, 0.1 / m_s[i]));
    for (Eigen::Index i = mBase; i < m; ++i)
      m_y[i] = std::min<value_type>(1.0, std::max<value_type>(1e-3, 0.1 / m_s[i]));
    // Start with y1 = y2 = w / 2 so y1 + y2 = w holds from iteration 0.
    for (Eigen::Index k = 0; k < K; ++k)
      m_y[mRows + 2 * k] = m_y[mRows + 2 * k + 1] = 0.5 * m_absCosts[k].weight;
  }
  const value_type bnorm = b.cwiseAbs().maxCoeff();
  const value_type fnorm = f.cwiseAbs().maxCoeff();
  const bool feasibilityOnly = (fnorm == 0 && K == 0);
  const value_type tol = m_options.tolerance;
  Vector& D = m_scaling;

  Status status = Status::MaxIterations;
  value_type rp_best = infty;
  int rp_stalled = 0;
  bool rowsUnconverged = false;
  m_rp.resize(m);
  m_tmp.resize(m);
  m_dy.resize(m);
  m_ds.resize(m);
  m_z.resize(m);
  m_Adx.resize(m);
  D.resize(m);
  value_type *rpd = m_rp.data(), *sd = m_s.data(), *yd = m_y.data(), *Dd = D.data(),
             *tmpd = m_tmp.data(), *dyd = m_dy.data(), *dsd = m_ds.data(), *Axd = m_Ax.data();
  const value_type* bd = b.data();
  // Predictor RHS simplifies: rd + A^T (D rp - y) = f + A^T D rp.
  for (; m_iterations < m_options.max_iterations; ++m_iterations) {
    value_type gap, rp;
    m_ops->preparePredictor(m, Axd, sd, yd, bd, rpd, Dd, tmpd, gap, rp);
    const value_type mu = gap / m;
    const value_type fx = f.dot(x);
    if (rp < 0.9 * rp_best) {
      rp_best = rp;
      rp_stalled = 0;
    } else if ((rp > tol * (1 + bnorm) || rowsUnconverged) && ++rp_stalled >= 8) {
      status = Status::NumericalFailure;
      break;
    }
    if (feasibilityOnly && rp <= tol * (1 + bnorm)) {
      multiply(x, m_Ax);
      bool feasOk = true;
      for (Eigen::Index i = 0; i < m; ++i) {
        const value_type ax = Axd[i];
        if (ax - bd[i] > tol * (1 + std::abs(bd[i]) + std::abs(ax))) {
          feasOk = false;
          break;
        }
      }
      if (feasOk) {
        status = Status::Optimal;
        break;
      }
      for (Eigen::Index i = 0; i < m; ++i) {
        const value_type r = Axd[i] + sd[i] - bd[i];
        rpd[i] = r;
        tmpd[i] = Dd[i] * r;
      }
    }
    if (rp <= tol * (1 + bnorm) && gap <= tol * (1 + std::abs(fx))) {
      multiplyTransposed(m_y, m_rd);
      m_rd += f;
      const value_type rd = m_rd.cwiseAbs().maxCoeff();
      const bool dualConverged =
          rd <= tol * (1 + fnorm) ||
          (rd <= 1e-2 * (1 + fnorm) && gap <= 1e-3 * tol * (1 + std::abs(fx)));
      // Verify per-row primal residuals (global bnorm can mask small rows) and
      // recompute A*x directly to catch incremental drift before accepting.
      if (dualConverged) {
        rowsUnconverged = false;
        for (Eigen::Index i = 0; i < m; ++i)
          if (std::abs(rpd[i]) > tol * (1 + std::abs(bd[i]) + std::abs(Axd[i]))) {
            rowsUnconverged = true;
            break;
          }
        if (!rowsUnconverged) {
          multiply(x, m_Ax);
          const value_type rpTol = tol * (1 + bnorm);
          for (Eigen::Index i = 0; i < m; ++i) {
            const value_type ax = Axd[i];
            const value_type ar = std::abs(ax + sd[i] - bd[i]);
            if (ar > rpTol || ar > tol * (1 + std::abs(bd[i]) + std::abs(ax))) {
              rowsUnconverged = true;
              break;
            }
          }
          if (!rowsUnconverged) {
            status = Status::Optimal;
            break;
          }
          // Refresh residuals and predictor RHS only when drift was detected.
          for (Eigen::Index i = 0; i < m; ++i) {
            const value_type r = Axd[i] + sd[i] - bd[i];
            rpd[i] = r;
            tmpd[i] = Dd[i] * r;
          }
        }
      }
    }

    if (!factorNormalMatrix(D, m_tmp, m_dx)) {
      status = Status::NumericalFailure;
      break;
    }

    // Predictor (affine scaling) direction: A^T (D rp) was fused into factorNormalMatrix.
    m_dx = -m_f - m_dx;
    solveNormal(m_dx);
    if (!m_dx.allFinite()) {
      status = Status::NumericalFailure;
      break;
    }
    multiply(m_dx, m_Adx);
    value_type ap_aff, ad_aff, S1, S2, S3;
    m_ops->affineStep(m, m_Adx.data(), rpd, sd, yd, dyd, dsd, ap_aff, ad_aff, S1, S2, S3);
    const value_type mu_aff = (gap + ap_aff * S1 + ad_aff * S2 + ap_aff * ad_aff * S3) / m;
    const value_type mu_ratio = mu > 0 ? std::min(1.0, std::max(0.0, mu_aff / mu)) : 0.0;
    const value_type sigma = mu_ratio * mu_ratio * mu_ratio;

    // Corrector: S^-1 r_c = z = y + c with c = (ds_aff * dy_aff - sigma mu) / s,
    // and the right-hand side is rd + A^T (D rp - z) = f + A^T (D rp - c).
    fusedCorrectorRhsMultiplyTransposed(sigma * mu, m_dx);
    m_dx = -m_f - m_dx;
    solveNormal(m_dx);
    if (!m_dx.allFinite()) {
      status = Status::NumericalFailure;
      break;
    }
    multiply(m_dx, m_Adx);
    value_type ap, ad;
    m_ops->correctorStep(m, m_Adx.data(), rpd, Dd, sd, yd, m_z.data(), dyd, dsd, ap, ad);
    if (!std::isfinite(ap) || !std::isfinite(ad)) {
      status = Status::NumericalFailure;
      break;
    }

    if (m_options.max_correctors > 0 && std::min(ap, ad) < 0.65 && mu > 0)
      improveCentrality(mu, sigma, ap, ad);
    x += ap * m_dx;
    m_ops->updateStep(m, m_Adx.data(), dsd, dyd, ap, ad, Axd, sd, yd);
    if (!x.allFinite()) {
      status = Status::NumericalFailure;
      break;
    }
  }
  x_out = x.head(m_n);
  if (warm != nullptr && status == Status::Optimal) {
    warm->x = x_out;
    warm->s = m_s;
    warm->y = m_y;
  }
  return status;
}

}  // namespace solver
}  // namespace vegam
