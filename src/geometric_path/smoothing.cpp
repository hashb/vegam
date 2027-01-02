#include <vegam/geometric_path/smoothing.hpp>

#include "tolerances.hpp"

#include "poly_extrema.hpp"
#include "path_columns.hpp"
#include "poly_shift.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {

namespace {

// Symmetric positive definite band matrix with half-bandwidth kW, stored as
// m_band[i * (kW + 1) + d] = A(i, i - d).
class BandMatrix {
 public:
  static constexpr int kW = 2;
  explicit BandMatrix(Eigen::Index n) : m_n(n), m_band(n * (kW + 1), 0.0) {}
  value_type& operator()(Eigen::Index i, Eigen::Index j) {
    if (i < j) std::swap(i, j);
    return m_band[i * (kW + 1) + (i - j)];
  }
  value_type operator()(Eigen::Index i, Eigen::Index j) const {
    if (i < j) std::swap(i, j);
    return m_band[i * (kW + 1) + (i - j)];
  }
  void multiply(const Vector& x, Vector& y) const {
    y.setZero(m_n);
    for (Eigen::Index i = 0; i < m_n; ++i)
      for (Eigen::Index j = std::max<Eigen::Index>(0, i - kW); j <= std::min(m_n - 1, i + kW); ++j)
        y[i] += (*this)(i, j) * x[j];
  }
  bool factor() {
    for (Eigen::Index j = 0; j < m_n; ++j) {
      const Eigen::Index i0 = std::max<Eigen::Index>(0, j - kW);
      value_type s = (*this)(j, j);
      for (Eigen::Index k = i0; k < j; ++k) s -= (*this)(j, k) * (*this)(j, k);
      if (!(s > 0)) return false;
      (*this)(j, j) = std::sqrt(s);
      for (Eigen::Index i = j + 1; i <= std::min(m_n - 1, j + kW); ++i) {
        value_type t = (*this)(i, j);
        for (Eigen::Index k = std::max(i0, i - kW); k < j; ++k) t -= (*this)(i, k) * (*this)(j, k);
        (*this)(i, j) = t / (*this)(j, j);
      }
    }
    return true;
  }
  void copyFrom(const BandMatrix& other) {
    m_n = other.m_n;
    m_band = other.m_band;
  }
  // Fallback diagonal regularization for closely spaced breakpoints.
  bool factorRegularized(std::vector<value_type>& original) {
    original = m_band;
    if (factor()) return true;
    for (value_type reg = 1e-12; reg <= 1.0; reg *= 100.0) {
      m_band = original;
      for (Eigen::Index i = 0; i < m_n; ++i) {
        value_type& diag = (*this)(i, i);
        diag += reg * (diag > 0 ? diag : value_type(1));
      }
      if (factor()) return true;
    }
    return false;
  }
  void solve(Vector& b) const {
    for (Eigen::Index i = 0; i < m_n; ++i) {
      value_type v = b[i];
      for (Eigen::Index k = std::max<Eigen::Index>(0, i - kW); k < i; ++k)
        v -= (*this)(i, k) * b[k];
      b[i] = v / (*this)(i, i);
    }
    for (Eigen::Index i = m_n - 1; i >= 0; --i) {
      value_type v = b[i];
      for (Eigen::Index k = i + 1; k <= std::min(m_n - 1, i + kW); ++k) v -= (*this)(k, i) * b[k];
      b[i] = v / (*this)(i, i);
    }
  }

 private:
  Eigen::Index m_n;
  std::vector<value_type> m_band;
};

// Discrete L2-weighted second-derivative rows (preserving end slopes v0, v1).
struct D2Rows {
  struct Row {
    Eigen::Index k;  // first sample of the row
    value_type c[3];
    value_type constant;
  };
  std::vector<Row> rows;
  D2Rows(const Vector& s, value_type v0, value_type v1) {
    const Eigen::Index M = s.size() - 1;
    const value_type h0 = s[1] - s[0], h1 = s[M] - s[M - 1];
    rows.push_back({0, {-2 / (h0 * h0), 2 / (h0 * h0), 0}, -2 * v0 / h0});
    for (Eigen::Index k = 1; k < M; ++k) {
      const value_type a = s[k] - s[k - 1], b = s[k + 1] - s[k];
      const value_type w = std::sqrt(0.5 * (a + b));
      rows.push_back({k - 1, {2 * w / (a * (a + b)), -2 * w / (a * b), 2 * w / (b * (a + b))}, 0});
    }
    // Keep all three entries inside the sample vector, including the zero
    // padding. Padding at the right would still read sample M + 1.
    rows.push_back({M - 2, {0, 2 / (h1 * h1), -2 / (h1 * h1)}, 2 * v1 / h1});
    const value_type we = std::sqrt(0.5 * h0), wl = std::sqrt(0.5 * h1);
    for (int i = 0; i < 3; ++i) rows.front().c[i] *= we;
    rows.front().constant *= we;
    for (int i = 0; i < 3; ++i) rows.back().c[i] *= wl;
    rows.back().constant *= wl;
  }
};

// Minimize 0.5 |D2 (q + d)|^2 over the interior deviations lb <= d_k <= ub,
// with d_0 = d_M = 0 (projected Newton method with Bertsekas Armijo search).
Vector smoothJoint(const D2Rows& D2, const Vector& q, const Vector& lb, const Vector& ub,
                   const PathSmoothingOptions& options) {
  const Eigen::Index M = q.size() - 1, n = M - 1;  // free variables 1..M-1
  Vector d = Vector::Zero(M + 1);
  if (n < 1) return d;
  BandMatrix H(n);
  Vector g = Vector::Zero(n);
  for (const D2Rows::Row& row : D2.rows) {
    value_type r0 = row.constant;
    for (int a = 0; a < 3; ++a) r0 += row.c[a] * q[row.k + a];
    for (int a = 0; a < 3; ++a) {
      const Eigen::Index i = row.k + a - 1;  // free index of sample k + a
      if (i < 0 || i >= n) continue;
      g[i] += row.c[a] * r0;
      for (int b = 0; b < 3; ++b) {
        const Eigen::Index j = row.k + b - 1;
        if (j < 0 || j >= n || j > i) continue;
        H(i, j) += row.c[a] * row.c[b];
      }
    }
  }
  const value_type gscale = std::max(1e-300, g.cwiseAbs().maxCoeff());
  Vector z = Vector::Zero(n).cwiseMax(lb).cwiseMin(ub);
  Vector r(n), p(n), znew(n), step(n), Hs(n);
  std::vector<char> active(static_cast<std::size_t>(n));
  BandMatrix K(n);
  std::vector<value_type> backup;
  backup.reserve(static_cast<std::size_t>(n * (BandMatrix::kW + 1)));
  // Projected Armijo search using df = r^T step + 0.5 step^T H step to avoid cancellation.
  auto lineSearch = [&](const Vector& dirVec, value_type initAlpha, int maxSteps) -> bool {
    value_type alpha = initAlpha;
    for (int ls = 0; ls < maxSteps; ++ls, alpha *= 0.5) {
      znew = (z + alpha * dirVec).cwiseMax(lb).cwiseMin(ub);
      step = znew - z;
      const value_type dir = r.dot(step);
      if (!(dir < 0)) continue;
      H.multiply(step, Hs);
      const value_type df = dir + 0.5 * step.dot(Hs);
      if (df <= 1e-4 * dir) {
        z = znew;
        return true;
      }
    }
    return false;
  };
  for (int it = 0; it < options.max_iterations; ++it) {
    H.multiply(z, r);
    r += g;
    value_type pg = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type span = ub[i] - lb[i];
      const std::size_t iu = static_cast<std::size_t>(i);
      if (!(span > 0)) {
        active[iu] = 1;
      } else {
        const value_type eps = 0.5e-12 * span;
        active[iu] =
            ((z[i] <= lb[i] + eps && r[i] > 0) || (z[i] >= ub[i] - eps && r[i] < 0)) ? 1 : 0;
      }
      if (!active[iu]) pg = std::max(pg, std::abs(r[i]));
    }
    if (pg <= options.tolerance * gscale) break;
    K.copyFrom(H);
    for (Eigen::Index i = 0; i < n; ++i) {
      if (!active[static_cast<std::size_t>(i)]) continue;
      for (Eigen::Index j = std::max<Eigen::Index>(0, i - BandMatrix::kW);
           j <= std::min(n - 1, i + BandMatrix::kW); ++j)
        K(i, j) = (i == j) ? 1 : 0;
    }
    bool accepted = false;
    if (K.factorRegularized(backup)) {
      p = -r;
      for (Eigen::Index i = 0; i < n; ++i)
        if (active[static_cast<std::size_t>(i)]) p[i] = 0;
      K.solve(p);
      if (p.allFinite()) accepted = lineSearch(p, 1.0, 30);
    }
    // Projected Cauchy fallback if the Newton step failed.
    if (!accepted) {
      for (Eigen::Index i = 0; i < n; ++i) p[i] = active[static_cast<std::size_t>(i)] ? 0.0 : -r[i];
      H.multiply(p, Hs);
      const value_type denom = p.dot(Hs);
      const value_type alpha0 = (denom > 0 && std::isfinite(denom)) ? p.squaredNorm() / denom : 1.0;
      accepted = lineSearch(p, alpha0, 40);
    }
    if (!accepted) break;
  }
  d.segment(1, n) = z;
  return d;
}

// Exact per-interval peak |p(s)| of a piecewise cubic, per joint.
Matrix intervalPeaks(const Matrices& coefficients, const Vector& samples) {
  const Eigen::Index dof = coefficients.empty() ? 0 : coefficients[0].cols();
  Matrix peaks = Matrix::Zero(samples.size() - 1, dof);
  for (Eigen::Index k = 0; k + 1 < samples.size(); ++k) {
    const value_type h = samples[k + 1] - samples[k];
    const Matrix& c = coefficients[k];
    for (Eigen::Index j = 0; j < dof; ++j) {
      const auto extrema = detail::polyExtrema(c.col(j), h);
      peaks(k, j) = std::max(std::abs(extrema.first), std::abs(extrema.second));
    }
  }
  return peaks;
}

// Scale a 1D piecewise cubic correction (4 x M) down so |p(s)| <= budget everywhere.
void boundDeviation1D(Eigen::Matrix<value_type, 4, Eigen::Dynamic>& corr, const Vector& samples,
                      value_type budget) {
  value_type peak = 0;
  for (Eigen::Index k = 0; k + 1 < samples.size(); ++k) {
    const auto extrema = detail::polyExtrema(corr.col(k), samples[k + 1] - samples[k]);
    peak = std::max({peak, std::abs(extrema.first), std::abs(extrema.second)});
  }
  const value_type f = budget <= 0     ? value_type(0)
                       : peak > budget ? budget / peak * (1 - 1e-12)
                                       : value_type(1);
  if (f != 1) corr *= f;
}

// Scale each joint of the cubic correction down so that it stays within
// budget[j] between the samples as well.
void boundDeviation(Matrices& coefficients, const Vector& samples, const Vector& budget) {
  const Vector peak = intervalPeaks(coefficients, samples).colwise().maxCoeff();
  for (Eigen::Index j = 0; j < budget.size(); ++j) {
    const value_type f = budget[j] <= 0        ? 0
                         : peak[j] > budget[j] ? budget[j] / peak[j] * (1 - 1e-12)
                                               : 1;
    for (Matrix& c : coefficients) c.col(j) *= f;
  }
}

// A custom path need not be a cubic spline through the smoothing samples.
// Add the bounded correction to it rather than replacing that baseline.
class CorrectedPath : public GeometricPath {
 public:
  CorrectedPath(GeometricPathPtr path, std::shared_ptr<PiecewisePolyPath> correction)
      : GeometricPath(path->configSize(), path->dof()),
        m_path(std::move(path)),
        m_correction(std::move(correction)) {}

  Vector evalSingle(value_type s, int order) const override {
    Vector out(order == 0 ? m_configSize : m_dof);
    evalInto(s, order, out);
    return out;
  }
  void evalInto(value_type s, int order, Eigen::Ref<Vector> out) const override {
    if (order < 0) throw std::invalid_argument("order must be non-negative.");
    if (!std::isfinite(s))
      throw std::invalid_argument("GeometricPath: path position must be finite.");
    const Eigen::Index expected = order == 0 ? m_configSize : m_dof;
    if (out.size() != expected)
      throw std::invalid_argument("GeometricPath::evalInto: output buffer size mismatch.");
    m_path->evalInto(s, order, out);
    if (order > m_correction->degree()) return;
    const auto& breaks = m_correction->breakpoints();
    if (s < breaks.front() || s > breaks.back()) {
      if (order > 0) return;
      s = std::clamp(s, breaks.front(), breaks.back());
    }
    const auto it = std::upper_bound(breaks.begin() + 1, breaks.end() - 1, s);
    const std::size_t seg = static_cast<std::size_t>(it - breaks.begin()) - 1;
    const value_type tau = s - breaks[seg];
    const value_type* segData = m_correction->segmentCoefficients(seg).data();
    const int deg = m_correction->degree();
    const Eigen::Index rows = static_cast<Eigen::Index>(deg) + 1;
    value_type* dst = out.data();
    if (rows == 4) {
      switch (order) {
        case 0:
          for (Eigen::Index j = 0; j < m_dof; ++j) {
            const value_type* col = segData + j * 4;
            dst[j] += ((col[0] * tau + col[1]) * tau + col[2]) * tau + col[3];
          }
          return;
        case 1:
          for (Eigen::Index j = 0; j < m_dof; ++j) {
            const value_type* col = segData + j * 4;
            dst[j] += ((3 * col[0]) * tau + 2 * col[1]) * tau + col[2];
          }
          return;
        case 2:
          for (Eigen::Index j = 0; j < m_dof; ++j) {
            const value_type* col = segData + j * 4;
            dst[j] += (6 * col[0]) * tau + 2 * col[1];
          }
          return;
        default:
          for (Eigen::Index j = 0; j < m_dof; ++j) dst[j] += 6 * segData[j * 4];
          return;
      }
    }
    const int terms = deg + 1 - order;
    for (Eigen::Index j = 0; j < m_dof; ++j) {
      const value_type* col = segData + j * rows;
      value_type v = 0;
      for (int k = 0; k < terms; ++k) {
        value_type scale = 1;
        for (int r = 0; r < order; ++r) scale *= static_cast<value_type>(deg - k - r);
        v = v * tau + scale * col[k];
      }
      dst[j] += v;
    }
  }
  Vectors eval(const Vector& s, int order) const override {
    Vectors out;
    evalInto(s, order, out);
    return out;
  }
  void evalInto(const Vector& s, int order, Vectors& out) const override {
    m_path->evalInto(s, order, out);
    const Vectors correction = m_correction->eval(s, order);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] += correction[i];
  }
  void evalColumns(const Vector& s, int order, Eigen::Ref<Matrix> out) const override {
    m_path->evalColumns(s, order, out);
    Matrix correction(out.rows(), out.cols());
    m_correction->evalColumns(s, order, correction);
    out += correction;
  }
  Bound pathInterval() const override { return m_path->pathInterval(); }

 private:
  GeometricPathPtr m_path;
  std::shared_ptr<PiecewisePolyPath> m_correction;
};

// Joints with tolerance > 0 whose q' or q'' jumps at a breakpoint (throws if discontinuous).
std::vector<char> nonC2Joints(const PiecewisePolyPath& path, const Vector& tol) {
  constexpr value_type kRelativeJump = 1e-9;
  const Matrices coefficients = detail::segmentMatrices(path);
  const Eigen::Index dof = tol.size(), rows = coefficients[0].rows();
  const int orders = static_cast<int>(std::min<Eigen::Index>(3, rows));
  std::vector<Matrix> error(orders, Matrix::Zero(coefficients.size(), dof));
  Matrix scale = Matrix::Zero(orders, dof);
  for (std::size_t k = 1; k < coefficients.size(); ++k) {
    const value_type h = path.breakpoints()[k] - path.breakpoints()[k - 1];
    const Matrix left = detail::shiftPolynomial(coefficients[k - 1], h);
    // Absolute coefficients bound the cancellation error when evaluating the
    // left-hand limit, including paths with large coefficients or short spans.
    const Matrix magnitude = detail::shiftPolynomial(coefficients[k - 1].cwiseAbs(), h);
    const Matrix& right = coefficients[k];
    for (int order = 0; order < orders; ++order) {
      const Eigen::Index row = rows - 1 - order;
      error[order].row(k) = (left.row(row) - right.row(row)).cwiseAbs();
      scale.row(order) = scale.row(order).cwiseMax(magnitude.row(row) + right.row(row).cwiseAbs());
    }
  }
  std::vector<char> jumps(static_cast<std::size_t>(dof), 0);
  for (Eigen::Index j = 0; j < dof; ++j) {
    if (tol[j] <= 0) continue;
    for (int order = 0; order < orders; ++order) {
      if (!(error[order].col(j).maxCoeff() > kRelativeJump * scale(order, j))) continue;
      if (order == 0)
        throw std::invalid_argument(
            "smoothPath: the input path must be continuous at its breakpoints.");
      jumps[static_cast<std::size_t>(j)] = 1;
    }
  }
  return jumps;
}

// Merge samples with path breakpoints, dropping samples within 1e-3 of local spacing
// of a breakpoint to avoid ill-conditioned tiny QP intervals.
Vector mergeBreakpoints(const Vector& s, const std::vector<value_type>& breaks) {
  constexpr value_type kSnap = 1e-3;
  const value_type roundoff = 32 * std::numeric_limits<value_type>::epsilon() *
                              std::max({value_type(1), std::abs(s[0]), std::abs(s[s.size() - 1])});
  // Sorted union, keeping the breakpoint when both have the same position.
  std::vector<value_type> all;
  std::vector<char> isBreak;
  all.reserve(s.size() + breaks.size());
  isBreak.reserve(s.size() + breaks.size());
  Eigen::Index i = 0;
  for (value_type b : breaks) {
    for (; i < s.size() && s[i] < b; ++i) {
      all.push_back(s[i]);
      isBreak.push_back(0);
    }
    if (i < s.size() && s[i] == b) ++i;
    all.push_back(b);
    isBreak.push_back(1);
  }
  const std::size_t n = all.size();
  // Positions of the neighboring samples of each sample (the interval ends
  // when there are none), to measure the local sample spacing.
  std::vector<value_type> nextSample(n, all.back());
  for (std::size_t m = n, next = n; m-- > 0;) {
    if (next < n) nextSample[m] = all[next];
    if (!isBreak[m]) next = m;
  }
  std::vector<value_type> merged;
  merged.reserve(n);
  value_type previousSample = all.front();
  for (std::size_t m = 0; m < n; ++m) {
    if (isBreak[m]) {
      merged.push_back(all[m]);
      continue;
    }
    const value_type h = std::min(all[m] - previousSample, nextSample[m] - all[m]);
    const value_type snap = std::max(kSnap * h, roundoff);
    previousSample = all[m];
    // The nearest breakpoints are the adjacent entries of the union.
    if ((m > 0 && isBreak[m - 1] && all[m] - all[m - 1] <= snap) ||
        (m + 1 < n && isBreak[m + 1] && all[m + 1] - all[m] <= snap))
      continue;
    merged.push_back(all[m]);
  }
  return Eigen::Map<const Vector>(merged.data(), merged.size());
}

struct SmoothingBounds {
  Vector tol;
  Vector lo, hi;
  bool anyBounds = false;
};

SmoothingBounds validateBounds(Eigen::Index dof, const Vector& tolerance,
                               const PathSmoothingOptions& options) {
  if (options.samples < 0) throw std::invalid_argument("smoothPath: samples must not be negative.");
  if (options.max_iterations < 0)
    throw std::invalid_argument("smoothPath: max_iterations must not be negative.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument("smoothPath: solver tolerance must be finite and non-negative.");
  SmoothingBounds b;
  if (tolerance.size() == 1)
    b.tol = Vector::Constant(dof, tolerance[0]);
  else if (tolerance.size() == dof)
    b.tol = tolerance;
  else
    throw std::invalid_argument("smoothPath: tolerance must have size 1 or dof.");
  if (!b.tol.allFinite() || (b.tol.array() < 0).any())
    throw std::invalid_argument("smoothPath: tolerance must be finite and non-negative.");

  if (options.lower_bound.size() != 0 && options.lower_bound.size() != dof)
    throw std::invalid_argument("smoothPath: lower_bound must be empty or have size dof.");
  if (options.upper_bound.size() != 0 && options.upper_bound.size() != dof)
    throw std::invalid_argument("smoothPath: upper_bound must be empty or have size dof.");
  if ((options.lower_bound.size() != 0 && options.lower_bound.hasNaN()) ||
      (options.upper_bound.size() != 0 && options.upper_bound.hasNaN()))
    throw std::invalid_argument("smoothPath: position bounds must not contain NaN.");
  b.lo = options.lower_bound.size() ? options.lower_bound : Vector::Constant(dof, -infty);
  b.hi = options.upper_bound.size() ? options.upper_bound : Vector::Constant(dof, infty);
  for (Eigen::Index j = 0; j < dof; ++j) {
    if (!(b.lo[j] <= b.hi[j]) || b.lo[j] == infty || b.hi[j] == -infty)
      throw std::invalid_argument("smoothPath: lower_bound must not exceed upper_bound.");
    if (std::isfinite(b.lo[j]) || std::isfinite(b.hi[j])) b.anyBounds = true;
  }
  return b;
}

Vector smoothingSamples(const GeometricPath& path, const PiecewisePolyPath* pp,
                        const Vector& samplesIn, const PathSmoothingOptions& options) {
  const Bound I = path.pathInterval();
  Vector s = samplesIn;
  if (s.size() == 0) {
    int M = options.samples;
    if (M <= 0) {
      M = 200;
      if (pp) M = std::max<int>(M, 20 * static_cast<int>(pp->numSegments()));
    }
    s = Vector::LinSpaced(M + 1, I(0), I(1));
  }
  const value_type endTol = detail::kNearlyZero * (I(1) - I(0));
  if (s.size() < 2 || !s.allFinite() || std::abs(s[0] - I(0)) > endTol ||
      std::abs(s[s.size() - 1] - I(1)) > endTol ||
      ((s.tail(s.size() - 1) - s.head(s.size() - 1)).array() <= 0).any())
    throw std::invalid_argument(
        "smoothPath: samples must be strictly increasing and span the path interval.");
  s[0] = I(0);
  s[s.size() - 1] = I(1);
  if (((s.tail(s.size() - 1) - s.head(s.size() - 1)).array() <= 0).any())
    throw std::invalid_argument("smoothPath: interior samples must lie inside the path interval.");
  if (pp) s = mergeBreakpoints(s, pp->breakpoints());
  return s;
}

void checkEndpointsWithinBounds(const GeometricPath& path, const SmoothingBounds& b) {
  const Bound I = path.pathInterval();
  const Vector q0 = path.evalSingle(I(0), 0), q1 = path.evalSingle(I(1), 0);
  for (Eigen::Index j = 0; j < q0.size(); ++j) {
    const value_type scale = std::max({value_type(1), std::abs(q0[j]), std::abs(q1[j])});
    const value_type eps = 1e-12 * scale;
    if (q0[j] < b.lo[j] - eps || q0[j] > b.hi[j] + eps || q1[j] < b.lo[j] - eps ||
        q1[j] > b.hi[j] + eps)
      throw std::invalid_argument(
          "smoothPath: path endpoints must lie within the joint position bounds.");
  }
}

// Polynomial piece of `pp` on each sample interval, expanded about the
// interval start (padded to `degree`).
Matrices originalPieces(const PiecewisePolyPath& pp, const Vector& samples, Eigen::Index degree) {
  Matrices pieces(samples.size() - 1, Matrix::Zero(degree + 1, pp.dof()));
  std::size_t segment = 0;
  for (Eigen::Index k = 0; k + 1 < samples.size(); ++k) {
    while (segment + 1 < pp.numSegments() && samples[k] >= pp.breakpoints()[segment + 1]) ++segment;
    const Matrix original = detail::shiftPolynomial(pp.segmentCoefficients(segment),
                                                    samples[k] - pp.breakpoints()[segment]);
    pieces[k].bottomRows(original.rows()) = original;
  }
  return pieces;
}

struct SmoothingProblem {
  const GeometricPath& path;
  const PiecewisePolyPath* poly;
  const PathSmoothingOptions& options;
  SmoothingBounds bounds;
  std::vector<char> resample;
  Vector s;
  Vector v0, v1;
  Eigen::Index degree;
  Vector budget;
  Vectors q;

  Eigen::Index intervals() const { return s.size() - 1; }
  Vector jointSamples(Eigen::Index j) const {
    Vector qj(s.size());
    for (Eigen::Index k = 0; k < s.size(); ++k) qj[k] = q[k][j];
    return qj;
  }
};

// C2 cubic baseline for non-C2 joints; bisects intervals until error <= 25% of tolerance.
Matrices resampledBaseline(SmoothingProblem& p) {
  constexpr value_type kBaselineShare = 0.25;
  constexpr int kMaxBisections = 20;
  const Eigen::Index dof = p.bounds.tol.size();
  const Vector& tol = p.bounds.tol;
  for (int round = 0;; ++round) {
    Matrices baseline = detail::segmentMatrices(*PiecewisePolyPath::cubicSpline(
        p.path.eval(p.s, 0), p.s, BoundaryCondFull{BoundaryCond(1, p.v0), BoundaryCond(1, p.v1)}));
    Matrices difference = originalPieces(*p.poly, p.s, p.degree);
    for (std::size_t k = 0; k < difference.size(); ++k)
      difference[k] = baseline[k] - difference[k].bottomRows(4);
    const Matrix peaks = intervalPeaks(difference, p.s);
    std::vector<value_type> refined;
    refined.reserve(2 * p.s.size());
    for (Eigen::Index k = 0; k + 1 < p.s.size(); ++k) {
      refined.push_back(p.s[k]);
      bool split = false;
      for (Eigen::Index j = 0; j < dof; ++j)
        split = split || (p.resample[j] && peaks(k, j) > kBaselineShare * tol[j]);
      if (split && round < kMaxBisections) refined.push_back(0.5 * (p.s[k] + p.s[k + 1]));
    }
    refined.push_back(p.s[p.s.size() - 1]);
    if (static_cast<Eigen::Index>(refined.size()) == p.s.size()) {
      const Vector error = peaks.colwise().maxCoeff();
      for (Eigen::Index j = 0; j < dof; ++j) {
        if (!p.resample[j]) continue;
        if (!(error[j] < tol[j]))
          throw std::invalid_argument(
              "smoothPath: the cubic spline through the samples of the input path "
              "leaves the tolerance; use more samples.");
        p.budget[j] = tol[j] - error[j];
      }
      return baseline;
    }
    p.s = Eigen::Map<const Vector>(refined.data(), refined.size());
  }
}

void deviationBounds(const Vector& qj, value_type budget, value_type lo, value_type hi, Vector& lb,
                     Vector& ub) {
  const Eigen::Index n = qj.size() - 2;
  lb = Vector::Constant(n, -budget);
  ub = Vector::Constant(n, budget);
  const bool hasLower = std::isfinite(lo), hasUpper = std::isfinite(hi);
  if (!hasLower && !hasUpper) return;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (hasLower) lb[i] = std::max(lb[i], lo - qj[i + 1]);
    if (hasUpper) ub[i] = std::min(ub[i], hi - qj[i + 1]);
    if (lb[i] > ub[i]) {
      const value_type scale = std::max({value_type(1), std::abs(qj[i + 1]), budget});
      if (lb[i] - ub[i] <= 1e-12 * scale) {
        lb[i] = ub[i] = 0.5 * (lb[i] + ub[i]);
      } else {
        throw std::invalid_argument(
            "smoothPath: the input path is outside the joint position bounds "
            "by more than the tolerance.");
      }
    }
  }
}

Matrices smoothedCorrection(const SmoothingProblem& p, std::vector<Vector>& lb,
                            std::vector<Vector>& ub) {
  const Eigen::Index M = p.intervals(), dof = p.bounds.tol.size();
  Vectors deviations(M + 1, Vector::Zero(dof));
  lb.assign(static_cast<std::size_t>(dof), Vector());
  ub.assign(static_cast<std::size_t>(dof), Vector());
  for (Eigen::Index j = 0; j < dof; ++j) {
    if (p.bounds.tol[j] <= 0 || M < 2) continue;
    const Vector qj = p.jointSamples(j);
    const std::size_t ju = static_cast<std::size_t>(j);
    deviationBounds(qj, p.budget[j], p.bounds.lo[j], p.bounds.hi[j], lb[ju], ub[ju]);
    const D2Rows D2(p.s, p.v0[j], p.v1[j]);
    const Vector d = smoothJoint(D2, qj, lb[ju], ub[ju], p.options);
    for (Eigen::Index k = 0; k <= M; ++k) deviations[k][j] = d[k];
  }
  const auto correction = PiecewisePolyPath::cubicSpline(
      deviations, p.s, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  Matrices coefficients = detail::segmentMatrices(*correction);
  boundDeviation(coefficients, p.s, p.budget);
  return coefficients;
}

Matrices baselinePieces(const SmoothingProblem& p, const Matrices& baseline) {
  Matrices sum = originalPieces(*p.poly, p.s, p.degree);
  for (Eigen::Index k = 0; k < p.intervals(); ++k) {
    for (std::size_t j = 0; j < p.resample.size(); ++j) {
      if (!p.resample[j]) continue;
      const Eigen::Index jj = static_cast<Eigen::Index>(j);
      sum[k].col(jj).setZero();
      sum[k].col(jj).tail(4) = baseline[k].col(jj);
    }
  }
  return sum;
}

using Cubic1D = Eigen::Matrix<value_type, 4, Eigen::Dynamic>;

value_type evalCubic(const Eigen::Ref<const Vector>& c, value_type tau) {
  return ((c[0] * tau + c[1]) * tau + c[2]) * tau + c[3];
}

Cubic1D fitCorrection1D(const Vector& d, const Vector& s) {
  const Eigen::Index M = s.size() - 1;
  Vectors dev1d(static_cast<std::size_t>(M + 1), Vector(1));
  for (Eigen::Index k = 0; k <= M; ++k) dev1d[static_cast<std::size_t>(k)][0] = d[k];
  const Matrices cs = detail::segmentMatrices(
      *PiecewisePolyPath::cubicSpline(dev1d, s, {BoundaryCond::Clamped, BoundaryCond::Clamped}));
  Cubic1D out(4, M);
  for (Eigen::Index k = 0; k < M; ++k) out.col(k) = cs[static_cast<std::size_t>(k)].col(0);
  return out;
}

// Position-bound violations of base + factor * corr (exact for polynomials,
// sampled + golden-section refined for custom evaluators).
class BoundViolations {
 public:
  static constexpr int kSub = 32;

  BoundViolations(const SmoothingProblem& p, const Matrices* pieces) : m_p(p), m_pieces(pieces) {
    if (m_pieces) return;
    const Eigen::Index M = p.intervals();
    Vector subGrid(M * kSub + 1);
    for (Eigen::Index k = 0; k < M; ++k) {
      const value_type h = p.s[k + 1] - p.s[k];
      for (int m = 0; m < kSub; ++m) subGrid[k * kSub + m] = p.s[k] + h * m / kSub;
    }
    subGrid[M * kSub] = p.s[M];
    m_subBase = p.path.eval(subGrid, 0);
  }

  void selectJoint(Eigen::Index j, const Vector& qj) {
    m_j = j;
    m_lo = m_p.bounds.lo[j];
    m_hi = m_p.bounds.hi[j];
    m_hasLower = std::isfinite(m_lo);
    m_hasUpper = std::isfinite(m_hi);
    m_scale = std::max({value_type(1), m_hasLower ? std::abs(m_lo) : value_type(0),
                        m_hasUpper ? std::abs(m_hi) : value_type(0), qj.cwiseAbs().maxCoeff()});
    m_loTol = 1e-11 * std::max(value_type(1), std::abs(m_lo));
    m_hiTol = 1e-11 * std::max(value_type(1), std::abs(m_hi));
    const std::size_t M = static_cast<std::size_t>(m_p.intervals());
    m_lower.assign(M, 0.0);
    m_upper.assign(M, 0.0);
  }

  value_type measure(const Cubic1D& corr, value_type factor) {
    value_type worst = 0;
    Vector totalCol;
    if (m_pieces) totalCol.resize(m_p.degree + 1);
    for (Eigen::Index k = 0; k < m_p.intervals(); ++k) {
      const std::size_t ku = static_cast<std::size_t>(k);
      const value_type h = m_p.s[k + 1] - m_p.s[k];
      value_type mn, mx;
      if (m_pieces) {
        totalCol = (*m_pieces)[ku].col(m_j);
        totalCol.tail(4) += factor * corr.col(k);
        const auto extrema = detail::polyExtrema(totalCol, h);
        mn = extrema.first;
        mx = extrema.second;
      } else {
        sampledRange(k, h, corr, factor, mn, mx);
      }
      m_lower[ku] = m_hasLower && m_lo - mn > m_loTol ? m_lo - mn : 0;
      m_upper[ku] = m_hasUpper && mx - m_hi > m_hiTol ? mx - m_hi : 0;
      worst = std::max({worst, m_lower[ku], m_upper[ku]});
    }
    return worst;
  }

  const std::vector<value_type>& lower() const { return m_lower; }
  const std::vector<value_type>& upper() const { return m_upper; }

 private:
  void sampledRange(Eigen::Index k, value_type h, const Cubic1D& corr, value_type factor,
                    value_type& mn, value_type& mx) const {
    value_type vals[kSub + 1];
    mn = std::numeric_limits<value_type>::infinity();
    mx = -std::numeric_limits<value_type>::infinity();
    for (int m = 0; m <= kSub; ++m) {
      const value_type tau = h * m / kSub;
      vals[m] = m_subBase[static_cast<std::size_t>(k * kSub + m)][m_j] +
                factor * evalCubic(corr.col(k), tau);
      mn = std::min(mn, vals[m]);
      mx = std::max(mx, vals[m]);
    }
    const value_type margin = 0.05 * (mx - mn) + 1e-4 * m_scale;
    for (int m = 0; m <= kSub; ++m) {
      const bool localMax = (m == 0      ? vals[0] >= vals[1]
                             : m == kSub ? vals[kSub] >= vals[kSub - 1]
                                         : vals[m] >= vals[m - 1] && vals[m] >= vals[m + 1]);
      const bool localMin = (m == 0      ? vals[0] <= vals[1]
                             : m == kSub ? vals[kSub] <= vals[kSub - 1]
                                         : vals[m] <= vals[m - 1] && vals[m] <= vals[m + 1]);
      const value_type ta = h * std::max(0, m - 1) / kSub;
      const value_type tb = h * std::min(kSub, m + 1) / kSub;
      if (m_hasUpper && localMax && vals[m] >= m_hi - margin) {
        const value_type v = refineExtremum(k, ta, tb, corr, factor, true);
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
      if (m_hasLower && localMin && vals[m] <= m_lo + margin) {
        const value_type v = refineExtremum(k, ta, tb, corr, factor, false);
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
    }
  }

  value_type refineExtremum(Eigen::Index k, value_type a, value_type b, const Cubic1D& corr,
                            value_type factor, bool findMax) const {
    constexpr value_type kGoldenRatio = 0.61803398874989485;
    value_type x1 = b - kGoldenRatio * (b - a), x2 = a + kGoldenRatio * (b - a);
    auto fval = [&](value_type tau) {
      return m_p.path.evalSingle(m_p.s[k] + tau, 0)[m_j] + factor * evalCubic(corr.col(k), tau);
    };
    value_type f1 = fval(x1), f2 = fval(x2);
    for (int it = 0; it < 24; ++it) {
      if (findMax ? (f1 < f2) : (f1 > f2)) {
        a = x1;
        x1 = x2;
        f1 = f2;
        x2 = a + kGoldenRatio * (b - a);
        f2 = fval(x2);
      } else {
        b = x2;
        x2 = x1;
        f2 = f1;
        x1 = b - kGoldenRatio * (b - a);
        f1 = fval(x1);
      }
    }
    return fval(0.5 * (a + b));
  }

  const SmoothingProblem& m_p;
  const Matrices* m_pieces;
  // Original path sampled at kSub substeps per interval (populated only when m_pieces is null).
  Vectors m_subBase;
  Eigen::Index m_j = 0;
  value_type m_lo = 0, m_hi = 0, m_scale = 1, m_loTol = 0, m_hiTol = 0;
  bool m_hasLower = false, m_hasUpper = false;
  std::vector<value_type> m_lower, m_upper;
};

bool tightenDeviationBounds(const Cubic1D& corr, const BoundViolations& violations, Vector& lb,
                            Vector& ub) {
  const Eigen::Index M = corr.cols(), n = lb.size();
  Vector newLb = lb, newUb = ub;
  for (Eigen::Index k = 0; k < M; ++k) {
    const std::size_t ku = static_cast<std::size_t>(k);
    if (violations.upper()[ku] > 0) {
      for (Eigen::Index m : {k, k + 1}) {
        if (m <= 0 || m >= M) continue;
        const Eigen::Index idx = m - 1;
        const value_type cur = (m == k) ? corr(3, k) : corr(3, k + 1);
        newUb[idx] = std::min(newUb[idx], cur - 1.25 * violations.upper()[ku]);
      }
    }
    if (violations.lower()[ku] > 0) {
      for (Eigen::Index m : {k, k + 1}) {
        if (m <= 0 || m >= M) continue;
        const Eigen::Index idx = m - 1;
        const value_type cur = (m == k) ? corr(3, k) : corr(3, k + 1);
        newLb[idx] = std::max(newLb[idx], cur + 1.25 * violations.lower()[ku]);
      }
    }
  }
  bool changed = false;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (newLb[i] > newUb[i]) {
      const value_type mid = std::min(ub[i], std::max(lb[i], 0.5 * (newLb[i] + newUb[i])));
      newLb[i] = newUb[i] = mid;
    } else {
      newLb[i] = std::min(ub[i], std::max(lb[i], newLb[i]));
      newUb[i] = std::max(lb[i], std::min(ub[i], newUb[i]));
    }
    if (newLb[i] != lb[i] || newUb[i] != ub[i]) changed = true;
  }
  lb = newLb;
  ub = newUb;
  return changed;
}

// Iteratively tighten deviation bounds (with scaling bisection fallback) so
// joint j stays within [lo, hi] continuously between samples.
void enforceJointBounds(const SmoothingProblem& p, BoundViolations& violations, Eigen::Index j,
                        Vector lb, Vector ub, Matrices& coefficients) {
  const Eigen::Index M = p.intervals();
  const Vector qj = p.jointSamples(j);
  violations.selectJoint(j, qj);
  Cubic1D corr(4, M);
  for (Eigen::Index k = 0; k < M; ++k)
    corr.col(k) = coefficients[static_cast<std::size_t>(k)].col(j);

  value_type worst = violations.measure(corr, 1.0);
  if (worst == 0) return;
  if (p.bounds.tol[j] <= 0 || M < 2)
    throw std::invalid_argument("smoothPath: fixed joint " + std::to_string(j) +
                                " exceeds its position bounds inside the path.");

  Cubic1D bestCorr = corr;
  value_type bestWorst = worst;
  const D2Rows D2(p.s, p.v0[j], p.v1[j]);
  constexpr int kMaxBoundIters = 12;
  for (int outer = 0; outer < kMaxBoundIters && bestWorst > 0; ++outer) {
    if (!tightenDeviationBounds(corr, violations, lb, ub)) break;
    const Vector d = smoothJoint(D2, qj, lb, ub, p.options);
    corr = fitCorrection1D(d, p.s);
    boundDeviation1D(corr, p.s, p.budget[j]);
    worst = violations.measure(corr, 1.0);
    if (worst < bestWorst) {
      bestWorst = worst;
      bestCorr = corr;
    }
  }
  // Final safeguard: if the baseline itself satisfies the bounds, bisect
  // the scale factor f in [0, 1] so base + f * corr stays inside [lo, hi].
  if (bestWorst > 0 && violations.measure(bestCorr, 0.0) == 0) {
    value_type fLo = 0.0, fHi = 1.0;
    for (int it = 0; it < 40; ++it) {
      const value_type fMid = 0.5 * (fLo + fHi);
      if (violations.measure(bestCorr, fMid) == 0)
        fLo = fMid;
      else
        fHi = fMid;
    }
    bestCorr *= fLo;
  } else if (bestWorst > 0) {
    throw std::invalid_argument(
        "smoothPath: could not satisfy the position bounds "
        "for joint " +
        std::to_string(j) + ".");
  }
  for (Eigen::Index k = 0; k < M; ++k)
    coefficients[static_cast<std::size_t>(k)].col(j) = bestCorr.col(k);
}

}  // namespace

GeometricPathPtr smoothPath(const GeometricPathPtr& path, const Vector& tolerance,
                            const Vector& samplesIn, const PathSmoothingOptions& options) {
  if (!path) throw std::invalid_argument("smoothPath: null path.");
  const Eigen::Index dof = path->dof();
  SmoothingBounds bounds = validateBounds(dof, tolerance, options);
  const bool canDeviate = (bounds.tol.array() > 0).any();
  if (!canDeviate && !bounds.anyBounds) return path;
  if (path->configSize() != dof)
    throw std::invalid_argument("smoothPath: only vector-space paths are supported.");
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(path.get());
  std::vector<char> resample =
      pp ? nonC2Joints(*pp, bounds.tol) : std::vector<char>(static_cast<std::size_t>(dof), 0);
  const bool anyResample = std::find(resample.begin(), resample.end(), 1) != resample.end();
  if (anyResample && pp->degree() > 3)
    throw std::invalid_argument(
        "smoothPath: an input path with derivative jumps must have degree 3 or less.");
  Vector s = smoothingSamples(*path, pp, samplesIn, options);
  if (bounds.anyBounds) checkEndpointsWithinBounds(*path, bounds);
  if (s.size() < 3 && !anyResample && !bounds.anyBounds) return path;

  const Bound I = path->pathInterval();
  SmoothingProblem p{*path,
                     pp,
                     options,
                     std::move(bounds),
                     std::move(resample),
                     std::move(s),
                     path->evalSingle(I(0), 1),
                     path->evalSingle(I(1), 1),
                     pp ? std::max(3, pp->degree()) : 3,
                     Vector(),
                     Vectors()};
  p.budget = p.bounds.tol;
  Matrices baseline;
  if (anyResample) baseline = resampledBaseline(p);
  p.q = path->eval(p.s, 0);

  std::vector<Vector> lb, ub;
  Matrices coefficients = smoothedCorrection(p, lb, ub);
  Matrices sum;
  if (pp) sum = baselinePieces(p, baseline);
  if (p.bounds.anyBounds) {
    BoundViolations violations(p, pp ? &sum : nullptr);
    for (Eigen::Index j = 0; j < dof; ++j) {
      if (!std::isfinite(p.bounds.lo[j]) && !std::isfinite(p.bounds.hi[j])) continue;
      const std::size_t ju = static_cast<std::size_t>(j);
      enforceJointBounds(p, violations, j, lb[ju], ub[ju], coefficients);
    }
  }

  const Eigen::Index M = p.intervals();
  if (!canDeviate || M < 2) return path;
  const std::vector<value_type> breakpoints(p.s.data(), p.s.data() + p.s.size());
  if (pp) {
    // Keep polynomial outputs polynomial so algorithms can discover every
    // derivative breakpoint, including those belonging to the input path.
    for (Eigen::Index k = 0; k < M; ++k)
      sum[static_cast<std::size_t>(k)].bottomRows(4) += coefficients[static_cast<std::size_t>(k)];
    return std::make_shared<PiecewisePolyPath>(sum, breakpoints);
  }
  return std::make_shared<CorrectedPath>(
      path, std::make_shared<PiecewisePolyPath>(coefficients, breakpoints));
}

GeometricPathPtr smoothPath(const GeometricPathPtr& path, value_type tolerance,
                            const Vector& samples, const PathSmoothingOptions& options) {
  return smoothPath(path, Vector::Constant(1, tolerance), samples, options);
}

PiecewisePolyPathPtr smoothPath(const PiecewisePolyPathPtr& path, const Vector& tolerance,
                                const Vector& samples, const PathSmoothingOptions& options) {
  return std::static_pointer_cast<PiecewisePolyPath>(
      smoothPath(std::static_pointer_cast<GeometricPath>(path), tolerance, samples, options));
}

PiecewisePolyPathPtr smoothPath(const PiecewisePolyPathPtr& path, value_type tolerance,
                                const Vector& samples, const PathSmoothingOptions& options) {
  return std::static_pointer_cast<PiecewisePolyPath>(
      smoothPath(std::static_pointer_cast<GeometricPath>(path), tolerance, samples, options));
}

}  // namespace vegam
