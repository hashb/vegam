#include "waypoints_ipm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>
#include <vector>

#include "calculator_waypoints.hpp"

// Structured primal-dual interior-point method for the waypoint states and section durations.
//
//   minimize    the sum of the section durations h_k, plus a small tie-breaking cost
//   subject to  -1 <= g_i <= 1, the scaled jerk, acceleration and velocity of each joint
//
// Each joint moves with M equally long constant-jerk pieces per section (SectionBasis), so that the
// constraints are smooth functions of the states and of h_k. waypoints_calculator.cpp then replaces
// the pieces by the exact time-optimal profiles between the same states, which are never slower.
//
// Each iteration eliminates the unknowns inside a section and its duration, then solves a block
// tridiagonal system over the waypoints. The step follows Mehrotra's predictor-corrector scheme.
//
// kRelativeGap is the accuracy of the duration. The other constants of Impl are heuristics for fast
// and robust convergence, without a recorded derivation. The problem is not convex, so changing
// them can lead to another local optimum.

namespace vegam::detail::zuegig {

namespace {

//! Linear maps from the scaled section boundary n = (dp, v0 h, v1 h, a0 h^2, a1 h^2, w h^2...) to the scaled jerk
//! (J h^3), knot acceleration (A h^2), and velocity control values (V h) of M equal constant-jerk pieces.
//! Velocity within a piece is a quadratic Bezier curve whose end points are averages of the control values.
template <int M>
struct SectionBasis {
  static constexpr int kLocal = M - 3;
  static constexpr int kCols = 5 + kLocal;
  static constexpr int kRows = 3 * M;
  static constexpr int I =
      M - 1;  // interior knots; as a local constant, MSVC rejects y[I] in the lambda below
  double row[kRows][kCols];  // order: J_0..J_{M-1}, A_1..A_M, V_1..V_M

  SectionBasis() {
    const double f = 1.0 / M;
    // Knot velocities and end position as linear functions of the knot accelerations A_0..A_M (plus v0)
    double vk[M + 1][M + 1]{};
    double cp[M + 1]{};
    for (int i = 1; i <= M; ++i) {
      for (int c = 0; c <= M; ++c) {
        cp[c] += f * vk[i - 1][c];
        vk[i][c] = vk[i - 1][c];
      }
      cp[i - 1] += f * f / 3.0;
      cp[i] += f * f / 6.0;
      vk[i][i - 1] += 0.5 * f;
      vk[i][i] += 0.5 * f;
    }
    // Two boundary equations E * A_interior = R * n, solved by the minimum-norm solution plus a kernel basis
    double e[2][I], r[2][5]{};
    for (int c = 0; c < I; ++c) {
      e[0][c] = vk[M][c + 1];
      e[1][c] = cp[c + 1];
    }
    // clang-format off
    r[0][1] = -1.0; r[0][2] = 1.0; r[0][3] = -vk[M][0]; r[0][4] = -vk[M][M];
    r[1][0] = 1.0; r[1][1] = -1.0; r[1][3] = -cp[0]; r[1][4] = -cp[M];
    // clang-format on

    double q[I][I]{};  // orthonormal rows: first two span E, the rest its kernel
    int n_q = 0;
    const auto add = [&](const double* x) {
      double y[I];
      std::copy_n(x, I, y);
      for (int pass = 0; pass < 2; ++pass) {
        for (int b = 0; b < n_q; ++b) {
          double dot = 0.0;
          for (int c = 0; c < I; ++c) dot += q[b][c] * y[c];
          for (int c = 0; c < I; ++c) y[c] -= dot * q[b][c];
        }
      }
      double nrm = 0.0;
      for (int c = 0; c < I; ++c) nrm += y[c] * y[c];
      nrm = std::sqrt(nrm);
      if (nrm < 1e-6) return;
      for (int c = 0; c < I; ++c) q[n_q][c] = y[c] / nrm;
      ++n_q;
    };
    add(e[0]);
    add(e[1]);
    for (int c = 0; c < I && n_q < I; ++c) {
      double unit[I]{};
      unit[c] = 1.0;
      add(unit);
    }
    double g00 = 0.0, g01 = 0.0, g11 = 0.0;
    for (int c = 0; c < I; ++c) {
      g00 += e[0][c] * e[0][c];
      g01 += e[0][c] * e[1][c];
      g11 += e[1][c] * e[1][c];
    }
    const double det = g00 * g11 - g01 * g01;
    double ak[M + 1][kCols]{};
    ak[0][3] = 1.0;
    ak[M][4] = 1.0;
    for (int c = 0; c < I; ++c) {
      for (int z = 0; z < 5; ++z) {
        const double y0 = (g11 * r[0][z] - g01 * r[1][z]) / det;
        const double y1 = (g00 * r[1][z] - g01 * r[0][z]) / det;
        ak[c + 1][z] = e[0][c] * y0 + e[1][c] * y1;
      }
      for (int z = 0; z < kLocal; ++z) ak[c + 1][5 + z] = q[2 + z][c];
    }
    for (int m = 0; m < M; ++m) {
      for (int z = 0; z < kCols; ++z) {
        row[m][z] = (ak[m + 1][z] - ak[m][z]) / f;
        row[M + m][z] = ak[m + 1][z];
        double vel = 0.0;
        for (int c = 0; c <= M; ++c) vel += vk[m][c] * ak[c][z];
        row[2 * M + m][z] = vel + 0.5 * f * ak[m][z] + (z == 1 ? 1.0 : 0.0);
      }
    }
  }

  static const SectionBasis& get() {
    static const SectionBasis basis;
    return basis;
  }
};

//! In-place Cholesky factorization of the lower triangle (row-major), diagonal stored inverted
template <int N>
inline bool cholesky(double* m, int dyn) {
  const int n = N > 0 ? N : dyn;
  for (int j = 0; j < n; ++j) {
    double* rj = m + j * n;
    double d = rj[j];
    for (int c = 0; c < j; ++c) d -= rj[c] * rj[c];
    if (!(d > 0.0)) return false;
    const double inv = 1.0 / std::sqrt(d);
    rj[j] = inv;
    for (int i = j + 1; i < n; ++i) {
      double* ri = m + i * n;
      double s = ri[j];
      for (int c = 0; c < j; ++c) s -= ri[c] * rj[c];
      ri[j] = s * inv;
    }
  }
  return true;
}

}  // namespace

struct WaypointsIpm::Impl {
  size_t S{0}, D{0}, X{0};
  static constexpr int kMaxIterations{60};
  static constexpr double kRelativeGap{3e-4};  // convergence tolerance of the duration
  static constexpr double kCurvatureGap{0.5};  // switch to exact curvature below this relative gap
  static constexpr double kCurvatureFloor{
      0.1};  // least duration curvature, relative to the Gauss-Newton part
  static constexpr double kProximal{0.1};  // regularization of the section durations
  static constexpr double kMaxShrink{
      0.5};  // largest relative reduction of a section duration per step
  static constexpr double kBoundary{0.99};  // fraction of the step to the linearized boundary
  // The step is reduced by kBacktrack until it is feasible. Below kPoorStep, the next iteration is
  // a Gauss-Newton one.
  static constexpr double kBacktrack{0.6};
  static constexpr double kPoorStep{0.1};
  static constexpr double kDualRange{100.0};  // multipliers stay within this factor of mu / slack
  static constexpr double kWideObjective{
      0.3};  // weight of the duration while the limits are widened
  static constexpr double kOvershoot{
      0.02};  // a full step reduces the widening by more than all of it
  static constexpr int kMaxPoorSteps{
      18};  // give up after as many poor steps in a row with moving ends

  double start_{0.9};                   // largest normalized constraint value of the starting point
  std::vector<double> scale_, center_;  // per unit and kind: 1 / half range, center / half range
  std::vector<double> g_, gt_, lp_, lm_, wt_, grad_;  // per constraint
  std::vector<double> w_, wn_, dw_, vn_, an_, hn_, dx_, dh_, dg_, corr_p_, corr_m_, gr_, v2_, a2_,
      h2_, best_w_;
  int pieces_{0};
  std::vector<double> diag_, off_, rhs_, hu_, hs_, hr_, loc_;
  double tie_break_{0.0};
  double objective_{1.0};  // weight of the duration
  bool moving_{false};     // whether the motion does not start or end at rest
  std::vector<double> r_,
      dr_;  // per constraint for moving ends: widening of the limits, and its reduction by a full step

  template <int M>
  double evaluate(const double* pos, const double* v, const double* a, const double* h,
                  const double* w, double* g) const {
    using Basis = SectionBasis<M>;
    const Basis& basis = Basis::get();
    double worst = 0.0;
    for (size_t k = 0; k < S; ++k) {
      const double H = h[k], H2 = H * H;
      const double ih = 1.0 / H, ih2 = ih * ih, ih3 = ih2 * ih;
      for (size_t d = 0; d < D; ++d) {
        const size_t u = k * D + d;
        double n[Basis::kCols];
        n[0] = pos[u + D] - pos[u];
        n[1] = v[u] * H;
        n[2] = v[u + D] * H;
        n[3] = a[u] * H2;
        n[4] = a[u + D] * H2;
        for (int c = 0; c < Basis::kLocal; ++c) n[5 + c] = w[u * Basis::kLocal + c] * H2;
        const double s[3]{scale_[3 * u] * ih3, scale_[3 * u + 1] * ih2, scale_[3 * u + 2] * ih};
        double* out = g + u * Basis::kRows;
        for (int q = 0; q < 3; ++q) {
          for (int m = 0; m < M; ++m) {
            const double* r = basis.row[q * M + m];
            double x = 0.0;
            for (int c = 0; c < Basis::kCols; ++c) x += r[c] * n[c];
            x = x * s[q] - center_[3 * u + q];
            out[q * M + m] = x;
            worst = std::max(worst, std::abs(x));
          }
        }
      }
    }
    return worst;
  }

  //! Assemble the Newton matrix, eliminate section-local variables and durations, and factorize
  template <int M, int XN>
  void factorize(const double* v, const double* a, const double* h, bool curvature, double prox) {
    using Basis = SectionBasis<M>;
    constexpr int NC = Basis::kCols, W = Basis::kLocal, NR = Basis::kRows;
    const Basis& basis = Basis::get();
    const int x = XN > 0 ? XN : static_cast<int>(X);
    std::fill(diag_.begin(), diag_.end(), 0.0);
    std::fill(off_.begin(), off_.end(), 0.0);
    for (size_t k = 0; k < S; ++k) {
      const double H = h[k], H2 = H * H, ih = 1.0 / H, ih2 = ih * ih, ih3 = ih2 * ih;
      double* hu = &hu_[k * 2 * X];
      double hh = 0.0, hc = 0.0;
      double* L0 = &diag_[k * X * X];
      double* L1 = L0 + X * X;
      double* U = &off_[k * X * X];
      for (size_t d = 0; d < D; ++d) {
        const size_t u = k * D + d;
        const double dn[5]{0.0, v[u], v[u + D], 2.0 * a[u] * H, 2.0 * a[u + D] * H};
        double dnl[W > 0 ? W : 1], ddl[W > 0 ? W : 1];
        for (int c = 0; c < W; ++c) {
          ddl[c] = 2.0 * w_[u * W + c];
          dnl[c] = ddl[c] * H;
        }
        double B[NC][NC]{};
        double hhc = 0.0, hxc[NC]{};
        double* G = &grad_[u * NR * NC];
        const double s[3]{scale_[3 * u] * ih3, scale_[3 * u + 1] * ih2, scale_[3 * u + 2] * ih};
        for (int q = 0; q < 3; ++q) {
          const double pw = 3 - q;
          const double cen = center_[3 * u + q];
          for (int m = 0; m < M; ++m, G += NC) {
            const int i = q * M + m;
            const double* r = basis.row[i];
            const size_t ci = u * NR + i;
            double dd = r[1] * dn[1] + r[2] * dn[2] + r[3] * dn[3] + r[4] * dn[4];
            for (int c = 0; c < W; ++c) dd += r[5 + c] * dnl[c];
            dd *= s[q];
            const double raw = g_[ci] + cen;
            G[0] = dd - pw * raw * ih;
            const double s1 = s[q] * H, s2 = s[q] * H2;
            G[1] = r[1] * s1;
            G[2] = r[3] * s2;
            G[3] = r[2] * s1;
            G[4] = r[4] * s2;
            for (int c = 0; c < W; ++c) G[5 + c] = r[5 + c] * s2;
            const double wt = wt_[ci];
            for (int c = 0; c < NC; ++c) {
              const double wc = wt * G[c];
              for (int e = 0; e <= c; ++e) B[c][e] += wc * G[e];
            }
            if (curvature) {
              const double l = lp_[ci] - lm_[ci];
              double ddn = r[3] * 2.0 * a[u] + r[4] * 2.0 * a[u + D];
              for (int c = 0; c < W; ++c) ddn += r[5 + c] * ddl[c];
              hhc += l * (ddn * s[q] - 2.0 * pw * dd * ih + pw * (pw + 1.0) * raw * ih2);
              const double lpw = l * pw * ih, ls = l * s[q];
              hxc[1] += ls * r[1] - lpw * G[1];
              hxc[2] += ls * r[3] * 2.0 * H - lpw * G[2];
              hxc[3] += ls * r[2] - lpw * G[3];
              hxc[4] += ls * r[4] * 2.0 * H - lpw * G[4];
              for (int c = 0; c < W; ++c) hxc[5 + c] += ls * r[5 + c] * 2.0 * H - lpw * G[5 + c];
            }
          }
        }
        if (curvature) {
          B[0][0] += hhc;
          hc += hhc;
          for (int c = 1; c < NC; ++c) B[c][0] += hxc[c];
        }
        {
          // Tie-breaking cost for joints that do not limit the duration: penalize the normalized squared
          // acceleration and velocity difference to the section mean. Its gradient is in backsolve().
          const double cv = 2.0 * tie_break_ * H * scale_[3 * u + 2] * scale_[3 * u + 2];
          const double ca = 2.0 * tie_break_ * H * scale_[3 * u + 1] * scale_[3 * u + 1];
          B[1][1] += cv;
          B[2][2] += ca;
          B[3][3] += cv;
          B[4][4] += ca;
          for (int c = 0; c < W; ++c) B[5 + c][5 + c] += ca;
        }
        if constexpr (W > 0) {
          // Eliminate the local variables: loc = [L (W x W), Y = L^-1 B_wx (W x 5)]
          double* loc = &loc_[u * W * (W + 5)];
          for (int r = 0; r < W; ++r)
            for (int c = 0; c <= r; ++c) loc[r * W + c] = B[5 + r][5 + c];
          if (!cholesky<W>(loc, W)) {
            double tr = 0.0;
            for (int r = 0; r < W; ++r) tr += std::abs(B[5 + r][5 + r]);
            for (int r = 0; r < W; ++r)
              for (int c = 0; c <= r; ++c) loc[r * W + c] = (r == c) ? tr + 1.0 : 0.0;
            cholesky<W>(loc, W);
          }
          double* Y = loc + W * W;
          for (int r = 0; r < W; ++r) {
            for (int c = 0; c < 5; ++c) {
              double t = B[5 + r][c];
              for (int e = 0; e < r; ++e) t -= loc[r * W + e] * Y[e * 5 + c];
              Y[r * 5 + c] = t * loc[r * W + r];
            }
          }
          for (int c = 0; c < 5; ++c)
            for (int e = 0; e <= c; ++e) {
              double t = 0.0;
              for (int r = 0; r < W; ++r) t += Y[r * 5 + c] * Y[r * 5 + e];
              B[c][e] -= t;
            }
        }
        hh += B[0][0];
        const size_t i0 = 2 * d;
        hu[i0] = B[1][0];
        hu[i0 + 1] = B[2][0];
        hu[X + i0] = B[3][0];
        hu[X + i0 + 1] = B[4][0];
        L0[i0 * X + i0] += B[1][1];
        L0[(i0 + 1) * X + i0] += B[2][1];
        L0[(i0 + 1) * X + i0 + 1] += B[2][2];
        L1[i0 * X + i0] += B[3][3];
        L1[(i0 + 1) * X + i0] += B[4][3];
        L1[(i0 + 1) * X + i0 + 1] += B[4][4];
        U[i0 * X + i0] += B[3][1];  // U is stored as (next, this)
        U[i0 * X + i0 + 1] += B[3][2];
        U[(i0 + 1) * X + i0] += B[4][1];
        U[(i0 + 1) * X + i0 + 1] += B[4][2];
      }
      hh += prox * ih;
      if (hh < kCurvatureFloor * (hh - hc)) hh = kCurvatureFloor * std::max(hh - hc, 1e-300);
      hh = std::max(hh, 1e-12 * ih * ih);
      const double ihh = 1.0 / hh;
      hs_[k] = ihh;
      for (int r = 0; r < x; ++r) {
        const double t0 = hu[r] * ihh, t1 = hu[x + r] * ihh;
        for (int c = 0; c <= r; ++c) {
          L0[r * x + c] -= t0 * hu[c];
          L1[r * x + c] -= t1 * hu[x + c];
        }
        for (int c = 0; c < x; ++c) U[r * x + c] -= t1 * hu[c];
      }
    }
    // Block tridiagonal Cholesky over the interior waypoints 1..S-1
    double tmp[XN > 0 ? XN * XN : 1];
    std::vector<double> dyn;
    double* keep = tmp;
    if constexpr (XN == 0) {
      dyn.resize(X * X);
      keep = dyn.data();
    }
    for (size_t k = 1; k < S; ++k) {
      double* L = &diag_[k * X * X];
      std::copy_n(L, x * x, keep);
      if (!cholesky<XN>(L, x)) {
        double add = 0.0;
        for (int r = 0; r < x; ++r) add = std::max(add, std::abs(keep[r * x + r]));
        add = std::max(add * 1e-3, 1e-12);
        for (int q = 0; q < 16; ++q, add *= 4.0) {
          std::copy_n(keep, x * x, L);
          for (int r = 0; r < x; ++r) L[r * x + r] += add;
          if (cholesky<XN>(L, x)) break;
        }
      }
      if (k + 1 == S) break;
      double* Uk = &off_[k * X * X];
      double* Ln = L + X * X;
      for (int r = 0; r < x; ++r) {  // Uk <- Uk * L^-T
        double* ur = Uk + r * x;
        for (int c = 0; c < x; ++c) {
          double t = ur[c];
          const double* lc = L + c * x;
          for (int e = 0; e < c; ++e) t -= ur[e] * lc[e];
          ur[c] = t * lc[c];
        }
      }
      for (int r = 0; r < x; ++r) {
        for (int c = 0; c <= r; ++c) {
          double t = 0.0;
          for (int e = 0; e < x; ++e) t += Uk[r * x + e] * Uk[c * x + e];
          Ln[r * x + c] -= t;
        }
      }
    }
  }

  //! Solve for the step given gr_ (multiplier estimates per constraint); fills dx_, dh_, dw_, dg_
  template <int M, int XN>
  void backsolve(const double* pos, const double* v, const double* a, const double* h) {
    using Basis = SectionBasis<M>;
    constexpr int NC = Basis::kCols, W = Basis::kLocal, NR = Basis::kRows;
    const int x = XN > 0 ? XN : static_cast<int>(X);
    std::fill(rhs_.begin(), rhs_.end(), 0.0);
    for (size_t k = 0; k < S; ++k) {
      double hr = -objective_;
      double* r0 = &rhs_[k * X];
      double* r1 = r0 + X;
      for (size_t d = 0; d < D; ++d) {
        const size_t u = k * D + d;
        double b[NC]{};
        const double* G = &grad_[u * NR * NC];
        const double* gr = &gr_[u * NR];
        for (int i = 0; i < NR; ++i, G += NC)
          for (int c = 0; c < NC; ++c) b[c] -= gr[i] * G[c];
        {
          const double H = h[k], mean = (pos[u + D] - pos[u]) / H;
          const double cv = 2.0 * tie_break_ * H * scale_[3 * u + 2] * scale_[3 * u + 2];
          const double ca = 2.0 * tie_break_ * H * scale_[3 * u + 1] * scale_[3 * u + 1];
          b[1] -= cv * (v[u] - mean);
          b[2] -= ca * a[u];
          b[3] -= cv * (v[u + D] - mean);
          b[4] -= ca * a[u + D];
          for (int c = 0; c < W; ++c) b[5 + c] -= ca * w_[u * W + c];
        }
        if constexpr (W > 0) {
          const double* loc = &loc_[u * W * (W + 5)];
          const double* Y = loc + W * W;
          double* y = &dw_[u * W];
          for (int r = 0; r < W; ++r) {
            double t = b[5 + r];
            for (int e = 0; e < r; ++e) t -= loc[r * W + e] * y[e];
            y[r] = t * loc[r * W + r];
          }
          for (int c = 0; c < 5; ++c)
            for (int r = 0; r < W; ++r) b[c] -= Y[r * 5 + c] * y[r];
        }
        hr += b[0];
        r0[2 * d] += b[1];
        r0[2 * d + 1] += b[2];
        r1[2 * d] += b[3];
        r1[2 * d + 1] += b[4];
      }
      hr_[k] = hr;
      const double t = hr * hs_[k];
      const double* hu = &hu_[k * 2 * X];
      for (int r = 0; r < x; ++r) {
        r0[r] -= hu[r] * t;
        r1[r] -= hu[x + r] * t;
      }
    }
    for (size_t k = 1; k < S; ++k) {
      const double* L = &diag_[k * X * X];
      double* r = &rhs_[k * X];
      for (int i = 0; i < x; ++i) {
        double t = r[i];
        for (int e = 0; e < i; ++e) t -= L[i * x + e] * r[e];
        r[i] = t * L[i * x + i];
      }
      if (k + 1 < S) {
        const double* Uk = &off_[k * X * X];
        double* rn = r + X;
        for (int i = 0; i < x; ++i) {
          double t = 0.0;
          for (int e = 0; e < x; ++e) t += Uk[i * x + e] * r[e];
          rn[i] -= t;
        }
      }
    }
    std::fill(dx_.begin(), dx_.end(), 0.0);
    for (size_t k = S; k-- > 1;) {
      const double* L = &diag_[k * X * X];
      double* z = &dx_[k * X];
      std::copy_n(&rhs_[k * X], x, z);
      if (k + 1 < S) {
        const double* Uk = &off_[k * X * X];
        const double* zn = z + X;
        for (int i = 0; i < x; ++i)
          for (int e = 0; e < x; ++e) z[e] -= Uk[i * x + e] * zn[i];
      }
      for (int i = x; i-- > 0;) {
        const double t = z[i] * L[i * x + i];
        z[i] = t;
        for (int e = 0; e < i; ++e) z[e] -= L[i * x + e] * t;
      }
    }
    for (size_t k = 0; k < S; ++k) {
      const double* hu = &hu_[k * 2 * X];
      const double* z = &dx_[k * X];
      double t = hr_[k];
      for (int r = 0; r < 2 * x; ++r) t -= hu[r] * z[r];
      dh_[k] = t * hs_[k];
      for (size_t d = 0; d < D; ++d) {
        const size_t u = k * D + d;
        double q[NC]{dh_[k], z[2 * d], z[2 * d + 1], z[X + 2 * d], z[X + 2 * d + 1]};
        if constexpr (W > 0) {
          const double* loc = &loc_[u * W * (W + 5)];
          const double* Y = loc + W * W;
          double* y = &dw_[u * W];
          for (int r = W; r-- > 0;) {
            double s = y[r];
            for (int c = 0; c < 5; ++c) s -= Y[r * 5 + c] * q[c];
            for (int e = r + 1; e < W; ++e) s -= loc[e * W + r] * y[e];
            y[r] = s * loc[r * W + r];
            q[5 + r] = y[r];
          }
        }
        const double* G = &grad_[u * NR * NC];
        double* dg = &dg_[u * NR];
        for (int i = 0; i < NR; ++i, G += NC) {
          double s = 0.0;
          for (int c = 0; c < NC; ++c) s += G[c] * q[c];
          dg[i] = s;
        }
      }
    }
  }

  //! Apply a step along the time-dilation retraction: a uniform change of all durations keeps the geometric path.
  template <int M>
  void retract(double t, const double* v, const double* a, const double* h) {
    constexpr int W = SectionBasis<M>::kLocal;
    for (size_t k = 0; k < S; ++k) {
      const double sg = t * dh_[k] / h[k];
      const double e = std::exp(sg);
      hn_[k] = h[k] * e;
      if constexpr (W > 0) {
        const double e2 = 1.0 / (e * e);
        for (size_t i = k * D * W; i < (k + 1) * D * W; ++i)
          wn_[i] = e2 * (w_[i] * (1.0 + 2.0 * sg) + t * dw_[i]);
      }
    }
    for (size_t k = 1; k < S; ++k) {
      const double sg =
          t * (dh_[k - 1] / h[k - 1] * h[k] + dh_[k] / h[k] * h[k - 1]) / (h[k] + h[k - 1]);
      const double e = std::exp(-sg), e2 = e * e;
      for (size_t d = 0; d < D; ++d) {
        const size_t u = k * D + d;
        vn_[u] = e * (v[u] * (1.0 + sg) + t * dx_[k * X + 2 * d]);
        an_[u] = e2 * (a[u] * (1.0 + 2.0 * sg) + t * dx_[k * X + 2 * d + 1]);
      }
    }
  }

  //! Widen the limits so that the starting point fulfills them
  template <int M>
  bool widen_limits(const double* pos, const double* v, const double* a, const double* h) {
    constexpr int NR = SectionBasis<M>::kRows;
    if (!std::isfinite(evaluate<M>(pos, v, a, h, w_.data(), g_.data()))) return false;
    r_.resize(g_.size());
    dr_.resize(g_.size());
    for (size_t i = 0; i < g_.size(); ++i) {
      r_[i] = std::max(0.0, std::abs(g_[i]) - start_);
      dr_[i] = (1.0 + kOvershoot) * r_[i];
    }
    // Without acceleration at an end, the next velocity control value is the fixed velocity of the end itself
    for (size_t d = 0; d < D; ++d) {
      if (a[d] == 0.0) dr_[d * NR + 2 * M] = 0.0;
      if (a[S * D + d] == 0.0) dr_[((S - 1) * D + d) * NR + 3 * M - 1] = 0.0;
    }
    return true;
  }

  //! With moving ends, the starting point can violate the limits. They are widened to 1 + r_ for that, and all Newton
  //! steps also reduce r_ to zero. Slacks and steps are relative to the widened limits.
  template <int M, int XN, bool Moving>
  WaypointsIpmResult run(const double* pos, double* v, double* a, double* h) {
    using Basis = SectionBasis<M>;
    const size_t nc = S * D * Basis::kRows;
    constexpr int NC = Basis::kCols, W = Basis::kLocal;
    for (auto* p : {&g_, &gt_, &lp_, &lm_, &wt_, &dg_, &gr_, &corr_p_, &corr_m_}) p->resize(nc);
    grad_.resize(nc * NC);
    w_.assign(S * D * W, 0.0);
    wn_.assign(S * D * W, 0.0);
    dw_.assign(S * D * W, 0.0);
    vn_.assign(v, v + (S + 1) * D);
    an_.assign(a, a + (S + 1) * D);
    hn_.resize(S);
    dh_.resize(S);
    hs_.resize(S);
    hr_.resize(S);
    dx_.resize((S + 1) * X);
    rhs_.resize((S + 1) * X);
    hu_.resize(S * 2 * X);
    diag_.resize((S + 1) * X * X);
    off_.resize(S * X * X);
    loc_.resize(S * D * W * (W + 5));
    WaypointsIpmResult res;

    if constexpr (Moving) {
      if (!widen_limits<M>(pos, v, a, h)) return res;
      std::copy_n(v, (S + 1) * D, vn_.begin());
      std::copy_n(a, (S + 1) * D, an_.begin());
    } else {
      // Stretch time until strictly feasible
      for (int it = 0;; ++it) {
        const double worst = evaluate<M>(pos, v, a, h, w_.data(), g_.data());
        if (worst < start_) break;
        // The jerk falls with the cube of the stretch, hence the cube root. Velocities and
        // accelerations fall more slowly: if they are still too high, continue in steps of 10%.
        if (it > 200 || !std::isfinite(worst)) return res;
        const double c = (it == 0) ? std::max(1.05, std::cbrt(worst / (0.9 * start_))) : 1.1;
        for (size_t i = 0; i < (S + 1) * D; ++i) {
          v[i] /= c;
          a[i] /= c * c;
        }
        for (size_t k = 0; k < S; ++k) h[k] *= c;
        std::copy_n(v, (S + 1) * D, vn_.begin());
        std::copy_n(a, (S + 1) * D, an_.begin());
      }
    }
    const auto upper = [&](const std::vector<double>& g, size_t i) {
      if constexpr (Moving)
        return 1.0 - g[i] + r_[i];
      else
        return 1.0 - g[i];
    };
    const auto lower = [&](const std::vector<double>& g, size_t i) {
      if constexpr (Moving)
        return 1.0 + g[i] + r_[i];
      else
        return 1.0 + g[i];
    };
    const auto dg_p = [&](size_t i) {
      if constexpr (Moving)
        return dg_[i] + dr_[i];
      else
        return dg_[i];
    };
    const auto dg_m = [&](size_t i) {
      if constexpr (Moving)
        return dg_[i] - dr_[i];
      else
        return dg_[i];
    };
    const auto is_positive = [](double x) { return x > 0.0; };
    bool wide = Moving && std::any_of(dr_.begin(), dr_.end(), is_positive);
    double T = 0.0;
    for (size_t k = 0; k < S; ++k) T += h[k];
    const double inc = 1.0 / (2.0 * static_cast<double>(nc));
    double mu = T * inc;
    for (size_t i = 0; i < nc; ++i) {
      lp_[i] = mu / upper(g_, i);
      lm_[i] = mu / lower(g_, i);
    }
    bool skip_curvature = false;
    int poor_steps = 0;
    for (int it = 0; it < kMaxIterations; ++it) {
      const double gap = mu / inc;
      objective_ = wide ? kWideObjective : 1.0;
      for (size_t i = 0; i < nc; ++i) wt_[i] = lp_[i] / upper(g_, i) + lm_[i] / lower(g_, i);
      factorize<M, XN>(v, a, h, gap < kCurvatureGap * T && !skip_curvature,
                       kProximal * std::min(1.0, gap / T));

      const auto max_step = [&]() {
        double t = 1.0;
        for (size_t k = 0; k < S; ++k)
          if (dh_[k] < -kMaxShrink * h[k]) t = std::min(t, -kMaxShrink * h[k] / dh_[k]);
        double r = kBoundary / t;
        for (size_t i = 0; i < nc; ++i)
          r = std::max(r, std::max(dg_p(i) / upper(g_, i), -dg_m(i) / lower(g_, i)));
        return std::min(t, kBoundary / r);
      };
      const auto max_dual = [&](double target, bool corrected) {
        // Step to 99% of the distance at which a multiplier becomes zero
        double r = 0.99;
        for (size_t i = 0; i < nc; ++i) {
          const double cp = corrected ? corr_p_[i] : 0.0, cm = corrected ? corr_m_[i] : 0.0;
          const double np = (target + cp + lp_[i] * dg_p(i)) / upper(g_, i);
          const double nm = (target + cm - lm_[i] * dg_m(i)) / lower(g_, i);
          r = std::max(r, std::max(1.0 - np / lp_[i], 1.0 - nm / lm_[i]));
        }
        return 0.99 / r;
      };
      // Predictor step without centering, which sets the centering and second-order terms of the actual step
      double target = 0.0;
      {
        for (size_t i = 0; i < nc; ++i)
          gr_[i] = wide ? dr_[i] * (lp_[i] / upper(g_, i) - lm_[i] / lower(g_, i)) : 0.0;
        backsolve<M, XN>(pos, v, a, h);
        const double tp = max_step(), td = std::min(max_dual(0.0, false), tp);
        double ga = 0.0;
        for (size_t i = 0; i < nc; ++i) {
          const double sp = upper(g_, i), sm = lower(g_, i);
          const double np = lp_[i] + td * (lp_[i] * dg_p(i) / sp - lp_[i]);
          const double nm = lm_[i] + td * (-lm_[i] * dg_m(i) / sm - lm_[i]);
          ga += np * (sp - tp * dg_p(i)) + nm * (sm + tp * dg_m(i));
        }
        ga *= inc;
        const double ratio = ga / mu;
        // Mehrotra's heuristic: the better the predictor step, the smaller the target
        target = mu * std::min(1.0, std::max(1e-3, ratio * ratio * ratio));
        // Second-order term of the constraints along the step, and of the complementarity products
        retract<M>(tp, v, a, h);
        evaluate<M>(pos, vn_.data(), an_.data(), hn_.data(), wn_.data(), gt_.data());
        for (size_t i = 0; i < nc; ++i) {
          const double sp = upper(g_, i), sm = lower(g_, i);
          const double e = std::min(0.5, std::max(-0.5, gt_[i] - g_[i] - tp * dg_[i]));
          const double dlp = lp_[i] * dg_p(i) / sp - lp_[i], dlm = -lm_[i] * dg_m(i) / sm - lm_[i];
          const double f = tp * tp;
          // Safeguard: bound the second-order corrections relative to mu
          corr_p_[i] = std::min(std::max(lp_[i] * e + f * dlp * dg_p(i), -10 * mu), 10 * mu);
          corr_m_[i] = std::min(std::max(-lm_[i] * e - f * dlm * dg_m(i), -10 * mu), 10 * mu);
        }
      }
      const auto solve_step = [&]() {
        for (size_t i = 0; i < nc; ++i) {
          gr_[i] = (target + corr_p_[i]) / upper(g_, i) - (target + corr_m_[i]) / lower(g_, i);
          if (wide) gr_[i] += dr_[i] * (lp_[i] / upper(g_, i) - lm_[i] / lower(g_, i));
        }
        backsolve<M, XN>(pos, v, a, h);
        return max_step();
      };
      double tp = solve_step();
      if constexpr (Moving) {
        // Retry a poor step without the second-order terms, but with more centering
        if (tp < kPoorStep) {
          target = mu;
          std::fill(corr_p_.begin(), corr_p_.end(), 0.0);
          std::fill(corr_m_.begin(), corr_m_.end(), 0.0);
          tp = solve_step();
        }
      }
      const double td = max_dual(target, true);
      int ls = 0;
      // Each constraint has to keep 0.5% of its slack. 0.6^30 is 2e-7: the step has failed by then.
      for (; ls < 30; ++ls, tp *= kBacktrack) {
        retract<M>(tp, v, a, h);
        const double worst =
            evaluate<M>(pos, vn_.data(), an_.data(), hn_.data(), wn_.data(), gt_.data());
        bool ok = true;
        if constexpr (Moving) {
          for (size_t i = 0; i < nc; ++i) {
            const double limit = 1.0 + std::max(0.0, r_[i] - tp * dr_[i]);
            ok = ok && limit - gt_[i] >= 0.005 * upper(g_, i) &&
                 limit + gt_[i] >= 0.005 * lower(g_, i);
          }
        } else {
          if (!(worst < 1.0)) continue;
          for (size_t i = 0; i < nc; ++i)
            ok = ok && upper(gt_, i) >= 0.005 * upper(g_, i) &&
                 lower(gt_, i) >= 0.005 * lower(g_, i);
        }
        if (ok) break;
      }
      // A poor step under the exact curvature is followed by one Gauss-Newton iteration
      const bool skipped = skip_curvature;
      skip_curvature = !skipped && gap < kCurvatureGap * T && tp < kPoorStep;
      if constexpr (Moving) {
        poor_steps = (tp < kPoorStep) ? poor_steps + 1 : 0;
        if (poor_steps == kMaxPoorSteps) break;
      }
      if (ls == 30) {
        if (skip_curvature) continue;
        break;
      }
      double ga = 0.0;
      for (size_t i = 0; i < nc; ++i) {
        lp_[i] += td * ((target + corr_p_[i] + lp_[i] * dg_p(i)) / upper(g_, i) - lp_[i]);
        lm_[i] += td * ((target + corr_m_[i] - lm_[i] * dg_m(i)) / lower(g_, i) - lm_[i]);
        if constexpr (!Moving) ga += lp_[i] * upper(gt_, i) + lm_[i] * lower(gt_, i);
      }
      const bool was_wide = wide;
      if constexpr (Moving) {
        for (size_t i = 0; wide && i < nc; ++i) {
          r_[i] = std::max(0.0, r_[i] - tp * dr_[i]);
          dr_[i] = (r_[i] > 0.0) ? (1.0 - tp) * dr_[i] : 0.0;
        }
        wide = wide && std::any_of(dr_.begin(), dr_.end(), is_positive);
        for (size_t i = 0; i < nc; ++i) ga += lp_[i] * upper(gt_, i) + lm_[i] * lower(gt_, i);
      }
      mu = ga * inc;
      for (size_t i = 0; i < nc; ++i) {
        const double sp = mu / upper(gt_, i), sm = mu / lower(gt_, i);
        lp_[i] = std::min(std::max(lp_[i], sp / kDualRange), sp * kDualRange);
        lm_[i] = std::min(std::max(lm_[i], sm / kDualRange), sm * kDualRange);
      }
      if (was_wide && !wide) {
        // All limits hold now. Start to minimize the duration with its full weight.
        mu = 0.0;
        for (size_t k = 0; k < S; ++k) mu += hn_[k] * inc;
        for (size_t i = 0; i < nc; ++i) {
          lp_[i] = mu / upper(gt_, i);
          lm_[i] = mu / lower(gt_, i);
        }
      }
      g_.swap(gt_);
      std::copy_n(vn_.begin() + D, (S - 1) * D, v + D);
      std::copy_n(an_.begin() + D, (S - 1) * D, a + D);
      std::copy_n(hn_.begin(), S, h);
      w_.swap(wn_);
      double Tn = 0.0;
      for (size_t k = 0; k < S; ++k) Tn += h[k];
      res.iterations = it + 1;
      const double change = std::abs(Tn - T);
      T = Tn;
      if (!wide && ga < kRelativeGap * T && change < kRelativeGap * T) {
        res.ok = true;
        break;
      }
    }
    if (!wide) res.duration = T;
    return res;
  }

  template <int M>
  WaypointsIpmResult dispatch(const double* pos, double* v, double* a, double* h) {
    switch (D) {
      case 1:
        return moving_ ? run<M, 2, true>(pos, v, a, h) : run<M, 2, false>(pos, v, a, h);
      case 2:
        return moving_ ? run<M, 4, true>(pos, v, a, h) : run<M, 4, false>(pos, v, a, h);
      case 3:
        return moving_ ? run<M, 6, true>(pos, v, a, h) : run<M, 6, false>(pos, v, a, h);
      case 6:
        return moving_ ? run<M, 12, true>(pos, v, a, h) : run<M, 12, false>(pos, v, a, h);
      case 7:
        return moving_ ? run<M, 14, true>(pos, v, a, h) : run<M, 14, false>(pos, v, a, h);
      default:
        return moving_ ? run<M, 0, true>(pos, v, a, h) : run<M, 0, false>(pos, v, a, h);
    }
  }

  //! Fewer pieces are faster, more pieces are closer to the optimum. This matters most for few or long sections.
  int pieces_per_section(const double* pos, const WaypointsSectionLimits* limits) const {
    double ratio = 0.0;  // mean section duration at full velocity, relative to the time to reach it
    for (size_t k = 0; k < S; ++k) {
      double r = 0.0;
      for (size_t u = k * D; u < (k + 1) * D; ++u) {
        const auto& l = limits[u];
        const double dp = pos[u + D] - pos[u], v = dp >= 0.0 ? l.v_max : -l.v_min,
                     a = std::min(l.a_max, -l.a_min);
        r = std::max(r, std::abs(dp) / v / (v / a + a / l.j_max));
      }
      ratio += r / static_cast<double>(S);
    }
    // In long sections, the ramps to full velocity are short compared with equally long pieces
    if (S <= 12 || ratio > 3.0) {
      return 12;
    }
    return (D <= 2 && S > 60) ? 4 : 6;
  }

  WaypointsIpmResult run_with_pieces(int pieces, const double* pos, double* v, double* a,
                                     double* h) {
    switch (pieces) {
      case 4:
        return dispatch<4>(pos, v, a, h);
      case 6:
        return dispatch<6>(pos, v, a, h);
      default:
        return dispatch<12>(pos, v, a, h);
    }
  }

  void initial_durations(const double* pos, const WaypointsSectionLimits* limits, double* h) const {
    for (size_t k = 0; k < S; ++k) {
      double t = 0.0;
      for (size_t u = k * D; u < (k + 1) * D; ++u) {
        const double dp = pos[u + D] - pos[u];
        t = std::max(t, dp >= 0.0 ? dp / limits[u].v_max : dp / limits[u].v_min);
      }
      h[k] = std::max(t, 1e-9);
    }
  }

  //! C2 cubic spline states for the current section durations (tridiagonal solve per joint)
  void spline(const double* pos, double* v, double* a, const double* h) {
    std::vector<double>& c = corr_p_;
    std::vector<double>& y = corr_m_;
    c.resize(S + 1);
    y.resize(S + 1);
    for (size_t d = 0; d < D; ++d) {
      c[0] = 0.0;
      y[0] = v[d];
      for (size_t k = 1; k < S; ++k) {
        const double hl = h[k - 1], hr = h[k];
        const double p0 = pos[(k - 1) * D + d], p1 = pos[k * D + d], p2 = pos[(k + 1) * D + d];
        const double m = 1.0 / (2.0 * (hl + hr) - hr * c[k - 1]);
        c[k] = hl * m;
        y[k] = (3.0 * (hr * (p1 - p0) / hl + hl * (p2 - p1) / hr) - hr * y[k - 1]) * m;
      }
      for (size_t k = S; k-- > 1;) {
        v[k * D + d] = y[k] - c[k] * v[(k + 1) * D + d];
        const double slope = (pos[(k + 1) * D + d] - pos[k * D + d]) / h[k];
        a[k * D + d] = (6.0 * slope - 4.0 * v[k * D + d] - 2.0 * v[(k + 1) * D + d]) / h[k];
      }
    }
  }
};

WaypointsIpm::WaypointsIpm() : impl_(std::make_unique<Impl>()) {}
WaypointsIpm::~WaypointsIpm() = default;

WaypointsIpmResult WaypointsIpm::solve(size_t sections, size_t dofs, const double* pos,
                                       const WaypointsSectionLimits* limits, double* v, double* a,
                                       double* h, double tie_break,
                                       const WaypointsIpmStart& moving_start) {
  Impl& s = *impl_;
  s.S = sections;
  s.D = dofs;
  s.X = 2 * dofs;
  s.tie_break_ = tie_break;
  s.moving_ = static_cast<bool>(moving_start);
  s.scale_.resize(3 * sections * dofs);
  s.center_.resize(3 * sections * dofs);
  for (size_t u = 0; u < sections * dofs; ++u) {
    const auto& l = limits[u];
    s.scale_[3 * u] = 1.0 / l.j_max;
    s.center_[3 * u] = 0.0;
    s.scale_[3 * u + 1] = 2.0 / (l.a_max - l.a_min);
    s.center_[3 * u + 1] = (l.a_max + l.a_min) / (l.a_max - l.a_min);
    s.scale_[3 * u + 2] = 2.0 / (l.v_max - l.v_min);
    s.center_[3 * u + 2] = (l.v_max + l.v_min) / (l.v_max - l.v_min);
  }
  // Most problems converge from the first start. Restart the others from a more centered one and keep the best.
  s.pieces_ = s.pieces_per_section(pos, limits);
  WaypointsIpmResult best;
  for (const double start : {0.9, 0.5}) {
    s.start_ = start;
    double* vs = v;
    double* as = a;
    double* hs = h;
    if (best.duration > 0.0) {
      s.v2_.assign(v, v + (sections + 1) * dofs);
      s.a2_.assign(a, a + (sections + 1) * dofs);
      s.h2_.resize(sections);
      vs = s.v2_.data();
      as = s.a2_.data();
      hs = s.h2_.data();
    }
    if (s.moving_) {
      if (!moving_start(start == 0.9 ? 0 : 1, vs, as, hs)) break;
      s.start_ = 0.9;
    } else {
      s.initial_durations(pos, limits, hs);
      s.spline(pos, vs, as, hs);
    }
    const auto r = s.run_with_pieces(s.pieces_, pos, vs, as, hs);
    const int iterations = best.iterations + r.iterations;
    if (r.duration > 0.0 && (!(best.duration > 0.0) || r.duration < best.duration)) {
      if (vs != v) {
        std::copy_n(vs, (sections + 1) * dofs, v);
        std::copy_n(as, (sections + 1) * dofs, a);
        std::copy_n(hs, sections, h);
      }
      best = r;
      s.best_w_.swap(s.w_);
    }
    best.ok |= r.ok;
    best.iterations = iterations;
    if (r.ok) break;
  }
  return best;
}

int WaypointsIpm::section_jerks(size_t section, size_t dof, double dp, double v0, double a0,
                                double v1, double a1, double h, double* jerk) const {
  const Impl& s = *impl_;
  const auto eval = [&](auto pieces) {
    constexpr int M = decltype(pieces)::value;
    using Basis = SectionBasis<M>;
    const double h2 = h * h;
    double n[Basis::kCols]{dp, v0 * h, v1 * h, a0 * h2, a1 * h2};
    for (int c = 0; c < Basis::kLocal; ++c) {
      n[5 + c] = s.best_w_[(section * s.D + dof) * Basis::kLocal + c] * h2;
    }
    for (int m = 0; m < M; ++m) {
      double x = 0.0;
      for (int c = 0; c < Basis::kCols; ++c) {
        x += Basis::get().row[m][c] * n[c];
      }
      jerk[m] = x / (h2 * h);
    }
    return M;
  };
  switch (s.pieces_) {
    case 4:
      return eval(std::integral_constant<int, 4>{});
    case 6:
      return eval(std::integral_constant<int, 6>{});
    default:
      return 0;
  }
}

}  // namespace vegam::detail::zuegig
