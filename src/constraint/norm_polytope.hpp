// Shared 2D inscribed polygon and moving-frame helpers for norm constraints
// (ToolAccelerationNorm and ToolJerkNorm).
#ifndef VEGAM_SRC_CONSTRAINT_NORM_POLYTOPE_HPP
#define VEGAM_SRC_CONSTRAINT_NORM_POLYTOPE_HPP

#include <algorithm>
#include <cmath>
#include <vegam/vegam.hpp>

namespace vegam {
namespace constraint {

constexpr value_type kPi = 3.14159265358979323846;

/// Unit vector along `v` minus its components on `u1` and `u2` (either may be
/// empty), or empty if the residual norm is not above `threshold`.
inline Vector unitOrthogonal(const Vector& v, const Vector& u1, const Vector& u2,
                             value_type threshold) {
  Vector w = v;
  if (u1.size() > 0) w -= u1.dot(w) * u1;
  if (u2.size() > 0) w -= u2.dot(w) * u2;
  const value_type n = w.norm();
  if (!(n > threshold)) return Vector();
  return w / n;
}

inline Vector unitOrthogonal(const Vector& v, const Vector& u1, value_type threshold) {
  static const Vector empty;
  return unitOrthogonal(v, u1, empty, threshold);
}

/// Propagates missing directions and aligns signs along a frame axis sequence
/// (`axis`), keeping each vector orthogonal to `e1s` (and `e2s` when given).
inline void smoothFrameAxis(const Vectors& e1s, Vectors& axis, const Vectors* e2s = nullptr,
                            value_type threshold = 1e-9) {
  const std::size_t n = axis.size();
  static const Vector empty;
  auto second = [&](std::size_t i) -> const Vector& { return e2s ? (*e2s)[i] : empty; };
  for (std::size_t i = 1; i < n; ++i) {
    if (axis[i].size() == 0 && axis[i - 1].size() > 0)
      axis[i] = unitOrthogonal(axis[i - 1], e1s[i], second(i), threshold);
    else if (axis[i].size() > 0 && axis[i - 1].size() > 0 && axis[i].dot(axis[i - 1]) < 0)
      axis[i] = -axis[i];
  }
  for (std::size_t i = n; i-- > 1;) {
    const std::size_t idx = i - 1;
    if (axis[idx].size() == 0 && axis[idx + 1].size() > 0)
      axis[idx] = unitOrthogonal(axis[idx + 1], e1s[idx], second(idx), threshold);
  }
}

/// Whether the horizontal chord through `(0, d2)` of the disk of squared
/// radius `R_sq` degenerates to a point (or misses the disk), in which case
/// forEachInscribed2DSide emits a regular K-gon by default.
inline bool inscribed2DChordDegenerate(value_type R_sq, value_type d2) {
  return !(R_sq - d2 * d2 > 1e-24 * R_sq);
}

/// Angle of the right endpoint of the horizontal chord through `(0, d2)`:
/// the upper arc has length pi - 2 alpha and the lower arc pi + 2 alpha.
/// +-pi/2 when the chord degenerates.
inline value_type inscribed2DChordAngle(value_type R_sq, value_type d2) {
  return std::atan2(d2, std::sqrt(std::max(R_sq - d2 * d2, value_type(0))));
}

/// Largest side angle of the K-gon with `nUpper` sides on the upper arc and
/// `K - nUpper` on the lower arc, for the chord angle `alpha`.
inline value_type inscribed2DLargestSideAngle(int K, int nUpper, value_type alpha) {
  return std::max((kPi - 2 * alpha) / nUpper, (kPi + 2 * alpha) / (K - nUpper));
}

/// Number of sides on the upper arc, in [1, K - 1], that minimizes the
/// largest side angle for the chord angle `alpha`.
inline int inscribed2DUpperSides(int K, value_type alpha) {
  const value_type exact = K * (kPi - 2 * alpha) / (2 * kPi);
  const int n1 = std::min(K - 1, std::max(1, static_cast<int>(std::floor(exact))));
  const int n2 = std::min(K - 1, std::max(1, static_cast<int>(std::ceil(exact))));
  return inscribed2DLargestSideAngle(K, n1, alpha) <= inscribed2DLargestSideAngle(K, n2, alpha)
             ? n1
             : n2;
}

// Emit K sides (k, nx, ny, rhs) inscribed in the disk of radius sqrt(R_sq).
// Places chord endpoints at (0, d2) as vertices when non-degenerate; positive
// `nUpper` forces a shared upper/lower arc split across adjacent disks.
template <typename Emit>
inline void forEachInscribed2DSide(int K, value_type R_sq, value_type d2, Emit&& emit,
                                   int nUpper = 0) {
  const value_type R = std::sqrt(R_sq);
  auto emitSide = [&](int k, value_type t0, value_type step) {
    const value_type mid = t0 + 0.5 * step;
    emit(k, std::cos(mid), std::sin(mid), R * std::cos(0.5 * step));
  };
  if (nUpper <= 0 && inscribed2DChordDegenerate(R_sq, d2)) {
    const value_type start = d2 >= 0 ? 0.5 * kPi : -0.5 * kPi;
    const value_type step = 2 * kPi / K;
    for (int k = 0; k < K; ++k) emitSide(k, start + k * step, step);
    return;
  }
  const value_type alpha = inscribed2DChordAngle(R_sq, d2);
  const int n_upper = nUpper > 0 ? std::min(nUpper, K - 1) : inscribed2DUpperSides(K, alpha);
  const int n_lower = K - n_upper;
  const value_type step_upper = (kPi - 2 * alpha) / n_upper;
  const value_type step_lower = (kPi + 2 * alpha) / n_lower;
  for (int k = 0; k < K; ++k) {
    const bool upper = k < n_upper;
    const value_type start = upper ? alpha : kPi - alpha;
    const value_type step = upper ? step_upper : step_lower;
    const value_type t0 = start + (upper ? k : k - n_upper) * step;
    emitSide(k, t0, step);
  }
}

/// Builds the inscribed polyhedron {y : normals * y <= rho} of the unit sphere with `K` antipodal
/// faces and vertices at +-e1.
void buildInscribed3DPolyhedron(int K, Matrix& normals, value_type& rho);

}  // namespace constraint
}  // namespace vegam

#endif  // VEGAM_SRC_CONSTRAINT_NORM_POLYTOPE_HPP
