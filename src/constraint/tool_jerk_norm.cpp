#include <vegam/constraint/tool_jerk_norm.hpp>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "norm_polytope.hpp"
#include "third_order_decomp.hpp"
#include "limit_ratios.hpp"
#include "tool_axes.hpp"

namespace vegam {
namespace constraint {

namespace {

Vector anyUnitOrthogonal(Eigen::Index m, const Vector& u1, const Vector& u2) {
  for (Eigen::Index d = 0; d < m; ++d) {
    Vector e = Vector::Unit(m, d);
    Vector w = unitOrthogonal(e, u1, u2, 1e-6);
    if (w.size() > 0) return w;
  }
  return Vector();
}

std::vector<Eigen::Vector3d> buildSphereDirections(int K) {
  std::vector<Eigen::Vector3d> dirs;
  if (K == 6) return {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  if (K == 26) {
    for (int i : {-1, 0, 1})
      for (int j : {-1, 0, 1})
        for (int k : {-1, 0, 1})
          if (i || j || k) dirs.push_back(Eigen::Vector3d(i, j, k).normalized());
    return dirs;
  }
  const int mask = K == 12 ? 1 : K == 20 ? 2 : K == 32 ? 3 : K == 42 ? 5 : K == 62 ? 7 : 0;
  if (mask) {
    const double phi = 0.5 * (1.0 + std::sqrt(5.0));
    std::vector<Eigen::Vector3d> iv;
    for (double s1 : {-1.0, 1.0})
      for (double s2 : {-1.0, 1.0}) {
        iv.push_back(Eigen::Vector3d(0.0, s1, s2 * phi).normalized());
        iv.push_back(Eigen::Vector3d(s1, s2 * phi, 0.0).normalized());
        iv.push_back(Eigen::Vector3d(s2 * phi, 0.0, s1).normalized());
      }
    double el = infty;
    for (std::size_t i = 0; i < iv.size(); ++i)
      for (std::size_t j = i + 1; j < iv.size(); ++j) el = std::min(el, (iv[i] - iv[j]).norm());
    if (mask & 1) dirs.insert(dirs.end(), iv.begin(), iv.end());
    for (std::size_t i = 0; (mask & 6) && i < iv.size(); ++i)
      for (std::size_t j = i + 1; j < iv.size(); ++j) {
        if (std::abs((iv[i] - iv[j]).norm() - el) >= 1e-4) continue;
        if (mask & 4) dirs.push_back((iv[i] + iv[j]).normalized());
        for (std::size_t k = j + 1; (mask & 2) && k < iv.size(); ++k)
          if (std::abs((iv[i] - iv[k]).norm() - el) < 1e-4 &&
              std::abs((iv[j] - iv[k]).norm() - el) < 1e-4)
            dirs.push_back((iv[i] + iv[j] + iv[k]).normalized());
      }
    return dirs;
  }
  // Antipodal Fibonacci hemisphere.
  const int half = K / 2;
  const double goldenAngle = kPi * (1.0 + std::sqrt(5.0));
  dirs.reserve(K);
  for (int i = 0; i < half; ++i) {
    const double idx = i + 0.5, z = 1.0 - idx / half, r = std::sqrt(std::max(0.0, 1.0 - z * z));
    dirs.emplace_back(z, r * std::cos(goldenAngle * idx), r * std::sin(goldenAngle * idx));
  }
  for (int i = 0; i < half; ++i) dirs.push_back(-dirs[i]);
  return dirs;
}

}  // namespace

// Build inscribed polyhedron {y : N * y <= rho} in the unit sphere with vertices at +-e1
// via the dual convex hull of K antipodal face normals on S^2.
void buildInscribed3DPolyhedron(int K, Matrix& normalsOut, value_type& rhoOut) {
  const std::vector<Eigen::Vector3d> pts = buildSphereDirections(K);
  const int n = static_cast<int>(pts.size());
  auto argmax = [&](auto&& score) {
    int bestIdx = 0;
    double bestVal = -1;
    for (int i = 0; i < n; ++i)
      if (const double v = score(i); v > bestVal) {
        bestVal = v;
        bestIdx = i;
      }
    return bestIdx;
  };
  const int i0 = 0, i1 = argmax([&](int i) { return (pts[i] - pts[i0]).squaredNorm(); });
  const int i2 =
      argmax([&](int i) { return (pts[i] - pts[i0]).cross(pts[i1] - pts[i0]).squaredNorm(); });
  const Eigen::Vector3d n0 = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]);
  const int i3 = argmax([&](int i) { return std::abs((pts[i] - pts[i0]).dot(n0)); });
  const Eigen::Vector3d center = 0.25 * (pts[i0] + pts[i1] + pts[i2] + pts[i3]);
  using Face = std::array<int, 3>;
  auto faceNormal = [&](const Face& f) {
    return (pts[f[1]] - pts[f[0]]).cross(pts[f[2]] - pts[f[0]]);
  };
  std::vector<Face> faces{{i0, i1, i2}, {i0, i1, i3}, {i0, i2, i3}, {i1, i2, i3}};
  for (Face& f : faces)
    if (faceNormal(f).dot(pts[f[0]] - center) < 0) std::swap(f[1], f[2]);
  for (int p = 0; p < n; ++p) {
    if (p == i0 || p == i1 || p == i2 || p == i3) continue;
    std::vector<Face> visible, kept;
    kept.reserve(faces.size());
    for (const Face& f : faces)
      (faceNormal(f).dot(pts[p] - pts[f[0]]) > 1e-11 ? visible : kept).push_back(f);
    if (visible.empty()) continue;
    std::set<std::pair<int, int>> visEdges;
    for (const Face& f : visible) {
      visEdges.insert({f[0], f[1]});
      visEdges.insert({f[1], f[2]});
      visEdges.insert({f[2], f[0]});
    }
    for (const auto& e : visEdges)
      if (!visEdges.count({e.second, e.first})) kept.push_back({e.first, e.second, p});
    faces = std::move(kept);
  }
  double bestR2 = 0;
  Eigen::Vector3d bestV(1, 0, 0);
  for (const Face& f : faces) {
    const Eigen::Vector3d fn = faceNormal(f);
    const double fnNorm = fn.norm();
    if (!(fnNorm > 1e-14)) continue;
    Eigen::Vector3d u = fn / fnNorm;
    double d = u.dot(pts[f[0]]);
    if (d < 0) {
      u = -u;
      d = -d;
    }
    if (d > 1e-12 && 1.0 / (d * d) > bestR2) {
      bestR2 = 1.0 / (d * d);
      bestV = u / d;
    }
  }
  const double Rmax = std::sqrt(bestR2);
  const Eigen::Vector3d e1 = bestV / Rmax, e2 = e1.unitOrthogonal().normalized();
  Eigen::Matrix3d Q;
  Q << e1.transpose(), e2.transpose(), e1.cross(e2).transpose();
  normalsOut.resize(n, 3);
  for (int i = 0; i < n; ++i) normalsOut.row(i) = (Q * pts[i]).transpose();
  rhoOut = 1.0 / Rmax;
}

namespace {

// Limit disk in plane (e1, e2): squared radius R_sq and e2 offset d2 of D.
bool planarLimitDisk(value_type limit, const Vector& D, const Vector& e1, const Vector& e2,
                     value_type& R_sq, value_type& d2) {
  const value_type d1 = e1.dot(D);
  d2 = e2.dot(D);
  R_sq = limit * limit - (D - d1 * e1 - d2 * e2).squaredNorm();
  return std::isfinite(limit) && R_sq >= 0;
}

// Shared upper-arc side count when interval endpoints disagree, so interpolated row r
// tracks the same polygon side across the interval (0 = let each end choose its own).
int intervalUpperSides(int K, bool usable0, value_type R_sq0, value_type d2_0, bool usable1,
                       value_type R_sq1, value_type d2_1) {
  if (!usable0 || !usable1) return 0;
  const bool deg0 = inscribed2DChordDegenerate(R_sq0, d2_0);
  const bool deg1 = inscribed2DChordDegenerate(R_sq1, d2_1);
  if (deg0 && deg1 && (d2_0 >= 0) == (d2_1 >= 0)) return 0;  // the same regular K-gon
  const value_type a0 = inscribed2DChordAngle(R_sq0, d2_0);
  const value_type a1 = inscribed2DChordAngle(R_sq1, d2_1);
  if (!deg0 && !deg1) {
    const int n0 = inscribed2DUpperSides(K, a0);
    if (n0 == inscribed2DUpperSides(K, a1)) return 0;
  }
  int best = 1;
  value_type bestAngle = infty;
  for (int n = 1; n < K; ++n) {
    const value_type angle =
        std::max(inscribed2DLargestSideAngle(K, n, a0), inscribed2DLargestSideAngle(K, n, a1));
    if (angle < bestAngle) {
      bestAngle = angle;
      best = n;
    }
  }
  return best;
}

void fill2DPolygonRows(int K, value_type limit, const Vector& A, const Vector& B, const Vector& C,
                       const Vector& E, const Vector& D, const Vector& e1, const Vector& e2,
                       Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd, Vector& G,
                       int nUpper = 0) {
  Fa.setZero(K);
  Fb.setZero(K);
  Fc.setZero(K);
  Fe.setZero(K);
  Fd.setZero(K);
  G.resize(K);
  if (!std::isfinite(limit)) {
    G.setConstant(infty);
    return;
  }
  value_type R_sq, d2;
  if (!planarLimitDisk(limit, D, e1, e2, R_sq, d2)) {
    G.setConstant(-1);
    return;
  }
  const value_type d1 = e1.dot(D);
  const value_type a1 = e1.dot(A), a2 = e2.dot(A);
  const value_type b1 = e1.dot(B), b2 = e2.dot(B);
  const value_type c1 = e1.dot(C), c2 = e2.dot(C);
  const value_type e1v = e1.dot(E), e2v = e2.dot(E);
  forEachInscribed2DSide(
      K, R_sq, d2,
      [&](int k, value_type nx, value_type ny, value_type rhs) {
        Fa[k] = nx * a1 + ny * a2;
        Fb[k] = nx * b1 + ny * b2;
        Fc[k] = nx * c1 + ny * c2;
        Fe[k] = nx * e1v + ny * e2v;
        Fd[k] = nx * d1 + ny * d2;
        G[k] = rhs;
      },
      nUpper);
}

void fill3DPolyhedronRows(const Matrix& normals, value_type rho, value_type limit, const Vector& A,
                          const Vector& B, const Vector& C, const Vector& E, const Vector& D,
                          const Vector& e1, const Vector& e2, const Vector& e3, Vector& Fa,
                          Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd, Vector& G) {
  const Eigen::Index K = normals.rows();
  Fa.setZero(K);
  Fb.setZero(K);
  Fc.setZero(K);
  Fe.setZero(K);
  Fd.setZero(K);
  G.resize(K);
  if (!std::isfinite(limit)) {
    G.setConstant(infty);
    return;
  }
  const Eigen::Vector3d dp(e1.dot(D), e2.dot(D), e3.dot(D));
  const Vector dPerp = D - dp[0] * e1 - dp[1] * e2 - dp[2] * e3;
  const value_type R2 = limit * limit - dPerp.squaredNorm();
  if (R2 < 0) {
    G.setConstant(-1);
    return;
  }
  const value_type R = std::sqrt(R2);
  const Eigen::Vector3d ap(e1.dot(A), e2.dot(A), e3.dot(A));
  const Eigen::Vector3d bp(e1.dot(B), e2.dot(B), e3.dot(B));
  const Eigen::Vector3d cp(e1.dot(C), e2.dot(C), e3.dot(C));
  const Eigen::Vector3d ep(e1.dot(E), e2.dot(E), e3.dot(E));
  if (A.size() > 3) {
    const value_type eNormSq = E.squaredNorm();
    if (eNormSq > 0) {
      const value_type ePerpSq = (E - ep[0] * e1 - ep[1] * e2 - ep[2] * e3).squaredNorm();
      const value_type scaleSq =
          std::max({A.squaredNorm(), B.squaredNorm(), C.squaredNorm(), eNormSq});
      if (ePerpSq > 1e-12 * scaleSq)
        throw std::invalid_argument(
            "ToolJerkNorm: for output dimension > 3, span(A, B, C, E) must have dimension at most "
            "3 (select at most 3 axes via `axes`).");
    }
  }
  Fa.noalias() = normals * ap;
  Fb.noalias() = normals * bp;
  Fc.noalias() = normals * cp;
  Fe.noalias() = normals * ep;
  Fd.noalias() = normals * dp;
  G.setConstant(rho * R);
}

void pickLocalBasis(const Vector& A, const Vector& B, const Vector& C, const Vector& E,
                    const Vector* prevE1, Vector& e1, Vector& e2, Vector& e3) {
  const Eigen::Index m = A.size();
  const value_type eps = 1e-9 * std::max({A.norm(), B.norm(), C.norm(), E.norm()});
  const Vector empty;
  auto firstOrtho = [&](const Vector& u1, const Vector& u2,
                        std::initializer_list<const Vector*> cands) {
    for (const Vector* v : cands)
      if (Vector w = unitOrthogonal(*v, u1, u2, eps); w.size() > 0) return w;
    return Vector();
  };
  e1 = firstOrtho(empty, empty, {&A, &B, &C, &E});
  if (e1.size() == 0) e1 = (prevE1 && prevE1->size() > 0) ? *prevE1 : Vector::Unit(m, 0).eval();
  if (prevE1 && e1.dot(*prevE1) < 0) e1 = -e1;
  e2 = firstOrtho(e1, empty, {&B, &C, &E});
  e3 = (m >= 3 && e2.size() > 0) ? firstOrtho(e1, e2, {&C, &E}) : Vector();
}

}  // namespace

ToolJerkNorm::ToolJerkNorm(Kinematics toolJerk, value_type limit, Axes axes, int directions)
    : LinearConstraint(0, 0, false, false, false),
      m_toolJerk(std::move(toolJerk)),
      m_limit(limit),
      m_axes(std::move(axes)),
      m_directions(directions) {
  if (!m_toolJerk) throw std::invalid_argument("ToolJerkNorm: no tool jerk function.");
  checkToolNormLimit("ToolJerkNorm", "jerk", m_limit, m_axes);
  if (directions < 6 || directions % 2 != 0)
    throw std::invalid_argument(
        "ToolJerkNorm: the number of directions must be even and at least 6.");
  buildInscribed3DPolyhedron(m_directions, m_normals3D, m_rho3D);
}

ToolJerkNorm::ToolJerkNorm(Kinematics toolJerk, ScalarLimitFn limitFn, Axes axes, int directions)
    : ToolJerkNorm(std::move(toolJerk), 0, std::move(axes), directions) {
  if (!limitFn) throw std::invalid_argument("ToolJerkNorm: missing jerk limit function.");
  m_limitFn = std::move(limitFn);
}

value_type ToolJerkNorm::limitAt(value_type s) const {
  if (!m_limitFn) return m_limit;
  const value_type limit = m_limitFn(s);
  if (!(limit >= 0)) throw std::invalid_argument("ToolJerkNorm: jerk limit must be non-negative.");
  return limit;
}

std::ostream& ToolJerkNorm::print(std::ostream& os) const {
  os << "ToolJerkNorm\n";
  LinearConstraint::print(os);
  printToolAxes(os, m_axes);
  if (m_limitFn) return os << "    Path-dependent jerk norm limit\n";
  return os << "    Jerk limit: " << m_limit << "\n"
            << "    Directions: " << m_directions << "\n";
}

Vector ToolJerkNorm::toolJerk(const Vector& q, const Vector& qd, const Vector& qdd,
                              const Vector& qddd) const {
  return selectToolAxes("ToolJerkNorm", m_toolJerk(q, qd, qdd, qddd), m_axes, -1);
}

void ToolJerkNorm::computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq,
                                           const Vector& ddq, const Vector& dddq, Vector& Fa,
                                           Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd,
                                           Vector& G) const {
  const value_type limit = limitAt(s);
  Vector A, B, C, E, D;
  decomposeThirdOrder(
      "ToolJerkNorm",
      [&](const Vector& q_, const Vector& qd_, const Vector& qdd_, const Vector& qddd_) {
        return toolJerk(q_, qd_, qdd_, qddd_);
      },
      q, dq, ddq, dddq, A, B, C, E, D);
  Vector e1, e2, e3;
  pickLocalBasis(A, B, C, E, nullptr, e1, e2, e3);
  if (e3.size() == 0)
    fill2DPolygonRows(m_directions, limit, A, B, C, E, D, e1,
                      e2.size() > 0 ? e2 : Vector::Zero(A.size()).eval(), Fa, Fb, Fc, Fe, Fd, G);
  else
    fill3DPolyhedronRows(m_normals3D, m_rho3D, limit, A, B, C, E, D, e1, e2, e3, Fa, Fb, Fc, Fe, Fd,
                         G);
}

void ToolJerkNorm::computeThirdOrderIntervalParams(const GeometricPath&, const Vector& gridpoints,
                                                   const Vectors& q, const Vectors& dq,
                                                   const Vectors& ddq, const Vectors& dddqStart,
                                                   const Vectors& dddqEnd, Vectors& Fa, Vectors& Fb,
                                                   Vectors& Fc, Vectors& Fe, Vectors& Fd,
                                                   Vectors& G) const {
  const std::size_t N = gridpoints.size() > 0 ? gridpoints.size() - 1 : 0;
  if (q.size() != N + 1 || dq.size() != N + 1 || ddq.size() != N + 1 || dddqStart.size() != N ||
      dddqEnd.size() != N)
    throw std::invalid_argument("ToolJerkNorm: mismatched path derivative array sizes.");
  const std::size_t n2 = 2 * N;
  Fa.resize(n2);
  Fb.resize(n2);
  Fc.resize(n2);
  Fe.resize(n2);
  Fd.resize(n2);
  G.resize(n2);
  if (n2 == 0) return;

  Vector limits(gridpoints.size());
  for (Eigen::Index k = 0; k < gridpoints.size(); ++k) limits[k] = limitAt(gridpoints[k]);

  Vectors As(n2), Bs(n2), Cs(n2), Es(n2), Ds(n2);
  auto eval = [&](const Vector& q_, const Vector& qd_, const Vector& qdd_, const Vector& qddd_) {
    return toolJerk(q_, qd_, qdd_, qddd_);
  };
  for (std::size_t k = 0; k < N; ++k) {
    const std::size_t i0 = 2 * k, i1 = 2 * k + 1;
    if (k > 0 && dddqStart[k] == dddqEnd[k - 1]) {
      As[i0] = As[i0 - 1];
      Bs[i0] = Bs[i0 - 1];
      Cs[i0] = Cs[i0 - 1];
      Es[i0] = Es[i0 - 1];
      Ds[i0] = Ds[i0 - 1];
    } else {
      decomposeThirdOrder("ToolJerkNorm", eval, q[k], dq[k], ddq[k], dddqStart[k], As[i0], Bs[i0],
                          Cs[i0], Es[i0], Ds[i0]);
    }
    decomposeThirdOrder("ToolJerkNorm", eval, q[k + 1], dq[k + 1], ddq[k + 1], dddqEnd[k], As[i1],
                        Bs[i1], Cs[i1], Es[i1], Ds[i1]);
  }

  const Eigen::Index m = As[0].size();
  for (std::size_t i = 1; i < n2; ++i) {
    if (As[i].size() != m)
      throw std::invalid_argument("ToolJerkNorm: kinematics output size changed along the path.");
  }

  const Vector empty;
  Vectors e1s(n2), e2s(n2), e3s(n2);
  bool has3D = false;
  for (std::size_t i = 0; i < n2; ++i) {
    pickLocalBasis(As[i], Bs[i], Cs[i], Es[i], i > 0 ? &e1s[i - 1] : nullptr, e1s[i], e2s[i],
                   e3s[i]);
    if (e3s[i].size() > 0) has3D = true;
  }

  if (!has3D) {
    smoothFrameAxis(e1s, e2s);
    Vectors e2Full(n2);
    for (std::size_t i = 0; i < n2; ++i)
      e2Full[i] = e2s[i].size() > 0 ? e2s[i] : Vector::Zero(m).eval();
    for (std::size_t k = 0; k < N; ++k) {
      const std::size_t i0 = 2 * k, i1 = i0 + 1;
      value_type R_sq0, d2_0, R_sq1, d2_1;
      const bool usable0 = planarLimitDisk(limits[k], Ds[i0], e1s[i0], e2Full[i0], R_sq0, d2_0);
      const bool usable1 = planarLimitDisk(limits[k + 1], Ds[i1], e1s[i1], e2Full[i1], R_sq1, d2_1);
      const int nUpper =
          intervalUpperSides(m_directions, usable0, R_sq0, d2_0, usable1, R_sq1, d2_1);
      for (std::size_t i : {i0, i1})
        fill2DPolygonRows(m_directions, limits[(i + 1) / 2], As[i], Bs[i], Cs[i], Es[i], Ds[i],
                          e1s[i], e2Full[i], Fa[i], Fb[i], Fc[i], Fe[i], Fd[i], G[i], nUpper);
    }
  } else if (m == 3) {
    // Twist-free Bishop (parallel-transport) frame along e1 so the frame stays smooth at inflections.
    std::size_t seed = 0;
    while (seed < n2 && e2s[seed].size() == 0) ++seed;
    for (std::size_t i = seed + 1; i < n2; ++i) {
      e2s[i] = unitOrthogonal(e2s[i - 1], e1s[i], empty, 1e-9);
      if (e2s[i].size() == 0) e2s[i] = anyUnitOrthogonal(3, e1s[i], empty);
    }
    for (std::size_t i = seed; i-- > 0;) {
      e2s[i] = unitOrthogonal(e2s[i + 1], e1s[i], empty, 1e-9);
      if (e2s[i].size() == 0) e2s[i] = anyUnitOrthogonal(3, e1s[i], empty);
    }
    for (std::size_t i = 0; i < n2; ++i) {
      const Eigen::Vector3d u1 = e1s[i].head<3>(), u2 = e2s[i].head<3>();
      e3s[i].resize(3);
      e3s[i].head<3>() = u1.cross(u2);
      fill3DPolyhedronRows(m_normals3D, m_rho3D, limits[(i + 1) / 2], As[i], Bs[i], Cs[i], Es[i],
                           Ds[i], e1s[i], e2s[i], e3s[i], Fa[i], Fb[i], Fc[i], Fe[i], Fd[i], G[i]);
    }
  } else {
    smoothFrameAxis(e1s, e2s);
    for (std::size_t i = 0; i < n2; ++i)
      if (e2s[i].size() == 0) e2s[i] = anyUnitOrthogonal(m, e1s[i], empty);
    smoothFrameAxis(e1s, e3s, &e2s);
    for (std::size_t i = 0; i < n2; ++i) {
      if (e3s[i].size() == 0) e3s[i] = anyUnitOrthogonal(m, e1s[i], e2s[i]);
      fill3DPolyhedronRows(m_normals3D, m_rho3D, limits[(i + 1) / 2], As[i], Bs[i], Cs[i], Es[i],
                           Ds[i], e1s[i], e2s[i], e3s[i], Fa[i], Fb[i], Fc[i], Fe[i], Fd[i], G[i]);
    }
  }
}

void ToolJerkNorm::limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                               const Eigen::Ref<const Matrix>& qd,
                               const Eigen::Ref<const Matrix>& qdd,
                               const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const {
  const Eigen::Index n = s.size();
  detail::checkSampleCounts(n, q, qd, qdd, qddd);
  ratios.resize(1, n);
  Vector qi, qdi, qddi, qdddi;
  for (Eigen::Index i = 0; i < n; ++i) {
    qi = q.col(i);
    qdi = qd.col(i);
    qddi = qdd.col(i);
    qdddi = qddd.col(i);
    ratios(0, i) = normRatio(toolJerk(qi, qdi, qddi, qdddi).norm(), limitAt(s[i]));
  }
}

}  // namespace constraint
}  // namespace vegam
