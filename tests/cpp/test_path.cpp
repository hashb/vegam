#include <gtest/gtest.h>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <vegam/geometric_path.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/geometric_path/smoothing.hpp>

#include "geometric_path/path_columns.hpp"
#include "is_near.hpp"
#include "test_random.hpp"

using namespace vegam;

namespace {
// Largest jump of the derivative of the given order at interior breakpoints.
double maxJump(const PiecewisePolyPath& p, int order) {
  double jump = 0;
  for (std::size_t k = 1; k < p.numSegments(); ++k) {
    const Matrix& l = p.segmentCoefficients(k - 1);
    const Matrix& r = p.segmentCoefficients(k);
    const double h = p.breakpoints()[k] - p.breakpoints()[k - 1];
    const int degree = static_cast<int>(l.rows()) - 1;
    for (Eigen::Index j = 0; j < l.cols(); ++j) {
      double left = 0, factorial = 1;
      for (int i = 0; i <= degree; ++i) {
        const int e = degree - i;
        if (e < order) continue;
        double factor = 1;
        for (int m = 0; m < order; ++m) factor *= e - m;
        left += l(i, j) * factor * std::pow(h, e - order);
      }
      for (int m = 2; m <= order; ++m) factorial *= m;
      jump = std::max(jump, std::abs(left - factorial * r(degree - order, j)));
    }
  }
  return jump;
}

Vectors randomWaypoints(int n, int dof, unsigned seed) {
  return vegam_test::randomWaypoints(n, dof, seed);
}
}  // namespace

TEST(Path, CubicSplineInterpolatesWithC2Continuity) {
  const Vectors w = randomWaypoints(7, 3, 1);
  const Vector t = (Vector(7) << 0, 0.1, 0.35, 0.4, 0.7, 0.9, 1.2).finished();
  for (const BoundaryCond::Type bcType :
       {BoundaryCond::NotAKnot, BoundaryCond::Clamped, BoundaryCond::Natural}) {
    const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(w, t, {bcType, bcType});
    for (int i = 0; i < 7; ++i)
      EXPECT_LT((p->evalSingle(t[i]) - w[i]).cwiseAbs().maxCoeff(), 1e-12);
    for (int i = 1; i < 6; ++i) {
      // Compare the actual one-sided limits. Sampling at t +/- epsilon also
      // measures the (potentially large) derivative over that displacement.
      const Matrix& l = p->segmentCoefficients(i - 1);
      const Matrix& r = p->segmentCoefficients(i);
      const value_type h = t[i] - t[i - 1];
      EXPECT_LT(((((l.row(0) * h + l.row(1)) * h + l.row(2)) * h + l.row(3)) - r.row(3))
                    .cwiseAbs()
                    .maxCoeff(),
                1e-12);
      EXPECT_LT(
          (((3 * l.row(0) * h + 2 * l.row(1)) * h + l.row(2)) - r.row(2)).cwiseAbs().maxCoeff(),
          1e-11);
      EXPECT_LT((6 * l.row(0) * h + 2 * l.row(1) - 2 * r.row(1)).cwiseAbs().maxCoeff(), 1e-10);
    }
    if (bcType == BoundaryCond::Clamped) {
      EXPECT_LT(p->evalSingle(t[0], 1).cwiseAbs().maxCoeff(), 1e-12);
      EXPECT_LT(p->evalSingle(t[6], 1).cwiseAbs().maxCoeff(), 1e-12);
    }
    if (bcType == BoundaryCond::Natural) {
      EXPECT_LT(p->evalSingle(t[0], 2).cwiseAbs().maxCoeff(), 1e-10);
      EXPECT_LT(p->evalSingle(t[6], 2).cwiseAbs().maxCoeff(), 1e-10);
    }
    if (bcType == BoundaryCond::NotAKnot) {
      // Third derivative continuous at the second and second-to-last knots.
      EXPECT_LT(
          (p->evalSingle(t[1] - 1e-9, 3) - p->evalSingle(t[1] + 1e-9, 3)).cwiseAbs().maxCoeff(),
          1e-6);
    }
  }
  // Omitting pathPositions defaults to normalized chord-length knots on [0, 1].
  const PiecewisePolyPathPtr autoKnots =
      PiecewisePolyPath::cubicSpline(w, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  EXPECT_NEAR(autoKnots->pathInterval()[0], 0.0, 1e-14);
  EXPECT_NEAR(autoKnots->pathInterval()[1], 1.0, 1e-14);
  EXPECT_NEAR(autoKnots->length(), 1.0, 1e-14);
  const Vector& wp = autoKnots->waypointPositions();
  EXPECT_EQ(wp.size(), 7);
  for (int i = 0; i < 7; ++i)
    EXPECT_LT((autoKnots->evalSingle(wp[i]) - w[i]).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(Path, ChordLengthKnotsEndExactlyAtOne) {
  // x * (1 / x) != 1.0 for these totals; both waypoint layouts must still end at exactly s = 1.
  const BoundaryCond notAKnot(BoundaryCond::NotAKnot);  // linear through two points
  for (const double length : {49.0, 98.0, 103.0, 107.0, 161.0, 187.0, 196.0, 197.0}) {
    Matrix columns(1, 2);
    columns << 0.0, length;
    const Vectors list{columns.col(0), columns.col(1)};
    const PiecewisePolyPathPtr paths[] = {
        detail::PathColumns::cubicSpline(columns, BoundaryCondFull{notAKnot, notAKnot}),
        PiecewisePolyPath::cubicSpline(list, {}, {notAKnot, notAKnot})};
    for (const PiecewisePolyPathPtr& p : paths) {
      EXPECT_EQ(p->pathInterval()[1], 1.0) << "length " << length;
      EXPECT_EQ(p->waypointPositions()[1], 1.0) << "length " << length;
      EXPECT_NEAR(p->evalSingle(1.0, 1)[0], length, 1e-9 * length) << "length " << length;
    }
  }
}

TEST(Path, NotAKnotSplineReproducesCubicPolynomial) {
  // not-a-knot reproduces any cubic exactly.
  Vectors w;
  const Vector t = Vector::LinSpaced(6, -1, 2);
  for (int i = 0; i < 6; ++i) {
    const double s = t[i];
    w.push_back((Vector(1) << 1 - 2 * s + 0.5 * s * s * s).finished());
  }
  const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(w, t);
  for (double s : {-0.9, 0.0, 0.33, 1.7}) {
    EXPECT_NEAR(p->evalSingle(s)[0], 1 - 2 * s + 0.5 * s * s * s, 1e-12);
    EXPECT_NEAR(p->evalSingle(s, 1)[0], -2 + 1.5 * s * s, 1e-11);
    EXPECT_NEAR(p->evalSingle(s, 2)[0], 3 * s, 1e-10);
    EXPECT_NEAR(p->evalSingle(s, 3)[0], 3, 1e-9);
    EXPECT_NEAR(p->evalSingle(s, 4)[0], 0, 1e-12);
  }
}

TEST(Path, CubicSplineSpecialCases) {
  const Vectors w2 = randomWaypoints(2, 2, 2);
  const PiecewisePolyPathPtr line =
      PiecewisePolyPath::cubicSpline(w2, (Vector(2) << 0, 1).finished());
  EXPECT_LT((line->evalSingle(0.5) - 0.5 * (w2[0] + w2[1])).cwiseAbs().maxCoeff(), 1e-12);
  const Vectors w3 = randomWaypoints(3, 2, 3);
  const PiecewisePolyPathPtr parabola =
      PiecewisePolyPath::cubicSpline(w3, (Vector(3) << 0, 1, 3).finished());
  EXPECT_LT(parabola->evalSingle(1.5, 3).cwiseAbs().maxCoeff(), 1e-10);
  EXPECT_ANY_THROW(PiecewisePolyPath::cubicSpline(w3, (Vector(3) << 0, 1, 1).finished()));
  EXPECT_ANY_THROW(BoundaryCond("periodic"));
  EXPECT_ANY_THROW(BoundaryCond(static_cast<const char*>(nullptr)));
  EXPECT_ANY_THROW(BoundaryCond{BoundaryCond::Manual});
}

TEST(Path, ManualBoundaryConditions) {
  const Vectors w = randomWaypoints(5, 2, 4);
  const Vector t = Vector::LinSpaced(5, 0, 1);
  const Vector v0 = (Vector(2) << 1, -2).finished();
  const Vector a1 = (Vector(2) << 3, 0.5).finished();
  const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(
      w, t, BoundaryCondFull{BoundaryCond(1, v0), BoundaryCond(2, a1)});
  EXPECT_LT((p->evalSingle(0, 1) - v0).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((p->evalSingle(1, 2) - a1).cwiseAbs().maxCoeff(), 1e-10);
}

TEST(Path, BatchEvaluationMatchesSingle) {
  const Vectors w = randomWaypoints(6, 4, 5);
  const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(6, 0, 1));
  const Vector s = (Vector(7) << 0, 0.05, 0.2, 0.2, 0.9, 0.3, 1).finished();
  for (int order = 0; order <= 3; ++order) {
    const Vectors batch = p->eval(s, order);
    for (Eigen::Index i = 0; i < s.size(); ++i)
      EXPECT_LT((batch[i] - p->evalSingle(s[i], order)).cwiseAbs().maxCoeff(), 1e-14);
  }
}

TEST(Path, HermiteSplineAndSerialization) {
  const Vectors w = randomWaypoints(4, 2, 6);
  const Vectors v = randomWaypoints(4, 2, 7);
  const Vector t = (Vector(4) << 0, 0.5, 1.5, 2).finished();
  const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicHermiteSpline(w, v, t);
  for (int i = 0; i < 4; ++i) {
    EXPECT_LT((p->evalSingle(t[i]) - w[i]).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((p->evalSingle(t[i], 1) - v[i]).cwiseAbs().maxCoeff(), 1e-12);
  }
  std::stringstream ss;
  p->serialize(ss);
  const PiecewisePolyPathPtr q = PiecewisePolyPath::deserialize(ss);
  EXPECT_EQ(q->dof(), 2);
  EXPECT_LT((q->evalSingle(0.7, 2) - p->evalSingle(0.7, 2)).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(Path, SerializationIsLocaleIndependent) {
  struct CommaNumpunct : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
  };
  const std::locale commaLocale(std::locale::classic(), new CommaNumpunct());

  const Vectors w = {Vector::Constant(2, 1234.5), Vector::Constant(2, -6789.25),
                     Vector::Constant(2, 2345.75)};
  const Vector t = (Vector(3) << 0.0, 1.5, 3.25).finished();
  const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(w, t);

  std::stringstream ss;
  ss.imbue(commaLocale);
  p->serialize(ss);
  EXPECT_EQ(ss.str().find(','), std::string::npos);
  EXPECT_EQ(std::use_facet<std::numpunct<char>>(ss.getloc()).decimal_point(), ',');

  const PiecewisePolyPathPtr q = PiecewisePolyPath::deserialize(ss);
  EXPECT_EQ(std::use_facet<std::numpunct<char>>(ss.getloc()).decimal_point(), ',');
  EXPECT_EQ(q->dof(), p->dof());
  EXPECT_LT((q->evalSingle(1.1, 0) - p->evalSingle(1.1, 0)).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((q->evalSingle(1.1, 2) - p->evalSingle(1.1, 2)).cwiseAbs().maxCoeff(), 1e-12);

  std::istringstream bad("bad header");
  bad.imbue(commaLocale);
  EXPECT_THROW(PiecewisePolyPath::deserialize(bad), std::runtime_error);
  EXPECT_EQ(std::use_facet<std::numpunct<char>>(bad.getloc()).decimal_point(), ',');
}

TEST(Path, SerializeRestoresPrecisionAndRoundTripsWaypointsAndLegacy) {
  const Vectors w = {Vector::Constant(2, 0.0), (Vector(2) << 1.0, 0.5).finished(),
                     (Vector(2) << 2.0, -0.5).finished()};
  const Vector t = (Vector(3) << 0.0, 0.4, 1.0).finished();
  const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(w, t);
  ASSERT_EQ(p->waypointPositions().size(), 3);

  std::stringstream ss;
  ss.precision(3);
  p->serialize(ss);
  EXPECT_EQ(ss.precision(), 3);

  const PiecewisePolyPathPtr q = PiecewisePolyPath::deserialize(ss);
  ASSERT_EQ(q->waypointPositions().size(), 3);
  EXPECT_LT((q->waypointPositions() - p->waypointPositions()).cwiseAbs().maxCoeff(), 1e-12);

  // Two serialized paths back-to-back in one stream round-trip cleanly.
  const PiecewisePolyPathPtr p2 = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(3, 0, 2));
  std::stringstream both;
  p->serialize(both);
  p2->serialize(both);
  const PiecewisePolyPathPtr r1 = PiecewisePolyPath::deserialize(both);
  const PiecewisePolyPathPtr r2 = PiecewisePolyPath::deserialize(both);
  EXPECT_LT((r1->waypointPositions() - t).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((r2->waypointPositions() - Vector::LinSpaced(3, 0, 2)).cwiseAbs().maxCoeff(), 1e-12);

  // Legacy format without trailing waypoints still deserializes with empty waypointPositions.
  std::stringstream legacy;
  p->serialize(legacy);
  std::string text = legacy.str();
  const auto wpPos = text.find("waypoints");
  ASSERT_NE(wpPos, std::string::npos);
  text.erase(wpPos);
  std::istringstream legacyIn(text);
  legacyIn.exceptions(std::ios::failbit);
  const PiecewisePolyPathPtr old = PiecewisePolyPath::deserialize(legacyIn);
  EXPECT_FALSE(legacyIn.fail());
  EXPECT_EQ(old->waypointPositions().size(), 0);
  EXPECT_LT((old->evalSingle(0.4, 0) - p->evalSingle(0.4, 0)).cwiseAbs().maxCoeff(), 1e-12);

  // Legacy stream with no trailing whitespace/newline must also not set failbit.
  std::string trimmed = text;
  while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back())))
    trimmed.pop_back();
  std::istringstream legacyTrimmed(trimmed);
  legacyTrimmed.exceptions(std::ios::failbit);
  const PiecewisePolyPathPtr oldTrimmed = PiecewisePolyPath::deserialize(legacyTrimmed);
  EXPECT_FALSE(legacyTrimmed.fail());
  EXPECT_EQ(oldTrimmed->waypointPositions().size(), 0);

  // Malformed huge waypoint count fails cleanly without OOM.
  std::istringstream huge(text + "waypoints 999999999999\n");
  EXPECT_THROW(PiecewisePolyPath::deserialize(huge), std::runtime_error);
}

TEST(Path, GridProposalChecksEachIntervalOnce) {
  struct Path : GeometricPath {
    Path() : GeometricPath(1) {}
    Bound pathInterval() const override { return Bound(0, 1); }
    Vector evalSingle(value_type s, int order) const override {
      EXPECT_EQ(order, 2);
      ++checks;
      return Vector::Constant(1, s < 0.5 ? 0.0 : 1.0);
    }
    mutable int checks = 0;
  } path;
  const Vector seed = Vector::LinSpaced(3, 0, 1);
  // Only the right half splits, twice. Check the left half once and
  // the right half at each of its 1 + 2 + 4 nodes.
  const Vector grid = path.proposeGridpoints(0.01, 100, 1, 2, seed);
  EXPECT_EQ(grid, (Vector(6) << 0, 0.5, 0.625, 0.75, 0.875, 1).finished());
  EXPECT_EQ(path.checks, 8);
  // Stop after one split per seed interval, then double the entire grid.
  EXPECT_EQ(path.proposeGridpoints(0.01, 1, 1, 5, seed),
            (Vector(7) << 0, 0.25, 0.5, 0.625, 0.75, 0.875, 1).finished());
}

TEST(Path, GridProposalSkipsIntervalsWithoutAnInteriorPoint) {
  struct Path : GeometricPath {
    Path() : GeometricPath(1) {}
    Bound interval{0, 1};
    Bound pathInterval() const override { return interval; }
    Vector evalSingle(value_type, int) const override { return Vector::Zero(1); }
  } path;
  const double next = std::nextafter(0.5, 1.0);
  const Vector seed = (Vector(4) << 0, 0.5, next, 1).finished();
  // The middle interval cannot split. Reaching seven points takes two passes.
  const Vector grid = path.proposeGridpoints(0.01, 100, 1, 7, seed);
  ASSERT_EQ(grid.size(), 10);
  EXPECT_EQ(grid[4], 0.5);
  EXPECT_EQ(grid[5], next);
  for (Eigen::Index i = 1; i < grid.size(); ++i) EXPECT_GT(grid[i], grid[i - 1]);

  path.interval = Bound(0.5, next);
  EXPECT_THROW(path.proposeGridpoints(0.01, 100, 1, 3), std::invalid_argument);
}

TEST(Path, ProposesGridpoints) {
  const Vectors w = randomWaypoints(5, 3, 8);
  const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(5, 0, 1));
  const Vector g = p->proposeGridpoints(1e-3, 100, 0.05, 50);
  EXPECT_GE(g.size(), 50);
  EXPECT_NEAR(g[0], 0, 0);
  EXPECT_NEAR(g[g.size() - 1], 1, 0);
  for (Eigen::Index i = 1; i < g.size(); ++i) {
    EXPECT_GT(g[i], g[i - 1]);
    EXPECT_LE(g[i] - g[i - 1], 0.05 + 1e-12);
  }
}

TEST(Path, SmoothingReducesCurvatureWithinTube) {
  Vectors w;
  for (double q : {0., 0.25, -0.25, 0.25, -0.25, 0.})
    w.push_back((Vector(4) << q, -q, 0.5 * q, 2 * q).finished());
  const auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(6, 0, 1),
                                                   {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const Vector samples = Vector::LinSpaced(201, 0, 1);
  const Vector tol = (Vector(4) << 0.05, 0.02, 0.0, 0.1).finished();
  const GeometricPathPtr smooth = smoothPath(path, tol, samples);
  EXPECT_EQ(smooth->dof(), 4);
  const Vectors q0 = path->eval(samples, 0), q1 = smooth->eval(samples, 0);
  const Vectors a0 = path->eval(samples, 2), a1 = smooth->eval(samples, 2);
  double curv0 = 0, curv1 = 0;
  for (Eigen::Index k = 0; k < samples.size(); ++k) {
    for (int j = 0; j < 4; ++j) EXPECT_LE(std::abs(q1[k][j] - q0[k][j]), tol[j] + 1e-9);
    curv0 += a0[k].squaredNorm();
    curv1 += a1[k].squaredNorm();
  }
  EXPECT_LT(curv1, 0.9 * curv0);
  // Ends and end derivatives are kept.
  EXPECT_LT((q1.front() - q0.front()).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((q1.back() - q0.back()).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((smooth->evalSingle(0, 1) - path->evalSingle(0, 1)).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_LT((smooth->evalSingle(1, 1) - path->evalSingle(1, 1)).cwiseAbs().maxCoeff(), 1e-9);
  // Zero tolerance keeps the path.
  const GeometricPathPtr same = smoothPath(path, Vector::Zero(1), samples);
  const Vectors q2 = same->eval(samples, 0);
  for (Eigen::Index k = 0; k < samples.size(); ++k)
    EXPECT_LT((q2[k] - q0[k]).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_ANY_THROW(smoothPath(path, Vector::Ones(3), samples));
}

TEST(Path, SmoothingPreservesUnsampledBreakpointsAndBoundsEntireTube) {
  Vectors w;
  for (double q : {0., 1., -1., 1., -1., 0.}) w.push_back((Vector(2) << q, q).finished());
  const auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(6, 0, 1));
  const Vector sparse = (Vector(3) << 0, 0.5, 1).finished();
  const Vector dense = Vector::LinSpaced(10001, 0, 1);
  const Vectors original = path->eval(dense, 0);
  for (double tolerance : {1e-8, 0.01}) {
    const auto smooth = smoothPath(path, (Vector(2) << tolerance, 0).finished(), sparse);
    const auto* poly = dynamic_cast<const PiecewisePolyPath*>(smooth.get());
    EXPECT_NE(poly, nullptr);
    if (poly) {
      for (double b : path->breakpoints())
        EXPECT_NE(std::find(poly->breakpoints().begin(), poly->breakpoints().end(), b),
                  poly->breakpoints().end());
    }
    const Vectors output = smooth->eval(dense, 0);
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      EXPECT_LE(std::abs(output[i][0] - original[i][0]), tolerance + 1e-12);
      EXPECT_NEAR(output[i][1], original[i][1], 1e-12);
    }
    for (double end : {0., 1.})
      for (int order : {0, 1})
        EXPECT_LT(
            (smooth->evalSingle(end, order) - path->evalSingle(end, order)).cwiseAbs().maxCoeff(),
            1e-11);
  }
}

TEST(Path, SmoothingPreservesNoncubicPathsAndZeroToleranceDerivatives) {
  Matrix coefficients(6, 2);
  coefficients << 4, -3, -9, 7, 5, -5, 1, 3, 2, -1, 0, 2;
  const auto path =
      std::make_shared<PiecewisePolyPath>(Matrices{coefficients}, std::vector<double>{0, 1});
  const Vector sparse = (Vector(4) << 0, 0.3, 0.7, 1).finished();
  EXPECT_EQ(smoothPath(path, Vector::Zero(1), sparse).get(), path.get());
  // No optimization still preserves the exact input, including fifth-order
  // terms which cannot be represented by a cubic interpolant of the samples.
  PathSmoothingOptions options;
  options.max_iterations = 0;
  const auto same = smoothPath(path, Vector::Constant(1, 0.1), sparse, options);
  const auto smooth = smoothPath(path, (Vector(2) << 0.01, 0).finished(), sparse);
  const Vector dense = Vector::LinSpaced(1001, 0, 1);
  for (int order = 0; order <= 5; ++order) {
    const Vectors original = path->eval(dense, order);
    const Vectors unchanged = same->eval(dense, order);
    const Vectors output = smooth->eval(dense, order);
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      EXPECT_LT((unchanged[i] - original[i]).cwiseAbs().maxCoeff(), 1e-10);
      EXPECT_NEAR(output[i][1], original[i][1], 1e-10);
      if (order == 0) EXPECT_LE(std::abs(output[i][0] - original[i][0]), 0.01 + 1e-12);
    }
  }
}

TEST(Path, SmoothingRetainsCustomEvaluatorsAndHandlesMinimalGrids) {
  class TrigPath : public GeometricPath {
   public:
    TrigPath() : GeometricPath(2) {}
    Vector evalSingle(value_type s, int order) const override {
      const double phase = order * std::acos(-1.) / 2;
      return (Vector(2) << std::pow(7., order) * std::sin(7 * s + phase),
              std::pow(5., order) * std::cos(5 * s + phase))
          .finished();
    }
    Bound pathInterval() const override { return Bound(0, 1); }
  };
  const auto path = std::make_shared<TrigPath>();
  const Vector endpoints = (Vector(2) << 0, 1).finished();
  EXPECT_EQ(smoothPath(path, Vector::Constant(1, 0.1), endpoints).get(), path.get());
  // Three samples also exercise both boundary stencils on the shortest
  // grid with a free deviation variable (and assertions enabled).
  const Vector sparse = (Vector(3) << 0, 0.3, 1).finished();
  const auto smooth = smoothPath(path, (Vector(2) << 0.01, 0).finished(), sparse);
  const Vector dense = Vector::LinSpaced(1001, 0, 1);
  for (int order = 0; order <= 3; ++order) {
    const Vectors original = path->eval(dense, order);
    const Vectors output = smooth->eval(dense, order);
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      EXPECT_NEAR(output[i][1], original[i][1], 0);
      EXPECT_LT((output[i] - smooth->evalSingle(dense[i], order)).norm(), 1e-12);
      if (order == 0) EXPECT_LE(std::abs(output[i][0] - original[i][0]), 0.01 + 1e-12);
    }
  }
  for (double end : {0., 1.})
    for (int order : {0, 1})
      EXPECT_LT((smooth->evalSingle(end, order) - path->evalSingle(end, order)).norm(), 1e-12);
}

TEST(Path, SmoothingReplacesDerivativeJumpsWithC2PathWithinTube) {
  const Matrix left = (Matrix(3, 1) << 0, 1, 0).finished();
  const Vector samples = Vector::LinSpaced(11, 0, 1);
  const Vector dense = Vector::LinSpaced(20001, 0, 1);
  for (const Matrix& right :
       Matrices{(Matrix(3, 1) << 1, 1, 0.5).finished(),     // acceleration jumps 0 -> 2
                (Matrix(3, 1) << 0, 2, 0.5).finished()}) {  // velocity jumps 1 -> 2
    const auto path =
        std::make_shared<PiecewisePolyPath>(Matrices{left, right}, std::vector<double>{0, 0.5, 1});
    EXPECT_EQ(smoothPath(path, Vector::Zero(1), samples).get(), path.get());
    const auto smooth = std::dynamic_pointer_cast<PiecewisePolyPath>(
        smoothPath(path, Vector::Constant(1, 0.01), samples));
    EXPECT_NE(smooth, nullptr);
    if (!smooth) continue;
    for (int order = 0; order <= 2; ++order) EXPECT_LT(maxJump(*smooth, order), 1e-9);
    const Vectors q0 = path->eval(dense, 0), q1 = smooth->eval(dense, 0);
    double deviation = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i)
      deviation = std::max(deviation, std::abs(q1[i][0] - q0[i][0]));
    EXPECT_LE(deviation, 0.01 + 1e-12);
    EXPECT_GT(deviation, 1e-3);
    for (double end : {0., 1.})
      for (int order : {0, 1})
        EXPECT_LT(
            (smooth->evalSingle(end, order) - path->evalSingle(end, order)).cwiseAbs().maxCoeff(),
            1e-11);
  }
  // A discontinuous path cannot be smoothed within a tube.
  const auto jump = std::make_shared<PiecewisePolyPath>(
      Matrices{left, (Matrix(3, 1) << 0, 1, 0.6).finished()}, std::vector<double>{0, 0.5, 1});
  EXPECT_ANY_THROW(smoothPath(jump, Vector::Constant(1, 0.01), samples));
  EXPECT_EQ(smoothPath(jump, Vector::Zero(1), samples).get(), jump.get());
  // Nor can a higher-degree path with a derivative jump be bounded exactly.
  Matrix quintic = Matrix::Zero(6, 1), kinked = Matrix::Zero(6, 1);
  quintic(4, 0) = 1;
  kinked(4, 0) = 2;
  kinked(5, 0) = 0.5;
  const auto high = std::make_shared<PiecewisePolyPath>(Matrices{quintic, kinked},
                                                        std::vector<double>{0, 0.5, 1});
  EXPECT_ANY_THROW(smoothPath(high, Vector::Constant(1, 0.01), samples));
}

TEST(Path, SmoothingRoundsLinearAndHermiteCorners) {
  // Coarse samples: the C2 baseline needs bisection near the corners to
  // leave most of the tube to the correction.
  Matrices pieces;
  const std::vector<double> breaks{0, 0.3, 0.6, 1};
  const double slopes[3][2] = {{2, -1}, {-3, 0.5}, {1, 1}};
  Vector start = Vector::Zero(2);
  for (int k = 0; k < 3; ++k) {
    Matrix c(2, 2);
    c << slopes[k][0], slopes[k][1], start[0], start[1];
    pieces.push_back(c);
    start += (Vector(2) << slopes[k][0], slopes[k][1]).finished() * (breaks[k + 1] - breaks[k]);
  }
  const auto linear = std::make_shared<PiecewisePolyPath>(pieces, breaks);
  const Vectors waypoints = randomWaypoints(5, 2, 3);
  Vectors velocities = randomWaypoints(5, 2, 4);
  const auto hermite = PiecewisePolyPath::cubicHermiteSpline(
      waypoints, velocities, (Vector(5) << 0, 0.2, 0.5, 0.8, 1).finished());
  const Vector dense = Vector::LinSpaced(20001, 0, 1);
  for (const auto& path : {linear, hermite}) {
    const Vector tol = (Vector(2) << 0.02, 0).finished();
    const auto smooth = std::dynamic_pointer_cast<PiecewisePolyPath>(
        smoothPath(path, tol, Vector::LinSpaced(5, 0, 1)));
    EXPECT_NE(smooth, nullptr);
    if (!smooth) continue;
    const Vectors q0 = path->eval(dense, 0), q1 = smooth->eval(dense, 0);
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      EXPECT_LE(std::abs(q1[i][0] - q0[i][0]), tol[0] + 1e-12);
      EXPECT_NEAR(q1[i][1], q0[i][1], 1e-12);  // zero tolerance keeps the joint
    }
    // The smoothed joint is C2; the kept joint retains its own jumps.
    const PiecewisePolyPath first(
        [&] {
          Matrices c;
          for (std::size_t i = 0; i < smooth->numSegments(); ++i)
            c.push_back(smooth->segmentCoefficients(i).leftCols(1));
          return c;
        }(),
        smooth->breakpoints());
    for (int order = 0; order <= 2; ++order) EXPECT_LT(maxJump(first, order), 1e-8);
    EXPECT_GT(maxJump(*smooth, 1) + maxJump(*smooth, 2), 0.1);
  }
}

TEST(Path, SmoothingKeepsLongC2SplinesAdditive) {
  // cubicSpline makes the second derivative continuous only up to the error
  // of its tridiagonal solve, which grows with the number of segments.
  for (unsigned seed = 0; seed < 20; ++seed) {
    std::minstd_rand rng(seed + 1);
    Vectors w{Vector::Zero(3)};
    for (int i = 0; i < 2000; ++i) w.push_back(w.back() + 0.01 * vegam_test::randomVector(rng, 3));
    const auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(2001, 0, 1));
    // Without optimization the additive correction is zero, so the output is
    // the input itself (a resampled spline would differ between samples).
    PathSmoothingOptions options;
    options.max_iterations = 0;
    const Vector samples = Vector::LinSpaced(101, 0, 1);
    const auto same = smoothPath(path, Vector::Constant(1, 0.01), samples, options);
    const Vector dense = Vector::LinSpaced(10007, 0, 1);
    const Vectors q0 = path->eval(dense, 0), q1 = same->eval(dense, 0);
    double difference = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i)
      difference = std::max(difference, (q1[i] - q0[i]).cwiseAbs().maxCoeff());
    EXPECT_LT(difference, 1e-12);
  }
}

TEST(Path, SmoothingReplacesSamplesNextToBreakpoints) {
  Vectors w;
  for (double q : {0., 1., -1., 1., 0.}) w.push_back((Vector(1) << q).finished());
  const Vector samples = Vector::LinSpaced(101, 0, 1);
  const Vector dense = Vector::LinSpaced(20001, 0, 1);
  for (double offset : {1e-6, 1e-9, 1e-12, -1e-12}) {
    const double knot = 0.5 + offset;
    const auto path =
        PiecewisePolyPath::cubicSpline(w, (Vector(5) << 0, 0.25, knot, 0.75, 1).finished());
    const auto smooth = std::dynamic_pointer_cast<PiecewisePolyPath>(
        smoothPath(path, Vector::Constant(1, 0.01), samples));
    EXPECT_NE(smooth, nullptr);
    if (!smooth) continue;
    const auto& b = smooth->breakpoints();
    EXPECT_NE(std::find(b.begin(), b.end(), knot), b.end());
    EXPECT_EQ(std::find(b.begin(), b.end(), samples[50]), b.end());
    EXPECT_EQ(b.size(), 101);
    const Vectors q0 = path->eval(dense, 0), q1 = smooth->eval(dense, 0);
    double deviation = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i)
      deviation = std::max(deviation, std::abs(q1[i][0] - q0[i][0]));
    // The deviation is used, as with a well-separated knot.
    EXPECT_TRUE(deviation > 0.0099 && deviation <= 0.01 + 1e-12);
  }
}

TEST(Path, PiecewisePolynomialSegmentMatchesOriginalPath) {
  const PiecewisePolyPathPtr path =
      PiecewisePolyPath::cubicSpline(randomWaypoints(6, 3, 11), Vector::LinSpaced(6, 0, 2));
  // Inside one piece, across breakpoints, and from and to breakpoints.
  const double ends[][2] = {{0.45, 0.6}, {0.1, 1.7}, {0.4, 1.6}, {0.0, 2.0}, {1.21, 2.0}};
  for (const auto& e : ends) {
    const PiecewisePolyPathPtr part = path->segment(e[0], e[1]);
    EXPECT_EQ(part->pathInterval()[0], e[0]);
    EXPECT_EQ(part->pathInterval()[1], e[1]);
    // The breakpoints strictly inside are kept, and no others.
    std::vector<double> expected{e[0]};
    for (double b : path->breakpoints())
      if (b > e[0] && b < e[1]) expected.push_back(b);
    expected.push_back(e[1]);
    EXPECT_EQ(part->breakpoints(), expected);
    const Vector s = Vector::LinSpaced(201, e[0], e[1]);
    for (int order = 0; order <= 3; ++order) {
      const Vectors a = path->eval(s, order), b = part->eval(s, order);
      double difference = 0;
      // The third derivative is one-sided at the breakpoints.
      for (Eigen::Index i = 1; i + 1 < s.size(); ++i)
        difference = std::max(difference, (a[i] - b[i]).cwiseAbs().maxCoeff());
      EXPECT_LT(difference, 1e-10);
    }
  }
  EXPECT_ANY_THROW(path->segment(0.5, 0.5));
  EXPECT_ANY_THROW(path->segment(1.0, 0.5));
  EXPECT_ANY_THROW(path->segment(-0.1, 0.5));
  EXPECT_ANY_THROW(path->segment(0.5, 2.1));
}

namespace {
// The point of the lines through the waypoints at the length s along them.
Vector onLines(const Vectors& w, double s) {
  for (std::size_t i = 0; i + 1 < w.size(); ++i) {
    const double length = (w[i + 1] - w[i]).norm();
    if (s <= length || i + 2 == w.size()) return w[i] + (w[i + 1] - w[i]) * (s / length);
    s -= length;
  }
  return w.back();
}

double linesLength(const Vectors& w) {
  double length = 0;
  for (std::size_t i = 0; i + 1 < w.size(); ++i) length += (w[i + 1] - w[i]).norm();
  return length;
}
}  // namespace

TEST(Path, BlendedWaypointsRoundCornersWithinTolerance) {
  const int dof = 4;
  Vector perJoint(dof);
  perJoint << 1e-3, 0.02, 0.1, 5e-3;
  for (unsigned seed : {1u, 2u, 3u}) {
    const Vectors w = randomWaypoints(7, dof, seed);
    const double length = linesLength(w);
    for (const Vector& tolerance :
         {Vector(Vector::Constant(1, 1e-3)), Vector(Vector::Constant(1, 0.05)), perJoint}) {
      const PiecewisePolyPathPtr path = PiecewisePolyPath::blendedWaypoints(w, tolerance);
      const Vector& at = path->waypointPositions();
      auto tol = [&](Eigen::Index j) { return tolerance[tolerance.size() == 1 ? 0 : j]; };
      // From the first waypoint to the last one, parameterized by the length
      // of the lines.
      EXPECT_EQ(path->pathInterval()[0], 0);
      EXPECT_NEAR(path->pathInterval()[1], length, 1e-12 * length);
      EXPECT_LT((path->evalSingle(0) - w.front()).norm(), 1e-13);
      EXPECT_LT((path->evalSingle(path->pathInterval()[1]) - w.back()).norm(), 1e-12);
      // Twice continuously differentiable.
      for (int order = 0; order <= 2; ++order) EXPECT_LT(path->derivativeJump(order), 1e-10);
      // Within the tolerance of the lines in every joint.
      for (int i = 0; i <= 20000; ++i) {
        const double s = length * i / 20000;
        const Vector deviation = (path->evalSingle(s) - onLines(w, s)).cwiseAbs();
        for (Eigen::Index j = 0; j < dof; ++j) EXPECT_LE(deviation[j], tol(j) * (1 + 1e-9) + 1e-14);
      }
      // The waypoints: at the middle of their blends, within the tolerance.
      EXPECT_EQ(static_cast<std::size_t>(at.size()), w.size());
      EXPECT_EQ(at[0], 0);
      EXPECT_NEAR(at[at.size() - 1], length, 1e-12 * length);
      for (Eigen::Index i = 1; i < at.size(); ++i) EXPECT_GT(at[i], at[i - 1]);
      // The deviation is largest there, and a joint uses its tolerance at
      // a corner whose blend the lines do not shorten.
      double used = 0;
      for (std::size_t i = 1; i + 1 < w.size(); ++i) {
        const Vector miss = (path->evalSingle(at[i]) - w[i]).cwiseAbs();
        for (Eigen::Index j = 0; j < dof; ++j) {
          EXPECT_LE(miss[j], tol(j) * (1 + 1e-9));
          used = std::max(used, miss[j] / tol(j));
        }
        EXPECT_GT(miss.maxCoeff(), 0);
      }
      EXPECT_GT(used, 1 - 1e-9);
      // A blend can extend past the midpoint between waypoints. Sample the
      // actual straight polynomial pieces to check their unit-speed motion.
      int lines = 0;
      for (std::size_t i = 0; i < path->numSegments(); ++i) {
        const Matrix& c = path->segmentCoefficients(i);
        if (!c.topRows(c.rows() - 2).isZero(0)) continue;
        ++lines;
        const double s = 0.5 * (path->breakpoints()[i] + path->breakpoints()[i + 1]);
        EXPECT_LT((path->evalSingle(s) - onLines(w, s)).norm(), 1e-12);
        EXPECT_NEAR(path->evalSingle(s, 1).norm(), 1.0, 1e-12);
        EXPECT_LT(path->evalSingle(s, 2).norm(), 1e-9);
      }
      EXPECT_GT(lines, 0);
    }
  }
}

TEST(Path, BlendedWaypointsHandleRepeatedPointsReversalsAndShortLines) {
  const Vector tolerance = Vector::Constant(1, 0.01);
  auto point = [](double x, double y) {
    Vector q(2);
    q << x, y;
    return q;
  };
  // Two waypoints: a line.
  {
    const PiecewisePolyPathPtr line =
        PiecewisePolyPath::blendedWaypoints({point(0, 0), point(3, 4)}, tolerance);
    EXPECT_EQ(line->numSegments(), 1);
    EXPECT_NEAR(line->pathInterval()[1], 5.0, 1e-14);
    EXPECT_LT((line->evalSingle(2.5) - point(1.5, 2)).norm(), 1e-14);
  }
  // Waypoints on a line: nothing to blend. A repeated waypoint counts once.
  {
    const PiecewisePolyPathPtr line = PiecewisePolyPath::blendedWaypoints(
        {point(0, 0), point(1, 2), point(1, 2), point(3, 6)}, tolerance);
    const Vector& at = line->waypointPositions();
    for (double s : {0.3, 2.0, 2.2361, 5.5})
      EXPECT_LT((line->evalSingle(s) - point(1, 2) * (s / std::sqrt(5.0))).norm(), 1e-13);
    EXPECT_EQ(at.size(), 4);
    EXPECT_EQ(at[1], at[2]);
    EXPECT_NEAR(at[1], std::sqrt(5.0), 1e-14);
    for (int order = 0; order <= 2; ++order) EXPECT_LT(line->derivativeJump(order), 1e-10);
  }
  // Back the way it came: the path turns around within the tolerance of
  // the waypoint, where its derivative vanishes, without dividing 0/0.
  {
#ifdef FE_INVALID
    std::feclearexcept(FE_INVALID);
#endif
    const PiecewisePolyPathPtr back =
        PiecewisePolyPath::blendedWaypoints({point(0, 0), point(1, 0), point(0, 0)}, tolerance);
#ifdef FE_INVALID
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
#endif
    const Vector& at = back->waypointPositions();
    double farthest = 0;
    for (int i = 0; i <= 4000; ++i)
      farthest = std::max(farthest, back->evalSingle(2.0 * i / 4000)[0]);
    EXPECT_LT(farthest, 1);
    EXPECT_GE(farthest, 1 - 0.01 * (1 + 1e-9));
    EXPECT_LT(back->evalSingle(at[1], 1).norm(), 1e-12);
    EXPECT_LT((back->evalSingle(2) - point(0, 0)).norm(), 1e-13);
  }
  // Lines too short for the blends that the tolerance allows: the blends
  // share them, and the path stays twice differentiable, within the
  // tolerance, between the same ends. With an infinite tolerance the
  // blends take all of the lines.
  {
    const Vectors zigzag{point(0, 0), point(0.1, 0.1), point(0.2, 0), point(0.3, 0.1), point(1, 0)};
    for (double t : {0.05, std::numeric_limits<double>::infinity()}) {
      const PiecewisePolyPathPtr path = PiecewisePolyPath::blendedWaypoints(zigzag, t);
      const double length = linesLength(zigzag);
      for (int order = 0; order <= 2; ++order) EXPECT_LT(path->derivativeJump(order), 1e-10);
      EXPECT_LT((path->evalSingle(0) - zigzag.front()).norm(), 1e-13);
      EXPECT_LT((path->evalSingle(length) - zigzag.back()).norm(), 1e-12);
      double worst = 0;
      for (int i = 0; i <= 4000; ++i) {
        const double s = length * i / 4000;
        worst = std::max(worst, (path->evalSingle(s) - onLines(zigzag, s)).cwiseAbs().maxCoeff());
      }
      EXPECT_LE(worst, t);
      EXPECT_GT(worst, 0.005);
      // Three blends and what they leave of the lines at the ends.
      if (std::isinf(t)) EXPECT_EQ(path->numSegments(), 5);
    }
  }
  // A blend that roundoff would not let through: an error, down to which
  // tolerance the path is smooth.
  {
    const Vectors corner{point(0, 0), point(1, 0), point(1, 1)};
    for (double tiny : {1e-300, 1e-20, 1e-11})
      EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints(corner, tiny));
    const PiecewisePolyPathPtr tight = PiecewisePolyPath::blendedWaypoints(corner, 1e-9);
    EXPECT_EQ(tight->numSegments(), 3);
    for (int order = 0; order <= 2; ++order) EXPECT_LT(tight->derivativeJump(order), 1e-9);
    // Two waypoints 1e-10 apart on a path of length 2: above the near-duplicate
    // threshold (1e-12), still creates a blend shorter than 1e-9 of the path
    // when every waypoint is kept. By default, (1, 0) is within the collinear
    // tolerance of the line from (0, 0) to (1, 1e-10), and the path turns
    // around once.
    const Vectors step{point(0, 0), point(1, 0), point(1, 1e-10), point(0, 1e-10)};
    BlendedWaypointsOptions keepAll;
    keepAll.collinear_tolerance = 0.0;
    keepAll.duplicate_tolerance = 0.0;
    EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints(step, tolerance, keepAll));
    BlendedWaypointsOptions keepCollinear;
    keepCollinear.collinear_tolerance = 0.0;
    const PiecewisePolyPathPtr dedupedStep =
        PiecewisePolyPath::blendedWaypoints(step, tolerance, keepCollinear);
    EXPECT_EQ(dedupedStep->numSegments(), 3);
    EXPECT_EQ(dedupedStep->waypointPositions().size(), 4);
    EXPECT_EQ((dedupedStep->evalSingle(0.0) - step.front()).norm(), 0.0);
    EXPECT_LE((dedupedStep->evalSingle(dedupedStep->pathInterval()[1]) - step.back()).norm(),
              1e-14);
    EXPECT_EQ(PiecewisePolyPath::blendedWaypoints(step, tolerance)->numSegments(), 3);
    // Scale invariance: micro-motion path (1e-7 rad) must not collapse under default dedup.
    const Vectors micro{point(0, 0), point(1e-7, 0), point(1e-7, 1e-7)};
    const PiecewisePolyPathPtr microPath = PiecewisePolyPath::blendedWaypoints(micro, 1e-5);
    EXPECT_GT(microPath->pathInterval()[1], 1e-7);
    EXPECT_EQ((microPath->evalSingle(0.0) - micro.front()).norm(), 0.0);
    EXPECT_LE((microPath->evalSingle(microPath->pathInterval()[1]) - micro.back()).norm(), 1e-20);
    for (double bad : {-1.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
      BlendedWaypointsOptions badDup;
      badDup.duplicate_tolerance = bad;
      EXPECT_THROW(PiecewisePolyPath::blendedWaypoints(step, tolerance, badDup),
                   std::invalid_argument);
    }
  }
  // Invalid arguments.
  EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints({point(0, 0)}, tolerance));
  {
    // All the waypoints the same: a path that does not move.
    const PiecewisePolyPathPtr still =
        PiecewisePolyPath::blendedWaypoints({point(1, 2), point(1, 2)}, tolerance);
    EXPECT_EQ(still->pathInterval(), Bound(0, 1));
    EXPECT_EQ((still->evalSingle(0.5) - point(1, 2)).norm(), 0);
    EXPECT_EQ(still->evalSingle(0.5, 1).norm(), 0);
  }
  EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints({point(0, 0), Vector::Zero(3)}, tolerance));
  EXPECT_ANY_THROW(
      PiecewisePolyPath::blendedWaypoints({point(0, 0), point(std::nan(""), 1)}, tolerance));
  for (double bad : {0.0, -1.0, std::nan("")})
    EXPECT_ANY_THROW(
        PiecewisePolyPath::blendedWaypoints({point(0, 0), point(1, 1), point(2, 0)}, bad));
  EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints({point(0, 0), point(1, 1), point(2, 0)},
                                                       Vector::Constant(3, 0.1)));
}

TEST(Path, CubicSplineValidatesFiniteInputsAndSolvesAllBoundaryConditions) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const Vectors w = randomWaypoints(5, 2, 21);
  const Vector t = (Vector(5) << 0, 0.2, 0.5, 0.8, 1.0).finished();

  // Reject NaN / inf in pathPositions, waypoints, and BoundaryCond::values.
  for (double bad : {nan, inf, -inf}) {
    Vector badT = t;
    badT[2] = bad;
    EXPECT_ANY_THROW(PiecewisePolyPath::cubicSpline(w, badT));
    Vectors badW = w;
    badW[2][1] = bad;
    EXPECT_ANY_THROW(PiecewisePolyPath::cubicSpline(badW, t));
    Vector badBc = (Vector(2) << 0.0, bad).finished();
    EXPECT_ANY_THROW(PiecewisePolyPath::cubicSpline(
        w, t, BoundaryCondFull{BoundaryCond(1, badBc), BoundaryCond::Natural}));
    EXPECT_ANY_THROW(PiecewisePolyPath::cubicSpline(
        w, t, BoundaryCondFull{BoundaryCond::Natural, BoundaryCond(2, badBc)}));
  }
  EXPECT_ANY_THROW(
      PiecewisePolyPath::cubicSpline({w[0], w[1]}, (Vector(2) << -1e308, 1e308).finished()));
  // cubicHermiteSpline also validates pathPositions and finiteness before dividing.
  const Vectors v = randomWaypoints(5, 2, 22);
  EXPECT_ANY_THROW(
      PiecewisePolyPath::cubicHermiteSpline(w, v, (Vector(5) << 0, 0.5, 0.5, 0.8, 1.0).finished()));
  EXPECT_ANY_THROW(
      PiecewisePolyPath::cubicHermiteSpline(w, v, (Vector(5) << 0, 0.5, 0.3, 0.8, 1.0).finished()));
  EXPECT_ANY_THROW(
      PiecewisePolyPath::cubicHermiteSpline(w, v, (Vector(5) << 0, nan, 0.5, 0.8, 1.0).finished()));
  EXPECT_ANY_THROW(
      PiecewisePolyPath::cubicHermiteSpline(w, v, (Vector(5) << 0, 0.2, 0.5, 0.8, inf).finished()));
  {
    Vectors badV = v;
    badV[1][0] = nan;
    EXPECT_ANY_THROW(PiecewisePolyPath::cubicHermiteSpline(
        w, badV, (Vector(5) << 0, 0.2, 0.5, 0.8, 1.0).finished()));
  }

  // Strongly non-uniform knots (forces partial pivoting in NotAKnot row 0/end).
  const Vector nonuniform = (Vector(6) << 0.0, 1.0, 1.0 + 1e-6, 1.5, 2.5, 2.5 + 1e-6).finished();
  Vectors cubicW;
  for (Eigen::Index i = 0; i < nonuniform.size(); ++i) {
    const double s = nonuniform[i];
    cubicW.push_back((Vector(2) << 0.3 * s * s * s - 1.2 * s * s + 0.5 * s + 2.0,
                      -0.4 * s * s * s + 0.7 * s - 1.0)
                         .finished());
  }
  const PiecewisePolyPathPtr reproduced = PiecewisePolyPath::cubicSpline(cubicW, nonuniform);
  for (double s : {0.0, 0.5, 1.0 + 5e-7, 1.25, 2.0, 2.5 + 5e-7}) {
    const Vector expected = (Vector(2) << 0.3 * s * s * s - 1.2 * s * s + 0.5 * s + 2.0,
                             -0.4 * s * s * s + 0.7 * s - 1.0)
                                .finished();
    EXPECT_LT((reproduced->evalSingle(s) - expected).cwiseAbs().maxCoeff(), 1e-9);
  }
  EXPECT_LT(reproduced->derivativeJump(1), 1e-10);
  EXPECT_LT(reproduced->derivativeJump(2), 1e-8);

  // All n = 2 and n = 3 boundary-condition combinations.
  const Vectors w2 = randomWaypoints(2, 2, 23);
  const Vector t2 = (Vector(2) << 0.0, 2.0).finished();
  const Vector v0 = (Vector(2) << 1.5, -0.5).finished();
  const Vector a1 = (Vector(2) << -2.0, 1.0).finished();
  {
    const PiecewisePolyPathPtr p = PiecewisePolyPath::cubicSpline(
        w2, t2, BoundaryCondFull{BoundaryCond(1, v0), BoundaryCond(2, a1)});
    EXPECT_LT((p->evalSingle(0.0) - w2[0]).norm(), 1e-12);
    EXPECT_LT((p->evalSingle(2.0) - w2[1]).norm(), 1e-12);
    EXPECT_LT((p->evalSingle(0.0, 1) - v0).norm(), 1e-12);
    EXPECT_LT((p->evalSingle(2.0, 2) - a1).norm(), 1e-11);
  }
  const Vectors w3 = randomWaypoints(3, 2, 24);
  const Vector t3 = (Vector(3) << 0.0, 1.0, 1.001).finished();
  for (const BoundaryCond& b0 :
       {BoundaryCond(BoundaryCond::NotAKnot), BoundaryCond(BoundaryCond::Clamped),
        BoundaryCond(BoundaryCond::Natural), BoundaryCond(1, v0)}) {
    for (const BoundaryCond& b1 :
         {BoundaryCond(BoundaryCond::NotAKnot), BoundaryCond(BoundaryCond::Clamped),
          BoundaryCond(BoundaryCond::Natural), BoundaryCond(2, a1)}) {
      const PiecewisePolyPathPtr p =
          PiecewisePolyPath::cubicSpline(w3, t3, BoundaryCondFull{b0, b1});
      for (int i = 0; i < 3; ++i)
        EXPECT_LT((p->evalSingle(t3[i]) - w3[i]).cwiseAbs().maxCoeff(), 1e-11);
      EXPECT_LT(p->derivativeJump(1), 1e-10);
      EXPECT_LT(p->derivativeJump(2), 1e-9);
    }
  }
}

TEST(Path, BoundsMatchesDenseSamplesAcrossPolynomialTypes) {
  auto checkMatchesSamples = [](const PiecewisePolyPath& path, value_type tol = 1e-4) {
    const auto [lo, hi] = path.bounds();
    ASSERT_EQ(lo.size(), path.dof());
    ASSERT_EQ(hi.size(), path.dof());
    const Bound I = path.pathInterval();
    const Vectors samples = path.eval(Vector::LinSpaced(20001, I[0], I[1]));
    Vector sLo = samples[0], sHi = samples[0];
    for (const Vector& q : samples) {
      sLo = sLo.cwiseMin(q);
      sHi = sHi.cwiseMax(q);
    }
    for (Eigen::Index j = 0; j < path.dof(); ++j) {
      EXPECT_LE(lo[j], sLo[j] + 1e-12) << "j=" << j;
      EXPECT_GE(hi[j], sHi[j] - 1e-12) << "j=" << j;
      EXPECT_NEAR(lo[j], sLo[j], tol) << "j=" << j;
      EXPECT_NEAR(hi[j], sHi[j], tol) << "j=" << j;
    }
  };

  // Random cubic splines (including overshoot past waypoints).
  bool sawOvershoot = false;
  for (unsigned seed = 0; seed < 20; ++seed) {
    const Vectors w = randomWaypoints(6, 3, 100 + seed);
    const auto path = PiecewisePolyPath::cubicSpline(w);
    checkMatchesSamples(*path);
    const auto [lo, hi] = path->bounds();
    Vector wpLo = w[0], wpHi = w[0];
    for (const Vector& q : w) {
      wpLo = wpLo.cwiseMin(q);
      wpHi = wpHi.cwiseMax(q);
    }
    if ((lo - wpLo).minCoeff() < -1e-3 || (hi - wpHi).maxCoeff() > 1e-3) sawOvershoot = true;

    // Sub-path bounds stay within full-path bounds and match samples on [0.2, 0.7].
    const auto sub = path->segment(0.2, 0.7);
    checkMatchesSamples(*sub);
    const auto [subLo, subHi] = sub->bounds();
    EXPECT_TRUE((subLo.array() >= lo.array() - 1e-12).all());
    EXPECT_TRUE((subHi.array() <= hi.array() + 1e-12).all());
  }
  EXPECT_TRUE(sawOvershoot);

  // Cubic Hermite spline with overshoot tangents.
  const auto v2 = [](double x, double y) { return (Vector(2) << x, y).finished(); };
  const auto hermite = PiecewisePolyPath::cubicHermiteSpline({v2(0.0, 0.0), v2(1.0, 0.0)},
                                                             {v2(1.0, 4.0), v2(1.0, -4.0)},
                                                             (Vector(2) << 0.0, 1.0).finished());
  checkMatchesSamples(*hermite);
  EXPECT_GT(hermite->bounds().second[1], 0.9);

  // Degree-5 blended waypoints (exercises crossingRoots in polyExtrema) stay within waypoints.
  const Vectors square{v2(0.0, 0.0), v2(1.0, 0.0), v2(1.0, 1.0), v2(0.0, 1.0)};
  const auto blended = PiecewisePolyPath::blendedWaypoints(square, 0.15);
  EXPECT_GT(blended->degree(), 3);
  checkMatchesSamples(*blended);
  EXPECT_TRUE((blended->bounds().first.array() >= -1e-12).all());
  EXPECT_TRUE((blended->bounds().second.array() <= 1.0 + 1e-12).all());

  // Smoothed polynomial path preserves PiecewisePolyPathPtr for both scalar and vector overloads.
  const PiecewisePolyPathPtr sqSpline = PiecewisePolyPath::cubicSpline(square);
  const PiecewisePolyPathPtr smoothed = smoothPath(sqSpline, 0.05);
  ASSERT_TRUE(smoothed != nullptr);
  checkMatchesSamples(*smoothed);
  const PiecewisePolyPathPtr smoothedVec = smoothPath(sqSpline, Vector::Constant(2, 0.05));
  ASSERT_TRUE(smoothedVec != nullptr);
  checkMatchesSamples(*smoothedVec);
  const PiecewisePolyPathPtr smoothedZero = smoothPath(sqSpline, 0.0);
  EXPECT_EQ(smoothedZero.get(), sqSpline.get());

  // Leading-zero high-degree polynomial on a huge interval must not produce 0 * inf = NaN.
  {
    Matrix coeffs = Matrix::Zero(9, 2);
    // Joint 0: quadratic u * (h - u) padded with 6 leading zeros on [0, h] with h = 1e60.
    // Joint 1: constant 7.5 padded with 8 leading zeros.
    const double h = 1e60;
    coeffs(6, 0) = -1.0;
    coeffs(7, 0) = h;
    coeffs(8, 1) = 7.5;
    const PiecewisePolyPath padded({coeffs}, {0.0, h});
    const auto [lo, hi] = padded.bounds();
    EXPECT_DOUBLE_EQ(lo[0], 0.0);
    EXPECT_NEAR(hi[0], 0.25 * h * h, 1e-12 * 0.25 * h * h);
    EXPECT_DOUBLE_EQ(lo[1], 7.5);
    EXPECT_DOUBLE_EQ(hi[1], 7.5);
  }

  // Constant path and 2-waypoint straight line.
  const auto constant = PiecewisePolyPath::cubicSpline({v2(0.3, -0.7), v2(0.3, -0.7)});
  EXPECT_EQ(constant->bounds().first, v2(0.3, -0.7));
  EXPECT_EQ(constant->bounds().second, v2(0.3, -0.7));

  const auto line = PiecewisePolyPath::cubicSpline({v2(-0.5, 2.0), v2(1.5, -1.0)});
  EXPECT_TRUE(line->bounds().first.isApprox(v2(-0.5, -1.0), 1e-12));
  EXPECT_TRUE(line->bounds().second.isApprox(v2(1.5, 2.0), 1e-12));
}

TEST(Path, BlendedWaypointsRemoveNearDuplicatesAndEnforceJointBounds) {
  auto point = [](double x, double y) {
    Vector q(2);
    q << x, y;
    return q;
  };
  const Vector tolerance = Vector::Constant(1, 0.01);

  // Near-duplicate interior planner waypoints (1e-13 apart on a length-2 path).
  {
    const Vectors wp{point(0, 0), point(1, 0), point(1, 1e-13), point(0, 1e-13)};
    const PiecewisePolyPathPtr path = PiecewisePolyPath::blendedWaypoints(wp, tolerance);
    const Vector& at = path->waypointPositions();
    EXPECT_EQ(at.size(), 4);
    EXPECT_EQ(at[1], at[2]);
    EXPECT_LT((path->evalSingle(0) - wp.front()).norm(), 1e-14);
    EXPECT_LT((path->evalSingle(path->pathInterval()[1]) - wp.back()).norm(), 1e-13);
    for (int order = 0; order <= 2; ++order) EXPECT_LT(path->derivativeJump(order), 1e-10);
  }
  // Near-duplicates at start and end preserve exact start and end waypoints.
  {
    const Vectors wp{point(0, 0), point(0, 1e-13), point(1, 0), point(1, 1e-13)};
    const PiecewisePolyPathPtr path = PiecewisePolyPath::blendedWaypoints(wp, tolerance);
    EXPECT_LT((path->evalSingle(0) - wp.front()).norm(), 1e-14);
    EXPECT_LT((path->evalSingle(path->pathInterval()[1]) - wp.back()).norm(), 1e-14);
  }
  // Legitimate tiny-scale move (1e-15 total length) is NOT collapsed.
  {
    const Vectors tiny{point(0, 0), point(1e-15, 0)};
    const PiecewisePolyPathPtr path = PiecewisePolyPath::blendedWaypoints(tiny, 1e-16);
    EXPECT_NEAR(path->pathInterval()[1], 1e-15, 1e-29);
  }

  // Joint position bounds: valid waypoints on and inside the boundary stay
  // inside [lo, hi] everywhere along both smooth and flat blends.
  {
    const Vectors wp{point(0, 0), point(1, 0), point(1, 1), point(0, 1), point(0, 0)};
    const Vector lo = (Vector(2) << 0.0, 0.0).finished();
    const Vector hi = (Vector(2) << 1.0, 1.0).finished();
    BlendedWaypointsOptions opts;
    opts.lower_bound = lo;
    opts.upper_bound = hi;
    for (double tol : {0.01, 0.3, std::numeric_limits<double>::infinity()}) {
      const PiecewisePolyPathPtr path = PiecewisePolyPath::blendedWaypoints(wp, tol, opts);
      const double L = path->pathInterval()[1];
      for (int i = 0; i <= 20000; ++i) {
        const Vector q = path->evalSingle(L * i / 20000);
        for (int j = 0; j < 2; ++j) {
          EXPECT_GE(q[j], lo[j] - 1e-13);
          EXPECT_LE(q[j], hi[j] + 1e-13);
        }
      }
    }
    // Partial bounds (-inf / +inf and one-sided empty bound).
    BlendedWaypointsOptions partialOpts;
    partialOpts.lower_bound = (Vector(2) << -infty, 0.0).finished();
    EXPECT_EQ(PiecewisePolyPath::blendedWaypoints(wp, tolerance, partialOpts)->dof(), 2);
    // Out-of-bounds waypoint rejected (including a near-duplicate waypoint).
    EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints({point(0, 0), point(1.01, 0), point(1, 1)},
                                                         tolerance, opts));
    EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints(
        {point(0, 0), point(1, 0), point(1, -1e-6), point(0, 0)}, tolerance, opts));
    // Invalid bounds rejected.
    BlendedWaypointsOptions badOpts;
    badOpts.lower_bound = hi;
    badOpts.upper_bound = lo;
    EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints(wp, tolerance, badOpts));
    badOpts.lower_bound = Vector::Constant(3, -1.0);
    badOpts.upper_bound = hi;
    EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints(wp, tolerance, badOpts));
    badOpts.lower_bound = (Vector(2) << std::nan(""), 0.0).finished();
    badOpts.upper_bound = hi;
    EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints(wp, tolerance, badOpts));
  }
}

TEST(Path, SmoothingHandlesLargeIntervalsCloseBreakpointsAndJointBounds) {
  // 1. Large path interval [0, 1e7] with relative endpoint tolerance.
  {
    const Vectors w = randomWaypoints(5, 2, 31);
    const auto path = PiecewisePolyPath::cubicSpline(
        w, Vector::LinSpaced(5, 0.0, 1e7), {BoundaryCond::Clamped, BoundaryCond::Clamped});
    Vector samples = Vector::LinSpaced(51, 0.0, 1e7);
    // 1e-5 drift on length 1e7 is 1e-12 relative (well within VEGAM_NEARLY_ZERO
    // relative, but rejected by the old absolute VEGAM_NEARLY_ZERO = 1e-8).
    samples[0] = 1e-5;
    samples[samples.size() - 1] = 1e7 - 1e-5;
    const GeometricPathPtr smooth = smoothPath(path, Vector::Constant(1, 0.05), samples);
    EXPECT_EQ(smooth->pathInterval()[0], 0.0);
    EXPECT_EQ(smooth->pathInterval()[1], 1e7);
    const Vector dense = Vector::LinSpaced(2001, 0.0, 1e7);
    const Vectors q0 = path->eval(dense, 0), q1 = smooth->eval(dense, 0);
    double maxDiff = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i)
      maxDiff = std::max(maxDiff, (q1[i] - q0[i]).cwiseAbs().maxCoeff());
    EXPECT_TRUE(maxDiff > 1e-3 && maxDiff <= 0.05 + 1e-11);
  }

  // 2. Closely spaced breakpoints do not cause Cholesky failure returning d = 0.
  {
    const auto base =
        PiecewisePolyPath::cubicSpline(randomWaypoints(5, 2, 32), Vector::LinSpaced(5, 0.0, 1.0),
                                       {BoundaryCond::Clamped, BoundaryCond::Clamped});
    const Vector knots = (Vector(6) << 0.0, 0.25, 0.5, 0.5 + 1e-7, 0.75, 1.0).finished();
    const auto path = PiecewisePolyPath::cubicSpline(
        base->eval(knots), knots, {BoundaryCond::Clamped, BoundaryCond::Clamped});
    const Vector samples = Vector::LinSpaced(101, 0.0, 1.0);
    const GeometricPathPtr smooth = smoothPath(path, Vector::Constant(1, 0.05), samples);
    const Vector dense = Vector::LinSpaced(2001, 0.0, 1.0);
    const Vectors q0 = path->eval(dense, 0), q1 = smooth->eval(dense, 0);
    const Vectors a0 = path->eval(dense, 2), a1 = smooth->eval(dense, 2);
    double maxDiff = 0, curv0 = 0, curv1 = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      maxDiff = std::max(maxDiff, (q1[i] - q0[i]).cwiseAbs().maxCoeff());
      curv0 += a0[i].squaredNorm();
      curv1 += a1[i].squaredNorm();
    }
    EXPECT_TRUE(maxDiff > 1e-3 && maxDiff <= 0.05 + 1e-11);
    EXPECT_LT(curv1, 0.9 * curv0);
  }

  // 3. Joint position bounds on an outward-bowing cubic spline (where
  // unconstrained smoothing exceeds upper_bound = 1.0 by > 0.2).
  {
    // Starts at 0 with high upward slope v0 = 5, plateaus near 0.98, ends at 0
    // with v1 = -5: minimum-curvature parabola reaches 1.25 > 1.0.
    Vectors w;
    for (double y : {0.0, 0.85, 0.98, 0.98, 0.85, 0.0}) w.push_back((Vector(1) << y).finished());
    const auto path = PiecewisePolyPath::cubicSpline(
        w, Vector::LinSpaced(6, 0.0, 1.0),
        BoundaryCondFull{BoundaryCond(1, Vector::Constant(1, 5.0)),
                         BoundaryCond(1, Vector::Constant(1, -5.0))});
    const Vector dense = Vector::LinSpaced(20001, 0.0, 1.0);
    // Verify input stays in [0, 1] and unconstrained smoothing exceeds 1.0.
    double inputMax = -infty, freeMax = -infty;
    const Vector samples = Vector::LinSpaced(21, 0.0, 1.0);  // deliberately coarse
    const auto freeSmooth = smoothPath(path, Vector::Constant(1, 0.4), samples);
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      inputMax = std::max(inputMax, path->evalSingle(dense[i])[0]);
      freeMax = std::max(freeMax, freeSmooth->evalSingle(dense[i])[0]);
    }
    EXPECT_LE(inputMax, 1.0);
    EXPECT_GT(freeMax, 1.1);

    PathSmoothingOptions opts;
    opts.lower_bound = Vector::Constant(1, 0.0);
    opts.upper_bound = Vector::Constant(1, 1.0);
    const auto bounded = smoothPath(path, Vector::Constant(1, 0.4), samples, opts);
    double boundedMin = infty, boundedMax = -infty, maxDev = 0;
    double curv0 = 0, curv1 = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      const double q0 = path->evalSingle(dense[i])[0];
      const double q1 = bounded->evalSingle(dense[i])[0];
      boundedMin = std::min(boundedMin, q1);
      boundedMax = std::max(boundedMax, q1);
      maxDev = std::max(maxDev, std::abs(q1 - q0));
      curv0 += std::pow(path->evalSingle(dense[i], 2)[0], 2);
      curv1 += std::pow(bounded->evalSingle(dense[i], 2)[0], 2);
    }
    EXPECT_GE(boundedMin, -1e-10);
    EXPECT_LE(boundedMax, 1.0 + 1e-10);
    EXPECT_LE(maxDev, 0.4 + 1e-11);
    EXPECT_LT(curv1, 0.9 * curv0);
  }

  // 4. Joint position bounds on a flat-top piecewise linear path (resampled C2
  // baseline whose spline has Gibbs overshoot above 1.0 without tightening).
  {
    Matrices pieces;
    const std::vector<double> breaks{0.0, 0.25, 0.75, 1.0};
    pieces.push_back((Matrix(2, 1) << 4.0, 0.0).finished());
    pieces.push_back((Matrix(2, 1) << 0.0, 1.0).finished());
    pieces.push_back((Matrix(2, 1) << -4.0, 1.0).finished());
    const auto flatTop = std::make_shared<PiecewisePolyPath>(pieces, breaks);
    PathSmoothingOptions opts;
    opts.lower_bound = Vector::Constant(1, 0.0);
    opts.upper_bound = Vector::Constant(1, 1.0);
    const auto bounded = std::dynamic_pointer_cast<PiecewisePolyPath>(
        smoothPath(flatTop, Vector::Constant(1, 0.05), Vector::LinSpaced(21, 0.0, 1.0), opts));
    EXPECT_NE(bounded, nullptr);
    if (bounded) {
      for (int order = 0; order <= 2; ++order) EXPECT_LT(maxJump(*bounded, order), 1e-8);
      const Vector dense = Vector::LinSpaced(20001, 0.0, 1.0);
      for (Eigen::Index i = 0; i < dense.size(); ++i) {
        const double q0 = flatTop->evalSingle(dense[i])[0];
        const double q1 = bounded->evalSingle(dense[i])[0];
        EXPECT_GE(q1, -1e-10);
        EXPECT_LE(q1, 1.0 + 1e-10);
        EXPECT_LE(std::abs(q1 - q0), 0.05 + 1e-11);
      }
    }
  }

  // 5. Joint position bounds on a degree-6 blendedWaypoints path and a custom path.
  {
    const Vectors wp{(Vector(2) << 0, 0).finished(), (Vector(2) << 1, 0.99).finished(),
                     (Vector(2) << 2, 0.99).finished(), (Vector(2) << 3, 0).finished()};
    const auto blend = PiecewisePolyPath::blendedWaypoints(wp, 0.05);
    PathSmoothingOptions opts;
    opts.lower_bound = (Vector(2) << -infty, 0.0).finished();
    opts.upper_bound = (Vector(2) << infty, 1.0).finished();
    const auto bounded = smoothPath(blend, Vector::Constant(1, 0.2), Vector(), opts);
    const double L = blend->pathInterval()[1];
    for (int i = 0; i <= 5000; ++i) {
      const double s = L * i / 5000;
      const Vector q = bounded->evalSingle(s);
      EXPECT_GE(q[1], -1e-10);
      EXPECT_LE(q[1], 1.0 + 1e-10);
    }
  }
  {
    // Custom non-polynomial GeometricPath: arch with steep ends and flat top.
    class ArchPath : public GeometricPath {
     public:
      ArchPath() : GeometricPath(1) {}
      Vector evalSingle(value_type s, int order = 0) const override {
        const double pi = std::acos(-1.0);
        const double x = pi * s;
        // sin(x) + 0.25 * sin(3*x): stays in [0, ~0.85], steep slope at ends.
        double v = 0;
        if (order == 0)
          v = 0.85 * (std::sin(x) + 0.25 * std::sin(3 * x));
        else if (order == 1)
          v = 0.85 * pi * (std::cos(x) + 0.75 * std::cos(3 * x));
        else
          v = -0.85 * pi * pi * (std::sin(x) + 2.25 * std::sin(3 * x));
        return Vector::Constant(1, v);
      }
      Bound pathInterval() const override { return Bound(0, 1); }
    };
    const auto arch = std::make_shared<ArchPath>();
    const Vector dense = Vector::LinSpaced(10001, 0, 1);
    double archMax = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i)
      archMax = std::max(archMax, arch->evalSingle(dense[i])[0]);
    const double hi = archMax + 0.01;
    PathSmoothingOptions opts;
    opts.lower_bound = Vector::Constant(1, 0.0);
    opts.upper_bound = Vector::Constant(1, hi);
    const auto freeSmooth = smoothPath(arch, Vector::Constant(1, 0.3), Vector::LinSpaced(21, 0, 1));
    double freeMax = 0;
    for (Eigen::Index i = 0; i < dense.size(); ++i)
      freeMax = std::max(freeMax, freeSmooth->evalSingle(dense[i])[0]);
    EXPECT_GT(freeMax, hi + 0.05);
    const auto bounded =
        smoothPath(arch, Vector::Constant(1, 0.3), Vector::LinSpaced(21, 0, 1), opts);
    for (Eigen::Index i = 0; i < dense.size(); ++i) {
      const double v = bounded->evalSingle(dense[i])[0];
      EXPECT_GE(v, -1e-9);
      EXPECT_LE(v, hi + 1e-9);
    }
  }

  // 6. Invalid bounds rejected (even when tolerance is zero).
  {
    const auto path =
        PiecewisePolyPath::cubicSpline(randomWaypoints(4, 2, 33), Vector::LinSpaced(4, 0, 1));
    PathSmoothingOptions bad;
    bad.lower_bound = Vector::Constant(3, -1.0);
    EXPECT_ANY_THROW(smoothPath(path, Vector::Zero(1), Vector(), bad));
    bad.lower_bound = (Vector(2) << 1.0, 0.0).finished();
    bad.upper_bound = (Vector(2) << 0.0, 1.0).finished();
    EXPECT_ANY_THROW(smoothPath(path, Vector::Constant(1, 0.1), Vector(), bad));
    bad.lower_bound = (Vector(2) << std::nan(""), 0.0).finished();
    bad.upper_bound = Vector();
    EXPECT_ANY_THROW(smoothPath(path, Vector::Constant(1, 0.1), Vector(), bad));
    bad.lower_bound = (Vector(2) << infty, 0.0).finished();
    bad.upper_bound = (Vector(2) << infty, 1.0).finished();
    EXPECT_ANY_THROW(smoothPath(path, Vector::Constant(1, 0.1), Vector(), bad));
    // Path endpoint outside bounds rejected.
    bad.lower_bound = Vector::Constant(2, 10.0);
    bad.upper_bound = Vector::Constant(2, 20.0);
    EXPECT_ANY_THROW(smoothPath(path, Vector::Constant(1, 0.1), Vector(), bad));
  }
}

TEST(Path, BlendedWaypointsRemoveCollinearWaypoints) {
  const Vector tolerance = Vector::Constant(1, 0.01);
  const int dof = 4;
  for (unsigned seed : {4u, 5u}) {
    // A planner's output: the lines between 6 corners resampled at 20
    // points each.
    const Vectors corners = randomWaypoints(6, dof, seed);
    Vectors dense{corners.front()};
    std::vector<double> expected{0};  // path positions of the dense points
    const PiecewisePolyPathPtr reference = PiecewisePolyPath::blendedWaypoints(corners, tolerance);
    const Vector& cornerAt = reference->waypointPositions();
    for (std::size_t i = 0; i + 1 < corners.size(); ++i)
      for (int k = 1; k <= 20; ++k) {
        dense.push_back(corners[i] + (corners[i + 1] - corners[i]) * (k / 20.0));
        expected.push_back(cornerAt[i] + (cornerAt[i + 1] - cornerAt[i]) * (k / 20.0));
      }
    const PiecewisePolyPathPtr path = PiecewisePolyPath::blendedWaypoints(dense, tolerance);
    const Vector& at = path->waypointPositions();
    // The same path as through the corners.
    EXPECT_EQ(path->numSegments(), reference->numSegments());
    const double length = reference->pathInterval()[1];
    EXPECT_NEAR(path->pathInterval()[1], length, 1e-12 * length);
    for (int i = 0; i <= 2000; ++i) {
      const double s = length * i / 2000;
      EXPECT_LT((path->evalSingle(s) - reference->evalSingle(s)).cwiseAbs().maxCoeff(), 1e-12);
    }
    // One position per waypoint, at its projection on the line.
    EXPECT_EQ(static_cast<std::size_t>(at.size()), dense.size());
    for (std::size_t i = 0; i < dense.size(); ++i) EXPECT_NEAR(at[i], expected[i], 1e-12 * length);

    // Noise well below the collinear tolerance: dropped as well, and the
    // path stays within tolerance + collinear tolerance of the noisy lines.
    // (A point is compared with the line between two noisy neighbors, so its
    // distance can reach a few times the noise; and the noise comes from
    // minstd_rand, whose output the standard specifies, unlike rand().)
    Vectors noisy = dense;
    std::minstd_rand noise(seed + 10);
    for (std::size_t i = 1; i + 1 < noisy.size(); ++i)
      for (Eigen::Index j = 0; j < dof; ++j)
        noisy[i][j] +=
            1e-7 *
            (2.0 * (noise() - noise.min()) / static_cast<double>(noise.max() - noise.min()) - 1);
    const PiecewisePolyPathPtr rough = PiecewisePolyPath::blendedWaypoints(noisy, tolerance);
    EXPECT_EQ(rough->numSegments(), reference->numSegments());
    const double roughLength = linesLength(noisy);
    for (int i = 0; i <= 20000; ++i) {
      const double s = rough->pathInterval()[1] * i / 20000;
      // The path parameter is the length of the lines kept, slightly
      // shorter than that of all the noisy lines.
      const double sAll = s * roughLength / rough->pathInterval()[1];
      EXPECT_LE((rough->evalSingle(s) - onLines(noisy, sAll)).cwiseAbs().maxCoeff(),
                0.01 + 1e-6 + 1e-9);
    }
    // collinear_tolerance = 0 keeps them all: a segment per line.
    BlendedWaypointsOptions keepAll;
    keepAll.collinear_tolerance = 0.0;
    const PiecewisePolyPathPtr all = PiecewisePolyPath::blendedWaypoints(dense, tolerance, keepAll);
    EXPECT_GT(all->numSegments(), 3 * reference->numSegments());
  }

  auto point = [](double x, double y) {
    Vector q(2);
    q << x, y;
    return q;
  };
  // A reversal on the line is a corner: the path goes to 2 and back. The
  // point before it, on the way, is dropped.
  {
    const PiecewisePolyPathPtr back = PiecewisePolyPath::blendedWaypoints(
        {point(0, 0), point(1, 0), point(2, 0), point(1, 0)}, tolerance);
    const Vector& at = back->waypointPositions();
    EXPECT_EQ(back->numSegments(), 3);  // line, turn, line
    EXPECT_NEAR(back->pathInterval()[1], 3.0, 1e-14);
    EXPECT_TRUE(isNear(at, (Vector(4) << 0, 1, 2, 3).finished(), 1e-14));
    EXPECT_GE(back->evalSingle(at[2])[0], 2 - 0.01 * (1 + 1e-9));
    EXPECT_LT(back->evalSingle(at[2], 1).norm(), 1e-12);
  }
  // Off the line by more than the collinear tolerance: a corner (the blend
  // bends the path towards it). Within it: dropped (the line itself). Never
  // more than the blend tolerance itself.
  {
    const Vectors bent{point(0, 0), point(1, 1e-5), point(2, 0)};
    auto middle = [&](value_type collinear, value_type blend) {
      BlendedWaypointsOptions opts;
      opts.collinear_tolerance = collinear;
      const PiecewisePolyPathPtr p = PiecewisePolyPath::blendedWaypoints(bent, blend, opts);
      return p->evalSingle(0.5 * p->pathInterval()[1])[1];
    };
    EXPECT_GT(middle(1e-6, 0.01), 1e-6);
    EXPECT_LT(std::abs(middle(1e-4, 0.01)), 1e-15);
    EXPECT_GT(middle(1e-4, 5e-6), 1e-6);
  }
  for (double bad :
       {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    BlendedWaypointsOptions opts;
    opts.collinear_tolerance = bad;
    EXPECT_ANY_THROW(
        PiecewisePolyPath::blendedWaypoints({point(0, 0), point(1, 1)}, tolerance, opts));
  }
}

TEST(Path, PiecewisePolyPathValidatesConstructionAndDeserialization) {
  static_assert(!std::is_default_constructible_v<PiecewisePolyPath>);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Matrix ok = Matrix::Ones(2, 2);

  // Non-finite breakpoints (even when strictly ordered, like -inf < +inf).
  EXPECT_ANY_THROW(PiecewisePolyPath({ok}, {-inf, 1.0}));
  EXPECT_ANY_THROW(PiecewisePolyPath({ok}, {0.0, inf}));
  EXPECT_ANY_THROW(PiecewisePolyPath({ok}, {0.0, nan}));

  // Empty coefficient dimensions (0 rows or 0 cols).
  EXPECT_ANY_THROW(PiecewisePolyPath({Matrix(0, 2)}, {0.0, 1.0}));
  EXPECT_ANY_THROW(PiecewisePolyPath({Matrix(2, 0)}, {0.0, 1.0}));

  // Non-finite coefficients.
  Matrix badCoef = ok;
  badCoef(0, 1) = nan;
  EXPECT_ANY_THROW(PiecewisePolyPath({badCoef}, {0.0, 1.0}));
  badCoef(0, 1) = inf;
  EXPECT_ANY_THROW(PiecewisePolyPath({badCoef}, {0.0, 1.0}));

  // Malformed deserialization headers are rejected before allocation.
  for (const char* badStream :
       {"0 1 1\n0 1\n", "-1 1 1\n0 1\n", "1 -1 1\n0 1\n", "1 1 0\n0 1\n", "1 1 -2\n0 1\n"}) {
    std::istringstream is(badStream);
    EXPECT_ANY_THROW(PiecewisePolyPath::deserialize(is));
  }
}

TEST(Path, DeserializeRejectsOverflowAndTruncatedHeaders) {
  std::istringstream is("8 2147483647 1073741824\n0 1 2 3 4 5 6 7 8\n1 2 3 4 5 6 7 8 9");
  EXPECT_THROW(vegam::PiecewisePolyPath::deserialize(is), std::runtime_error);

  for (const char* hugeTruncated : {"1000000000 1 1\n0 1\n", "1 1000000000 1\n0 1\n1 2\n"}) {
    std::istringstream ts(hugeTruncated);
    EXPECT_THROW(vegam::PiecewisePolyPath::deserialize(ts), std::runtime_error);
  }
}

TEST(Path, ScalarToleranceMatchesConstantVector) {
  const Vectors w = randomWaypoints(5, 3, 42);
  const auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(5, 0, 1),
                                                   {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const GeometricPathPtr sVec = smoothPath(path, Vector::Constant(3, 0.05));
  const GeometricPathPtr sScalar = smoothPath(path, 0.05);
  const Vector ss = Vector::LinSpaced(51, 0, 1);
  for (Eigen::Index i = 0; i < ss.size(); ++i)
    EXPECT_LT((sVec->evalSingle(ss[i]) - sScalar->evalSingle(ss[i])).norm(), 1e-12);

  const PiecewisePolyPathPtr bVec =
      PiecewisePolyPath::blendedWaypoints(w, Vector::Constant(3, 0.02));
  const PiecewisePolyPathPtr bOne =
      PiecewisePolyPath::blendedWaypoints(w, Vector::Constant(1, 0.02));
  const PiecewisePolyPathPtr bScalar = PiecewisePolyPath::blendedWaypoints(w, 0.02);
  EXPECT_NEAR(bVec->pathInterval()[1], bScalar->pathInterval()[1], 1e-12);
  EXPECT_NEAR(bOne->pathInterval()[1], bScalar->pathInterval()[1], 1e-12);
  for (Eigen::Index i = 0; i < ss.size(); ++i) {
    const value_type s = ss[i] * bScalar->pathInterval()[1];
    EXPECT_LT((bVec->evalSingle(s) - bScalar->evalSingle(s)).norm(), 1e-12);
  }
  EXPECT_ANY_THROW(PiecewisePolyPath::blendedWaypoints(w, -0.02));
  EXPECT_ANY_THROW(smoothPath(path, -0.01));
  EXPECT_ANY_THROW(smoothPath(path, Vector::Constant(3, -0.01)));
}

namespace {
Vectors points1(std::initializer_list<double> values) {
  Vectors out;
  for (double v : values) out.push_back(Vector::Constant(1, v));
  return out;
}
Vector positions(std::initializer_list<double> values) {
  Vector out(static_cast<Eigen::Index>(values.size()));
  Eigen::Index i = 0;
  for (double v : values) out[i++] = v;
  return out;
}
}  // namespace

TEST(Path, DefaultSplineKnotsHandleNearDuplicatesAndBracedBoundaryConditions) {
  // Braced boundary conditions compile unambiguously.
  const Vectors wp4{Vector::Constant(1, 0.0), Vector::Constant(1, 0.7), Vector::Constant(1, 1.4),
                    Vector::Constant(1, 2.0)};
  const BoundaryCond bc0(BoundaryCond::Clamped), bc1(BoundaryCond::Natural);
  const auto pBracedStr = PiecewisePolyPath::cubicSpline(wp4, {}, {"clamped", "clamped"});
  const auto pBracedBc = PiecewisePolyPath::cubicSpline(wp4, {}, {bc0, bc1});
  const auto pSingleBc =
      PiecewisePolyPath::cubicSpline(wp4, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const auto pExplicit = PiecewisePolyPath::cubicSpline(wp4, Vector::LinSpaced(4, 0, 1));
  EXPECT_TRUE(pBracedStr->evalSingle(0.0, 1).isZero(1e-12));
  EXPECT_TRUE(pBracedStr->evalSingle(1.0, 1).isZero(1e-12));
  EXPECT_TRUE(pBracedBc->evalSingle(0.0, 1).isZero(1e-12));
  EXPECT_TRUE(pBracedBc->evalSingle(1.0, 2).isZero(1e-12));
  EXPECT_TRUE(pSingleBc->evalSingle(0.0, 1).isZero(1e-12));
  EXPECT_TRUE(pExplicit->waypointPositions().isApprox(Vector::LinSpaced(4, 0, 1), 1e-12));

  // Near-duplicate consecutive waypoints are merged: the spline goes through one of them,
  // and they share a position, instead of overshooting.
  for (double eps : {1e-7, 1e-9, 1e-12}) {
    const Vectors nearDup{Vector::Constant(1, 0.0), Vector::Constant(1, 1.0),
                          Vector::Constant(1, 1.0 - eps), Vector::Constant(1, 2.0)};
    const auto spline = PiecewisePolyPath::cubicSpline(nearDup);
    Vector expected(4);
    expected << 0, 0.5, 0.5, 1;
    EXPECT_TRUE(spline->waypointPositions().isApprox(expected, 1e-12));
    const Vector ss = Vector::LinSpaced(501, 0, 1);
    const Vectors qs = spline->eval(ss, 0);
    double peak = 0.0;
    for (const Vector& q : qs) peak = std::max(peak, q.cwiseAbs().maxCoeff());
    EXPECT_LE(peak, 2.0 + 1e-12);
    EXPECT_NEAR(spline->evalSingle(1.0)[0], 2.0, 1e-15);
  }
  // A repeat of the last waypoint: the path ends exactly on the last one.
  {
    const auto spline = PiecewisePolyPath::cubicSpline(points1({0, 1, 1 + 1e-13}));
    EXPECT_EQ(spline->waypointPositions()[1], 1.0);
    EXPECT_NEAR(spline->evalSingle(1.0)[0], 1.0 + 1e-13, 1e-15);
  }
  // All waypoints coincide: uniform positions, a constant path.
  {
    const auto spline = PiecewisePolyPath::cubicSpline(points1({0.5, 0.5, 0.5}));
    EXPECT_TRUE(spline->waypointPositions().isApprox(Vector::LinSpaced(3, 0, 1), 1e-12));
    EXPECT_TRUE(spline->evalSingle(0.3).isApprox(Vector::Constant(1, 0.5), 1e-12));
  }
}

TEST(Path, RemovesRunsOfNearlyDuplicateWaypoints) {
  std::vector<std::size_t> idx;
  // Exact repeats only at tolerance 0 (the default).
  Vectors kept = removeDuplicateWaypoints(points1({0, 0, 1, 1, 1, 2, 2}), 0, &idx);
  EXPECT_TRUE((idx == std::vector<std::size_t>{0, 2, 6}));
  EXPECT_TRUE(kept.size() == 3 && kept[1][0] == 1 && kept[2][0] == 2);
  EXPECT_EQ(removeDuplicateWaypoints(points1({0, 0, 1})).size(), 2);
  // A run is measured from its first waypoint, and the last run keeps the last waypoint.
  removeDuplicateWaypoints(points1({0, 0.4, 0.8, 1.2, 3, 3.05}), 0.5, &idx);
  EXPECT_TRUE((idx == std::vector<std::size_t>{0, 2, 5}));
  // The last waypoint close to the run before merges that run too.
  removeDuplicateWaypoints(points1({0, 2, 2.6, 2.4}), 0.5, &idx);
  EXPECT_TRUE((idx == std::vector<std::size_t>{0, 3}));
  // A distinct goal survives even when every waypoint is within tolerance.
  kept = removeDuplicateWaypoints(points1({1, 1.1, 0.9}), 0.5, &idx);
  EXPECT_TRUE((idx == std::vector<std::size_t>{0, 2}) && kept.size() == 2);
  EXPECT_EQ(removeDuplicateWaypoints(points1({1, 1, 1}), 0.5).size(), 1);
  EXPECT_ANY_THROW(removeDuplicateWaypoints(points1({0, 1}), -0.1));
  // A closed loop keeps both ends.
  removeDuplicateWaypoints(points1({0, 1, 0}), 0, &idx);
  EXPECT_EQ(idx.size(), 3);
  // Per joint: a scalar applies to every joint, a vector gives one tolerance per joint.
  const Vectors two{(Vector(2) << 0, 0).finished(), (Vector(2) << 0.3, 0.4).finished(),
                    (Vector(2) << 1, 1).finished()};
  removeDuplicateWaypoints(two, 0.4, &idx);
  EXPECT_TRUE((idx == std::vector<std::size_t>{0, 2}));
  removeDuplicateWaypoints(two, 0.39, &idx);
  EXPECT_EQ(idx.size(), 3);
  removeDuplicateWaypoints(two, (Vector(2) << 0.3, 0.4).finished(), &idx);
  EXPECT_TRUE((idx == std::vector<std::size_t>{0, 2}));
  removeDuplicateWaypoints(two, (Vector(2) << 0.4, 0.3).finished(), &idx);
  EXPECT_EQ(idx.size(), 3);
  EXPECT_TRUE(removeDuplicateWaypoints({}, 0).empty());
  EXPECT_ANY_THROW(removeDuplicateWaypoints(points1({0, 1}), std::nan("")));
  EXPECT_ANY_THROW(removeDuplicateWaypoints(two, Vector::Zero(3)));
  EXPECT_ANY_THROW(removeDuplicateWaypoints({Vector::Zero(1), Vector::Zero(2)}, 0));

  // Before a spline with explicit positions: keep the positions of the waypoints kept.
  const Vectors repeated = points1({0, 1, 1, 2, 2 + 1e-9, 3});
  const Vector s = positions({0, 1, 2, 3, 4, 5});
  kept = removeDuplicateWaypoints(repeated, 1e-6, &idx);
  Vector keptS(static_cast<Eigen::Index>(idx.size()));
  for (std::size_t k = 0; k < idx.size(); ++k)
    keptS[static_cast<Eigen::Index>(k)] = s[static_cast<Eigen::Index>(idx[k])];
  EXPECT_TRUE(keptS.isApprox(positions({0, 1, 3, 5})));
  const auto path = PiecewisePolyPath::cubicSpline(kept, keptS);
  double minSlope = 1.0;
  for (double x : {0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0})
    minSlope = std::min(minSlope, path->evalSingle(x, 1)[0]);
  EXPECT_GT(minSlope, 0);
}
