#include <gtest/gtest.h>

#include <type_traits>
#include <vegam/all.hpp>

#include "test_options.hpp"

#include "constraint/path_derivative_cache.hpp"
#include "constraint/raw_params.hpp"

using namespace vegam;

namespace {

struct Parameters {
  Vectors a, b, c, g;
  Matrices F;
  Bounds u, x;
};

Parameters parameters(LinearConstraint& constraint, const GeometricPath& path, const Vector& grid,
                      const detail::PathDerivativeCache* cache) {
  Parameters p;
  detail::PathDerivativeCacheScope scope(cache);
  detail::computeRawParams(constraint, path, grid, p.a, p.b, p.c, p.F, p.g, p.u, p.x);
  return p;
}

template <class Values>
void checkEqual(const Values& actual, const Values& expected) {
  EXPECT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    EXPECT_LT((actual[i] - expected[i]).norm(), 1e-12);
}

// Existing extensions override this hook and may call the base implementation
// before adjusting its output. Cached construction must preserve both steps.
template <class Base>
struct LegacyBuiltin : Base {
  using Base::Base;
  mutable int calls = 0;

 protected:
  void computeParamsImpl(const GeometricPath& path, const Vector& grid, Vectors& a, Vectors& b,
                         Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override {
    ++calls;
    Base::computeParamsImpl(path, grid, a, b, c, F, g, ubound, xbound);
    for (Bound& x : xbound) x[1] *= 0.25;
    for (Vector& rhs : g) rhs *= 0.5;
  }
};

template <class Base>
void checkLegacy(LegacyBuiltin<Base>& constraint, const GeometricPath& path, const Vector& grid,
                 const detail::PathDerivativeCache& cache) {
  const Parameters expected = parameters(constraint, path, grid, nullptr);
  const Parameters actual = parameters(constraint, path, grid, &cache);
  EXPECT_EQ(constraint.calls, 2);
  checkEqual(actual.a, expected.a);
  checkEqual(actual.b, expected.b);
  checkEqual(actual.c, expected.c);
  checkEqual(actual.F, expected.F);
  checkEqual(actual.g, expected.g);
  checkEqual(actual.u, expected.u);
  checkEqual(actual.x, expected.x);
}

PiecewisePolyPath line() {
  Matrix coefficients(2, 2);
  coefficients << 1, 2, 0, 0;
  return PiecewisePolyPath({coefficients}, {0, 1});
}

}  // namespace

TEST(ConstraintCache, RespectsMovingLimitsAndReversingToolAcceleration) {
  const auto path = std::make_shared<PiecewisePolyPath>(line());
  const auto limits = constraint::Limits(Vector::Ones(2)).scaled([](double s) { return 4 + s; });
  // Moving path-varying acceleration limits under TOPPRA3.
  {
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 4.0)),
        std::make_shared<constraint::JointAcceleration>(limits),
        std::make_shared<constraint::JointJerk>(Vector::Constant(2, 50.0))};
    const PlanResult res = plan(path, cs, strictPlanOptions());
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
  }
  // Reversing tool tangent q0 * (1 - q0) at s = 0.5 with exact smooth norm constraint.
  {
    auto tool = [](const Vector& q, const Vector& v, const Vector& a) -> Vector {
      return Vector::Constant(1, (1 - 2 * q[0]) * a[0] - 2 * v[0] * v[0]);
    };
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 5.0)),
        std::make_shared<constraint::ToolAccelerationNorm>(tool, 2.0),
        std::make_shared<constraint::JointJerk>(Vector::Constant(2, 50.0))};
    const PlanResult res = plan(path, cs, strictPlanOptions());
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
  }
}

namespace {
class InteriorZeroRowConstraint : public LinearConstraint {
 public:
  InteriorZeroRowConstraint()
      : LinearConstraint(/*k=*/1, /*m=*/2, /*constantF=*/false, /*uBound=*/false,
                         /*xBound=*/false) {}

 protected:
  void computeParamsImpl(const GeometricPath&, const Vector& gridpoints, Vectors& a, Vectors& b,
                         Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override {
    const Eigen::Index N = gridpoints.size();
    const auto n = static_cast<std::size_t>(N);
    a.assign(n, Vector::Zero(2));
    b.assign(n, Vector::Zero(2));
    c.assign(n, Vector::Zero(2));
    Matrix F0(1, 2);
    F0 << 1.0, 0.0;
    F.assign(n, F0);
    g.resize(n);
    for (Eigen::Index i = 0; i < N; ++i) {
      const value_type s = gridpoints[i];
      // Strictly inside interval [0.4, 0.5] so all 11 knot gridpoints (0.0, 0.1, ..., 1.0)
      // stay feasible and only the fast-path interior sample triggers sp.infeasible.
      g[static_cast<std::size_t>(i)] = Vector::Constant(1, (s > 0.41 && s < 0.49) ? -1.0 : 1.0);
    }
    ubound.clear();
    xbound.clear();
  }
};
}  // namespace

TEST(ConstraintCache, FastPathRejectsInfeasibleZeroCoefficientRows) {
  // Zero-coefficient rows with negative RHS must still mark the problem infeasible instead
  // of being silently dropped.
  // line() has 2 DOFs where joint 1 is constant (dq=ddq=dddq=0).
  const auto path = std::make_shared<PiecewisePolyPath>(line());
  PlanOptions opts = withIntervals(10);
  opts.enforcement.grid_refinements = 0;
  // Case 1: general linear constraint with zero a/b/c and g < 0 inside interval [0.4, 0.5].
  {
    auto bad = std::make_shared<InteriorZeroRowConstraint>();
    const PlanResult res =
        plan(path,
             {std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 4.0)), bad,
              std::make_shared<constraint::JointJerk>(Vector::Constant(2, 50.0))},
             opts);
    EXPECT_FALSE(res.ok());
  }
  // Case 2: stationary joint 1 with negative upper jerk bound jhi = -1.
  {
    Vector jlo(2), jhi(2);
    jlo << -50.0, -50.0;
    jhi << 50.0, -1.0;
    const PlanResult res =
        plan(path,
             {std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 4.0)),
              std::make_shared<constraint::JointJerk>(constraint::Limits(jlo, jhi))},
             opts);
    EXPECT_FALSE(res.ok());
  }
}

TEST(ConstraintCache, ReusesFixedRowsUntilTheGridChanges) {
  const auto path = std::make_shared<PiecewisePolyPath>(line());
  auto acceleration =
      std::make_shared<LegacyBuiltin<constraint::JointAcceleration>>(Vector::Constant(2, 8));
  algorithm::TOPPRA solver(path, {acceleration}, withIntervals(20));
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  const double duration = solver.makeParameterizer()->duration();
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  EXPECT_NEAR(solver.makeParameterizer()->duration(), duration, 1e-10);
  EXPECT_EQ(acceleration->calls, 1);

  Vector grid = Vector::LinSpaced(21, 0, 1);
  grid[3] += 0.025;
  PlanOptions moved;
  moved.gridpoints = grid;
  algorithm::TOPPRA other(path, {acceleration}, moved);
  ASSERT_EQ(other.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(acceleration->calls, 2);
}

static_assert(!std::is_copy_assignable_v<constraint::JointVelocity>);
static_assert(!std::is_move_assignable_v<constraint::JointVelocity>);
static_assert(std::is_const_v<LinearConstraintPtr::element_type>);

TEST(ConstraintCache, PreservesBuiltinSubclassOverrides) {
  const auto path = line();
  const Vector grid = Vector::LinSpaced(5, 0, 1), limit = Vector::Constant(2, 4);
  const detail::PathDerivativeCache cache(path, grid);
  auto velocity = [](const Vector&, const Vector& qd) -> Vector { return qd; };
  auto acceleration = [](const Vector&, const Vector&, const Vector& qdd) -> Vector { return qdd; };
  LegacyBuiltin<constraint::JointVelocity> jointVelocity(limit);
  LegacyBuiltin<constraint::JointAcceleration> jointAcceleration(limit);
  LegacyBuiltin<constraint::ToolVelocity> toolVelocity(velocity, limit);
  LegacyBuiltin<constraint::ToolAcceleration> toolAcceleration(acceleration, limit);
  checkLegacy(jointVelocity, path, grid, cache);
  checkLegacy(jointAcceleration, path, grid, cache);
  checkLegacy(toolVelocity, path, grid, cache);
  checkLegacy(toolAcceleration, path, grid, cache);

  // JointTorque seals computeParamsImpl as final so subclasses overriding only
  // computeInverseDynamics keep curve and caching fast paths automatically.
  struct CustomTorque : constraint::JointTorque {
    explicit CustomTorque(const Vector& lim) : JointTorque(lim) {}
    void computeInverseDynamics(const Vector&, const Vector&, const Vector& qdd,
                                Vector& tau) const override {
      tau = qdd;
    }
  } torque(limit);
  const Parameters expected = parameters(torque, path, grid, nullptr);
  const Parameters actual = parameters(torque, path, grid, &cache);
  checkEqual(actual.a, expected.a);
  checkEqual(actual.b, expected.b);
  checkEqual(actual.c, expected.c);
  checkEqual(actual.F, expected.F);
  checkEqual(actual.g, expected.g);
  checkEqual(actual.u, expected.u);
  checkEqual(actual.x, expected.x);
}

TEST(ConstraintCache, PreservesCustomLinearConstraints) {
  struct LegacyConstraint : LinearConstraint {
    LegacyConstraint() : LinearConstraint(0, 0, true, false, true) {}
    mutable const GeometricPath* receivedPath = nullptr;
    mutable int calls = 0;

    void computeParamsImpl(const GeometricPath& path, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds& xbound) const override {
      receivedPath = &path;
      ++calls;
      for (Bound& x : xbound) x = Bound(0.25, 1.25);
    }
  } constraint;
  const auto path = line();
  const Vector grid = Vector::LinSpaced(5, 0, 1);
  const detail::PathDerivativeCache cache(path, grid);
  const Parameters actual = parameters(constraint, path, grid, &cache);
  EXPECT_EQ(constraint.calls, 1);
  EXPECT_EQ(constraint.receivedPath, &path);
  EXPECT_EQ(actual.x.size(), 5);
  for (const Bound& x : actual.x) {
    EXPECT_EQ(x[0], 0.25);
    EXPECT_EQ(x[1], 1.25);
  }
}

TEST(ConstraintCache, SuppliesDerivativesToSubclassesAndChecksObjectIdentity) {
  struct CountingPath : GeometricPath {
    explicit CountingPath(PiecewisePolyPath source)
        : GeometricPath(source.dof()), source(std::move(source)) {}
    Vector evalSingle(value_type s, int order) const override {
      return source.evalSingle(s, order);
    }
    Vectors eval(const Vector& grid, int order) const override {
      ++calls;
      return source.eval(grid, order);
    }
    Bound pathInterval() const override { return source.pathInterval(); }
    PiecewisePolyPath source;
    mutable int calls = 0;
  };
  // Derived classes that do not override the parameter hook.
  struct Plain : constraint::JointAcceleration {
    using JointAcceleration::JointAcceleration;
  };
  const CountingPath path(line());
  const Vector grid = Vector::LinSpaced(5, 0, 1), limit = Vector::Constant(2, 4);
  const detail::PathDerivativeCache cache(path, grid);
  cache.eval(1);
  cache.eval(2);
  EXPECT_EQ(path.calls, 2);
  Plain plain(limit);
  LegacyBuiltin<constraint::JointAcceleration> legacy(limit);
  const Parameters cached = parameters(plain, path, grid, &cache);
  parameters(legacy, path, grid, &cache);
  EXPECT_EQ(path.calls, 2);
  // A cache of another gridpoint vector (even with equal values) is ignored.
  const Vector copy = grid;
  const Parameters fresh = parameters(plain, path, copy, &cache);
  EXPECT_EQ(path.calls, 4);
  checkEqual(fresh.a, cached.a);
  checkEqual(fresh.b, cached.b);
  // The cache only applies during the call that supplied it.
  parameters(plain, path, grid, nullptr);
  EXPECT_EQ(path.calls, 6);
}

TEST(ConstraintCache, JointTorqueCallsInverseDynamicsThreeTimesPerGridpoint) {
  // As in toppra: c = tau(q, 0, 0), a = tau(q, 0, q') - c and
  // b = tau(q, q', q'') - c, with no other call.
  int invDynCalls = 0;
  auto invDyn = [&invDynCalls](const Vector& q, const Vector&, const Vector& qdd) -> Vector {
    ++invDynCalls;
    return (qdd + 0.5 * q.array().sin().matrix()).eval();
  };
  const Vector grid = Vector::LinSpaced(11, 0, 1);
  const auto path = PiecewisePolyPath::cubicSpline(
      Vectors{(Vector(2) << 0, 0).finished(), (Vector(2) << 1, -0.5).finished(),
              (Vector(2) << 0.5, 1).finished()},
      Vector::LinSpaced(3, 0, 1), {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const Vector tlim = Vector::Constant(2, 5);
  auto torque = std::make_shared<constraint::JointTorque>(invDyn, tlim);
  const detail::PathDerivativeCache cache(*path, grid);
  detail::PathDerivativeCacheScope scope(&cache);
  Vectors a, b, c, g;
  Matrices F;
  Bounds ub, xb;
  detail::computeRawParams(*torque, *path, grid, a, b, c, F, g, ub, xb);
  EXPECT_EQ(invDynCalls, 3 * grid.size());
}
