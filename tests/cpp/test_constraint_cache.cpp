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
  LegacyBuiltin<constraint::JointTorque> torque(acceleration, limit);
  LegacyBuiltin<constraint::ToolVelocity> toolVelocity(velocity, limit);
  LegacyBuiltin<constraint::ToolAcceleration> toolAcceleration(acceleration, limit);
  checkLegacy(jointVelocity, path, grid, cache);
  checkLegacy(jointAcceleration, path, grid, cache);
  checkLegacy(torque, path, grid, cache);
  checkLegacy(toolVelocity, path, grid, cache);
  checkLegacy(toolAcceleration, path, grid, cache);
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
