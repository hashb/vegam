// Evaluation of the output trajectories: single-time evaluation matches the
// batch one, and does not allocate (it runs in real-time control loops).
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

#include <vegam/all.hpp>

#include "is_near.hpp"
#include "test_options.hpp"
#include "test_random.hpp"

#if defined(__SANITIZE_ADDRESS__)
#define VEGAM_TEST_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define VEGAM_TEST_HAS_ASAN 1
#else
#define VEGAM_TEST_HAS_ASAN 0
#endif
#else
#define VEGAM_TEST_HAS_ASAN 0
#endif

#if !VEGAM_TEST_HAS_ASAN
#include <stdlib.h>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<bool> g_countAllocs{false};
std::atomic<std::size_t> g_allocCount{0};

struct AllocationCounter {
  AllocationCounter() {
    g_allocCount.store(0, std::memory_order_seq_cst);
    g_countAllocs.store(true, std::memory_order_seq_cst);
  }
  ~AllocationCounter() { g_countAllocs.store(false, std::memory_order_seq_cst); }
  std::size_t count() const { return g_allocCount.load(std::memory_order_seq_cst); }
};
}  // namespace

void* operator new(std::size_t size) {
  if (g_countAllocs.load(std::memory_order_relaxed))
    g_allocCount.fetch_add(1, std::memory_order_relaxed);
  void* p = std::malloc(size == 0 ? 1 : size);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

#if defined(__cpp_aligned_new)
namespace {
// The CRT of Windows has no posix_memalign, and its aligned blocks must be
// released with _aligned_free.
void* alignedAlloc(std::size_t size, std::size_t align) {
#if defined(_WIN32)
  return _aligned_malloc(size, align);
#else
  void* p = nullptr;
  return posix_memalign(&p, align, size) == 0 ? p : nullptr;
#endif
}
void alignedFree(void* p) noexcept {
#if defined(_WIN32)
  _aligned_free(p);
#else
  std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t size, std::align_val_t align) {
  if (g_countAllocs.load(std::memory_order_relaxed))
    g_allocCount.fetch_add(1, std::memory_order_relaxed);
  const std::size_t a = std::max(static_cast<std::size_t>(align), sizeof(void*));
  void* p = alignedAlloc(size == 0 ? 1 : size, a);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void* p, std::align_val_t) noexcept { alignedFree(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { alignedFree(p); }
#endif
#endif

using namespace vegam;

namespace {

struct TestProblem {
  GeometricPathPtr path;
  Vector vlim, alim, jlim;
  ParameterizerPtr traj;
};

TestProblem makeQuinticProblem(int dof = 6, unsigned seed = 7) {
  const Vectors wp = vegam_test::randomWaypoints(6, dof, seed);
  TestProblem p;
  p.path = PiecewisePolyPath::cubicSpline(wp, Vector::LinSpaced(6, 0, 1),
                                          {BoundaryCond::Clamped, BoundaryCond::Clamped});
  p.vlim = Vector::Constant(dof, 1.5);
  p.alim = Vector::Constant(dof, 4.0);
  p.jlim = Vector::Constant(dof, 25.0);
  LinearConstraintPtrs cs{std::make_shared<constraint::JointVelocity>(p.vlim),
                          std::make_shared<constraint::JointAcceleration>(p.alim),
                          std::make_shared<constraint::JointJerk>(p.jlim)};
  algorithm::TOPPRA3 algo(p.path, cs, withIntervals(80));
  const ReturnCode rc = algo.computePathParameterization();
  EXPECT_EQ(rc, ReturnCode::OK);
  EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
  p.traj = algo.makeParameterizer();
  return p;
}

}  // namespace

TEST(ParameterizerEval, SingleDerivativesMatchBatch) {
  const TestProblem p = makeQuinticProblem(4, 3);
  const Vector grid = Vector::LinSpaced(21, 0, 1);
  Vector v = Vector::Zero(21);
  for (Eigen::Index i = 1; i < 20; ++i) v[i] = 0.4 + 0.3 * std::sin(0.3 * i);

  std::vector<ParameterizerPtr> trajs{
      p.traj,
      std::make_shared<parameterizer::ConstAccel>(p.path, grid, v),
  };
  for (const ParameterizerPtr& t : trajs) {
    const Vector ts = Vector::LinSpaced(37, 0, t->duration());
    Vectors bq, bqd, bqdd, bqddd;
    t->evalDerivatives(ts, bq, bqd, bqdd, bqddd);
    Vector q(t->configSize()), qd(t->dof()), qdd(t->dof()), qddd(t->dof());
    for (Eigen::Index i = 0; i < ts.size(); ++i) {
      t->evalDerivativesSingle(ts[i], q, qd, qdd, qddd);
      EXPECT_LT((q - bq[i]).cwiseAbs().maxCoeff(), 1e-13);
      EXPECT_LT((qd - bqd[i]).cwiseAbs().maxCoeff(), 1e-13);
      EXPECT_LT((qdd - bqdd[i]).cwiseAbs().maxCoeff(), 1e-13);
      EXPECT_LT((qddd - bqddd[i]).cwiseAbs().maxCoeff(), 1e-12);
    }
  }
}

namespace {
// Same polynomial as a PiecewisePolyPath, but a different dynamic type, so the trajectory
// evaluates it through the generic GeometricPath interface instead of the fast path.
struct GenericPolyPath : PiecewisePolyPath {
  explicit GenericPolyPath(const PiecewisePolyPath& p) : PiecewisePolyPath(p) {}
};
}  // namespace

TEST(ParameterizerEval, AllEntryPointsAgree) {
  const TestProblem p = makeQuinticProblem(3, 5);
  const auto& poly = static_cast<const PiecewisePolyPath&>(*p.path);
  const GeometricPathPtr generic = std::make_shared<GenericPolyPath>(poly);
  const Vector grid = Vector::LinSpaced(21, 0, 1);
  Vector v = Vector::Zero(21);
  for (Eigen::Index i = 1; i < 20; ++i) v[i] = 0.4 + 0.3 * std::sin(0.3 * i);

  std::vector<ParameterizerPtr> trajs{p.traj};
  for (const GeometricPathPtr& path : {p.path, generic}) {
    trajs.push_back(std::make_shared<parameterizer::ConstAccel>(path, grid, v));
    trajs.push_back(std::make_shared<parameterizer::QuinticSpline>(path, grid, v));
    trajs.push_back(std::make_shared<parameterizer::Stationary>(path, 0.5));
  }
  for (const ParameterizerPtr& t : trajs) {
    const Eigen::Index n = 23, dof = t->dof();
    Vector ts = Vector::LinSpaced(n, -0.05, t->duration() + 0.05);
    ts[1] = 0;
    ts[n - 2] = t->duration();
    Matrix mq(dof, n), mqd(dof, n), mqdd(dof, n), mqddd(dof, n);
    Vector positions;
    t->evalDerivatives(ts, mq, mqd, mqdd, mqddd, &positions);
    const Matrix* reference[] = {&mq, &mqd, &mqdd, &mqddd};

    Vector s, sd, sdd, sddd;
    t->evalPathPosition(ts, s, sd, sdd, sddd);
    EXPECT_TRUE(isNear(positions, s));

    Vectors vq, vqd, vqdd, vqddd;
    t->evalDerivatives(ts, vq, vqd, vqdd, vqddd);
    const Vectors* vectors[] = {&vq, &vqd, &vqdd, &vqddd};
    Vector q(dof), qd(dof), qdd(dof), qddd(dof), single(dof);
    Matrix columns(dof, n);
    Eigen::Index hint = 0;
    for (int o = 0; o < 4; ++o) {
      const Matrix& expected = *reference[o];
      t->evalColumns(ts, o, columns);
      EXPECT_TRUE(columns.isApprox(expected, 1e-12)) << "order " << o;
      const Vectors viaEval = t->eval(ts, o);
      for (Eigen::Index i = 0; i < n; ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        const double tol = 1e-12 * (1 + expected.col(i).cwiseAbs().maxCoeff());
        EXPECT_LT((viaEval[k] - expected.col(i)).cwiseAbs().maxCoeff(), tol) << "order " << o;
        EXPECT_LT(((*vectors[o])[k] - expected.col(i)).cwiseAbs().maxCoeff(), tol) << "order " << o;
        EXPECT_LT((t->evalSingle(ts[i], o) - expected.col(i)).cwiseAbs().maxCoeff(), tol)
            << "order " << o << " t " << ts[i];
        t->evalInto(ts[i], o, single);
        EXPECT_LT((single - expected.col(i)).cwiseAbs().maxCoeff(), tol)
            << "evalInto order " << o << " t " << ts[i];
        ASSERT_TRUE(t->tryEvalInto(ts[i], o, single, &hint));
        EXPECT_LT((single - expected.col(i)).cwiseAbs().maxCoeff(), tol)
            << "tryEvalInto order " << o << " t " << ts[i];
      }
    }
    hint = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
      t->evalDerivativesSingle(ts[i], q, qd, qdd, qddd);
      const Vector* singleDerivs[] = {&q, &qd, &qdd, &qddd};
      for (int o = 0; o < 4; ++o) {
        const double tol = 1e-12 * (1 + reference[o]->col(i).cwiseAbs().maxCoeff());
        EXPECT_LT((*singleDerivs[o] - reference[o]->col(i)).cwiseAbs().maxCoeff(), tol)
            << "order " << o;
      }
      ASSERT_TRUE(t->tryEvalDerivativesSingle(ts[i], q, qd, qdd, qddd, &hint));
      for (int o = 0; o < 4; ++o) {
        const double tol = 1e-12 * (1 + reference[o]->col(i).cwiseAbs().maxCoeff());
        EXPECT_LT((*singleDerivs[o] - reference[o]->col(i)).cwiseAbs().maxCoeff(), tol)
            << "tryEvalDerivativesSingle order " << o;
      }
    }

    if (t->duration() > 0) {
      const double dt = t->duration() / 9.5;
      Vector cycle;
      Vectors cq, cqd, cqdd, cqddd;
      t->sampleAtCycle(dt, cycle, cq, cqd, cqdd, cqddd);
      EXPECT_EQ(cycle, t->cycleTimes(dt));
      Matrix cycleColumns(dof, cycle.size());
      t->evalColumns(cycle, 3, cycleColumns);
      for (Eigen::Index i = 0; i < cycle.size(); ++i)
        EXPECT_TRUE(cqddd[static_cast<std::size_t>(i)].isApprox(cycleColumns.col(i), 1e-12));
    }
  }
}

TEST(ParameterizerEval, EndpointTolerancePreservesMovingEndDerivatives) {
  const auto path = PiecewisePolyPath::cubicSpline({Vector::Zero(2), Vector::Constant(2, 1.0)},
                                                   (Vector(2) << 0.0, 1.0).finished(),
                                                   {BoundaryCond::Natural, BoundaryCond::Natural});
  const LinearConstraintPtrs lims2{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0))};
  const LinearConstraintPtrs lims3{
      lims2[0], lims2[1], std::make_shared<constraint::JointJerk>(Vector::Constant(2, 40.0))};
  const PathState start{std::nullopt, 0.5, 0.0}, end{std::nullopt, 0.5, 0.0};
  const PlanResult caRes =
      plan(path, lims2, start, end, PlanOptions{}.withOutput(OutputType::ConstAccel));
  const PlanResult qsRes =
      plan(path, lims3, start, end, PlanOptions{}.withOutput(OutputType::QuinticSpline));
  const PlanResult csRes = planWaypoints({Vector::Zero(2), Vector::Constant(2, 1.0)}, lims3,
                                         JointState{{}, Vector::Constant(2, 0.5), {}},
                                         JointState{{}, Vector::Constant(2, 0.5), {}});
  ASSERT_TRUE(caRes.ok() && qsRes.ok() && csRes.ok());

  for (const ParameterizerPtr& traj : {caRes.trajectory, qsRes.trajectory, csRes.trajectory}) {
    const value_type T = traj->duration();
    const value_type eps = 0.5e-9 * std::max(T, value_type(1));
    const Vector tNear = (Vector(2) << -eps, T + eps).finished();
    const Vector tFar = (Vector(2) << -0.05, T + 0.05).finished();
    Matrix q(2, 2), qd(2, 2), qdd(2, 2), qddd(2, 2);
    traj->evalDerivatives(tNear, q, qd, qdd, qddd);
    EXPECT_TRUE(qd.col(0).isApprox(traj->evalSingle(0.0, 1), 1e-12));
    EXPECT_TRUE(qd.col(1).isApprox(traj->evalSingle(T, 1), 1e-12));
    EXPECT_GT(qd.col(0).norm(), 0.1);
    EXPECT_GT(qd.col(1).norm(), 0.1);
    EXPECT_TRUE(traj->evalSingle(-eps, 1).isApprox(traj->evalSingle(0.0, 1), 1e-12));
    EXPECT_TRUE(traj->evalSingle(T + eps, 1).isApprox(traj->evalSingle(T, 1), 1e-12));
    // Strictly outside tolerance still holds endpoints with zero derivatives.
    traj->evalDerivatives(tFar, q, qd, qdd, qddd);
    EXPECT_DOUBLE_EQ(qd.cwiseAbs().maxCoeff(), 0.0);
    EXPECT_DOUBLE_EQ(qdd.cwiseAbs().maxCoeff(), 0.0);
    EXPECT_DOUBLE_EQ(qddd.cwiseAbs().maxCoeff(), 0.0);
  }
}

TEST(ParameterizerEval, SingleDerivativesAvoidHeapAllocations) {
#if !VEGAM_TEST_HAS_ASAN
  // Positive control: verify that the allocation hook intercepts heap allocations.
  {
    AllocationCounter sanity;
    Vector* volatile probe = new Vector(16);
    const std::size_t sanity_allocs = sanity.count();
    delete probe;
    EXPECT_GE(sanity_allocs, 1);
  }
#endif
  const TestProblem p = makeQuinticProblem(6, 31);
  const Vector grid = Vector::LinSpaced(31, 0, 1);
  Vector v = Vector::Zero(31);
  for (Eigen::Index i = 1; i < 30; ++i) v[i] = 0.7;

  std::vector<ParameterizerPtr> trajs{
      p.traj,
      std::make_shared<parameterizer::ConstAccel>(p.path, grid, v),
  };

  // Also test smoothed custom non-polynomial paths (CorrectedPath), including
  // dof > 16, whose single-point evalInto must perform zero heap allocations
  // (Eigen aligned_malloc is additionally enforced by vegam_rt_eval_tests).
  struct SmoothSinPath : GeometricPath {
    explicit SmoothSinPath(int d) : GeometricPath(d) {}
    void evalInto(value_type s, int order, Eigen::Ref<Vector> out) const override {
      for (Eigen::Index j = 0; j < m_dof; ++j) {
        const value_type f = 1.0 + 0.1 * static_cast<value_type>(j);
        const value_type a = f * s;
        if (order == 0)
          out[j] = std::sin(a);
        else if (order == 1)
          out[j] = f * std::cos(a);
        else if (order == 2)
          out[j] = -f * f * std::sin(a);
        else
          out[j] = -f * f * f * std::cos(a);
      }
    }
    Vector evalSingle(value_type s, int order) const override {
      Vector out(m_dof);
      evalInto(s, order, out);
      return out;
    }
    Bound pathInterval() const override { return Bound(0, 1); }
  };
  const GeometricPathPtr corrected =
      smoothPath(std::make_shared<SmoothSinPath>(3), Vector::Constant(3, 0.05), grid);
  trajs.push_back(std::make_shared<parameterizer::QuinticSpline>(corrected, grid, v, true));
  const GeometricPathPtr correctedHighDof =
      smoothPath(std::make_shared<SmoothSinPath>(24), Vector::Constant(24, 0.05), grid);
  trajs.push_back(std::make_shared<parameterizer::QuinticSpline>(correctedHighDof, grid, v, true));

  for (const ParameterizerPtr& traj : trajs) {
    Vector q(traj->configSize()), qd(traj->dof()), qdd(traj->dof()), qddd(traj->dof());
    const double T = traj->duration();
    auto evaluate = [&] {
      for (int k = 0; k <= 2000; ++k) traj->evalDerivativesSingle(T * k / 2000.0, q, qd, qdd, qddd);
    };
#if VEGAM_TEST_HAS_ASAN
    // ASan owns the allocation hooks. Keep exercising the numerical path.
    evaluate();
#else
    {
      AllocationCounter counter;
      evaluate();
      EXPECT_EQ(counter.count(), 0u);
    }
#endif
    EXPECT_TRUE(q.allFinite() && qd.allFinite() && qdd.allFinite() && qddd.allFinite());
  }
}

TEST(ParameterizerEval, TimeAtPathPositionInvertsTrajectory) {
  using namespace vegam;
  const int dof = 3;
  const Vectors w = vegam_test::randomWaypoints(7, dof, 17);
  auto path = PiecewisePolyPath::blendedWaypoints(w, 0.01);
  const Vector& at = path->waypointPositions();
  const LinearConstraintPtrs second = {
      std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 8))};
  LinearConstraintPtrs third = second;
  third.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 80)));
  const double length = path->pathInterval()[1];

  std::vector<ParameterizerPtr> outputs;
  {
    algorithm::TOPPRA3 algo(path, third);  // QuinticSpline
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    outputs.push_back(algo.makeParameterizer());
    PlanOptions stretched;  // to a target duration
    stretched.duration = 1.5 * outputs.back()->duration();
    algorithm::TOPPRA3 slow(path, third, stretched);
    EXPECT_EQ(slow.computePathParameterization(), ReturnCode::OK);
    outputs.push_back(slow.makeParameterizer());
    algorithm::TOPPRA toppra(path, second);  // ConstAccel
    EXPECT_EQ(toppra.computePathParameterization(), ReturnCode::OK);
    outputs.push_back(toppra.makeParameterizer());
  }
  for (const ParameterizerPtr& traj : outputs) {
    // s(t(s)) = s, and t(s) never decreases.
    double previous = 0;
    for (int i = 0; i <= 3000; ++i) {
      const double s = length * i / 3000;
      const double t = traj->timeAtPathPosition(s);
      EXPECT_GE(t, previous);
      EXPECT_TRUE(t >= 0 && t <= traj->duration());
      value_type sAt, sd, sdd, sddd;
      traj->evalPathPositionSingle(t, sAt, sd, sdd, sddd);
      EXPECT_LE(std::abs(sAt - s), 1e-9 * length);
      previous = t;
    }
    // The ends and the gridpoints: their times.
    EXPECT_EQ(traj->timeAtPathPosition(0), 0);
    EXPECT_NEAR(traj->timeAtPathPosition(length), traj->duration(), 1e-12 * traj->duration());
    const Vector& g = traj->gridpoints();
    const Vector times = traj->timesAtPathPositions(g);
    EXPECT_LE((times - traj->times()).cwiseAbs().maxCoeff(), 1e-12 * traj->duration());
    // The waypoints: where the trajectory is closest to them.
    const Vector waypointTimes = traj->timesAtPathPositions(at);
    for (std::size_t i = 0; i < w.size(); ++i)
      EXPECT_LT((traj->evalSingle(waypointTimes[i]) - path->evalSingle(at[i])).norm(), 1e-9);
    // Clamped within 1e-9 of the length, an error beyond, and for NaN.
    EXPECT_EQ(traj->timeAtPathPosition(length * (1 + 1e-10)), traj->timeAtPathPosition(length));
    EXPECT_ANY_THROW(traj->timeAtPathPosition(length * (1 + 1e-6)));
    EXPECT_ANY_THROW(traj->timeAtPathPosition(-1e-6 * length));
    EXPECT_ANY_THROW(traj->timeAtPathPosition(std::numeric_limits<double>::quiet_NaN()));
  }
  // A path that does not move: every point is the start, reached at once.
  {
    const parameterizer::Stationary hold(path, 2.0);
    EXPECT_EQ(hold.timeAtPathPosition(0.3 * length), 0);
    EXPECT_ANY_THROW(hold.timeAtPathPosition(2 * length));
  }
}
