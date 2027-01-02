// Real-time evaluation safety tests compiled with EIGEN_RUNTIME_NO_MALLOC across
// all trajectory and path evaluation translation units. Verifies zero operator new
// AND zero Eigen aligned_malloc allocations, noexcept error paths, interval hints,
// and arbitrary-DOF CorrectedPath evaluation.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/geometric_path/smoothing.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/cubic_spline.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>
#include <vegam/parameterizer/stationary.hpp>

#if defined(__SANITIZE_ADDRESS__)
#define VEGAM_RT_TEST_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define VEGAM_RT_TEST_HAS_ASAN 1
#else
#define VEGAM_RT_TEST_HAS_ASAN 0
#endif
#else
#define VEGAM_RT_TEST_HAS_ASAN 0
#endif

#if !VEGAM_RT_TEST_HAS_ASAN
#include <stdlib.h>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<bool> g_countNew{false};
std::atomic<std::size_t> g_newCount{0};
}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#define VEGAM_RT_TEST_NOINLINE __attribute__((noinline))
#else
#define VEGAM_RT_TEST_NOINLINE
#endif

VEGAM_RT_TEST_NOINLINE void* operator new(std::size_t size) {
  if (g_countNew.load(std::memory_order_relaxed))
    g_newCount.fetch_add(1, std::memory_order_relaxed);
  void* p = std::malloc(size == 0 ? 1 : size);
  if (!p) throw std::bad_alloc();
  return p;
}

VEGAM_RT_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
VEGAM_RT_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

#if defined(__cpp_aligned_new)
namespace {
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

VEGAM_RT_TEST_NOINLINE void* operator new(std::size_t size, std::align_val_t align) {
  if (g_countNew.load(std::memory_order_relaxed))
    g_newCount.fetch_add(1, std::memory_order_relaxed);
  const std::size_t a = std::max(static_cast<std::size_t>(align), sizeof(void*));
  void* p = alignedAlloc(size == 0 ? 1 : size, a);
  if (!p) throw std::bad_alloc();
  return p;
}

VEGAM_RT_TEST_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { alignedFree(p); }
VEGAM_RT_TEST_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  alignedFree(p);
}
#endif
#endif

using namespace vegam;

namespace {

// Guards a scope against BOTH Eigen aligned_malloc and C++ operator new.
class NoAllocScope {
 public:
  NoAllocScope() {
    m_eigenBefore = vegam_rt_test::eigenAssertFailures().load(std::memory_order_seq_cst);
    Eigen::internal::set_is_malloc_allowed(false);
#if !VEGAM_RT_TEST_HAS_ASAN
    g_newCount.store(0, std::memory_order_seq_cst);
    g_countNew.store(true, std::memory_order_seq_cst);
#endif
  }

  ~NoAllocScope() {
#if !VEGAM_RT_TEST_HAS_ASAN
    g_countNew.store(false, std::memory_order_seq_cst);
#endif
    Eigen::internal::set_is_malloc_allowed(true);
  }

  std::size_t eigenAllocs() const {
    return vegam_rt_test::eigenAssertFailures().load(std::memory_order_seq_cst) - m_eigenBefore;
  }

  std::size_t newAllocs() const {
#if !VEGAM_RT_TEST_HAS_ASAN
    return g_newCount.load(std::memory_order_seq_cst);
#else
    return 0;
#endif
  }

 private:
  std::size_t m_eigenBefore = 0;
};

struct SmoothSinPath : GeometricPath {
  explicit SmoothSinPath(int dof) : GeometricPath(dof) {}

  void evalInto(value_type s, int order, Eigen::Ref<Vector> out) const override {
    if (order < 0) throw std::invalid_argument("order must be non-negative.");
    if (!std::isfinite(s)) throw std::invalid_argument("s must be finite.");
    if (out.size() != m_dof) throw std::invalid_argument("size mismatch");
    for (Eigen::Index j = 0; j < m_dof; ++j) {
      const value_type f = 1.0 + 0.1 * static_cast<value_type>(j);
      const value_type a = f * s;
      if (order == 0)
        out[j] = std::sin(a);
      else if (order == 1)
        out[j] = f * std::cos(a);
      else if (order == 2)
        out[j] = -f * f * std::sin(a);
      else if (order == 3)
        out[j] = -f * f * f * std::cos(a);
      else
        out[j] = 0;
    }
  }

  Vector evalSingle(value_type s, int order) const override {
    Vector out(m_dof);
    evalInto(s, order, out);
    return out;
  }

  Bound pathInterval() const override { return Bound(0, 1); }
};

struct ThrowingPath : GeometricPath {
  ThrowingPath() : GeometricPath(3) {}
  Vector evalSingle(value_type, int) const override {
    throw std::runtime_error("custom path failure");
  }
  void evalInto(value_type, int, Eigen::Ref<Vector>) const override {
    throw std::runtime_error("custom path failure");
  }
  Bound pathInterval() const override { return Bound(0, 1); }
};

struct ThrowingParameterizer : Parameterizer {
  ThrowingParameterizer(GeometricPathPtr path, const Vector& g, const Vector& v)
      : Parameterizer(std::move(path), g, v) {
    m_ts = Vector::LinSpaced(g.size(), 0, 1);
  }
  void evalPathPositionImpl(const Vector&, Vector&, Vector&, Vector&, Vector&) const override {
    throw std::runtime_error("custom parameterizer failure");
  }
  void evalPathPositionSingleImpl(value_type, value_type&, value_type&, value_type&,
                                  value_type&) const override {
    throw std::runtime_error("custom parameterizer failure");
  }
};

PiecewisePolyPathPtr makeCubicSpline(int dof) {
  Vectors wp(6, Vector(dof));
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < dof; ++j) wp[static_cast<std::size_t>(i)][j] = std::sin(0.5 * i + 0.3 * j);
  return PiecewisePolyPath::cubicSpline(wp, Vector::LinSpaced(6, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

PiecewisePolyPathPtr makeBlendedPath(int dof) {
  Vectors wp(5, Vector(dof));
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < dof; ++j)
      wp[static_cast<std::size_t>(i)][j] = std::cos(0.7 * i + 0.2 * j) + 0.4 * i;
  return PiecewisePolyPath::blendedWaypoints(wp, 0.05);
}

Vector makeVelocityProfile(Eigen::Index n) {
  Vector v = Vector::Zero(n);
  for (Eigen::Index i = 1; i + 1 < n; ++i) v[i] = 0.6 + 0.2 * std::sin(0.2 * i);
  return v;
}

}  // namespace

TEST(RealtimeEval, PositiveControlsCatchBothEigenAndNew) {
  // Stack Eigen Vector allocates via Eigen::internal::aligned_malloc (std::malloc),
  // NOT operator new. Verify EIGEN_RUNTIME_NO_MALLOC catches it!
  {
    NoAllocScope scope;
    Vector eigenOnly(32);
    eigenOnly.setZero();
    const value_type* volatile sink = eigenOnly.data();
    (void)sink;
    EXPECT_GE(scope.eigenAllocs(), 1u);
  }
#if !VEGAM_RT_TEST_HAS_ASAN
  // Plain heap allocation via operator new (volatile prevents C++14 allocation elision).
  {
    NoAllocScope scope;
    int* volatile p = new int(42);
    const std::size_t news = scope.newAllocs();
    delete p;
    EXPECT_GE(news, 1u);
  }
#endif
}

TEST(RealtimeEval, ZeroAllocationsAcrossPathsParameterizersAndHighDof) {
  const Vector grid = Vector::LinSpaced(41, 0, 1);
  const Vector v = makeVelocityProfile(grid.size());

  const PiecewisePolyPathPtr cubic6 = makeCubicSpline(6);
  const PiecewisePolyPathPtr blend6 = makeBlendedPath(6);
  const PiecewisePolyPathPtr cubic72 = makeCubicSpline(72);
  const GeometricPathPtr smooth3 =
      smoothPath(std::make_shared<SmoothSinPath>(3), Vector::Constant(3, 0.05), grid);
  const GeometricPathPtr smooth48 =
      smoothPath(std::make_shared<SmoothSinPath>(48), Vector::Constant(48, 0.05), grid);

  const Vector blendGrid =
      Vector::LinSpaced(41, blend6->pathInterval()[0], blend6->pathInterval()[1]);
  std::vector<ParameterizerPtr> trajs{
      std::make_shared<parameterizer::QuinticSpline>(cubic6, grid, v, true),
      std::make_shared<parameterizer::CubicSpline>(cubic6),
      std::make_shared<parameterizer::CubicSpline>(cubic6, 2.0),
      std::make_shared<parameterizer::ConstAccel>(cubic6, grid, v),
      std::make_shared<parameterizer::Stationary>(cubic6, 1.0),
      std::make_shared<parameterizer::QuinticSpline>(blend6, blendGrid, v, true),
      std::make_shared<parameterizer::QuinticSpline>(cubic72, grid, v, true),
      std::make_shared<parameterizer::QuinticSpline>(smooth3, grid, v, true),
      std::make_shared<parameterizer::QuinticSpline>(smooth48, grid, v, true),
      std::make_shared<parameterizer::ConstAccel>(smooth48, grid, v),
  };

  for (const ParameterizerPtr& traj : trajs) {
    const int dof = traj->dof();
    Vector q(traj->configSize()), qd(dof), qdd(dof), qddd(dof);
    Vector singleOut(dof), qOut(traj->configSize());
    const value_type T = traj->duration();
    const Bound I = traj->geometricPath()->pathInterval();
    Eigen::Index hint = 0;
    const bool isPoly =
        dynamic_cast<const PiecewisePolyPath*>(traj->geometricPath().get()) != nullptr;

    NoAllocScope scope;
    for (int k = 0; k <= 500; ++k) {
      const value_type t = -0.05 + (T + 0.1) * k / 500.0;
      traj->evalDerivativesSingle(t, q, qd, qdd, qddd);
      EXPECT_TRUE(traj->tryEvalDerivativesSingle(t, q, qd, qdd, qddd));
      EXPECT_TRUE(traj->tryEvalDerivativesSingle(t, q, qd, qdd, qddd, &hint));

      value_type s = 0, sd = 0, sdd = 0, sddd = 0;
      traj->evalPathPositionSingle(t, s, sd, sdd, sddd);
      traj->geometricPath()->evalInto(s, 0, qOut);
      traj->geometricPath()->evalInto(s, 1, singleOut);
      traj->geometricPath()->evalInto(s, 2, singleOut);
      traj->geometricPath()->evalInto(s, 3, singleOut);

      // evalInto / tryEvalInto: zero-alloc for PiecewisePolyPath (any DOF),
      // and for custom paths on orders 0-3 (dof <= 64).
      const int maxSingleOrder = (isPoly || dof <= 64) ? 3 : 1;
      for (int order = 0; order <= maxSingleOrder; ++order) {
        Eigen::Ref<Vector> buf =
            order == 0 ? Eigen::Ref<Vector>(qOut) : Eigen::Ref<Vector>(singleOut);
        traj->evalInto(t, order, buf);
        EXPECT_TRUE(traj->tryEvalInto(t, order, buf));
        EXPECT_TRUE(traj->tryEvalInto(t, order, buf, &hint));
      }
    }
    // In-range timeAtPathPosition is also allocation-free for built-in parameterizers.
    for (int k = 0; k <= 50; ++k) {
      const value_type s = I[0] + (I[1] - I[0]) * k / 50.0;
      const value_type tAt = traj->timeAtPathPosition(s);
      EXPECT_TRUE(std::isfinite(tAt));
    }
    EXPECT_EQ(scope.eigenAllocs(), 0u) << "dof=" << dof << " isPoly=" << isPoly;
    EXPECT_EQ(scope.newAllocs(), 0u) << "dof=" << dof << " isPoly=" << isPoly;
    EXPECT_TRUE(q.allFinite() && qd.allFinite() && qdd.allFinite() && qddd.allFinite());
  }
}

TEST(RealtimeEval, TryEvalErrorPathsNeverThrowOrAllocate) {
  const Vector grid = Vector::LinSpaced(21, 0, 1);
  const Vector v = makeVelocityProfile(grid.size());
  const PiecewisePolyPathPtr path = makeCubicSpline(6);
  const parameterizer::QuinticSpline traj(path, grid, v, true);

  Vector q = Vector::Constant(6, 1.25);
  Vector qd = Vector::Constant(6, 2.25);
  Vector qdd = Vector::Constant(6, 3.25);
  Vector qddd = Vector::Constant(6, 4.25);
  Vector wrong(5);
  const Vector qOrig = q, qdOrig = qd, qddOrig = qdd, qdddOrig = qddd;

  const value_type nan = std::numeric_limits<value_type>::quiet_NaN();
  const value_type inf = std::numeric_limits<value_type>::infinity();
  Eigen::Index hint = 0;

  NoAllocScope scope;
  for (value_type badT : {nan, inf, -inf}) {
    EXPECT_FALSE(traj.tryEvalDerivativesSingle(badT, q, qd, qdd, qddd, &hint));
    EXPECT_FALSE(traj.tryEvalInto(badT, 0, q, &hint));
  }
  EXPECT_FALSE(traj.tryEvalDerivativesSingle(0.1, wrong, qd, qdd, qddd));
  EXPECT_FALSE(traj.tryEvalDerivativesSingle(0.1, q, wrong, qdd, qddd));
  EXPECT_FALSE(traj.tryEvalDerivativesSingle(0.1, q, qd, wrong, qddd));
  EXPECT_FALSE(traj.tryEvalDerivativesSingle(0.1, q, qd, qdd, wrong));
  EXPECT_FALSE(traj.tryEvalInto(0.1, -1, q));
  EXPECT_FALSE(traj.tryEvalInto(0.1, 4, q));
  EXPECT_FALSE(traj.tryEvalInto(0.1, 0, wrong));

  EXPECT_EQ(scope.eigenAllocs(), 0u);
  EXPECT_EQ(scope.newAllocs(), 0u);
  // Outputs must remain untouched on every failed call.
  EXPECT_EQ(q, qOrig);
  EXPECT_EQ(qd, qdOrig);
  EXPECT_EQ(qdd, qddOrig);
  EXPECT_EQ(qddd, qdddOrig);
}

TEST(RealtimeEval, TryEvalMatchesReferenceAndHandlesStaleHints) {
  const Vector grid = Vector::LinSpaced(31, 0, 1);
  const Vector v = makeVelocityProfile(grid.size());
  const PiecewisePolyPathPtr path = makeCubicSpline(6);
  const GeometricPathPtr smooth48 =
      smoothPath(std::make_shared<SmoothSinPath>(48), Vector::Constant(48, 0.05), grid);

  std::vector<ParameterizerPtr> trajs{
      std::make_shared<parameterizer::QuinticSpline>(path, grid, v, true),
      std::make_shared<parameterizer::CubicSpline>(path),
      std::make_shared<parameterizer::ConstAccel>(path, grid, v),
      std::make_shared<parameterizer::Stationary>(path, 0.5),
      std::make_shared<parameterizer::QuinticSpline>(smooth48, grid, v, true),
  };

  for (const ParameterizerPtr& traj : trajs) {
    const int dof = traj->dof();
    Vector qRef(dof), qdRef(dof), qddRef(dof), qdddRef(dof);
    Vector q(dof), qd(dof), qdd(dof), qddd(dof), single(dof);
    const value_type T = traj->duration();

    // Forward sweep with an initially invalid negative hint, then reverse sweep with oversized hint.
    Eigen::Index hint = -99;
    for (int k = 0; k <= 100; ++k) {
      const value_type t = -0.02 + (T + 0.04) * k / 100.0;
      traj->evalDerivativesSingle(t, qRef, qdRef, qddRef, qdddRef);
      ASSERT_TRUE(traj->tryEvalDerivativesSingle(t, q, qd, qdd, qddd, &hint));
      EXPECT_GE(hint, 0);
      EXPECT_LT(hint, traj->times().size() - 1);
      EXPECT_EQ(q, qRef);
      EXPECT_EQ(qd, qdRef);
      EXPECT_EQ(qdd, qddRef);
      EXPECT_EQ(qddd, qdddRef);

      const Vector* refs[4] = {&qRef, &qdRef, &qddRef, &qdddRef};
      for (int order = 0; order < 4; ++order) {
        ASSERT_TRUE(traj->tryEvalInto(t, order, single, &hint));
        EXPECT_LT((single - *refs[order]).cwiseAbs().maxCoeff(), 1e-13);
      }
    }

    hint = 999999;
    for (int k = 100; k >= 0; --k) {
      const value_type t = T * k / 100.0;
      traj->evalDerivativesSingle(t, qRef, qdRef, qddRef, qdddRef);
      ASSERT_TRUE(traj->tryEvalDerivativesSingle(t, q, qd, qdd, qddd, &hint));
      EXPECT_EQ(q, qRef);
      EXPECT_EQ(qd, qdRef);
      EXPECT_EQ(qdd, qddRef);
      EXPECT_EQ(qddd, qdddRef);
    }
  }
}

TEST(RealtimeEval, TryEvalCatchesCustomSubclassExceptions) {
  const Vector grid = Vector::LinSpaced(5, 0, 1);
  const Vector v = makeVelocityProfile(grid.size());
  const auto throwingPath = std::make_shared<ThrowingPath>();
  const parameterizer::ConstAccel withBadPath(throwingPath, grid, v);
  const ThrowingParameterizer badParam(makeCubicSpline(3), grid, v);

  Vector q = Vector::Constant(3, 1.25);
  Vector qd = Vector::Constant(3, 2.25);
  Vector qdd = Vector::Constant(3, 3.25);
  Vector qddd = Vector::Constant(3, 4.25);
  const Vector qOrig = q, qdOrig = qd, qddOrig = qdd, qdddOrig = qddd;
  Eigen::Index hint = 2;

  EXPECT_FALSE(withBadPath.tryEvalDerivativesSingle(0.2, q, qd, qdd, qddd, &hint));
  EXPECT_FALSE(withBadPath.tryEvalInto(0.2, 0, q, &hint));
  EXPECT_FALSE(badParam.tryEvalDerivativesSingle(0.2, q, qd, qdd, qddd, &hint));
  EXPECT_FALSE(badParam.tryEvalInto(0.2, 0, q, &hint));
  EXPECT_EQ(q, qOrig);
  EXPECT_EQ(qd, qdOrig);
  EXPECT_EQ(qdd, qddOrig);
  EXPECT_EQ(qddd, qdddOrig);
  EXPECT_EQ(hint, 2);

  // Path that succeeds for earlier orders (and even writes partially into `out` before throwing)
  // must never leak unscaled or partial values into caller buffers when tryEval* returns false.
  struct PartialThrowPath : GeometricPath {
    PartialThrowPath(int dof, int failOrder) : GeometricPath(dof), m_failOrder(failOrder) {}
    Vector evalSingle(value_type s, int order) const override {
      Vector out(m_dof);
      evalInto(s, order, out);
      return out;
    }
    void evalInto(value_type, int order, Eigen::Ref<Vector> out) const override {
      if (order == m_failOrder) {
        out[0] = 999.0;  // partial write before throwing
        throw std::runtime_error("partial failure");
      }
      out.setConstant(10.0 * static_cast<value_type>(order + 1));
    }
    Bound pathInterval() const override { return Bound(0, 1); }
    int m_failOrder;
  };

  for (int dof : {3, 72}) {
    for (int failOrder = 0; failOrder <= 3; ++failOrder) {
      const auto partialPath = std::make_shared<PartialThrowPath>(dof, failOrder);
      const parameterizer::ConstAccel traj(partialPath, grid, v);
      Vector pq = Vector::Constant(dof, -1.5);
      Vector pqd = Vector::Constant(dof, -2.5);
      Vector pqdd = Vector::Constant(dof, -3.5);
      Vector pqddd = Vector::Constant(dof, -4.5);
      const Vector pqOrig = pq, pqdOrig = pqd, pqddOrig = pqdd, pqdddOrig = pqddd;
      Eigen::Index phint = 3;

      EXPECT_FALSE(traj.tryEvalDerivativesSingle(0.2, pq, pqd, pqdd, pqddd, &phint));
      EXPECT_EQ(pq, pqOrig);
      EXPECT_EQ(pqd, pqdOrig);
      EXPECT_EQ(pqdd, pqddOrig);
      EXPECT_EQ(pqddd, pqdddOrig);
      EXPECT_EQ(phint, 3);

      // tryEvalInto must also fail cleanly on failOrder and on any higher order depending on it.
      for (int reqOrder = failOrder; reqOrder <= 3; ++reqOrder) {
        if (failOrder == 0 && reqOrder > 0) continue;
        Vector out = Vector::Constant(dof, -7.5);
        const Vector outOrig = out;
        EXPECT_FALSE(traj.tryEvalInto(0.2, reqOrder, out, &phint));
        EXPECT_EQ(out, outOrig);
        EXPECT_EQ(phint, 3);
      }
    }
  }
}

TEST(RealtimeEval, TryEvalRejectsNonFiniteCustomOutputsAndLeavesBuffersUntouched) {
  const Vector grid = Vector::LinSpaced(5, 0, 1);
  const Vector v = makeVelocityProfile(grid.size());
  const value_type nan = std::numeric_limits<value_type>::quiet_NaN();
  const value_type inf = std::numeric_limits<value_type>::infinity();

  struct NonFinitePath : GeometricPath {
    NonFinitePath(int dof, int badOrder, value_type badValue)
        : GeometricPath(dof), m_badOrder(badOrder), m_badValue(badValue) {}
    Vector evalSingle(value_type s, int order) const override {
      Vector out(m_dof);
      evalInto(s, order, out);
      return out;
    }
    void evalInto(value_type, int order, Eigen::Ref<Vector> out) const override {
      out.setConstant(1.0 + static_cast<value_type>(order));
      if (order == m_badOrder) out[m_dof - 1] = m_badValue;
    }
    Bound pathInterval() const override { return Bound(0, 1); }
    int m_badOrder;
    value_type m_badValue;
  };

  for (value_type badVal : {nan, inf, -inf}) {
    for (int badOrder = 0; badOrder <= 3; ++badOrder) {
      const auto path = std::make_shared<NonFinitePath>(3, badOrder, badVal);
      const parameterizer::ConstAccel traj(path, grid, v);
      Vector q = Vector::Constant(3, 1.25);
      Vector qd = Vector::Constant(3, 2.25);
      Vector qdd = Vector::Constant(3, 3.25);
      Vector qddd = Vector::Constant(3, 4.25);
      const Vector qOrig = q, qdOrig = qd, qddOrig = qdd, qdddOrig = qddd;
      Eigen::Index hint = 1;

      // Test both interior (sd > 0) and endpoint t = 0 (sd == 0).
      for (value_type t : {0.2, 0.0}) {
        EXPECT_FALSE(traj.tryEvalDerivativesSingle(t, q, qd, qdd, qddd, &hint));
        EXPECT_EQ(q, qOrig);
        EXPECT_EQ(qd, qdOrig);
        EXPECT_EQ(qdd, qddOrig);
        EXPECT_EQ(qddd, qdddOrig);
        EXPECT_EQ(hint, 1);

        Vector out = Vector::Constant(3, 5.5);
        const Vector outOrig = out;
        EXPECT_FALSE(traj.tryEvalInto(t, badOrder, out, &hint));
        EXPECT_EQ(out, outOrig);
        EXPECT_EQ(hint, 1);
      }
    }
  }

  // Overflow during chain rule (finite s, sd, sdd, sddd and finite path values whose product
  // overflows to +/-Inf or NaN) must also return false without modifying outputs or hint.
  struct HugeSpeedParameterizer : Parameterizer {
    HugeSpeedParameterizer(GeometricPathPtr path, const Vector& g, const Vector& vs)
        : Parameterizer(std::move(path), g, vs) {
      m_ts = Vector::LinSpaced(g.size(), 0, 1);
    }
    void evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                              Vector& sddd) const override {
      s.setConstant(times.size(), 0.5);
      sd.setConstant(times.size(), 1e200);
      sdd.setConstant(times.size(), 1e200);
      sddd.setConstant(times.size(), 1e200);
    }
    void evalPathPositionSingleImpl(value_type, value_type& s, value_type& sd, value_type& sdd,
                                    value_type& sddd) const override {
      s = 0.5;
      sd = 1e200;
      sdd = 1e200;
      sddd = 1e200;
    }
  };

  for (const GeometricPathPtr& path :
       {GeometricPathPtr(makeCubicSpline(4)), GeometricPathPtr(makeCubicSpline(72)),
        GeometricPathPtr(std::make_shared<SmoothSinPath>(4))}) {
    const HugeSpeedParameterizer hugeParam(path, grid, v);
    const int dof = hugeParam.dof();
    Vector q = Vector::Constant(dof, 1.5);
    Vector qd = Vector::Constant(dof, 2.5);
    Vector qdd = Vector::Constant(dof, 3.5);
    Vector qddd = Vector::Constant(dof, 4.5);
    const Vector qOrig = q, qdOrig = qd, qddOrig = qdd, qdddOrig = qddd;
    Eigen::Index hint = 2;
    EXPECT_FALSE(hugeParam.tryEvalDerivativesSingle(0.2, q, qd, qdd, qddd, &hint));
    EXPECT_EQ(q, qOrig);
    EXPECT_EQ(qd, qdOrig);
    EXPECT_EQ(qdd, qddOrig);
    EXPECT_EQ(qddd, qdddOrig);
    EXPECT_EQ(hint, 2);
  }
}

TEST(RealtimeEval, ThrowingEvalRejectsNonFiniteAndSizeMismatch) {
  const Vector grid = Vector::LinSpaced(11, 0, 1);
  const Vector v = makeVelocityProfile(grid.size());
  const PiecewisePolyPathPtr path = makeCubicSpline(4);
  const parameterizer::QuinticSpline traj(path, grid, v, true);

  const value_type nan = std::numeric_limits<value_type>::quiet_NaN();
  const value_type inf = std::numeric_limits<value_type>::infinity();
  Vector q(4), qd(4), qdd(4), qddd(4), wrong(3);
  value_type s = 0, sd = 0, sdd = 0, sddd = 0;

  for (value_type bad : {nan, inf, -inf}) {
    EXPECT_THROW(path->evalSingle(bad, 0), std::invalid_argument);
    EXPECT_THROW(path->evalInto(bad, 0, q), std::invalid_argument);
    EXPECT_THROW(traj.evalSingle(bad, 0), std::invalid_argument);
    EXPECT_THROW(traj.evalInto(bad, 0, q), std::invalid_argument);
    EXPECT_THROW(traj.evalDerivativesSingle(bad, q, qd, qdd, qddd), std::invalid_argument);
    EXPECT_THROW(traj.evalPathPositionSingle(bad, s, sd, sdd, sddd), std::invalid_argument);

    Vector badVec(2);
    badVec << 0.0, bad;
    Matrix cols(4, 2);
    EXPECT_THROW(path->evalColumns(badVec, 0, cols), std::invalid_argument);
    EXPECT_THROW(traj.evalColumns(badVec, 0, cols), std::invalid_argument);
    Vector sv, sdv, sddv, sdddv;
    EXPECT_THROW(traj.evalPathPosition(badVec, sv, sdv, sddv, sdddv), std::invalid_argument);
  }

  EXPECT_THROW(path->evalInto(0.5, 0, wrong), std::invalid_argument);
  EXPECT_THROW(traj.evalInto(0.1, 0, wrong), std::invalid_argument);
  EXPECT_THROW(traj.evalInto(0.1, -1, q), std::invalid_argument);
  EXPECT_THROW(traj.evalInto(0.1, 4, q), std::invalid_argument);
}

TEST(RealtimeEval, CubicSplineRejectsNullPathAndUnrepresentableRate) {
  EXPECT_THROW(parameterizer::CubicSpline(nullptr), std::invalid_argument);
  EXPECT_THROW(parameterizer::CubicSpline(nullptr, 1.0), std::invalid_argument);

  const PiecewisePolyPathPtr tinyPath = std::make_shared<PiecewisePolyPath>(
      Matrices{Matrix::Zero(4, 2)}, std::vector<value_type>{0.0, 1e-300});
  EXPECT_THROW(parameterizer::CubicSpline(tinyPath, 1e30), std::invalid_argument);

  const PiecewisePolyPathPtr hugePath = std::make_shared<PiecewisePolyPath>(
      Matrices{Matrix::Zero(4, 2)}, std::vector<value_type>{0.0, 1e200});
  EXPECT_THROW(parameterizer::CubicSpline(hugePath, 1e-200), std::invalid_argument);
}
