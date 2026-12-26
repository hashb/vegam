// Force-included into vegam_rt_eval_tests so every evaluation translation unit
// runs with EIGEN_RUNTIME_NO_MALLOC enabled and routes eigen_assert failures
// into a lock-free counter (working in Release/NDEBUG, Debug, and sanitizers).
#ifndef VEGAM_TEST_RT_EIGEN_ASSERT_HPP
#define VEGAM_TEST_RT_EIGEN_ASSERT_HPP

#include <atomic>
#include <cstddef>

namespace vegam_rt_test {
inline std::atomic<std::size_t>& eigenAssertFailures() noexcept {
  static std::atomic<std::size_t> count{0};
  return count;
}
}  // namespace vegam_rt_test

#ifndef EIGEN_RUNTIME_NO_MALLOC
#define EIGEN_RUNTIME_NO_MALLOC
#endif

#ifndef eigen_assert
#define eigen_assert(x)                                                                       \
  do {                                                                                        \
    if (!(x)) ::vegam_rt_test::eigenAssertFailures().fetch_add(1, std::memory_order_relaxed); \
  } while (false)
#endif

#endif  // VEGAM_TEST_RT_EIGEN_ASSERT_HPP
