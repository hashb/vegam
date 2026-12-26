#ifndef VEGAM_TESTS_IS_NEAR_HPP
#define VEGAM_TESTS_IS_NEAR_HPP

#include <gtest/gtest.h>

#include <cmath>
#include <vegam/vegam.hpp>

namespace vegam {

/// Whether each element of `a` is within `tolerance * (1 + |b|)` of that of `b`. Computed values
/// are not compared with ==: compilers may fuse a multiplication and an addition (by default, GCC
/// does on ARM), which rounds once instead of twice and changes the last digits.
inline ::testing::AssertionResult isNear(const Eigen::Ref<const Vector>& a,
                                         const Eigen::Ref<const Vector>& b,
                                         double tolerance = 1e-12) {
  if (a.size() != b.size())
    return ::testing::AssertionFailure() << "sizes " << a.size() << " and " << b.size();
  for (Eigen::Index i = 0; i < a.size(); ++i)
    if (!(std::abs(a[i] - b[i]) <= tolerance * (1 + std::abs(b[i]))))
      return ::testing::AssertionFailure()
             << "element " << i << ": " << a[i] << " and " << b[i] << " differ by " << a[i] - b[i];
  return ::testing::AssertionSuccess();
}

}  // namespace vegam

#endif  // VEGAM_TESTS_IS_NEAR_HPP
