#ifndef VEGAM_SRC_GEOMETRIC_PATH_POLY_SHIFT_HPP
#define VEGAM_SRC_GEOMETRIC_PATH_POLY_SHIFT_HPP

#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {

/// Re-expands each column of `c` (coefficients in descending power order) about
/// `t + offset` in place using Horner shifts along contiguous column storage.
inline void shiftPolynomialInPlace(Eigen::Ref<Matrix> c, value_type offset) {
  const Eigen::Index degree = c.rows() - 1;
  if (degree <= 0 || offset == 0) return;
  for (Eigen::Index j = 0; j < c.cols(); ++j)
    for (Eigen::Index i = 0; i < degree; ++i)
      for (Eigen::Index k = 1; k <= degree - i; ++k) c(k, j) += offset * c(k - 1, j);
}

inline Matrix shiftPolynomial(Matrix c, value_type offset) {
  shiftPolynomialInPlace(c, offset);
  return c;
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_GEOMETRIC_PATH_POLY_SHIFT_HPP
