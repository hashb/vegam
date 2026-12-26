#ifndef VEGAM_TESTS_TEST_RANDOM_HPP
#define VEGAM_TESTS_TEST_RANDOM_HPP

#include <random>
#include <vegam/vegam.hpp>

namespace vegam_test {

// Deterministic vector in [-1, 1]^dof using std::minstd_rand, whose raw output
// sequence is specified by the C++ standard (unlike rand() / Vector::Random()).
inline vegam::Vector randomVector(std::minstd_rand& rng, Eigen::Index dof) {
  constexpr double kSpan = static_cast<double>(std::minstd_rand::max() - std::minstd_rand::min());
  vegam::Vector q(dof);
  for (Eigen::Index j = 0; j < dof; ++j)
    q[j] = 2.0 * static_cast<double>(rng() - std::minstd_rand::min()) / kSpan - 1.0;
  return q;
}

inline vegam::Vectors randomWaypoints(int nwp, int dof, unsigned seed) {
  std::minstd_rand rng(seed);
  vegam::Vectors w;
  w.reserve(static_cast<std::size_t>(nwp));
  for (int i = 0; i < nwp; ++i) w.push_back(randomVector(rng, dof));
  return w;
}

}  // namespace vegam_test

#endif  // VEGAM_TESTS_TEST_RANDOM_HPP
