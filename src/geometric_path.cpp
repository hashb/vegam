// Portions of this file (GeometricPath and its gridpoint proposal) are derived
// from toppra (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#include <vegam/geometric_path.hpp>

#include "tolerances.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace vegam {

Vectors GeometricPath::eval(const Vector &positions, int order) const {
  Vectors outputs(positions.size());
  for (Eigen::Index i = 0; i < positions.size(); i++) outputs[i] = evalSingle(positions(i), order);
  return outputs;
}

void GeometricPath::evalColumns(const Vector &positions, int order, Eigen::Ref<Matrix> out) const {
  checkColumns(positions, order, out);
  const Vectors values = eval(positions, order);
  for (Eigen::Index i = 0; i < positions.size(); ++i)
    out.col(i) = values[static_cast<std::size_t>(i)];
}

void GeometricPath::checkColumns(const Vector &positions, int order,
                                 const Eigen::Ref<Matrix> &out) const {
  if (out.rows() != (order == 0 ? m_configSize : m_dof) || out.cols() != positions.size())
    throw std::invalid_argument(
        "GeometricPath::evalColumns: out needs a row per coordinate and a "
        "column per position.");
}

Vector GeometricPath::proposeGridpoints(double maxErrThreshold, int maxIteration,
                                        double maxSegLength, int minNbPoints,
                                        Vector initialGridpoints) const {
  const Bound I = pathInterval();
  if (!(maxSegLength > 0)) maxSegLength = 0.05 * (I[1] - I[0]);
  if (initialGridpoints.size() == 0) {
    initialGridpoints.resize(2);
    initialGridpoints << I[0], I[1];
  } else {
    if (initialGridpoints.size() == 1)
      throw std::invalid_argument("initialGridpoints should be empty or have at least 2 elements");
    const Eigen::Index N = initialGridpoints.size() - 1;
    for (int i : {0, 1}) {
      if (std::abs(I[i] - initialGridpoints[i * N]) > detail::kNearlyZero * (I[1] - I[0])) {
        std::ostringstream oss;
        oss << "initialGridpoints[" << i * N << "] must be " << I[i] << " and not "
            << initialGridpoints[i * N];
        throw std::invalid_argument(oss.str());
      }
    }
    if ((initialGridpoints.tail(N).array() <= initialGridpoints.head(N).array()).any())
      throw std::invalid_argument("initialGridpoints should be monotonically increasing.");
  }

  // Each seed interval has its own bisection tree. Visit the leaves in order
  // so accepted intervals never need another curvature evaluation.
  std::vector<value_type> gridpoints;
  gridpoints.reserve(initialGridpoints.size());
  gridpoints.push_back(initialGridpoints[0]);
  Vector curvature(dof());
  auto append = [&](auto &self, value_type left, value_type right, int depth) -> void {
    const value_type mid = 0.5 * (left + right);
    if (depth < maxIteration && left < mid && mid < right) {
      const value_type dist = right - left;
      bool split = dist > maxSegLength;
      if (!split) {
        evalInto(mid, 2, curvature);
        split = (0.5 * curvature * dist * dist).cwiseAbs().maxCoeff() > maxErrThreshold;
      }
      if (split) {
        self(self, left, mid, depth + 1);
        self(self, mid, right, depth + 1);
        return;
      }
    }
    gridpoints.push_back(right);
  };
  for (Eigen::Index i = 1; i < initialGridpoints.size(); ++i)
    append(append, initialGridpoints[i - 1], initialGridpoints[i], 0);

  // Halve every splittable interval together to keep the spacing even.
  while (static_cast<int>(gridpoints.size()) < minNbPoints) {
    std::vector<value_type> refined;
    refined.reserve(2 * gridpoints.size() - 1);
    refined.push_back(gridpoints.front());
    for (std::size_t i = 1; i < gridpoints.size(); ++i) {
      const value_type left = gridpoints[i - 1], right = gridpoints[i];
      const value_type mid = 0.5 * (left + right);
      if (left < mid && mid < right) refined.push_back(mid);
      refined.push_back(right);
    }
    if (refined.size() == gridpoints.size())
      throw std::invalid_argument("Too few distinct path positions to satisfy minNbPoints.");
    gridpoints.swap(refined);
  }
  return Eigen::Map<const Vector>(gridpoints.data(), gridpoints.size());
}

}  // namespace vegam
