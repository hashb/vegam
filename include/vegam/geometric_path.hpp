// Portions of this file (the GeometricPath interface) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_GEOMETRIC_PATH_HPP
#define VEGAM_GEOMETRIC_PATH_HPP

#include <vegam/vegam.hpp>

namespace vegam {

/// Abstract geometric path mapping `s` in `pathInterval()` to `q(s)`.
class VEGAM_EXPORT GeometricPath {
 public:
  GeometricPath() = default;
  /// A path whose configurations and derivatives both have `nDof` entries.
  explicit GeometricPath(int nDof) : m_configSize(nDof), m_dof(nDof) {}
  /// A path of configurations of size `configSize` and derivatives of size `nDof`.
  GeometricPath(int configSize, int nDof) : m_configSize(configSize), m_dof(nDof) {}

  /// Derivative of the given order (0 = position) at path position `pos`.
  virtual Vector evalSingle(value_type pos, int order = 0) const = 0;
  /// Derivative of the given order at each of `positions`.
  virtual Vectors eval(const Vector &positions, int order = 0) const;

  /// Non-allocating single-point evaluation into pre-sized `out`.
  /// Subclasses used in real-time evaluation loops should override this without heap allocations;
  /// the default forwards to evalSingle().
  virtual void evalInto(value_type pos, int order, Eigen::Ref<Vector> out) const {
    out = evalSingle(pos, order);
  }
  /// eval() into `out`, reusing its storage.
  virtual void evalInto(const Vector &positions, int order, Vectors &out) const {
    out = eval(positions, order);
  }

  /// Evaluate into columns of `out` (configSize rows for order 0, dof rows otherwise).
  virtual void evalColumns(const Vector &positions, int order, Eigen::Ref<Matrix> out) const;

  /// Bisect segments until interpolation error <= maxErrThreshold and length <= maxSegLength
  /// (default 5% of path interval when <= 0), then halve every interval with a distinct
  /// midpoint until there are at least minNbPoints. Throws std::invalid_argument if
  /// floating-point precision prevents reaching that minimum.
  Vector proposeGridpoints(double maxErrThreshold = 1e-4, int maxIteration = 100,
                           double maxSegLength = 0, int minNbPoints = 100,
                           Vector initialGridpoints = Vector()) const;

  int configSize() const { return m_configSize; }  ///< Size of a configuration q(s).
  int dof() const { return m_dof; }                ///< Size of the derivatives of q(s).

  /// [start, end] of the path positions s.
  virtual Bound pathInterval() const = 0;
  /// Override to declare that the configuration is constant over the entire interval.
  virtual bool isConstant() const { return false; }
  /// Length of the path interval (end - start).
  value_type length() const {
    const Bound I = pathInterval();
    return I[1] - I[0];
  }

  virtual ~GeometricPath() = default;

 protected:
  void checkColumns(const Vector &positions, int order, const Eigen::Ref<Matrix> &out) const;

  int m_configSize = 0, m_dof = 0;
};

}  // namespace vegam

#endif  // VEGAM_GEOMETRIC_PATH_HPP
