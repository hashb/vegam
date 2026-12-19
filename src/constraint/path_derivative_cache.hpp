#ifndef VEGAM_SRC_CONSTRAINT_PATH_DERIVATIVE_CACHE_HPP
#define VEGAM_SRC_CONSTRAINT_PATH_DERIVATIVE_CACHE_HPP

#include <array>
#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {

/// Lazy cache of path values/derivatives shared while constructing constraints on one grid.
/// `path` and `gridpoints` must outlive this cache.
class PathDerivativeCache {
 public:
  PathDerivativeCache(const GeometricPath& path, const Vector& gridpoints,
                      const Vectors* first = nullptr, const Vectors* second = nullptr)
      : m_path(path), m_gridpoints(gridpoints), m_cached{{nullptr, first, second}} {}
  PathDerivativeCache(const PathDerivativeCache&) = delete;
  PathDerivativeCache& operator=(const PathDerivativeCache&) = delete;

  const Vectors& eval(int order) const;
  bool covers(const GeometricPath& path, const Vector& gridpoints) const {
    return &path == &m_path && &gridpoints == &m_gridpoints;
  }
  bool covers(const PathDerivativeCache& other) const {
    return covers(other.m_path, other.m_gridpoints);
  }

 private:
  const GeometricPath& m_path;
  const Vector& m_gridpoints;
  mutable std::array<Vectors, 3> m_values;
  mutable std::array<const Vectors*, 3> m_cached;
};

/// Installs `cache` as the active thread-local cache for the lifetime of this guard.
class PathDerivativeCacheScope {
 public:
  explicit PathDerivativeCacheScope(const PathDerivativeCache* cache);
  ~PathDerivativeCacheScope();
  PathDerivativeCacheScope(const PathDerivativeCacheScope&) = delete;
  PathDerivativeCacheScope& operator=(const PathDerivativeCacheScope&) = delete;

 private:
  const PathDerivativeCache* m_previous;
};

/// Returns the active thread-local cache if it covers `local`, else `local`.
const PathDerivativeCache& activePathDerivatives(const PathDerivativeCache& local);
const PathDerivativeCache& activePathDerivatives(const PathDerivativeCache&&) = delete;

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_CONSTRAINT_PATH_DERIVATIVE_CACHE_HPP
