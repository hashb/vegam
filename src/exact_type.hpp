#ifndef VEGAM_SRC_EXACT_TYPE_HPP
#define VEGAM_SRC_EXACT_TYPE_HPP

#include <cstring>
#include <typeinfo>

namespace vegam::detail {

// Exact dynamic-type check (false for subclasses) that stays reliable across
// DSO / -fvisibility=hidden / RTLD_LOCAL boundaries where libstdc++ or libc++
// may not merge std::type_info addresses.
template <class T, class Base>
inline bool isExactType(const Base& obj) noexcept {
  const std::type_info& actual = typeid(obj);
  const std::type_info& target = typeid(T);
  if (actual == target) return true;
  const char* a = actual.name();
  const char* b = target.name();
  // libstdc++ prefixes hidden-visibility type names with '*'.
  if (*a == '*') ++a;
  if (*b == '*') ++b;
  return std::strcmp(a, b) == 0;
}

template <class T, class Base>
inline const T* exactCast(const Base& obj) noexcept {
  return isExactType<T>(obj) ? static_cast<const T*>(&obj) : nullptr;
}

template <class... Ts, class Base>
inline bool isAnyExactType(const Base& obj) noexcept {
  return (isExactType<Ts>(obj) || ...);
}

}  // namespace vegam::detail

#endif  // VEGAM_SRC_EXACT_TYPE_HPP
