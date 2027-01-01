#ifndef VEGAM_EXPORT_HPP
#define VEGAM_EXPORT_HPP

/// Marks the public classes and functions, the only symbols that the shared library
/// exports. On Windows, CMake defines vegam_EXPORTS to build the DLL and VEGAM_SHARED
/// to use it.
#if !defined(_WIN32)
#define VEGAM_EXPORT __attribute__((visibility("default")))
#elif defined(vegam_EXPORTS)
#define VEGAM_EXPORT __declspec(dllexport)
#elif defined(VEGAM_SHARED)
#define VEGAM_EXPORT __declspec(dllimport)
#else
#define VEGAM_EXPORT
#endif

#endif  // VEGAM_EXPORT_HPP
