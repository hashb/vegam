# Finds the dependencies of vegam, or downloads them.
#
# Each dependency is looked up first where CMake finds packages (system
# packages, CMAKE_PREFIX_PATH, <Pkg>_DIR, a target of a parent project). If it
# is missing and VEGAM_FETCH_DEPENDENCIES is ON (the default), a pinned release
# is downloaded with FetchContent and checked against its SHA-256, so that a
# fresh checkout builds with CMake and a C++17 compiler only.
#
#   Eigen 3.4 or 5.x   always (the public headers include it)
#   GoogleTest         VEGAM_BUILD_TESTS (tests/cpp/CMakeLists.txt)
#   nanobind           VEGAM_BUILD_PYTHON (vegam_find_nanobind below)
#
# To build offline, install the dependency, or point FetchContent to a copy of
# its sources: -DFETCHCONTENT_SOURCE_DIR_EIGEN=/path/to/eigen (likewise
# _GOOGLETEST, _NANOBIND). To use the pinned copy even when one is installed:
# -DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON (likewise GTest, nanobind).
#
# Sets VEGAM_EIGEN_TARGET, the target to link for Eigen, VEGAM_EIGEN_VERSION
# (3.4 or 5, for find_dependency in the installed vegamConfig.cmake), and
# VEGAM_EIGEN_BUNDLED (ON when Eigen was downloaded: its headers are then
# installed with vegam).

include(FetchContent)
if(POLICY CMP0135)
  # Timestamps of the extracted files are those of the download.
  cmake_policy(SET CMP0135 NEW)
endif()

option(VEGAM_FETCH_DEPENDENCIES
  "Download the dependencies that are not installed (pinned versions, checked hashes)" ON)

# Pinned versions. They are only the fallback for a dependency that is not
# installed, so they need no updates to keep working. Where multiple URLs are
# listed, they are tried in order; every download is verified against its
# SHA-256 hash.
# Eigen 3.4.0 is also the version of the CI and the wheels
# (tools/install_eigen.sh). Debian's copy of its release tarball is the same
# file, and snapshot.debian.org keeps it permanently.
set(VEGAM_EIGEN_URLS
  "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.bz2"
  "https://deb.debian.org/debian/pool/main/e/eigen3/eigen3_3.4.0.orig.tar.bz2"
  "https://snapshot.debian.org/archive/debian/20240101T000000Z/pool/main/e/eigen3/eigen3_3.4.0.orig.tar.bz2")
set(VEGAM_EIGEN_SHA256 "b4c198460eba6f28d34894e3a5710998818515104d6e74e5cc331ce31e46e626")
set(VEGAM_GOOGLETEST_URLS
  "https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz"
  "https://mirror.bazel.build/github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz")
set(VEGAM_GOOGLETEST_SHA256 "65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c")
# The sdist from PyPI, whose files are immutable: unlike the GitHub archive,
# it includes robin_map.
set(VEGAM_NANOBIND_URLS "https://files.pythonhosted.org/packages/c7/1f/e28fae715401e8f57400e72aeaff4fde12046d31828164f34f61f0816da8/nanobind-3.1.0.tar.gz")
set(VEGAM_NANOBIND_SHA256 "6661e3dc1434d78781ccf7913442d90361dab395c3424efadb63bbb6ddea7ea3")

function(vegam_dependency_missing name hint)
  message(FATAL_ERROR
    "vegam: ${name} was not found and VEGAM_FETCH_DEPENDENCIES is OFF. ${hint} "
    "or configure with -DVEGAM_FETCH_DEPENDENCIES=ON to download it.")
endfunction()

# Downloads and extracts a dependency without adding its CMake project (the
# SOURCE_SUBDIR has no CMakeLists.txt): vegam uses the sources directly.
# urls is a list of mirrors.
macro(vegam_fetch_sources name urls sha256)
  list(GET ${urls} 0 _vegam_first_url)
  message(STATUS "vegam: downloading ${name} (${_vegam_first_url})")
  FetchContent_Declare(${name} URL ${${urls}} URL_HASH SHA256=${sha256}
    SOURCE_SUBDIR vegam-sources-only)
  FetchContent_MakeAvailable(${name})
endmacro()

# --- Eigen -------------------------------------------------------------------

set(VEGAM_EIGEN_BUNDLED OFF)
set(VEGAM_EIGEN_VERSION 3.4)
if(NOT TARGET Eigen3::Eigen)
  # NO_MODULE: Eigen's own package (with Eigen3_VERSION), not FindEigen3 of
  # other projects. No version argument: CMake 3.18 predates version ranges.
  if(VEGAM_FETCH_DEPENDENCIES)
    find_package(Eigen3 NO_MODULE QUIET)
  else()
    find_package(Eigen3 NO_MODULE)
  endif()
endif()

if(TARGET Eigen3::Eigen AND NOT DEFINED Eigen3_VERSION)
  # A target of a parent project, of an unknown version: trusted.
  set(VEGAM_EIGEN_TARGET Eigen3::Eigen)
elseif(TARGET Eigen3::Eigen AND Eigen3_VERSION VERSION_GREATER_EQUAL 3.4
       AND Eigen3_VERSION VERSION_LESS 6)
  set(VEGAM_EIGEN_TARGET Eigen3::Eigen)
  if(Eigen3_VERSION VERSION_GREATER_EQUAL 5)
    set(VEGAM_EIGEN_VERSION 5)
  endif()
  message(STATUS "vegam: using Eigen ${Eigen3_VERSION} (${Eigen3_DIR})")
else()
  if(TARGET Eigen3::Eigen)
    set(_vegam_eigen_problem "Eigen ${Eigen3_VERSION} was found (${Eigen3_DIR}), but vegam requires Eigen 3.4 through 5.x")
  else()
    set(_vegam_eigen_problem "Eigen was not found")
  endif()
  if(NOT VEGAM_FETCH_DEPENDENCIES)
    message(FATAL_ERROR "vegam: ${_vegam_eigen_problem}. Install Eigen 3.4 or 5.x "
      "(apt install libeigen3-dev, brew install eigen, or tools/install_eigen.sh <prefix> "
      "and -DCMAKE_PREFIX_PATH=<prefix>), or configure with -DVEGAM_FETCH_DEPENDENCIES=ON "
      "to download it.")
  endif()
  message(STATUS "vegam: ${_vegam_eigen_problem}")
  vegam_fetch_sources(eigen VEGAM_EIGEN_URLS ${VEGAM_EIGEN_SHA256})
  # Header-only: an interface target, installed and exported with vegam
  # (vegam::eigen) along with the headers, so that an installed vegam does not
  # need Eigen to be installed. Not Eigen's own CMake project, which configures
  # its tests, BLAS and documentation. SYSTEM: Eigen's own warnings are not
  # those of vegam (-Werror in CI).
  add_library(vegam_eigen INTERFACE)
  set_target_properties(vegam_eigen PROPERTIES EXPORT_NAME eigen)
  target_include_directories(vegam_eigen SYSTEM INTERFACE
    $<BUILD_INTERFACE:${eigen_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/vegam/eigen3>)
  set(VEGAM_EIGEN_TARGET vegam_eigen)
  set(VEGAM_EIGEN_BUNDLED ON)
endif()

# --- GoogleTest --------------------------------------------------------------

# Defines GTest::gtest_main.
macro(vegam_find_googletest)
  if(NOT TARGET GTest::gtest_main)
    find_package(GTest CONFIG QUIET)
  endif()
  if(NOT TARGET GTest::gtest_main)
    if(NOT VEGAM_FETCH_DEPENDENCIES)
      vegam_dependency_missing(GoogleTest
        "Install it (apt install libgtest-dev, brew install googletest), pass -DVEGAM_BUILD_TESTS=OFF,")
    endif()
    list(GET VEGAM_GOOGLETEST_URLS 0 _vegam_first_url)
    message(STATUS "vegam: downloading GoogleTest (${_vegam_first_url})")
    set(BUILD_GMOCK OFF)
    set(INSTALL_GTEST OFF)
    set(gtest_force_shared_crt ON)
    FetchContent_Declare(googletest
      URL ${VEGAM_GOOGLETEST_URLS} URL_HASH SHA256=${VEGAM_GOOGLETEST_SHA256})
    FetchContent_MakeAvailable(googletest)
  endif()
endmacro()

# --- nanobind ----------------------------------------------------------------

# Defines nanobind_add_module and nanobind_add_stub. Requires Python
# (Interpreter Development.Module, and optional Development.SABIModule) to have been found.
macro(vegam_find_nanobind)
  find_package(nanobind 3.0.1 CONFIG QUIET)
  if(NOT nanobind_FOUND AND NOT CMAKE_DISABLE_FIND_PACKAGE_nanobind)
    # nanobind installed in the Python environment: ask the interpreter where its CMake files are.
    execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
      OUTPUT_VARIABLE _vegam_nanobind_dir OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _vegam_nanobind_result ERROR_QUIET)
    if(_vegam_nanobind_result EQUAL 0)
      find_package(nanobind 3.0.1 CONFIG QUIET PATHS ${_vegam_nanobind_dir} NO_DEFAULT_PATH)
    endif()
  endif()
  if(NOT nanobind_FOUND)
    if(NOT VEGAM_FETCH_DEPENDENCIES)
      vegam_dependency_missing(nanobind "Install it (uv pip install 'nanobind>=3.0.1')")
    endif()
    vegam_fetch_sources(nanobind VEGAM_NANOBIND_URLS ${VEGAM_NANOBIND_SHA256})
    # The extracted nanobind sdist already contains cmake/nanobind-config.cmake.
    include(${nanobind_SOURCE_DIR}/cmake/nanobind-config.cmake)
  endif()
endmacro()
