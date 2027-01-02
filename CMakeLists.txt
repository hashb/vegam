cmake_minimum_required(VERSION 3.18)
# PROJECT_IS_TOP_LEVEL was introduced in CMake 3.21.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(VEGAM_TOP_LEVEL ON)
else()
  set(VEGAM_TOP_LEVEL OFF)
endif()
# Release by default with single-configuration generators. Set before
# project(), which would otherwise make it Debug with MSVC.
get_property(VEGAM_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(VEGAM_TOP_LEVEL AND NOT VEGAM_MULTI_CONFIG
   AND NOT CMAKE_BUILD_TYPE AND NOT DEFINED ENV{CMAKE_BUILD_TYPE})
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()
# The version of the library and of the Python package (pyproject.toml).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" VEGAM_VERSION LIMIT_COUNT 1)
project(vegam VERSION ${VEGAM_VERSION} LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(VEGAM_TOP_LEVEL AND UNIX AND NOT EMSCRIPTEN)
  option(BUILD_SHARED_LIBS "Build shared libraries" ON)
endif()

# Off by default when BUILD_TESTING is off, as in the ROS build farm.
set(VEGAM_BUILD_EXTRAS ${VEGAM_TOP_LEVEL})
if(DEFINED BUILD_TESTING AND NOT BUILD_TESTING)
  set(VEGAM_BUILD_EXTRAS OFF)
endif()
option(VEGAM_BUILD_TESTS "Build the C++ tests" ${VEGAM_BUILD_EXTRAS})
option(VEGAM_BUILD_EXAMPLES "Build the examples" ${VEGAM_BUILD_EXTRAS})
option(VEGAM_INSTALL "Install the C++ library and headers" ${VEGAM_TOP_LEVEL})
option(VEGAM_BUILD_PYTHON "Build the Python bindings" OFF)
# The solver kernels are written to vectorize; by default they use the
# baseline instruction set of the target (SSE2 on x86-64). This compiles the
# library, and everything linked to it, for the CPU of the build machine
# (AVX2 on recent x86-64, a few percent faster), at the cost of portability.
option(VEGAM_NATIVE_ARCH "Compile for the CPU of the build machine (-march=native)" OFF)
# Compile for a specific target microarchitecture (for example, x86-64-v3 for
# AVX2/FMA). Propagated PUBLIC so Eigen alignment matches in consumers.
set(VEGAM_MARCH "" CACHE STRING
  "Target microarchitecture for -march=<value> (e.g. x86-64-v3)")
# Turns the warnings of the library into errors (the lint job of the CI).
option(VEGAM_WARNINGS_AS_ERRORS "Treat warnings of the library as errors" OFF)
# Instrument the vegam library for optional Clang libFuzzer targets.
option(VEGAM_BUILD_LIBFUZZER
  "Build optional libFuzzer targets with library instrumentation (requires Clang)" OFF)

# Eigen (and, for the tests and the Python bindings, GoogleTest and nanobind):
# used when installed, otherwise downloaded (VEGAM_FETCH_DEPENDENCIES).
include(cmake/VegamDependencies.cmake NO_POLICY_SCOPE)

set(VEGAM_ZUEGIG_SOURCES
  src/algorithm/zuegig/position_third_step1.cpp
  src/algorithm/zuegig/position_third_step2.cpp
  src/algorithm/zuegig/waypoints_calculator.cpp
  src/algorithm/zuegig/waypoints_exact.cpp
  src/algorithm/zuegig/waypoints_start.cpp
)

add_library(vegam
  src/geometric_path.cpp
  src/geometric_path/piecewise_poly_path.cpp
  src/geometric_path/smoothing.cpp
  src/constraint.cpp
  src/constraint/componentwise.cpp
  src/constraint/limit_functions.cpp
  src/constraint/joint_velocity.cpp
  src/constraint/joint_acceleration.cpp
  src/constraint/joint_torque.cpp
  src/constraint/joint_torque_rate.cpp
  src/constraint/joint_jerk.cpp
  src/constraint/tool_velocity.cpp
  src/constraint/tool_acceleration.cpp
  src/constraint/tool_jerk.cpp
  src/constraint/tool_velocity_norm.cpp
  src/constraint/tool_acceleration_norm.cpp
  src/constraint/tool_jerk_norm.cpp
  src/solver/lp2d.cpp
  src/solver/quintic_ipm.cpp
  src/solver/profile_repair.cpp
  src/algorithm.cpp
  src/algorithm/public_api.cpp
  src/algorithm/end_states.cpp
  src/algorithm/reachability.cpp
  src/algorithm/limit_check.cpp
  src/algorithm/limit_steps.cpp
  src/algorithm/output_samples.cpp
  src/algorithm/tool_curve.cpp
  src/algorithm/torque_curve.cpp
  src/algorithm/toppra.cpp
  src/algorithm/toppra3.cpp
  src/algorithm/toppra3_grid.cpp
  src/algorithm/zuegig.cpp
  src/planner.cpp
  src/log.cpp
  src/parameterizer.cpp
  src/parameterizer/const_accel.cpp
  src/parameterizer/cubic_spline.cpp
  src/parameterizer/quintic_spline.cpp
  src/parameterizer/stationary.cpp
  ${VEGAM_ZUEGIG_SOURCES}
)
add_library(vegam::vegam ALIAS vegam)
set_target_properties(vegam PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
  # Only VEGAM_EXPORT (vegam/export.hpp) is exported.
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
configure_file(cmake/version.hpp.in include/vegam/version.hpp @ONLY)
target_include_directories(vegam PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
# Internal headers (the solvers) are included from src/, never installed.
target_include_directories(vegam PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(vegam PUBLIC ${VEGAM_EIGEN_TARGET})
target_compile_features(vegam PUBLIC cxx_std_17)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(vegam PRIVATE -Wall -Wextra -Wshadow)
  if(VEGAM_WARNINGS_AS_ERRORS)
    target_compile_options(vegam PRIVATE -Werror)
  endif()
  # -fopenmp-simd only enables the `#pragma omp simd` hints of the solver
  # kernels (no OpenMP runtime is used). Checked, since not every Clang
  # build (Apple's, for one) accepts it.
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-fopenmp-simd VEGAM_HAS_OPENMP_SIMD)
  if(VEGAM_HAS_OPENMP_SIMD)
    target_compile_options(vegam PRIVATE -fopenmp-simd)
  endif()
  if(VEGAM_MARCH AND VEGAM_NATIVE_ARCH)
    message(FATAL_ERROR "Set either VEGAM_MARCH or VEGAM_NATIVE_ARCH, not both.")
  endif()
  # PUBLIC: Eigen's alignment settings must match in every translation unit
  # that exchanges Eigen objects with the library.
  if(VEGAM_MARCH)
    target_compile_options(vegam PUBLIC "-march=${VEGAM_MARCH}")
  elseif(VEGAM_NATIVE_ARCH)
    target_compile_options(vegam PUBLIC -march=native)
  endif()
elseif(MSVC)
  set_source_files_properties(${VEGAM_ZUEGIG_SOURCES} PROPERTIES COMPILE_DEFINITIONS "_USE_MATH_DEFINES")
  if(VEGAM_MARCH)
    message(FATAL_ERROR "VEGAM_MARCH is only supported with GCC and Clang.")
  endif()
  # /bigobj: Eigen-heavy translation units exceed the default section count.
  target_compile_options(vegam PRIVATE /W3 /utf-8 /bigobj)
  if(VEGAM_WARNINGS_AS_ERRORS)
    target_compile_options(vegam PRIVATE /WX)
  endif()
endif()

if(VEGAM_BUILD_LIBFUZZER)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "VEGAM_BUILD_LIBFUZZER requires Clang.")
  endif()
  target_compile_options(vegam PRIVATE
    -fsanitize=fuzzer-no-link,address,undefined -fno-omit-frame-pointer)
  target_link_options(vegam PUBLIC -fsanitize=address,undefined)
endif()

# vegam_internal: for the tests and the Python bindings, which use the internal
# headers in src/. A shared vegam hides those symbols, so this is then a static
# library of the same objects. Never link it together with vegam.
get_target_property(VEGAM_LIBRARY_TYPE vegam TYPE)
if(VEGAM_LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
  if(WIN32)
    target_compile_definitions(vegam INTERFACE VEGAM_SHARED)
    if(MSVC)
      # Exported classes with standard library and Eigen members or bases.
      target_compile_options(vegam PUBLIC /wd4251 /wd4275)
    endif()
  endif()
  add_library(vegam_internal STATIC EXCLUDE_FROM_ALL $<TARGET_OBJECTS:vegam>)
  set_target_properties(vegam_internal PROPERTIES LINKER_LANGUAGE CXX)
  target_include_directories(vegam_internal INTERFACE
    $<TARGET_PROPERTY:vegam,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_features(vegam_internal INTERFACE cxx_std_17)
  target_compile_options(vegam_internal INTERFACE
    $<TARGET_PROPERTY:vegam,INTERFACE_COMPILE_OPTIONS>)
  target_link_options(vegam_internal INTERFACE
    $<TARGET_PROPERTY:vegam,INTERFACE_LINK_OPTIONS>)
  target_link_libraries(vegam_internal INTERFACE ${VEGAM_EIGEN_TARGET})
else()
  add_library(vegam_internal ALIAS vegam)
endif()

if(VEGAM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
  add_subdirectory(tests/fuzz)
endif()

if(VEGAM_BUILD_EXAMPLES)
  add_executable(vegam_example examples/jerk_limited_example.cpp)
  target_link_libraries(vegam_example PRIVATE vegam)
  add_executable(vegam_zuegig_example examples/zuegig_example.cpp)
  target_link_libraries(vegam_zuegig_example PRIVATE vegam)
endif()

# UR5e example with the dynamics and kinematics computed by Pinocchio (vegam
# itself does not depend on it). With the pip package `pin`, point
# CMAKE_PREFIX_PATH to <site-packages>/cmeel.prefix.
option(VEGAM_BUILD_PINOCCHIO_EXAMPLES "Build the Pinocchio (UR5e) example" OFF)
if(VEGAM_BUILD_PINOCCHIO_EXAMPLES)
  find_package(pinocchio REQUIRED)
  add_executable(vegam_ur5e_pinocchio examples/ur5e_pinocchio.cpp)
  target_link_libraries(vegam_ur5e_pinocchio PRIVATE vegam pinocchio::pinocchio)
  target_compile_definitions(vegam_ur5e_pinocchio PRIVATE
    VEGAM_UR5E_URDF="${CMAKE_CURRENT_SOURCE_DIR}/examples/ur5e/ur5e.urdf")
endif()

if(VEGAM_BUILD_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  vegam_find_nanobind()
  # NOMINSIZE: the bindings are optimized for speed like the library (by
  # default nanobind optimizes them for size).
  nanobind_add_module(_vegam NOMINSIZE
    bindings/python/module.cpp
    bindings/python/common.cpp
    bindings/python/paths.cpp
    bindings/python/parameterizers.cpp
    bindings/python/py_linear_constraint.cpp
    bindings/python/constraints.cpp
    bindings/python/algorithms.cpp
  )
  target_link_libraries(_vegam PRIVATE vegam_internal)
  # For internal headers in src/ that are not installed.
  target_include_directories(_vegam PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(_vegam PRIVATE VEGAM_VERSION="${PROJECT_VERSION}")
  if(SKBUILD)
    install(TARGETS _vegam LIBRARY DESTINATION vegam)
  endif()

  # Generate vegam/_vegam.pyi with nanobind stubgen by importing the built
  # extension (skipped when cross-compiling). Stage the extension in a
  # temporary vegam/ package with an empty __init__.py so stubgen records the
  # installed module names without running python/vegam/__init__.py or loading
  # a stale editable build.
  option(VEGAM_PYTHON_STUBS "Generate the type stubs of the Python extension" ON)
  if(VEGAM_PYTHON_STUBS AND NOT CMAKE_CROSSCOMPILING)
    execute_process(COMMAND ${Python_EXECUTABLE} -c "import numpy"
      RESULT_VARIABLE VEGAM_NUMPY_RESULT OUTPUT_QUIET ERROR_QUIET)
  endif()
  if(VEGAM_PYTHON_STUBS AND CMAKE_CROSSCOMPILING)
    message(STATUS "Cross-compiling: the type stubs of the Python extension are not generated")
  elseif(VEGAM_PYTHON_STUBS AND NOT VEGAM_NUMPY_RESULT EQUAL 0)
    message(STATUS "numpy is not installed for ${Python_EXECUTABLE}: the type stubs "
      "of the Python extension are not generated")
  elseif(VEGAM_PYTHON_STUBS)
    set(VEGAM_STUBGEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/stubgen)
    set(VEGAM_STUB ${VEGAM_STUBGEN_DIR}/stubs/vegam/_vegam.pyi)
    add_custom_target(vegam_python_stubgen_module
      COMMAND ${CMAKE_COMMAND} -E rm -rf ${VEGAM_STUBGEN_DIR}/module
      COMMAND ${CMAKE_COMMAND} -E make_directory ${VEGAM_STUBGEN_DIR}/module/vegam
      COMMAND ${CMAKE_COMMAND} -E touch ${VEGAM_STUBGEN_DIR}/module/vegam/__init__.py
      COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_vegam> ${VEGAM_STUBGEN_DIR}/module/vegam/
      DEPENDS _vegam
      VERBATIM)
    # The package directory is put first on sys.path (-i), not in PYTHONPATH:
    # pip's isolated build environment (with nanobind) is on PYTHONPATH.
    nanobind_add_stub(vegam_python_stubs
      MODULE vegam._vegam
      INCLUDE_PRIVATE
      OUTPUT ${VEGAM_STUB}
      PYTHON_PATH ${VEGAM_STUBGEN_DIR}/module
      PATTERN_FILE ${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/stubgen_patterns.txt
      DEPENDS _vegam vegam_python_stubgen_module
        ${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/stubgen_patterns.txt)
    if(SKBUILD)
      install(FILES ${VEGAM_STUB} DESTINATION vegam)
    endif()
  endif()
endif()

# WebAssembly module (bindings/wasm.cpp, embind): configure with emcmake, for
# example `emcmake cmake -S . -B build-wasm -DVEGAM_BUILD_WASM=ON`. It writes
# vegam.js (an ES module exporting the factory `createVegam`) and vegam.wasm
# to <build>/wasm. See docs/wasm.md.
option(VEGAM_BUILD_WASM "Build the WebAssembly module (requires Emscripten)" OFF)
if(VEGAM_BUILD_WASM)
  if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "VEGAM_BUILD_WASM requires the Emscripten toolchain (emcmake cmake ...)")
  endif()
  # Native WebAssembly exceptions (paths, constraints, and evaluation throw on invalid input) and
  # 128-bit SIMD for the solver kernels: both are supported by every current
  # browser and by Node.js 18+. PUBLIC, since exception handling must match in
  # every object linked into the module.
  option(VEGAM_WASM_SIMD "Compile the WebAssembly module with 128-bit SIMD" ON)
  target_compile_options(vegam PUBLIC -fwasm-exceptions)
  if(VEGAM_WASM_SIMD)
    target_compile_options(vegam PUBLIC -msimd128)
  endif()
  add_executable(vegam_wasm bindings/wasm.cpp)
  target_link_libraries(vegam_wasm PRIVATE vegam)
  target_compile_definitions(vegam_wasm PRIVATE VEGAM_VERSION="${PROJECT_VERSION}")
  target_link_options(vegam_wasm PRIVATE
    -lembind -fwasm-exceptions
    -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createVegam
    -sENVIRONMENT=web,worker,node
    -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=1MB
    $<$<NOT:$<CONFIG:Debug>>:-O3>)
  set_target_properties(vegam_wasm PROPERTIES
    OUTPUT_NAME vegam
    SUFFIX ".js"
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/wasm)
  add_custom_command(TARGET vegam_wasm POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${CMAKE_CURRENT_SOURCE_DIR}/bindings/wasm/vegam.d.ts
      ${CMAKE_CURRENT_BINARY_DIR}/wasm/vegam.d.ts)
endif()

if(VEGAM_INSTALL AND NOT SKBUILD)
  install(TARGETS vegam EXPORT vegamTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  if(VEGAM_EIGEN_BUNDLED)
    # The downloaded Eigen headers, under include/vegam so that they never
    # shadow another Eigen installed to the same prefix.
    install(TARGETS vegam_eigen EXPORT vegamTargets)
    install(DIRECTORY ${eigen_SOURCE_DIR}/Eigen
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/vegam/eigen3)
    install(FILES ${eigen_SOURCE_DIR}/COPYING.MPL2
      DESTINATION ${CMAKE_INSTALL_DOCDIR} RENAME Eigen-COPYING.MPL2)
  endif()
  install(FILES package.xml DESTINATION ${CMAKE_INSTALL_DATADIR}/vegam)
  install(FILES LICENSE-APACHE LICENSE-MIT NOTICE DESTINATION ${CMAKE_INSTALL_DOCDIR})
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/vegam/version.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/vegam)
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT vegamTargets NAMESPACE vegam::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vegam)
  include(CMakePackageConfigHelpers)
  configure_package_config_file(cmake/vegamConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/vegamConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vegam)
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/vegamConfigVersion.cmake
    COMPATIBILITY SameMinorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/vegamConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/vegamConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vegam)
  if(VEGAM_TOP_LEVEL)
    include(cmake/VegamCPack.cmake)
  endif()
endif()
