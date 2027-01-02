vegam_find_googletest()

add_executable(vegam_tests test_path.cpp test_end_states.cpp test_solvers.cpp test_toppra_lp.cpp test_algorithm.cpp
  test_quintic_ipm.cpp
  test_constraints.cpp test_constraint_cache.cpp test_robustness.cpp
  test_parameterizer_eval.cpp test_cobot_constraints.cpp
  test_limit_guarantees.cpp test_stationary.cpp test_planner.cpp test_zuegig.cpp
  test_zuegig_reach.cpp
  test_concurrency.cpp test_log.cpp test_tool_curve.cpp
  test_torque_curve.cpp test_limit_steps.cpp)
target_include_directories(vegam_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
find_package(Threads REQUIRED)
target_link_libraries(vegam_tests PRIVATE vegam_internal GTest::gtest_main Threads::Threads)
if(MSVC)
  # M_PI is only declared with _USE_MATH_DEFINES on MSVC.
  target_compile_definitions(vegam_tests PRIVATE _USE_MATH_DEFINES)
  target_compile_options(vegam_tests PRIVATE /utf-8 /bigobj)
endif()

option(VEGAM_BUILD_PERFORMANCE_TESTS "Include wall-clock performance tests" OFF)
if(VEGAM_BUILD_PERFORMANCE_TESTS)
  target_sources(vegam_tests PRIVATE test_performance.cpp)
endif()

# The option structs are aggregates: check that C++20 callers can use designated
# initializers (test_designated_init.cpp turns missing-field warnings into errors).
if("cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
  add_executable(vegam_cxx20_tests test_designated_init.cpp)
  target_compile_features(vegam_cxx20_tests PRIVATE cxx_std_20)
  target_link_libraries(vegam_cxx20_tests PRIVATE vegam GTest::gtest_main)
  if(MSVC)
    target_compile_options(vegam_cxx20_tests PRIVATE /utf-8 /bigobj)
  endif()
  if(WIN32 AND VEGAM_LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
      add_custom_command(TARGET vegam_cxx20_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:vegam> $<TARGET_RUNTIME_DLLS:vegam_cxx20_tests>
          $<TARGET_FILE_DIR:vegam_cxx20_tests>
        COMMAND_EXPAND_LISTS)
    else()
      add_custom_command(TARGET vegam_cxx20_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:vegam> $<TARGET_FILE_DIR:vegam_cxx20_tests>)
    endif()
  endif()
endif()

# Narrow target for the ThreadSanitizer job: compiles only the multithreaded
# tests instead of the whole test suite.
add_executable(vegam_tsan_tests EXCLUDE_FROM_ALL test_concurrency.cpp test_log.cpp)
target_include_directories(vegam_tsan_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(vegam_tsan_tests PRIVATE vegam_internal GTest::gtest_main Threads::Threads)
if(MSVC)
  target_compile_definitions(vegam_tsan_tests PRIVATE _USE_MATH_DEFINES)
  target_compile_options(vegam_tsan_tests PRIVATE /utf-8 /bigobj)
endif()

# Real-time evaluation test target: compiles the trajectory/path evaluation
# sources directly with EIGEN_RUNTIME_NO_MALLOC and an eigen_assert counter so
# both Eigen aligned_malloc and C++ operator new allocations are caught in
# Release, Debug, and sanitizer builds.
add_executable(vegam_rt_eval_tests
  test_rt_eval.cpp
  ${PROJECT_SOURCE_DIR}/src/geometric_path.cpp
  ${PROJECT_SOURCE_DIR}/src/geometric_path/piecewise_poly_path.cpp
  ${PROJECT_SOURCE_DIR}/src/geometric_path/smoothing.cpp
  ${PROJECT_SOURCE_DIR}/src/parameterizer.cpp
  ${PROJECT_SOURCE_DIR}/src/parameterizer/const_accel.cpp
  ${PROJECT_SOURCE_DIR}/src/parameterizer/cubic_spline.cpp
  ${PROJECT_SOURCE_DIR}/src/parameterizer/quintic_spline.cpp
  ${PROJECT_SOURCE_DIR}/src/parameterizer/stationary.cpp
)
target_include_directories(vegam_rt_eval_tests PRIVATE
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_BINARY_DIR}/include"
  "${PROJECT_SOURCE_DIR}/src"
)
target_link_libraries(vegam_rt_eval_tests PRIVATE ${VEGAM_EIGEN_TARGET} GTest::gtest_main)
if(MSVC)
  target_compile_options(vegam_rt_eval_tests PRIVATE /W3 /utf-8 /bigobj
    "/FI${CMAKE_CURRENT_SOURCE_DIR}/rt_eigen_assert.hpp")
else()
  target_compile_options(vegam_rt_eval_tests PRIVATE -Wall -Wextra -Wshadow
    -include "${CMAKE_CURRENT_SOURCE_DIR}/rt_eigen_assert.hpp")
endif()

get_target_property(vegam_type vegam TYPE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND vegam_type STREQUAL "SHARED_LIBRARY")
  add_test(NAME exported_symbols COMMAND ${PROJECT_SOURCE_DIR}/tools/check_exports.sh
    $<TARGET_FILE:vegam> $<TARGET_FILE:vegam_internal>)
endif()

include(GoogleTest)
if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  # Source scanning works without running the target binary.
  gtest_add_tests(TARGET vegam_tests TEST_LIST vegam_tests_TESTS)
  gtest_add_tests(TARGET vegam_rt_eval_tests)
  include(TestProperties.cmake)
  if(TARGET vegam_cxx20_tests)
    gtest_add_tests(TARGET vegam_cxx20_tests)
  endif()
else()
  # Discover each parameterized case individually, with its GoogleTest name.
  gtest_discover_tests(vegam_tests NO_PRETTY_VALUES DISCOVERY_MODE PRE_TEST)
  gtest_discover_tests(vegam_rt_eval_tests DISCOVERY_MODE PRE_TEST)
  if(TARGET vegam_cxx20_tests)
    gtest_discover_tests(vegam_cxx20_tests DISCOVERY_MODE PRE_TEST)
  endif()
  set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/TestProperties.cmake")
endif()
