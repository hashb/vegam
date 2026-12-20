# A standalone project that uses vegam, the way your own code would.
#
# With vegam installed (cmake --install, or a package manager):
#   cmake -S examples/cpp_project -B build-example -DCMAKE_PREFIX_PATH=/path/to/vegam/install
# Or straight from a vegam checkout, without installing:
#   cmake -S examples/cpp_project -B build-example -DVEGAM_SOURCE_DIR=$PWD
# Then:
#   cmake --build build-example && ./build-example/plan_and_stream
cmake_minimum_required(VERSION 3.18)
project(vegam_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(VEGAM_SOURCE_DIR "" CACHE PATH "Build vegam from this checkout instead of find_package")
if(VEGAM_SOURCE_DIR)
  set(VEGAM_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
  set(VEGAM_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  add_subdirectory(${VEGAM_SOURCE_DIR} vegam EXCLUDE_FROM_ALL)
else()
  find_package(vegam REQUIRED)
endif()

add_executable(plan_and_stream main.cpp)
target_link_libraries(plan_and_stream PRIVATE vegam::vegam)
