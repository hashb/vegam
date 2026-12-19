cmake_minimum_required(VERSION 3.18)
project(vegam_rust LANGUAGES CXX)

set(BUILD_SHARED_LIBS OFF)
add_subdirectory(../.. core)
target_sources(vegam PRIVATE bridge.cpp "${CXXBRIDGE_SOURCE}")
target_include_directories(vegam PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(vegam SYSTEM PRIVATE "${CXXBRIDGE_INCLUDE}")
install(TARGETS vegam ARCHIVE DESTINATION lib)
