#!/usr/bin/env bash
# Configure, build and test the C++ library with CMake, as the CI jobs do.
#
# Usage: tools/ci/cpp.sh COMMAND [ARGS...]
#
#   build [CMAKE_ARGS...]  Configure build/ with Ninja and the performance
#                          tests, add CMAKE_ARGS, and build everything,
#                          continuing past errors to report them all.
#   test                   Run the C++ tests of build/, then the performance
#                          tests on their own, then the example.
#   clang                  Build only the library in build-clang/ with
#                          clang++-18 and warnings as errors, and export
#                          compile_commands.json for tools/run_clang_tidy.sh.
#   asan                   Build and run the C++ tests in build-asan/ under
#                          AddressSanitizer and UndefinedBehaviorSanitizer.
#   tsan                   Build and run the concurrency tests in build-tsan/
#                          under ThreadSanitizer.
#   wasm                   Build the WebAssembly module in build-wasm/ and
#                          smoke test it under Node.js. Needs emcmake on the
#                          PATH, or EMSDK set to an activated emsdk.
#
# BUILD_DIR overrides the build directory of build and test (default: build).
# CXX, CMAKE_GENERATOR and CMAKE_PREFIX_PATH from the environment are used.
# For clang, CLANG_CXX overrides the compiler (default: clang++-18).

# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

build_dir=${BUILD_DIR:-build}

cmd_build() {
  run cmake -S . -B "$build_dir" -G Ninja -DVEGAM_BUILD_PERFORMANCE_TESTS=ON ${1+"$@"}
  run cmake --build "$build_dir" -- -k 0
}

cmd_test() {
  run ctest --test-dir "$build_dir" -LE performance --output-on-failure --parallel 4
  run ctest --test-dir "$build_dir" -L performance --no-tests=error --output-on-failure
  run "$build_dir/vegam_example"
}

# GCC -Werror is checked by `build` on Linux in CI; -Werror is PRIVATE to the
# library target, so the tests and examples need not be built here.
cmd_clang() {
  run cmake -S . -B build-clang -G Ninja -DCMAKE_CXX_COMPILER="${CLANG_CXX:-clang++-18}" \
    -DVEGAM_WARNINGS_AS_ERRORS=ON -DVEGAM_BUILD_TESTS=OFF -DVEGAM_BUILD_EXAMPLES=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  run cmake --build build-clang
}

# Configure DIR with the sanitizer FLAGS (-O1, assertions off), then build
# TARGETS (default: all).
sanitizer_build() {
  local dir=$1 flags=$2
  shift 2
  run cmake -S . -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DVEGAM_BUILD_EXAMPLES=OFF -DCMAKE_DISABLE_FIND_PACKAGE_GTest=ON \
    -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O1 -g1 -DNDEBUG" \
    -DCMAKE_CXX_FLAGS="$flags -fno-omit-frame-pointer"
  if [ $# -gt 0 ]; then
    run cmake --build "$dir" --target "$@"
  else
    run cmake --build "$dir"
  fi
}

cmd_asan() {
  sanitizer_build build-asan "-fsanitize=address,undefined -fno-sanitize-recover=undefined"
  run ctest --test-dir build-asan --output-on-failure --parallel 4
}

# The tests that run solves and the log handler concurrently.
cmd_tsan() {
  sanitizer_build build-tsan "-fsanitize=thread" vegam_tsan_tests
  run env TSAN_OPTIONS="${TSAN_OPTIONS:-halt_on_error=1 second_deadlock_stack=1}" \
    build-tsan/tests/cpp/vegam_tsan_tests
}

# Eigen is downloaded: Emscripten does not see the system's.
cmd_wasm() {
  if ! command -v emcmake >/dev/null; then
    [ -n "${EMSDK:-}" ] || fail "emcmake is not on the PATH and EMSDK is not set."
    set +u  # emsdk_env.sh reads unset variables
    # shellcheck source=/dev/null
    source "$EMSDK/emsdk_env.sh" >/dev/null
    set -u
  fi
  run emcmake cmake -S . -B build-wasm -DVEGAM_BUILD_WASM=ON \
    -DVEGAM_BUILD_TESTS=OFF -DVEGAM_BUILD_EXAMPLES=OFF -DVEGAM_INSTALL=OFF
  run cmake --build build-wasm --parallel 4
  run node tests/wasm/smoke.mjs build-wasm/wasm/vegam.js
}

dispatch ${1+"$@"}
