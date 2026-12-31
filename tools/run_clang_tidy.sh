#!/usr/bin/env bash
# Run clang-tidy (.clang-tidy) on the library sources.
# Usage: tools/run_clang_tidy.sh BUILD_DIR [CLANG_TIDY]
# BUILD_DIR must have been configured with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON.
set -euo pipefail
build=$1
binary=${2:-clang-tidy}
git ls-files 'src/*.cpp' ':!src/algorithm/zuegig/**' |
  xargs -P "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)" -n 1 "$binary" -p "$build" --quiet
