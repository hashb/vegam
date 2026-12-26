#!/usr/bin/env bash
# Line coverage of the C++ library (src, include, bindings) by the C++ and
# Python tests, and of the Python package by the Python tests.
# Usage: tools/coverage.sh [OUTPUT_DIR]   (default: coverage)
# Needs CMake, Ninja, GCC, uv and, in the active Python environment, gcovr,
# pytest, pytest-cov, scipy, nanobind, nanobind-backend and scikit-build-core. Installs the
# Python package (built with coverage) into that environment. Writes the
# reports to OUTPUT_DIR: cpp/index.html, cpp.xml, python/index.html and
# python.xml (Cobertura), and summary.md.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=$(mkdir -p "${1:-coverage}" && cd "${1:-coverage}" && pwd)
build=$out/build

# Debug, so that the lines map to the source.
cmake -S "$root" -B "$build/cpp" -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=g++ \
  -DVEGAM_BUILD_EXAMPLES=OFF -DCMAKE_CXX_FLAGS=--coverage
cmake --build "$build/cpp"
find "$build" -name '*.gcda' -delete
ctest --test-dir "$build/cpp" --output-on-failure --parallel 4

# The installed extension writes its counts next to its objects in $build/python.
python_exe=$(python -c 'import sys; sys.stdout.write(sys.executable)')
CXX=g++ uv pip install --python "$python_exe" "$root" --no-build-isolation --reinstall-package pyvegam \
  --quiet -Cbuild-dir="$build/python" -Ccmake.build-type=Debug -Ccmake.define.CMAKE_CXX_FLAGS=--coverage
(cd "$root" && python -m pytest tests/python -q -p no:cacheprovider --cov=vegam \
  --cov-report=html:"$out/python" --cov-report=xml:"$out/python.xml" --cov-report=term)

mkdir -p "$out/cpp"
# Tests that run threads leave a few racy counts (not -fprofile-update=atomic, which
# makes the tests 5 times slower): gcovr warns about them.
gcovr --root "$root" --filter "$root/src/" --filter "$root/include/" --filter "$root/bindings/" \
  --gcov-ignore-parse-errors=suspicious_hits.warn_once_per_file \
  --gcov-ignore-parse-errors=negative_hits.warn_once_per_file --html-details "$out/cpp/index.html" \
  --cobertura "$out/cpp.xml" --txt "$out/cpp.txt" --print-summary "$build" | tee "$out/cpp_summary.txt"

python - "$out" <<'PY'
import sys
import xml.etree.ElementTree as ET

out = sys.argv[1]
rows = []
for name, xml in (("C++ (src, include, bindings)", "cpp.xml"), ("Python (vegam)", "python.xml")):
    root = ET.parse(f"{out}/{xml}").getroot()
    rows.append(f"| {name} | {100 * float(root.get('line-rate')):.1f}% | {root.get('lines-covered')} / {root.get('lines-valid')} |")
with open(f"{out}/summary.md", "w") as f:
    f.write("## Line coverage\n\n| Code | Lines | Covered |\n|---|---|---|\n" + "\n".join(rows) + "\n")
print(open(f"{out}/summary.md").read())
PY
