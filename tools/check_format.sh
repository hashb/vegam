#!/usr/bin/env bash
# Check that the C++ code follows .clang-format and the Python code ruff format.
# Usage: tools/check_format.sh
# To fix them: git ls-files '*.cpp' '*.hpp' ':!src/algorithm/zuegig/**' | xargs clang-format -i && ruff format .
set -euo pipefail
git ls-files '*.cpp' '*.hpp' ':!src/algorithm/zuegig/**' | xargs clang-format --dry-run --Werror
ruff format --check .
