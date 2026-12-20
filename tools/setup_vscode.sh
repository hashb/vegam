#!/usr/bin/env bash
# Set up VS Code C/C++ IntelliSense: configure a CMake build that exports
# compile_commands.json and point .vscode/c_cpp_properties.json at it, so the
# editor sees the same include paths (Eigen, GoogleTest, generated headers) and
# C++ standard as the build. Also writes the recommended extensions to
# .vscode/extensions.json and, if the `code` CLI is on PATH, installs the
# missing ones (set VEGAM_VSCODE_INSTALL=0 to skip).
# Usage: tools/setup_vscode.sh [BUILD_DIR] [-- EXTRA_CMAKE_ARGS...]
#   (default BUILD_DIR: build/vscode)
# Dependencies are resolved as for any build (see CONTRIBUTING.md): installed
# ones are used, otherwise the pinned releases are downloaded into BUILD_DIR.
# Rerun it after `git clean -x`, which removes both BUILD_DIR and .vscode.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)

build=build/vscode
if [ $# -gt 0 ] && [ "$1" != "--" ]; then
  build=$1
  shift
fi
[ "${1:-}" = "--" ] && shift
case $build in
  /*) ;;
  *) build=$root/$build ;;
esac

cmake -S "$root" -B "$build" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DVEGAM_BUILD_TESTS=ON -DVEGAM_BUILD_EXAMPLES=ON "$@"
test -f "$build/compile_commands.json"

# Paths inside the workspace are written relative to it, so that the
# configuration survives moving the checkout.
case $build in
  "$root"/*) ref="\${workspaceFolder}/${build#"$root"/}" ;;
  *) ref=$build ;;
esac

mkdir -p "$root/.vscode"
cat >"$root/.vscode/c_cpp_properties.json" <<EOF
{
    "configurations": [
        {
            "name": "vegam",
            // Written by tools/setup_vscode.sh: rerun it rather than editing.
            "compileCommands": "$ref/compile_commands.json",
            // Fallback for files the compilation database does not cover.
            "includePath": [
                "\${workspaceFolder}/include",
                "$ref/include",
                "\${workspaceFolder}/src"
            ],
            "cStandard": "c17",
            "cppStandard": "c++17"
        }
    ],
    "version": 4
}
EOF

echo "Wrote .vscode/c_cpp_properties.json using $build/compile_commands.json"

# C/C++ IntelliSense (with the configuration above) and CMake; Python with
# Ruff, which pyproject.toml configures. clangd is unwanted: its IntelliSense
# conflicts with the C/C++ extension's.
extensions=(
  ms-vscode.cpptools
  ms-vscode.cmake-tools
  ms-python.python
  charliermarsh.ruff
)
{
  echo '{'
  echo '    "recommendations": ['
  for i in "${!extensions[@]}"; do
    sep=,
    [ "$i" -eq $((${#extensions[@]} - 1)) ] && sep=
    echo "        \"${extensions[$i]}\"$sep"
  done
  echo '    ],'
  echo '    "unwantedRecommendations": ["llvm-vs-code-extensions.vscode-clangd"]'
  echo '}'
} >"$root/.vscode/extensions.json"
echo "Wrote .vscode/extensions.json"

if [ "${VEGAM_VSCODE_INSTALL:-1}" != 0 ] && command -v code >/dev/null; then
  installed=$(code --list-extensions | tr '[:upper:]' '[:lower:]')
  for ext in "${extensions[@]}"; do
    if ! grep -qxF "$(echo "$ext" | tr '[:upper:]' '[:lower:]')" <<<"$installed"; then
      code --install-extension "$ext"
    fi
  done
  echo "Recommended VS Code extensions are installed."
else
  echo "Install the recommended extensions from VS Code's Extensions view (@recommended)."
fi

echo "In VS Code, run 'C/C++: Reset IntelliSense Database' if errors remain."
