#!/usr/bin/env bash
# Install the tools and dependencies of the CI jobs, at the versions CI uses.
#
# Usage: tools/ci/install.sh COMMAND...
#
#   cpp         Eigen and Ninja. Linux: both from apt. macOS and Windows:
#               Ninja with uv unless on the PATH, and `eigen`.
#   eigen       Linux: Eigen from apt. macOS and Windows: Eigen
#               EIGEN_VERSION (default 3.4.0) built from source into
#               $EIGEN_PREFIX (default: <temporary directory>/eigen),
#               skipped if already there, and CMAKE_PREFIX_PATH set to it.
#   msvc        Windows, after MSVC's environment is set up: CC=cl, CXX=cl
#               and CMAKE_GENERATOR=Ninja, so that CMake does not pick
#               MinGW's g++ or the slower Visual Studio generator.
#   rust        Update the stable Rust toolchain with rustup if rustc is
#               older than 1.94 (required by the Phyz dev-dependencies).
#   lint        clang-format and ruff with uv; clang-18, clang-tidy-18,
#               Eigen and Ninja from apt.
#   ruff        ruff with uv (Python-only lint runs).
#   pytest      pytest and scipy with uv.
#   references  toppra and ruckig with uv (the reference checks of the
#               Python tests), and check that both import.
#   ty          ty with uv.
#   docs        doxygen, Eigen, Ninja and EGL (for MuJoCo's headless
#               rendering) from apt.
#   emscripten  Emscripten EMSDK_VERSION (default 7.0.5) into $EMSDK
#               (default: <temporary directory>/emsdk).
#   ccache      ccache (tools/install_ccache.sh) into
#               <temporary directory>/ccache-bin, added to the PATH.
#
# Several commands can be given at once. In GitHub Actions, the variables and
# PATH entries that a command sets are also written to GITHUB_ENV and
# GITHUB_PATH for the later steps; locally, the script prints them for you to
# export. uv installs into the python on the PATH (PYTHON overrides it); apt
# uses sudo when not run as root.

# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

python=${PYTHON:-$(command -v python || command -v python3 || echo python)}

# The pinned versions.
clang_format_version=18.1.8
ruff_version=0.16.9
ty_version=1.5.0
toppra_version=0.6.11
ruckig_version=0.19.4
emsdk_version=${EMSDK_VERSION:-7.0.5}
eigen_version=${EIGEN_VERSION:-3.4.0}

os=${RUNNER_OS:-$(uname -s)}
case $os in
  Linux) os=Linux ;;
  macOS | Darwin) os=macOS ;;
  Windows | MINGW* | MSYS* | CYGWIN*) os=Windows ;;
esac

uv_pip_install() {
  run uv pip install --python "$(python_executable "$python")" "$@"
}

apt_updated=
apt_install() {
  local sudo=
  [ "$(id -u)" = 0 ] || sudo=sudo
  if [ -z "$apt_updated" ]; then
    run ${sudo:+"$sudo"} apt-get update
    apt_updated=1
  fi
  run ${sudo:+"$sudo"} apt-get install -y "$@"
}

# Set NAME=VALUE here and in the later steps of the job.
set_env() {
  export "$1=$2"
  if [ -n "${GITHUB_ENV:-}" ]; then
    echo "$1=$2" >>"$GITHUB_ENV"
  else
    echo "Set in your shell: export $1=$(printf '%q' "$2")"
  fi
}

# Put DIR first on the PATH here and in the later steps of the job.
add_path() {
  PATH="$1:$PATH"
  if [ -n "${GITHUB_PATH:-}" ]; then
    echo "$1" >>"$GITHUB_PATH"
  else
    echo "Set in your shell: export PATH=$(printf '%q' "$1"):\$PATH"
  fi
}

cmd_cpp() {
  if [ "$os" = Linux ]; then
    apt_install libeigen3-dev ninja-build
    return
  fi
  command -v ninja >/dev/null || uv_pip_install ninja
  cmd_eigen
}

cmd_eigen() {
  if [ "$os" = Linux ]; then
    apt_install libeigen3-dev
    return
  fi
  local prefix=${EIGEN_PREFIX:-$tmp/eigen}
  run tools/install_eigen.sh "$prefix" "$eigen_version"
  set_env CMAKE_PREFIX_PATH "$prefix"
}

cmd_msvc() {
  command -v cl.exe >/dev/null || fail "Set up MSVC's environment first (cl.exe is not on the PATH)."
  set_env CC cl
  set_env CXX cl
  set_env CMAKE_GENERATOR Ninja
}

cmd_rust() {
  if ! grep -Eq 'rustc (1\.(9[4-9]|[1-9][0-9]{2})|[2-9]\.)' <<<"$(rustc --version)"; then
    run rustup update stable --no-self-update
  fi
  run rustc --version
}

cmd_lint() {
  uv_pip_install "clang-format==$clang_format_version" "ruff==$ruff_version"
  apt_install libeigen3-dev ninja-build clang-18 clang-tidy-18
}

cmd_ruff() {
  uv_pip_install "ruff==$ruff_version"
}

cmd_pytest() {
  uv_pip_install pytest scipy
}

cmd_references() {
  uv_pip_install "toppra==$toppra_version" "ruckig==$ruckig_version"
  # The tests skip a reference that cannot load: fail here instead.
  run "$python" -c "import toppra, ruckig"
}

cmd_ty() {
  uv_pip_install "ty==$ty_version"
}

cmd_docs() {
  apt_install doxygen libeigen3-dev ninja-build libegl1 libgl1-mesa-dri libegl-mesa0
}

cmd_emscripten() {
  local dir=${EMSDK:-$tmp/emsdk}
  if [ ! -x "$dir/emsdk" ]; then
    run git clone --depth 1 https://github.com/emscripten-core/emsdk.git "$dir"
  fi
  run "$dir/emsdk" install "$emsdk_version"
  run "$dir/emsdk" activate "$emsdk_version"
  set_env EMSDK "$dir"
}

cmd_ccache() {
  run tools/install_ccache.sh "$tmp/ccache-bin"
  add_path "$tmp/ccache-bin"
}

[ $# -gt 0 ] || dispatch
for command in "$@"; do
  dispatch "$command"
done
