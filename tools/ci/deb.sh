#!/usr/bin/env bash
# Build, verify, and test Ubuntu Debian packages (.deb) of the plain C++
# library (libvegam, headers, CMake package config, and licenses under /usr).
#
# Usage: tools/ci/deb.sh COMMAND [ARGS...]
#
#   build [ARCH]    Build and test vegam, then package
#                   dist/vegam_<version>_ubuntu<VERSION_ID>_<arch>.deb and
#                   verify its metadata and contents. ARCH is x86_64,
#                   x86_64-v3, or aarch64 (default: host uname -m).
#   test DEB_FILE   Install DEB_FILE into /usr (meant for CI or disposable
#                   containers, not host installs), build examples/cpp_project
#                   against the installed package, verify ldd resolves
#                   libvegam.so from /usr/lib/, and run plan_and_stream.

# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

cpu_supports_v3() {
  /lib64/ld-linux-x86-64.so.2 --help 2>/dev/null | grep -q 'x86-64-v3 (supported'
}

check_v3_runtime() {
  if cpu_supports_v3; then
    return 0
  fi
  if [ -n "${GITHUB_ACTIONS:-}" ]; then
    fail "CPU does not support x86-64-v3."
  fi
  echo "warning: CPU does not support x86-64-v3; skipping execution tests" >&2
  return 1
}

cmd_build() {
  local arch=${1:-$(uname -m)}
  local host_arch
  host_arch=$(uname -m)
  local -a cmake_args=()
  local can_run=true

  case $arch in
    x86_64)
      [ "$host_arch" = x86_64 ] || fail "Cannot build x86_64 .deb on $host_arch host."
      ;;
    x86_64-v3)
      [ "$host_arch" = x86_64 ] || fail "Cannot build x86_64-v3 .deb on $host_arch host."
      cmake_args+=(-DVEGAM_MARCH=x86-64-v3)
      check_v3_runtime || can_run=false
      ;;
    aarch64)
      [ "$host_arch" = aarch64 ] || fail "Cannot build aarch64 .deb on $host_arch host."
      ;;
    *)
      fail "Unknown architecture '$arch' (expected x86_64, x86_64-v3, or aarch64)."
      ;;
  esac

  local version ubuntu_version deb_name deb build_dir
  version=$(tr -d '[:space:]' <VERSION)
  [ -n "$version" ] || fail "VERSION file is empty."
  # shellcheck disable=SC1091
  ubuntu_version=$(. /etc/os-release && printf '%s' "${VERSION_ID:-}")
  [ -n "$ubuntu_version" ] || fail "Could not determine VERSION_ID from /etc/os-release."

  deb_name="vegam_${version}_ubuntu${ubuntu_version}_${arch}.deb"
  deb="$root/dist/$deb_name"
  build_dir="build-deb-${arch}"

  run cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr \
    -DBUILD_SHARED_LIBS=ON \
    -DVEGAM_FETCH_DEPENDENCIES=OFF \
    -DVEGAM_BUILD_TESTS=ON \
    -DVEGAM_BUILD_EXAMPLES=OFF \
    -DVEGAM_BUILD_PYTHON=OFF \
    ${cmake_args[@]+"${cmake_args[@]}"}
  run cmake --build "$build_dir"
  if [ "$can_run" = true ]; then
    run ctest --test-dir "$build_dir" --output-on-failure --parallel 4
  fi

  mkdir -p "$root/dist"
  rm -f "$deb"
  run cpack --config "$build_dir/CPackConfig.cmake" -G DEB -B "$root/dist" \
    -D "CPACK_DEBIAN_FILE_NAME=$deb_name"
  [ -f "$deb" ] || fail "Expected Debian package was not created: $deb"

  echo "Inspecting $deb"
  local info depends triggers contents targets
  info=$(dpkg-deb -I "$deb")
  echo "$info"

  depends=$(awk '/^ Depends:/ { print }' <<<"$info")
  grep -q 'libeigen3-dev' <<<"$depends" ||
    fail "Expected Depends to include libeigen3-dev (got: $depends)"
  grep -q 'libc6' <<<"$depends" ||
    fail "Expected Depends to include libc6 from shlibdeps (got: $depends)"
  grep -q 'libstdc++6' <<<"$depends" ||
    fail "Expected Depends to include libstdc++6 from shlibdeps (got: $depends)"

  triggers=$(dpkg-deb --info "$deb" triggers)
  grep -q '^activate-noawait ldconfig$' <<<"$triggers" ||
    fail "Expected triggers to contain 'activate-noawait ldconfig' (got: $triggers)"

  contents=$(dpkg-deb -c "$deb")
  local pattern
  for pattern in 'libvegam\.so' 'vegamConfig\.cmake' 'include/vegam/all\.hpp' \
    'include/vegam/version\.hpp' 'share/doc/vegam/LICENSE-MIT'; do
    grep -q "$pattern" <<<"$contents" ||
      fail "Expected package contents to match '$pattern'"
  done

  targets=$(dpkg-deb --fsys-tarfile "$deb" | tar -xOf - --wildcards '*/vegamTargets.cmake')
  if [ "$arch" = x86_64-v3 ]; then
    grep -q -- '-march=x86-64-v3' <<<"$targets" ||
      fail "Expected vegamTargets.cmake to propagate -march=x86-64-v3"
  else
    if grep -q -- '-march=' <<<"$targets"; then
      fail "Did not expect vegamTargets.cmake for $arch to contain -march="
    fi
  fi

  echo "Verified $deb"
}

cmd_test() {
  local deb=${1:?usage: deb.sh test DEB_FILE}
  [ -f "$deb" ] || fail "Debian package not found: $deb"
  local deb_path
  deb_path=$(realpath "$deb")

  local can_run=true
  case $(basename "$deb_path") in
    *_x86_64-v3.deb)
      check_v3_runtime || can_run=false
      ;;
  esac

  local sudo=
  [ "$(id -u)" = 0 ] || sudo=sudo
  run ${sudo:+"$sudo"} env DEBIAN_FRONTEND=noninteractive apt-get install -y --reinstall "$deb_path"

  local consumer="$tmp/deb-consumer"
  rm -rf "$consumer"
  run cmake -S examples/cpp_project -B "$consumer" -G Ninja
  run cmake --build "$consumer"

  local ldd_out
  ldd_out=$(ldd "$consumer/plan_and_stream")
  echo "$ldd_out"
  grep -qE 'libvegam\.so.*=> (/usr)?/lib/' <<<"$ldd_out" ||
    fail "plan_and_stream did not link against libvegam.so in /usr/lib/ or /lib/"

  if [ "$can_run" = true ]; then
    run "$consumer/plan_and_stream" "$tmp/setpoints.csv"
  fi
}

dispatch ${1+"$@"}
