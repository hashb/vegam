#!/usr/bin/env bash
# Install the Eigen headers and its CMake package (find_package(Eigen3)) to a
# prefix, from the release tarball. Used to build the wheels, inside the
# manylinux containers and on the macOS and Windows runners:
#
#   tools/install_eigen.sh <prefix> [version]
#
# then point CMake to it with CMAKE_PREFIX_PATH=<prefix>.
set -euo pipefail

prefix="${1:?usage: $0 <prefix> [version]}"
version="${2:-${EIGEN_VERSION:-3.4.0}}"

if [ -f "${prefix}/share/eigen3/cmake/Eigen3Config.cmake" ]; then
  echo "Eigen is already installed in ${prefix}"
  exit 0
fi

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
curl -fsSL --retry 5 -o "${work}/eigen.tar.gz" \
  "https://gitlab.com/libeigen/eigen/-/archive/${version}/eigen-${version}.tar.gz"
tar xzf "${work}/eigen.tar.gz" -C "${work}"
# Only the headers and the CMake package are installed. No Fortran: Eigen's
# optional BLAS would otherwise pick up a gfortran (the MinGW one of the
# Windows runners fails with the MSVC linker flags).
cmake -S "${work}/eigen-${version}" -B "${work}/build" \
  -DCMAKE_INSTALL_PREFIX="${prefix}" \
  -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF -DEIGEN_BUILD_PKGCONFIG=OFF \
  -DEIGEN_BUILD_BLAS=OFF -DEIGEN_BUILD_LAPACK=OFF -DEIGEN_BUILD_DEMOS=OFF \
  -DCMAKE_Fortran_COMPILER=NOTFOUND
cmake --install "${work}/build"
