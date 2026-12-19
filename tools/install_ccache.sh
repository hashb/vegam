#!/usr/bin/env bash
# Install ccache (the official binary, checksum verified) to a directory.
# Used to build the wheels: the C++ library does not depend on the Python
# version, so with ccache it is compiled once per platform instead of once
# per wheel. Inside the manylinux x86-64 containers (static binary) and on the
# macOS runners. The Linux aarch64 binary needs glibc
# 2.34, newer than the manylinux_2_28 containers, which install the ccache of
# EPEL instead (pyproject.toml).
#
#   tools/install_ccache.sh <bindir>
set -euo pipefail

bindir="${1:?usage: $0 <bindir>}"
version=4.12.1

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  name=linux-x86_64; ext=tar.xz
                 sha256=742e6a6e17c0a060046874eece2949b221c228e1119698a4c6e0b096cbc87152 ;;
  Darwin-*)      name=darwin; ext=tar.gz  # universal binary
                 sha256=4cc7353ecfb53102512c1affc09fd52600421c66b8abaeb071a3babd3bf8f530 ;;
  *) echo "install_ccache.sh: no ccache binary for $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
archive="${work}/ccache.${ext}"
curl -fsSL --retry 5 -o "${archive}" \
  "https://github.com/ccache/ccache/releases/download/v${version}/ccache-${version}-${name}.${ext}"
if command -v sha256sum >/dev/null; then
  actual="$(sha256sum "${archive}" | cut -d' ' -f1)"
else
  actual="$(shasum -a 256 "${archive}" | cut -d' ' -f1)"
fi
if [ "${actual}" != "${sha256}" ]; then
  echo "install_ccache.sh: checksum mismatch for ccache-${version}-${name}.${ext}" >&2
  exit 1
fi
tar xf "${archive}" -C "${work}"
mkdir -p "${bindir}"
cp "${work}/ccache-${version}-${name}"/ccache* "${bindir}/"
rm -f "${bindir}"/ccache.1
chmod +x "${bindir}"/ccache*
"${bindir}/ccache" --version | head -1
