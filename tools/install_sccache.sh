#!/usr/bin/env bash
# Install sccache (the official static linux-musl binary, checksum verified) to
# a directory. Used inside the manylinux containers when building wheels: the
# C++ library does not depend on the Python version, so with sccache it is
# compiled once per platform instead of once per wheel. On macOS and Windows,
# wheels.yml uses mozilla-actions/sccache-action.
#
#   tools/install_sccache.sh <bindir>
set -euo pipefail

bindir="${1:?usage: $0 <bindir>}"
version=0.22.0

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  target=x86_64-unknown-linux-musl
                 sha256=4b3f16ecc0fb2062961848ec79443fe1a925be80b9d1f9a6985a4fbd839e357c ;;
  Linux-aarch64) target=aarch64-unknown-linux-musl
                 sha256=cacd62d3ca19167f6ab9a0aeb571bef7b1da368ef008817f3f40074ffa5aceb0 ;;
  *) echo "install_sccache.sh: no sccache binary for $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

name="sccache-v${version}-${target}"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
archive="${work}/${name}.tar.gz"
curl -fsSL --retry 5 -o "${archive}" \
  "https://github.com/mozilla/sccache/releases/download/v${version}/${name}.tar.gz"
if command -v sha256sum >/dev/null; then
  actual="$(sha256sum "${archive}" | cut -d' ' -f1)"
else
  actual="$(shasum -a 256 "${archive}" | cut -d' ' -f1)"
fi
if [ "${actual}" != "${sha256}" ]; then
  echo "install_sccache.sh: checksum mismatch for ${name}.tar.gz" >&2
  exit 1
fi
tar xzf "${archive}" -C "${work}"
mkdir -p "${bindir}"
cp "${work}/${name}/sccache" "${bindir}/sccache"
chmod +x "${bindir}/sccache"
"${bindir}/sccache" --version | head -1
