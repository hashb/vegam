#!/usr/bin/env bash
# Check that the shared library (Linux) exports the whole public API and nothing
# internal. A class or function is public when a header in include/vegam names it
# and it is not in vegam::detail. Run by ctest as `exported_symbols`.
# Usage: tools/check_exports.sh LIBVEGAM_SO LIBVEGAM_INTERNAL_A
# LIBVEGAM_INTERNAL_A is the static library of the same objects (vegam_internal).
set -euo pipefail
export LC_ALL=C
headers=$(cd "$(dirname "$0")/../include/vegam" && pwd)
shared=$1
static=$2

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
grep -rhoE '[A-Za-z_][A-Za-z0-9_]*' "$headers" | sort -u >"$tmp/words"

# Keep the vegam symbols of stdin (mangled) that are `public` or `internal`, demangled.
# The symbol belongs to the first name after the vegam:: namespaces.
select_symbols() {
  { grep -E '^_Z[A-Z]*[0-9]*(N[VKRO]*)?5vegam' || true; } | c++filt | awk -v want="$1" '
    NR == FNR { words[$1]; next }
    match($0, /vegam::([a-z_]+::)*[A-Za-z0-9_]+/) {
      name = substr($0, RSTART, RLENGTH)
      internal = name ~ /^vegam::(detail|solver)::/
      sub(/.*::/, "", name)
      if (!(name in words)) internal = 1
      if (internal == (want == "internal")) print
    }' "$tmp/words" - | sort -u
}

nm -D --defined-only "$shared" | awk '{ print $NF }' >"$tmp/exported"
# T: functions with external linkage that are neither inline nor templates.
nm --defined-only "$static" | awk '$2 == "T" { print $3 }' >"$tmp/defined"
select_symbols public <"$tmp/exported" >"$tmp/exported_public"
{
  select_symbols internal <"$tmp/exported"
  # Other namespaces, except for instantiated templates of the standard library.
  { grep '^_Z' "$tmp/exported" || true; } | c++filt | { grep -vE 'vegam::|std::|__gnu_cxx::' || true; }
} >"$tmp/leaked"
select_symbols public <"$tmp/defined" | comm -23 - "$tmp/exported_public" >"$tmp/missing"

status=0
if [ ! -s "$tmp/exported_public" ]; then
  echo "No vegam symbols exported by $shared" >&2
  status=1
fi
if [ -s "$tmp/leaked" ]; then
  echo "Internal symbols exported by $shared:" >&2
  sed 's/^/  /' "$tmp/leaked" >&2
  status=1
fi
if [ -s "$tmp/missing" ]; then
  echo "Public, but not exported by $shared (add VEGAM_EXPORT):" >&2
  sed 's/^/  /' "$tmp/missing" >&2
  status=1
fi
[ "$status" -eq 0 ] && echo "$(wc -l <"$tmp/exported_public") public symbols exported, none internal."
exit "$status"
