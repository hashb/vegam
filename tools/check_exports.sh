#!/usr/bin/env bash
# Check that the shared library (Linux) exports the whole public API and nothing
# internal. A class or function is public when a header in include/vegam names it
# and it is not in vegam::detail or vegam::solver. Run by ctest as `exported_symbols`.
# Usage: tools/check_exports.sh LIBVEGAM_SO LIBVEGAM_INTERNAL_A [HEADERS_DIR]
# LIBVEGAM_INTERNAL_A is the static library of the same objects (vegam_internal).
set -euo pipefail
export LC_ALL=C
shared=$1
static=$2
headers=${3:-$(cd "$(dirname "$0")/../include/vegam" && pwd)}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

nm -D --defined-only "$shared" | awk '{ print $NF }' >"$tmp/exported"
# T: functions with external linkage that are neither inline nor templates.
nm --defined-only "$static" | awk '$2 == "T" { print $3 }' >"$tmp/defined"

python3 - "$headers" "$tmp" <<'PY'
import os
import re
import subprocess
import sys

headers_dir, tmp_dir = sys.argv[1], sys.argv[2]

COMMENT_OR_STR = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.S,
)
IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')

words = set()
for root, _, files in os.walk(headers_dir):
    for fname in files:
        path = os.path.join(root, fname)
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        # Strip C/C++ comments while preserving string/char literals.
        stripped = COMMENT_OR_STR.sub(
            lambda m: m.group(0) if m.group(0)[0] in '"\'' else ' ',
            text,
        )
        words.update(IDENT.findall(stripped))

PREFIX = re.compile(r'^_Z(?:Thn?[0-9]+_|Tvn?[0-9]+_n?[0-9]+_|TC|TV|TI|TS|TT|TH|GVZ|GV|Z)?')
STD_ABBREVS = ('St', 'Sa', 'Sb', 'Sd', 'Si', 'So', 'Ss')

def parse_components(sym):
    """Return (top_namespace_or_name, components) from an Itanium-mangled symbol."""
    m = PREFIX.match(sym)
    if not m:
        return None, []
    pos = m.end()
    if pos >= len(sym):
        return None, []
    nested = False
    if sym[pos] == 'N':
        nested = True
        pos += 1
        while pos < len(sym) and sym[pos] in 'VKRO':
            pos += 1
    if pos >= len(sym):
        return None, []
    if sym[pos:pos + 2] in STD_ABBREVS:
        return 'std', ['std']
    comps = []
    while pos < len(sym):
        if not sym[pos].isdigit():
            break
        end_digits = pos
        while end_digits < len(sym) and sym[end_digits].isdigit():
            end_digits += 1
        length = int(sym[pos:end_digits])
        if length <= 0 or end_digits + length > len(sym):
            break
        comps.append(sym[end_digits:end_digits + length])
        pos = end_digits + length
        if not nested:
            break
        while pos < len(sym) and sym[pos] == 'B' and pos + 1 < len(sym) and sym[pos + 1].isdigit():
            b_start = pos + 1
            b_end = b_start
            while b_end < len(sym) and sym[b_end].isdigit():
                b_end += 1
            b_len = int(sym[b_start:b_end])
            if b_len <= 0 or b_end + b_len > len(sym):
                break
            pos = b_end + b_len
    if not comps:
        return None, []
    return comps[0], comps

def classify_vegam(comps):
    """Return 'public' or 'internal' for a symbol whose first component is 'vegam'."""
    rest = comps[1:]
    if not rest:
        return 'internal'
    ns = []
    target = None
    for comp in rest:
        if re.fullmatch(r'[a-z_]+', comp):
            ns.append(comp)
            target = comp
        else:
            target = comp
            break
    ns_prefix = ns[:-1] if ns and ns[-1] == target else ns
    if rest[0] in ('detail', 'solver') or any(p in ('detail', 'solver') for p in ns_prefix):
        return 'internal'
    if target is None or target not in words:
        return 'internal'
    return 'public'

def demangle(symbols):
    if not symbols:
        return []
    out = subprocess.check_output(['c++filt'], input='\n'.join(symbols) + '\n', text=True)
    return sorted(set(line for line in out.splitlines() if line))

def read_lines(name):
    with open(os.path.join(tmp_dir, name), 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def write_lines(name, lines):
    with open(os.path.join(tmp_dir, name), 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + '\n')

exported = read_lines('exported')
defined = read_lines('defined')

exp_public = []
leaked = []
for sym in exported:
    if not sym.startswith('_Z'):
        continue
    top, comps = parse_components(sym)
    if top == 'vegam':
        if classify_vegam(comps) == 'public':
            exp_public.append(sym)
        else:
            leaked.append(sym)
    elif top not in ('std', '__gnu_cxx'):
        leaked.append(sym)

def_public = []
for sym in defined:
    top, comps = parse_components(sym)
    if top == 'vegam' and classify_vegam(comps) == 'public':
        def_public.append(sym)

write_lines('exported_public', demangle(exp_public))
write_lines('leaked', demangle(leaked))
write_lines('defined_public', demangle(def_public))
PY

comm -23 "$tmp/defined_public" "$tmp/exported_public" >"$tmp/missing"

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
