#!/usr/bin/env bash
# Build, install and test the Python package, and build the docs, as the CI
# jobs do. Uses the python on the PATH (PYTHON overrides it).
#
# Usage: tools/ci/python.sh COMMAND [ARGS...]
#
#   test       Install pyvegam, reusing the CMake build in build/ so the C++
#              library is not compiled again, and run tests/python.
#   types      Type check with ty (tools/check_types.sh); ARGS are passed to
#              ty check. Needs pyvegam and ty installed.
#   sdist      Build the sdist into dist/, install it into a new virtual
#              environment and run the tests of the unpacked sdist with it.
#   docs       Install pyvegam with the docs requirements and build the docs
#              into docs/_build/html (warnings are errors). Set
#              VEGAM_DOCS_SKIP_VIZ=1 to reuse docs/_generated/static.
#
# BUILD_DIR overrides the build directory of test (default: build).

# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

python=${PYTHON:-python}

cmd_test() {
  run "$python" -m pip install -Cbuild-dir="${BUILD_DIR:-build}" .
  run "$python" -m pytest tests/python
}

cmd_types() {
  run env PYTHON="$python" tools/check_types.sh ${1+"$@"}
}

cmd_sdist() {
  rm -f dist/pyvegam-*.tar.gz
  if command -v pipx >/dev/null; then
    run pipx run build --sdist
  else
    run "$python" -m build --sdist
  fi
  local sdist venv=$tmp/sdist-venv
  sdist=$(echo dist/pyvegam-*.tar.gz)
  rm -rf "$venv" "$tmp"/pyvegam-*/
  run "$python" -m venv "$venv"
  run "$venv/bin/pip" install "$sdist" pytest scipy
  run tar xzf "$sdist" -C "$tmp"
  # From outside the checkout, so that the tests import the installed package.
  (cd "$tmp" && run env VEGAM_ALLOW_STALE_EXTENSION=1 "$venv/bin/python" -m pytest \
    "$tmp/$(basename "$sdist" .tar.gz)/tests/python" -q -p no:cacheprovider)
}

cmd_docs() {
  run "$python" -m pip install . -r docs/requirements.txt
  run "$python" -m sphinx -W --keep-going -b html docs docs/_build/html
}

dispatch ${1+"$@"}
