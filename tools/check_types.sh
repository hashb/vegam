#!/bin/sh
# Type check the Python package, tests, examples and docs with ty, against the
# installed pyvegam (settings: [tool.ty] in pyproject.toml).
# Usage: uv pip install . ty==1.5.0 && tools/check_types.sh [ty check options]
# PYTHON selects the interpreter that has pyvegam (default: python).
set -eu
cd "$(dirname "$0")/.."
python=${PYTHON:-python}
# ty reads the package from python/vegam, which lacks the stub of the compiled
# extension: copy the one generated at build time (gitignored).
stub=$("$python" -c 'import os, vegam._vegam as m; print(os.path.join(os.path.dirname(m.__file__), "_vegam.pyi"))')
if [ ! -f "$stub" ]; then
  echo "check_types: no $stub. Build pyvegam with numpy installed to generate it." >&2
  exit 1
fi
if [ "$(realpath "$stub")" != "$(realpath python/vegam/_vegam.pyi 2>/dev/null || true)" ]; then
  cp "$stub" python/vegam/_vegam.pyi
fi
exec ty check --python "$("$python" -c 'import sys; print(sys.prefix)')" "$@"
