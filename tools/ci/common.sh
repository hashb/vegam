# shellcheck shell=bash disable=SC2034  # tmp and root are used by the scripts
# Sourced by the scripts in tools/ci. Each script takes a command, runs it
# from the repository root and echoes every command it runs, so a CI log
# shows the exact command lines and you can paste them, or the script call,
# into a local shell. The workflows install the tools (apt, uv, Emscripten,
# the Rust toolchain update); the scripts only build, test and check.

set -euo pipefail

# ${1+"$@"} in place of "$@" where there may be no arguments: Bash 3.2 (the
# macOS /bin/bash) treats an empty "$@" as unbound under set -u.

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"

# Scratch space for files that are not build trees: the runner's temporary
# directory in CI, the system's otherwise.
tmp=${RUNNER_TEMP:-${TMPDIR:-/tmp}}

# Echo a command, quoted, then run it.
run() {
  local quoted
  printf -v quoted '%q ' "$@"
  echo "+ ${quoted% }" >&2
  "$@"
}

# Resolve the Python executable path for uv (--python with a bare name like
# "python" searches .venv before PATH, whereas an explicit path targets the
# exact interpreter and yields a native path on Windows without CR/LF).
python_executable() {
  local py=${1:-${PYTHON:-$(command -v python || command -v python3 || echo python)}}
  "$py" -c 'import sys; sys.stdout.write(sys.executable)'
}

# Print an error (an annotation in GitHub Actions) and exit.
fail() {
  if [ -n "${GITHUB_ACTIONS:-}" ]; then
    echo "::error::$1" >&2
  else
    echo "error: $1" >&2
  fi
  exit 1
}

# Run the function cmd_<COMMAND> of the calling script with the remaining
# arguments, or print the script's header comment as its usage.
dispatch() {
  local script=${BASH_SOURCE[1]}
  local command=${1:-}
  local function=cmd_${command//-/_}
  if [ -z "$command" ] || ! declare -F "$function" >/dev/null; then
    # The comment block after the shebang, without its "# ".
    sed -n '2,/^$/s/^# \{0,1\}//p' "$script" >&2
    case $command in
      "" | -h | --help) exit 0 ;;
      *) echo "$(basename "$script"): unknown command '$command'" >&2; exit 2 ;;
    esac
  fi
  shift
  "$function" ${1+"$@"}
}
