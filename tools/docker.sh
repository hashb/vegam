#!/usr/bin/env bash
# Run development tasks in Docker, without installing their tools. Containers
# run as the current user, so the files they write in the checkout are yours.
#
# Usage: tools/docker.sh COMMAND [ARGS...]
#
#   serve_docs [PORT]  Build the docs of this checkout, serve them on
#                      http://localhost:PORT (default: 8000), and rebuild them
#                      and reload the browser when the docs, the examples or
#                      the code change. Restart it after changing VERSION,
#                      CMakeLists.txt, pyproject.toml or docs/requirements.txt.
#                      Ctrl-C stops it.
#
# The build files are in build/docker-docs/ (delete it for a clean build).

# shellcheck source-path=SCRIPTDIR source=ci/common.sh
source "$(dirname "$0")/ci/common.sh"

docs_build=build/docker-docs
# The sources of the vegam package, and what the diagram data also depends on.
package_sources=(bindings cmake include python src)
viz_sources=(examples docs/viz)

cmd_serve_docs() {
  local port=${1:-8000} tty=
  [ "$(id -u)" != 0 ] || fail "Run this as your own user, not as root: it writes files in the checkout."
  command -v docker >/dev/null || fail "docker is not on the PATH."
  if [ -t 0 ] && [ -t 1 ]; then tty=1; fi
  run docker build -t vegam-docs -f tools/docker/docs.Dockerfile .
  # The checkout has the same path as on the host, so that the paths in the
  # warnings can be opened. docs/worker is not part of the docs, and its
  # node_modules is slow to watch: hide it.
  run docker run --rm --init ${tty:+-it} --user "$(id -u):$(id -g)" \
    -v "$root:$root" --tmpfs "$root/docs/worker" -w "$root" \
    -p "127.0.0.1:$port:$port" \
    vegam-docs tools/docker.sh serve_docs_inside "$port"
}

# The commands below run in the container.

cmd_serve_docs_inside() {
  local port=$1 dir watch=()
  for dir in "${package_sources[@]}" examples; do
    watch+=(--watch "$dir")
  done
  # sphinx-autobuild makes pages connect to the address it listens on to reload
  # them, so it has to be localhost, which Docker cannot publish: forward the
  # address of the container to it.
  socat "TCP-LISTEN:$port,bind=$(hostname),fork,reuseaddr" "TCP:127.0.0.1:$port" 2>/dev/null &
  # docs_prebuild writes the diagram data, only when needed: conf.py need not.
  # The ignored directories are written by the build. Poll for changes: Docker on
  # macOS reports a change a second time when the build reads the file, which
  # would build everything twice.
  WATCHFILES_FORCE_POLLING=1 VEGAM_DOCS_SKIP_VIZ=1 run exec sphinx-autobuild --host localhost --port "$port" \
    --pre-build "tools/docker.sh docs_prebuild" "${watch[@]}" \
    --ignore "$root/docs/_build" --ignore "$root/docs/_doxygen" --ignore "$root/docs/_generated" \
    --re-ignore '/__pycache__(/|$)' --re-ignore '/python/vegam/_vegam\.' \
    -b html -d "$docs_build/doctrees" docs "$docs_build/html"
}

# Whether a file in the directories $2... changed since the stamp file $1.
changed_since() {
  local stamp=$1
  shift
  [ ! -e "$stamp" ] || [ -n "$(find "$@" -name __pycache__ -prune -o -newer "$stamp" -print -quit)" ]
}

# Install vegam and compute the diagram data if their sources changed since the
# last time in this container. A stamp has the time before its step, so that a
# change made during the step is not missed.
cmd_docs_prebuild() {
  local package=/tmp/package.stamp viz=/tmp/viz.stamp
  if changed_since "$package" "${package_sources[@]}"; then
    touch "$package.new"
    run uv pip install --python "$(python_executable python)" --no-deps --no-build-isolation \
      --reinstall-package pyvegam -Cbuild-dir="$docs_build/cmake" .
    mv "$package.new" "$package"
    rm -f "$viz"
  fi
  if [ ! -d docs/_generated/static/viz-data ] || changed_since "$viz" "${viz_sources[@]}"; then
    touch "$viz.new"
    run python docs/viz/generate.py docs/_generated/static
    mv "$viz.new" "$viz"
  fi
}

dispatch ${1+"$@"}
