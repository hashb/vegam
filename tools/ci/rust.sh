#!/usr/bin/env bash
# Check, build and test the Rust crate and its examples, as the CI jobs do.
#
# Usage: tools/ci/rust.sh COMMAND   (after tools/ci/install.sh rust)
#
#   lint        Check the formatting of the crate and of
#               examples/rust_project, and that the docs build as on docs.rs
#               (no CMake, Eigen or network access; warnings are errors).
#   clippy      Run clippy on all targets (warnings are errors) and package
#               the crate without verifying (cargo publish --dry-run runs in
#               rust.yml).
#   test        Run the tests and the ur5e example's tests, then build and
#               run every example in examples/.
#   test-lib    Run the library, integration, and doc tests without building
#               examples (used on macOS and Windows in CI).
#   standalone  Lint, test and run the standalone project
#               examples/rust_project.
#   package     Package the crate and build it from the package
#               (cargo publish --dry-run).

# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

cmd_lint() {
  run cargo fmt --check
  run cargo fmt --manifest-path examples/rust_project/Cargo.toml --check
  run env DOCS_RS=1 CMAKE=/nonexistent VEGAM_FETCH_DEPENDENCIES=OFF RUSTDOCFLAGS="-D warnings" \
    cargo doc --no-deps --target-dir "$tmp/docs-rs-target"
}

cmd_clippy() {
  run cargo clippy --release --all-targets -- -D warnings
  run cargo package --no-verify --target-dir "$tmp/package-target"
}

cmd_test() {
  if command -v cl.exe >/dev/null; then
    # Windows: put MSVC's linker ahead of Git Bash's link.exe.
    PATH="$(dirname "$(command -v cl.exe)"):$PATH"
  fi
  run cargo test --release
  run cargo test --release --example ur5e
  run cargo build --release --examples
  local source
  for source in examples/*.rs; do
    run cargo run --release --example "$(basename "$source" .rs)"
  done
}

cmd_test_lib() {
  if command -v cl.exe >/dev/null; then
    # Windows: put MSVC's linker ahead of Git Bash's link.exe.
    PATH="$(dirname "$(command -v cl.exe)"):$PATH"
  fi
  run cargo test --lib --tests
  run cargo test --doc
}

# Shares target/ with the crate, so the library is not built twice.
cmd_standalone() {
  export CARGO_TARGET_DIR="$root/target"
  cd examples/rust_project || exit
  run cargo clippy --release --all-targets -- -D warnings
  run cargo test --release
  run cargo run --release -- "$tmp/setpoints.csv"
}

cmd_package() {
  run cargo publish --dry-run
}

dispatch ${1+"$@"}
