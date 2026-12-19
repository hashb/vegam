# Working on vegam

You'll need a C++17 compiler. Run the commands below from the repository
root. For Python builds, `pip install .` and `uv build` fetch CMake and
Ninja if needed.

## C++ tests

Install CMake 3.18 or later and a build tool such as Make, Ninja, or
Visual Studio.

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build -j 4
```

CMake uses installed dependencies when available. Otherwise it downloads
[pinned releases](cmake/VegamDependencies.cmake) and verifies their SHA-256
hashes.

| Dependency | Used for | Fallback |
| --- | --- | --- |
| Eigen 3.4 or 5.x | All builds | Eigen 3.4.0, installed under `include/vegam/eigen3` |
| GoogleTest | C++ tests | 1.17.0 |
| nanobind | Python bindings (`-DVEGAM_BUILD_PYTHON=ON`) | 3.1.0, requires Python 3.10+ headers |

For offline builds, install the dependencies or point CMake to local sources
with `-DFETCHCONTENT_SOURCE_DIR_EIGEN=/path/to/eigen` and the equivalent
`_GOOGLETEST` and `_NANOBIND` options. Use `-DVEGAM_FETCH_DEPENDENCIES=OFF`
to disable downloads or `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON` to use the
pinned Eigen release. Use `-DVEGAM_BUILD_TESTS=OFF` to skip GoogleTest and
the C++ tests.

To run just the planner tests, use
`build/tests/cpp/vegam_tests --gtest_filter='Planner.*'`.
For timing tests, configure with `-DVEGAM_BUILD_PERFORMANCE_TESTS=ON`,
rebuild, and run `ctest --test-dir build -L performance`.

The standalone [C++ and Python benchmarks](https://github.com/hashb/vegam-demos/tree/main/benchmarks)
live in `vegam-demos`. To benchmark this checkout, pass its path as
`VEGAM_SOURCE_DIR` when configuring the benchmark project.

## Rust bindings

Use stable Rust with Cargo and the C++ build tools above. Cargo builds
the planner with CMake. See the [Rust guide](docs/rust.md) for offline builds.

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run --example waypoints
```

## Python tests

```bash
pip install '.[test]'
python -m pytest tests/python
```

For the optional reference checks on Linux x86-64 with Python 3.12,
install `toppra==0.6.11` and `ruckig==0.19.4` before running pytest.
If you use an editable install, rebuild the extension after changing C++
code with `pip install -e . --no-build-isolation`. The test suite checks
for stale builds. Run `tools/coverage.sh` for C++ and Python coverage.

## Documentation and examples

The [getting started guide](docs/getting-started.md#building-the-documentation)
explains how to build the docs. Configure CMake with
`-DVEGAM_BUILD_PINOCCHIO_EXAMPLES=ON` to build the C++ UR5e example.
For ROS 2, see the [example node](examples/ros2/vegam_ros_example/README.md).
Run `tools/ros2_ci.sh` in a ROS 2 environment to build and test both packages.

## API stability

From 1.0, the public C++ and Python APIs follow semantic versioning.
This includes the planner, options, results, constraints, paths, and
parameterizers. The solvers in `src/` are internal. Public algorithm classes
cannot be subclassed, and the C++ ABI may change in minor releases.

## Releasing

Releases are tagged by the **Wheels** workflow, never by hand: it creates
the `v<version>` tag only after every check passes, so a broken commit
cannot use up a version number. Pushing a tag yourself publishes nothing.

Set up trusted publishing for `pyvegam` on PyPI and TestPyPI using the
GitHub repository `hashb/vegam` and the workflow `wheels.yml`. Use the
`pypi` environment for PyPI and `testpypi` for TestPyPI. Configure a
required reviewer on the `pypi` environment to approve publication, and
let it deploy from `main`, where the release runs.

1. Update `VERSION`, `Cargo.toml`, both ROS package manifests, and
   `CHANGELOG.rst`, whose newest heading becomes `<version> (YYYY-MM-DD)`
   in place of `Forthcoming`. Run
   `python3 tools/check_versions.py --release <version>`, merge to `main`
   and wait for CI to pass.
2. Run **Wheels** on `main` with **Publish to TestPyPI** selected. Check
   that the uploaded version installs and imports as `vegam` in a clean
   environment.
3. Run **Wheels** on `main` with **Release version** set to `<version>`.
   It checks that every version matches and CI passed on the push of that
   commit to `main`. The tag and the PyPI and crates.io versions must be
   unused. The sdist, all wheels and `cargo publish --dry-run` must succeed.
   It then pushes the tag and, after approval, publishes to PyPI.
4. Create the GitHub release from the existing tag.
5. From a clean checkout of the same tag, run `cargo publish --dry-run`.
   If verification succeeds, run `cargo publish` to publish `vegam` to
   crates.io. This step is manual.

To check a tag you push by hand, enable the pre-push hook once per clone:
`git config core.hooksPath tools/hooks`.

### Allowing only the workflow to create tags

A tag ruleset stops anyone, admins included, from pushing a `v*` tag. The
workflow's own token cannot bypass a ruleset, so it tags as a GitHub App:

1. Create a GitHub App (Settings > Developer settings > GitHub Apps > New
   GitHub App) with no webhook and only the repository permission
   **Contents: Read and write**. Install it on `hashb/vegam` only.
2. In Settings > Environments, create `release-tag`. Under **Deployment
   branches and tags**, allow only the branch `main`. Store the App's private
   key as the environment secret `TAG_APP_PRIVATE_KEY`. Only the `tag` job
   should reference this environment. Keep the key out of repository and
   organization secrets so other workflows cannot use the App's bypass.
3. Add the App's client ID as the repository Actions variable
   `RELEASE_APP_CLIENT_ID` (Settings > Secrets and variables > Actions).
4. Add a tag ruleset (Settings > Rules > Rulesets > New ruleset > New tag
   ruleset): enforcement **Active**, target pattern `v*`, rules **Restrict
   creations**, **Restrict updates** and **Restrict deletions**, and the App
   as the only entry under **Bypass list**.

To delete a tag the workflow created by mistake, disable the ruleset first.

## License of contributions

vegam is licensed under MIT OR Apache-2.0. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in vegam by
you, as defined in the Apache-2.0 license, shall be dual licensed under the
MIT License and the Apache License, Version 2.0, without any additional terms
or conditions.
