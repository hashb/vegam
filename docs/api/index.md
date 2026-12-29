# API reference

Exact signatures and member documentation across vegam's language bindings.
For conceptual explanations and task-oriented recipes, start in
[Core concepts](../concepts.md) or the [User guide](../guide/paths.md).

- **[Python API](python.rst)** — `vegam`, `vegam.algorithm`,
  `vegam.constraint`, `vegam.parameterizer`, and `vegam.compat.toppra`.
- **[C++ API](cpp.rst)** — Doxygen reference for `<vegam/all.hpp>` and its
  component headers.
- **[Rust bindings](../rust.md)** — `vegam` crate guide (generate rustdoc with
  `cargo doc --no-deps --open`).
- **[WebAssembly bindings](../wasm.md)** — Emscripten embind module reference.
- **[ROS 2 integration](../cpp-examples.md#ros-2-integration)** — example
  `JointTrajectory` publisher node and `find_package(vegam)` setup.

## Quick lookup

| Concept | Python | C++ |
|---|---|---|
| One-call planning | {py:func}`vegam.plan` | `vegam::plan` |
| Solvers | {py:class}`vegam.algorithm.TOPPRA`, {py:class}`vegam.algorithm.TOPPRA3`, {py:class}`vegam.algorithm.CertTOPP` | `vegam::algorithm::TOPPRA`, `vegam::algorithm::TOPPRA3`, `vegam::algorithm::CertTOPP` |
| Paths | {py:class}`vegam.SplineInterpolator`, {py:class}`vegam.BlendedPath` | `vegam::PiecewisePolyPath` |
| Constraints | {py:mod}`vegam.constraint` | `vegam::constraint` |
| Output trajectories | {py:mod}`vegam.parameterizer` | `vegam::parameterizer` |
