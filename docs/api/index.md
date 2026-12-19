# API reference

vegam exposes the same core abstractions in C++ and Python, with high-level
planner bindings in Rust and WebAssembly.

- **[Python API](python.rst)** — `vegam`, `vegam.algorithm`,
  `vegam.constraint`, `vegam.parameterizer`, and `vegam.compat.toppra`.
- **[C++ API](cpp.rst)** — Doxygen reference for `<vegam/all.hpp>` and its
  component headers.
- **[Rust bindings](../rust.md)** — `vegam` crate guide (generate rustdoc with
  `cargo doc --no-deps --open`).
- **[WebAssembly bindings](../wasm.md)** — Emscripten embind module reference.

## Quick lookup

| Concept | Python | C++ |
|---|---|---|
| One-call planning | {py:func}`vegam.plan` | `vegam::plan` |
| Solvers | {py:class}`vegam.algorithm.TOPPRA`, {py:class}`vegam.algorithm.TOPPRA3` | `vegam::algorithm::TOPPRA`, `vegam::algorithm::TOPPRA3` |
| Paths | {py:class}`vegam.SplineInterpolator`, {py:class}`vegam.BlendedPath` | `vegam::PiecewisePolyPath` |
| Constraints | {py:mod}`vegam.constraint` | `vegam::constraint` |
| Output trajectories | {py:mod}`vegam.parameterizer` | `vegam::parameterizer` |
