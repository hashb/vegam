# API reference

- [Python](python.rst)
- [C++](cpp.rst)
- Rust: run `cargo doc --no-deps --open` in a checkout, or see the
  [guide](../rust.md)
- [WebAssembly](../wasm.md)

| To | Python | C++ |
|---|---|---|
| Plan along a path | {py:func}`vegam.plan` | `vegam::plan` |
| Plan through waypoints | {py:func}`vegam.plan_waypoints` | `vegam::planWaypoints` |
| Build a path | {py:class}`vegam.SplineInterpolator`, {py:class}`vegam.BlendedPath` | `vegam::PiecewisePolyPath` |
| Set limits | {py:mod}`vegam.constraint` | `vegam::constraint` |
| Read a trajectory | {py:mod}`vegam.parameterizer` | `vegam::parameterizer` |
| Look inside the solver | {py:class}`vegam.algorithm.TOPPRA`, {py:class}`vegam.algorithm.TOPPRA3` | `vegam::algorithm::TOPPRA`, `vegam::algorithm::TOPPRA3` |
