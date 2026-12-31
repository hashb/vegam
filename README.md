<div align="center">
  <h1 align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/hashb/vegam/main/docs/_static/vegam-logo-dark.svg">
      <img src="https://raw.githubusercontent.com/hashb/vegam/main/docs/_static/vegam-logo.svg" alt="vegam" height="72">
    </picture>
  </h1>
  <h3 align="center">
    Time-optimal path parameterization for robots.
  </h3>
  <p align="center">
    <strong>Fast. Smooth. Extensible.</strong>
  </p>
</div>
<p align="center">
  <a href="https://github.com/hashb/vegam/actions/workflows/ci.yml">
    <img src="https://github.com/hashb/vegam/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://docs.vegam.fyi/">
    <img src="https://github.com/hashb/vegam/actions/workflows/docs.yml/badge.svg" alt="Docs">
  </a>
  <a href="https://pypi.org/project/pyvegam/">
    <img src="https://img.shields.io/pypi/v/pyvegam.svg" alt="PyPI">
  </a>
  <a href="https://crates.io/crates/vegam">
    <img src="https://img.shields.io/crates/v/vegam.svg" alt="crates.io">
  </a>
  <a href="https://github.com/hashb/vegam/issues">
    <img src="https://img.shields.io/github/issues/hashb/vegam.svg" alt="Issues">
  </a>
  <a href="#license">
    <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="MIT OR Apache-2.0">
  </a>
</p>

> [!WARNING]
> Under active development. Expect breaking changes until version 0.1.0

vegam (VAY-gum, from Telugu వేగం, "speed") is a C++17 library 
(with Python, Rust, and WebAssembly bindings) for
time-optimal path parameterization (TOPP) of robot trajectories. Given a
geometric path $q(s)$ in joint space and kinematic or dynamic constraints,
vegam computes a rest-to-rest time parameterization $s(t)$ that minimizes
traversal duration while satisfying the constraints.

Building on [toppra](https://github.com/hungpham2511/toppra) (TOPP-RA), vegam
adds third-order constraints (joint jerk, Cartesian tool jerk, and joint torque
rate) via sequential linear programming (`TOPPRA3`), alongside joint velocity,
acceleration, and torque limits and Cartesian tool velocity and acceleration
limits. Its only C++ dependency is Eigen.

Documentation is published at [docs.vegam.fyi](https://docs.vegam.fyi/).


## Installation

For Python, install `pyvegam` from PyPI and import it as `vegam`. Wheels target
Python 3.10+ on Linux (x86-64 and aarch64), macOS (Apple silicon), and Windows
(x86-64).

```bash
uv pip install pyvegam
```

For other languages, see the documentation:

- **C++**: [Getting started](https://docs.vegam.fyi/getting-started.html#c) and
  [C++, Pinocchio, and ROS 2](https://docs.vegam.fyi/cpp-examples.html)
- **Rust**: [Rust bindings](https://docs.vegam.fyi/rust.html)
- **WebAssembly**: [WebAssembly](https://docs.vegam.fyi/wasm.html)


## Learn More

- [Getting started](https://docs.vegam.fyi/getting-started.html): plan your
  first trajectory in Python or C++
- [5-step Python tutorial](https://docs.vegam.fyi/tutorial.html): waypoints,
  jerk limits, blending, controller ticks, and diagnostics
- [Core concepts](https://docs.vegam.fyi/concepts.html) and
  [Constraints](https://docs.vegam.fyi/guide/constraints.html)
- [Examples](https://docs.vegam.fyi/examples.html) and the
  [MuJoCo UR5e gallery](https://docs.vegam.fyi/mujoco-examples.html)
- [Porting from toppra](https://docs.vegam.fyi/porting.html)
- [How vegam works](https://docs.vegam.fyi/guide/index.html) and
  [Research references](https://docs.vegam.fyi/references.html)


## Development

See [CONTRIBUTING.md](https://github.com/hashb/vegam/blob/main/CONTRIBUTING.md) for how to run the C++, Python, and
Rust tests and build the documentation. The standalone benchmarks
live in [vegam_demos](https://github.com/hashb/vegam_demos/tree/main/benchmarks).


## Citing vegam

If you use vegam in your research, please cite it. GitHub's "Cite this
repository" button (from [CITATION.cff](https://github.com/hashb/vegam/blob/main/CITATION.cff))
provides APA and BibTeX formats, or use:

```bibtex
@software{vegam,
  author  = {Chenna, Kautilya},
  title   = {vegam: Time-optimal path parameterization for robots},
  url     = {https://github.com/hashb/vegam},
  year    = {2026},
}
```

Please also cite [TOPP-RA](https://github.com/hungpham2511/toppra), on which
vegam builds:

```bibtex
@article{pham2018toppra,
  author  = {Pham, Hung and Pham, Quang-Cuong},
  title   = {A New Approach to Time-Optimal Path Parameterization Based on Reachability Analysis},
  journal = {IEEE Transactions on Robotics},
  volume  = {34},
  number  = {3},
  pages   = {645--659},
  year    = {2018},
  doi     = {10.1109/TRO.2018.2819195},
}
```


## License

vegam is licensed under either of

- [Apache License, Version 2.0](https://github.com/hashb/vegam/blob/main/LICENSE-APACHE)
- [MIT License](https://github.com/hashb/vegam/blob/main/LICENSE-MIT)

at your option.

Portions are derived from toppra, and some techniques follow ideas from
intrinsic-core; see [NOTICE](https://github.com/hashb/vegam/blob/main/NOTICE) for attribution.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in vegam by you, as defined in the Apache-2.0 license,
shall be dual licensed as above, without any additional terms or conditions.
