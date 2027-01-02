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
  <a href="https://doi.org/10.5281/zenodo.25845258">
    <img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25845258-blue.svg" alt="DOI">
  </a>
</p>

> [!WARNING]
> Under active development. Expect breaking changes until version 0.1.0

vegam (VAY-gum, from Telugu వేగం, "speed") is a C++17 library for time-optimal path
parameterization (TOPP), with Python, Rust, and WebAssembly bindings. Given a geometric
path $q(s)$ in joint space, it computes the time parameterization $s(t)$, from rest to
rest or between [moving states](https://docs.vegam.fyi/stable/guide/end-states.html), that
minimizes the duration under kinematic and dynamic constraints.

- **Second-order constraints** (joint velocity, acceleration, and torque; tool velocity
  and acceleration) are solved with TOPP-RA, based on
  [toppra](https://github.com/hungpham2511/toppra).
- **Third-order constraints** (joint jerk, tool jerk, and joint torque rate) are solved
  with `TOPPRA3`, a nonlinear interior-point method inspired by
  [Chen & Ding (2026)](https://arxiv.org/abs/2612.21150).
- **Waypoint planning** without a fixed path builds on [Zuegig](https://github.com/hashb/zuegig_int) a fork of 
  [Ruckig](https://github.com/pantor/ruckig).

See also [references](https://docs.vegam.fyi/references.html) section.

Read the documentation at [docs.vegam.fyi](https://docs.vegam.fyi/).


## Installation

Prebuilt binaries are available on PYPI for Python >= 3.10 on Linux (x86-64 and aarch64), macOS (aarch64) and Windows (x86-64)

```bash
uv pip install pyvegam
```

PYPI package name of this project is `pyvegam`. There is another package called `vegam` which is not related to this project.

For all other languages:

- **C++**: [Getting started](https://docs.vegam.fyi/getting-started.html#c) and
  [C++, Pinocchio, and ROS 2](https://docs.vegam.fyi/cpp-examples.html)
- **Rust**: [Rust bindings](https://docs.vegam.fyi/rust.html)
- **WebAssembly**: [WebAssembly](https://docs.vegam.fyi/wasm.html)


## Learn More

- [Getting started](https://docs.vegam.fyi/getting-started.html): plan your
  first trajectory in Python or C++
- [Python tutorial](https://docs.vegam.fyi/tutorial.html): waypoints,
  jerk limits, corner blending, and controller cycles
- [Core concepts](https://docs.vegam.fyi/concepts.html) and
  [Constraints](https://docs.vegam.fyi/guide/constraints.html)
- [Examples](https://docs.vegam.fyi/examples.html) and the
  [MuJoCo UR5e gallery](https://docs.vegam.fyi/mujoco-examples.html)
- [Choosing a tool](https://docs.vegam.fyi/choosing-a-tool.html): vegam,
  toppra, Ruckig, or MoveIt 2, and [Porting from toppra](https://docs.vegam.fyi/porting.html)
- [How vegam works](https://docs.vegam.fyi/guide/index.html) and
  [Research references](https://docs.vegam.fyi/references.html)


## Development

See [CONTRIBUTING.md](https://github.com/hashb/vegam/blob/main/CONTRIBUTING.md) on how to run the C++, Python, and
Rust examples and tests.

## Citing vegam

If you use vegam in your research, please cite it as:

```bibtex
@software{vegam,
  author  = {Chenna, Kautilya},
  title   = {vegam: Time-optimal path parameterization for robots},
  url     = {https://github.com/hashb/vegam},
  doi     = {10.5281/zenodo.25845258},
  year    = {2026},
}
```

## License

vegam is licensed under either of [Apache License, Version 2.0](https://github.com/hashb/vegam/blob/main/LICENSE-APACHE) or [MIT License](https://github.com/hashb/vegam/blob/main/LICENSE-MIT) at your option. The [SPDX](https://spdx.dev/) license identifier for this project is `MIT OR Apache-2.0`.
See [NOTICE](https://github.com/hashb/vegam/blob/main/NOTICE) for more information.

If you use vegam, please let me know. I would love to hear your feedback!. Give the repo a star while you are at it :)
