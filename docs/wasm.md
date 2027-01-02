# WebAssembly

vegam builds to a WebAssembly ES module with embind bindings (`bindings/wasm.cpp`) for browsers, web
workers, and Node.js. It has paths, joint velocity, acceleration, and jerk constraints, Cartesian tool
constraints, both planners, and trajectory sampling. Torque and custom constraints are not bound.

## Build

Install the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html)
(CI uses 7.0.5), then run:

```bash
source /path/to/emsdk/emsdk_env.sh
emcmake cmake -S . -B build-wasm -DVEGAM_BUILD_WASM=ON \
  -DVEGAM_BUILD_TESTS=OFF -DVEGAM_BUILD_EXAMPLES=OFF -DVEGAM_INSTALL=OFF
cmake --build build-wasm --parallel
node tests/wasm/smoke.mjs build-wasm/wasm/vegam.js
```

This writes `vegam.js` (about 55 KB) and `vegam.wasm` (about 1.8 MB, or 580 KB gzipped)
to `build-wasm/wasm/`. Serve them from the same folder.

The module uses native WebAssembly exceptions (`-fwasm-exceptions`) and 128-bit SIMD (`-msimd128`,
disable with `-DVEGAM_WASM_SIMD=OFF`). Current Chrome, Firefox, Safari, and Node.js 18+ support both.
The Emscripten toolchain searches only its own sysroot, so CMake downloads Eigen. To use a local copy,
pass `-DEigen3_DIR=<prefix>/share/eigen3/cmake`.

## Quickstart

```js
import createVegam from './vegam.js';
const vegam = await createVegam();

const dof = 6;
// Waypoints are flattened row-major: waypoint i, joint j at [i * dof + j].
const path = vegam.Path.blendedWaypoints(waypoints, dof, 0.05);
// Or: vegam.Path.cubicSpline(waypoints, dof, 'clamped');

const limits = new vegam.Constraints();
limits.jointVelocity(vmax);       // one value per joint, symmetric
limits.jointAcceleration(amax);
limits.jointJerk(jmax);           // selects TOPPRA3

const r = vegam.plan(path, limits, { cycleTime: 0.004 });
if (!r.ok) throw new Error(`${r.status}: ${r.message}`);
const { t, s, q, qd, qdd, qddd } = r.trajectory.sample(0.004);  // Float64Arrays

// embind objects live on the wasm heap: free them when done.
r.trajectory.delete();
path.delete();
limits.delete();
```

- `path.smooth(tolerance)` smooths a path within a scalar or per-joint tube.
- `path.waypointPositions()` returns the path position of each waypoint.
- `trajectory.timeAtPathPosition(s)` returns the arrival time at path position `s`.

(cartesian-limits-serialchain)=

## Tool limits

Tool constraints evaluate a `SerialChain` in C++. A solve does not call JavaScript. Build the chain from
the URDF joint origins (`xyz`, `rpy`) and axes, ending with fixed transforms to the tool point:

```js
const chain = new vegam.SerialChain();
chain.addRevolute([0, 0, 0.089159], [0, 0, 0], [0, 0, 1]);
// ... one addRevolute (or addPrismatic) per joint, then:
chain.addFixed([0, 0, 0.15], [0, 0, 0]);  // tool point

limits.toolVelocityNorm(chain, 0.5);        // |v| <= 0.5 m/s
limits.toolAccelerationNorm(chain, 3.0);
limits.toolJerkNorm(chain, 30.0);
limits.toolAcceleration(chain, [3, 3, 1]);  // per axis (x, y, z), symmetric
```

`chain.pose(q)` returns the 4×4 tool pose, column-major as in three.js `Matrix4.fromArray`.
`chain.toolStates(q, qd, qdd, qddd)` returns the position, velocity, acceleration, and jerk of the tool
point, 12 values per sample. The derivatives are exact, from a third-order Taylor expansion through the
chain.

## Path-varying limits

Constraints take an optional last argument `scale = { s: [...], v: [...] }`, a piecewise-linear
factor on the bound as a function of path position. A repeated position is a step. This example applies
a tool acceleration limit only between pick and place:

```js
const [s0, s1] = path.interval();
const carrying = {
  s: [s0, sPick, sPick, sPlace, sPlace, s1],
  v: [50, 50, 1, 1, 50, 50],
};
limits.toolAccelerationNorm(chain, 3.0, carrying);
```

## Waypoint planning

`planWaypoints` optimizes the geometry between waypoints along with the timing. It supports joint
velocity, acceleration, and jerk constraints:

```js
const limits = new vegam.Constraints();
limits.jointVelocity(vmax);
limits.jointAcceleration(amax);
limits.jointJerk(jmax);
const r = vegam.planWaypoints(waypoints, dof, limits, {
  maxPathDeviation: 0.05,
  cycleTime: 0.004,
});
if (!r.ok) throw new Error(`${r.status}: ${r.message}`);
const samples = r.trajectory.sample(0.004);
const arrivals = r.trajectory.evalAt(r.trajectory.waypointTimes());
r.trajectory.delete();
limits.delete();
```

The other options are `duplicateTolerance`, `lowerBound`, `upperBound`, `duration`, `cycleTime`,
`smoothingSteps`, and `start` / `end` ([moving states](guide/end-states.md), such as
`trajectory.jointState(t)`). See [Zuegig waypoint planning](guide/zuegig.md) for what they do, and
for [how limits that change along the path are handled](guide/zuegig.md#position-dependent-limits).

(options-and-error-handling)=

## Options

`plan()` takes these options. All are optional:

| Option | Meaning |
|---|---|
| `duration` | Target duration [s] |
| `cycleTime` | Controller period to round the duration up to [s] |
| `algorithm` | `"auto"`, `"toppra"`, or `"toppra3"` |
| `output` | `"default"`, `"constAccel"`, or `"quinticSpline"` |
| `intervals`, `gridpoints` | Initial [grid](guide/paths.md#gridpoints), as a uniform interval count or an array |
| `strict` | Use the [strict preset](guide/diagnostics.md#fast-and-strict-options) |
| `fastMode` | Override `PlanOptions::fast_mode` |
| `enforcement` | `false` disables limit enforcement, or `{ enabled, maxIterations, tolerance, gridRefinements, uniformSlowdown, samplesPerSegment }` |
| `toppra3` | `{ maxIterations, tolerance, zeroEndAcceleration, stopAtFirstValid }` |
| `start`, `end` | [Moving states](guide/end-states.md) `{ position, velocity, acceleration }`, such as `trajectory.pathState(t)` |

TypeScript declarations ship in `bindings/wasm/vegam.d.ts`.

## Errors

`plan()` reports planning errors in its result object:

```js
{ ok, status, message, warnings, duration, computeTime, trajectory,
  bestAttempt, stationary, limitsSatisfied, minimumDuration,
  maxLimitRatio, limitingConstraint, limitingPosition, failurePosition,
  timeScaling }
```

`status` is `"OK"` or one of the
[error codes](guide/diagnostics.md#errors-and-how-to-fix-them), such as
`"ERR_INVALID_INPUT"`. `trajectory` is always `null` when `ok` is `false`. On
`"ERR_LIMITS_NOT_SATISFIED"` and `"ERR_TARGET_DURATION"`, `bestAttempt` holds the best attempt for
inspection only (free it with `.delete()` when non-null).

Invalid arguments, such as wrong array lengths, negative limits, unknown option keys, or options of
the wrong type, throw a JavaScript `Error`.
