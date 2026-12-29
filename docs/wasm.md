# WebAssembly

vegam builds to a WebAssembly ES module with embind bindings
(`bindings/wasm.cpp`) for browsers, web workers, and Node.js. It exposes paths,
joint and Cartesian constraints, `plan()`, the experimental waypoint solver,
and trajectory sampling.

## Build with Emscripten

Install the
[Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html)
(CI uses 7.0.5), then configure with `emcmake`. Eigen is downloaded because
the Emscripten toolchain only searches its own sysroot for packages (to use a
local copy, pass `-DEigen3_DIR=<prefix>/share/eigen3/cmake`).

```bash
source /path/to/emsdk/emsdk_env.sh
emcmake cmake -S . -B build-wasm -DVEGAM_BUILD_WASM=ON \
  -DVEGAM_BUILD_TESTS=OFF -DVEGAM_BUILD_EXAMPLES=OFF -DVEGAM_INSTALL=OFF
cmake --build build-wasm --parallel
node tests/wasm/smoke.mjs build-wasm/wasm/vegam.js
```

The build writes `build-wasm/wasm/vegam.js` and `vegam.wasm` (about 800 KB,
290 KB gzipped). Serve them side by side.

The module uses native WebAssembly exceptions (`-fwasm-exceptions`) and 128-bit
SIMD (`-msimd128`; turn it off with `-DVEGAM_WASM_SIMD=OFF`). Both are
supported by current Chrome, Firefox, Safari, and Node.js 18+.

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

`path.waypointPositions()` gives the path position of each input waypoint,
`path.smooth(tolerance)` smooths a path within a scalar or per-joint tube, and
`trajectory.timeAtPathPosition(s)` maps path position `s` back to arrival time
in seconds.

## Cartesian limits (`SerialChain`)

Tool constraints evaluate a `SerialChain` directly in C++, so no JavaScript
callbacks run during a solve. Build it from URDF joint origins (`xyz`, `rpy`)
and axes, ending with fixed transforms to the tool point:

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

`chain.pose(q)` returns the 4×4 tool pose (column-major, matching three.js
`Matrix4.fromArray`). `chain.toolStates(q, qd, qdd, qddd)` returns position,
velocity, acceleration, and jerk of the tool point (12 values per sample) for
plotting. Derivatives come from a third-order Taylor expansion through the
chain, so they are exact.

## Path-varying limits

Every constraint takes an optional last argument `scale = { s: [...], v: [...] }`,
a piecewise-linear factor on the limit as a function of path position `s`. For
example, to apply Cartesian limits only while a gripper holds an item (path
positions `sPick` to `sPlace`) and relax them elsewhere:

```js
const [s0, s1] = path.interval();
const carrying = {
  s: [s0, sPick, sPick, sPlace, sPlace, s1],
  v: [50, 50, 1, 1, 50, 50],
};
limits.toolAccelerationNorm(chain, 3.0, carrying);
```

## Experimental waypoint solver

`solveWaypoints` takes a flat row-major array of joint poses and positive,
symmetric velocity, acceleration, and jerk limits per joint. The
[waypoint solver](guide/waypoint-solver.md) jointly chooses the inter-waypoint
geometry and arrival times (it does not enforce a fixed path, varying limits,
or collision constraints, and its API and results may change):

```js
const result = vegam.solveWaypoints(waypoints, dof, vmax, amax, jmax);
try {
  const samples = result.trajectory.sample(0.002);
  const arrivals = result.trajectory.evalAt(result.waypointTimes);
} finally {
  result.trajectory.delete();
}
```

The optional sixth argument accepts `spansPerSection`, `timeTolerance`, and
`smoothing` with the C++ defaults. The result includes `duration`, `computeTime`
(solve only), and a `Float64Array` of `waypointTimes`, all in seconds. Invalid
inputs and solver failures throw a JavaScript `Error`.

## Options and error handling

`plan()` accepts `{ algorithm, intervals, gridpoints, duration, cycleTime,
enforcement, strict, fastMode }`:

- `algorithm`: `"auto"`, `"toppra"`, `"toppra3"`, or `"certtopp"`.
- `intervals` / `gridpoints`: uniform interval count or explicit array.
- `duration` / `cycleTime`: fixed duration or controller tick period [s].
- `enforcement`: boolean enabling continuous-output limit enforcement.
- `strict`: boolean selecting `strictPlanOptions()` instead of
  `fastPlanOptions()`.
- `fastMode`: boolean overriding `PlanOptions::fast_mode` explicitly.

Invalid arguments to the bindings (wrong array lengths, negative limits) throw
a JavaScript `Error` with vegam's message. `plan()` reports planning failures
in its result object instead of throwing (only an option of the wrong type
throws):

```js
{ ok, status, message, duration, computeTime, trajectory,
  maxLimitRatio, limitingConstraint, timeScaling }
```

`status` is one of the `ReturnCode` names (`"OK"`, `"ERR_INVALID_INPUT"`, ...).
On `"ERR_LIMITS_NOT_SATISFIED"` and `"ERR_TARGET_DURATION"`, `trajectory` is
the best attempt, for inspection only: check `ok` before executing it.
