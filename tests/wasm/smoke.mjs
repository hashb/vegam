// Smoke test of the WebAssembly module under Node.js:
//   node tests/wasm/smoke.mjs <build>/wasm/vegam.js
import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const modulePath = process.argv[2];
if (!modulePath) throw new Error('usage: node smoke.mjs <path to vegam.js>');
const { default: createVegam } = await import(pathToFileURL(path.resolve(modulePath)).href);
const vegam = await createVegam();
console.log('vegam', vegam.version());

const dof = 6;
const waypoints = [
  0.0, -1.2, 1.4, -1.6, -1.5, 0.0,
  0.6, -1.0, 1.0, -1.2, -1.2, 0.4,
  1.2, -0.6, 0.4, -1.4, -1.0, 0.9,
  1.6, -0.9, 0.9, -1.8, -1.4, 1.2,
];
const ones = (v) => new Array(dof).fill(v);

// Joint limits on a clamped spline (the example in docs/getting-started.md).
{
  const path = vegam.Path.cubicSpline(waypoints, dof, 'clamped');
  const c = new vegam.Constraints();
  c.jointVelocity(ones(2));
  c.jointAcceleration(ones(5));
  c.jointJerk(ones(30));
  const r = vegam.plan(path, c);
  assert.ok(r.ok, `${r.status}: ${r.message}`);
  const s = r.trajectory.sample(0.004);
  const n = s.t.length;
  assert.equal(s.q.length, n * dof);
  const max = (a) => a.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  assert.ok(max(s.qd) <= 2 * 1.001, `velocity ${max(s.qd)}`);
  assert.ok(max(s.qdd) <= 5 * 1.001, `acceleration ${max(s.qdd)}`);
  assert.ok(max(s.qddd) <= 30 * 1.01, `jerk ${max(s.qddd)}`);
  const pb = path.bounds();
  const tb = r.trajectory.bounds();
  assert.equal(tb.lower.length, dof);
  assert.equal(tb.upper.length, dof);
  for (let j = 0; j < dof; ++j) {
    assert.ok(Math.abs(tb.lower[j] - pb.lower[j]) < 1e-12);
    assert.ok(Math.abs(tb.upper[j] - pb.upper[j]) < 1e-12);
  }
  console.log(`joint limits: ${r.duration.toFixed(3)} s, ${n} samples, ${(r.computeTime * 1e3).toFixed(1)} ms`);
  const rc = vegam.plan(path, c, { strict: true });
  assert.ok(rc.ok, `${rc.status}: ${rc.message}`);
  const rt3 = vegam.plan(path, c, { algorithm: 'toppra3', fastMode: false });
  assert.ok(rt3.ok, `${rt3.status}: ${rt3.message}`);
  const auto = vegam.plan(path, c, { algorithm: 'auto', intervals: 50 });
  assert.ok(auto.ok, `${auto.status}: ${auto.message}`);
  assert.deepEqual(auto.warnings, []);
  auto.trajectory.delete();
  for (const algorithm of ['topp-ra', 'TOPPRA', '']) {
    const unknown = vegam.plan(path, c, { algorithm });
    assert.equal(unknown.status, 'ERR_INVALID_INPUT');
    assert.equal(unknown.trajectory, null);
    assert.match(unknown.message, /algorithm must be/);
  }
  for (const intervals of [2.9, '5', 2 ** 32 + 50, NaN, Infinity])
    assert.throws(() => vegam.plan(path, c, { intervals }), /intervals must be an integer/);
  assert.equal(vegam.plan(path, c, { intervals: -5 }).status, 'ERR_INVALID_INPUT');
  assert.throws(() => vegam.plan(path, c, { unknownOption: 1 }), /Unknown key/);
  assert.throws(() => vegam.plan(path, c, { enforcement: 'false' }), /boolean or an options object/);
  assert.throws(() => vegam.plan(path, c, { enforcement: { bogus: 1 } }), /Unknown key/);
  assert.throws(() => vegam.plan(path, c, { toppra3: { bogus: 1 } }), /Unknown key/);
  const outOpt = vegam.plan(path, c, { output: 'constAccel', enforcement: { enabled: false } });
  assert.ok(outOpt.ok, `${outOpt.status}: ${outOpt.message}`);
  outOpt.trajectory.delete();
  assert.equal(vegam.plan(path, c, { output: 'cubic' }).status, 'ERR_INVALID_INPUT');
  rc.trajectory.delete(); rt3.trajectory.delete();
  path.delete(); c.delete(); r.trajectory.delete();
}

// Waypoint planning, with defaults and explicit options.
{
  const c = new vegam.Constraints();
  c.jointVelocity(ones(2));
  c.jointAcceleration(ones(5));
  c.jointJerk(ones(30));
  const planWp = (...options) => vegam.planWaypoints(waypoints, dof, c, ...options);
  for (const r of [
    planWp(),
    planWp({ smoothingSteps: 4 }),
    planWp({ maxPathDeviation: 0.1, cycleTime: 0.004 }),
  ]) {
    assert.ok(r.ok, `${r.status}: ${r.message}`);
    assert.ok(r.duration > 0 && r.computeTime >= 0);
    const wpTimes = r.trajectory.waypointTimes();
    assert.ok(wpTimes instanceof Float64Array);
    assert.equal(wpTimes.length, waypoints.length / dof);
    assert.ok(Math.abs(wpTimes.at(-1) - r.duration) < 1e-12 * r.duration);
    const { q } = r.trajectory.evalAt(wpTimes);
    assert.ok(q.every((v, i) => Math.abs(v - waypoints[i]) < 1e-7));
    const { qddd } = r.trajectory.sample(0.002);
    assert.ok(qddd.every(v => Math.abs(v) <= 30.00001));
    r.trajectory.delete();
  }
  // The result has the same fields as the one of plan().
  const w = planWp();
  assert.deepEqual(w.warnings, []);
  assert.equal(w.stationary, false);
  assert.equal(w.failurePosition, null);
  assert.equal(w.limitsSatisfied, true);
  assert.ok(w.timeScaling >= 1 && 'maxLimitRatio' in w && 'limitingConstraint' in w && 'limitingPosition' in w);
  w.trajectory.delete();
  // null options and null fields fall back to the defaults, as in plan().
  const d = planWp(null), n = planWp({ smoothingSteps: null });
  assert.equal(d.duration, n.duration);
  const shortRes = planWp({ duration: d.duration * 0.25 });
  assert.equal(shortRes.ok, false);
  assert.equal(shortRes.status, 'ERR_TARGET_DURATION');
  assert.equal(shortRes.trajectory, null);
  assert.ok(shortRes.bestAttempt !== null);
  shortRes.bestAttempt.delete();
  d.trajectory.delete(); n.trajectory.delete();
  assert.throws(() => planWp({ smoothingSteps: 8.5 }), Error);
  assert.throws(() => planWp({ smoothingSteps: 2 ** 32 + 8 }), Error);
  assert.throws(() => planWp({ max_path_deviation: 0.1 }), /Unknown key/);
  const badOpt = planWp({ smoothingSteps: -1 });
  assert.equal(badOpt.ok, false);
  assert.equal(badOpt.status, 'ERR_INVALID_INPUT');
  assert.equal(badOpt.trajectory, null);
  c.delete();

  // Stepped position-dependent joint limits (mapped per waypoint segment).
  const stepped = new vegam.Constraints();
  const stepScale = { s: [0, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 1], v: [0.3, 0.3, 1, 1, 0.3, 0.3] };
  stepped.jointVelocity(ones(2), stepScale);
  stepped.jointAcceleration(ones(5), stepScale);
  stepped.jointJerk(ones(30), stepScale);
  const stepRes = vegam.planWaypoints(waypoints, dof, stepped);
  assert.ok(stepRes.ok, `${stepRes.status}: ${stepRes.message}`);
  assert.ok(stepRes.duration > d.duration);
  const stepWpTimes = stepRes.trajectory.waypointTimes();
  assert.ok(stepRes.trajectory.evalAt(stepWpTimes).q.every((v, i) => Math.abs(v - waypoints[i]) < 1e-7));
  stepRes.trajectory.delete();
  stepped.delete();

  const missingJerk = new vegam.Constraints();
  missingJerk.jointVelocity(ones(2));
  missingJerk.jointAcceleration(ones(5));
  const badPw = vegam.planWaypoints(waypoints, dof, missingJerk);
  assert.equal(badPw.ok, false);
  assert.equal(badPw.status, 'ERR_INVALID_INPUT');
  assert.equal(badPw.trajectory, null);
  missingJerk.delete();
}

// Motions that continue another one without stopping, and that end moving.
{
  const near = (a, b, tolerance = 1e-6) => {
    assert.equal(a.length, b.length);
    a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < tolerance, `${v} vs ${b[i]}`));
  };
  const c = new vegam.Constraints();
  c.jointVelocity(ones(2));
  c.jointAcceleration(ones(5));
  c.jointJerk(ones(30));
  const ok = (r) => { assert.ok(r.ok, `${r.status}: ${r.message}`); return r.trajectory; };

  const first = ok(vegam.planWaypoints(waypoints, dof, c));
  const start = first.jointState(0.5);
  near(start.velocity, first.evalAt([0.5]).qd);
  const end = { velocity: ones(0.1) };
  const next = ok(vegam.planWaypoints(waypoints.slice(-dof), dof, c, { start, end }));
  const s = next.evalAt([0, next.duration()]);
  near(s.q, [...start.position, ...waypoints.slice(-dof)]);
  near(s.qd, [...start.velocity, ...end.velocity]);
  near(s.qdd, [...start.acceleration, ...ones(0)]);

  const path = vegam.Path.cubicSpline(waypoints, dof, 'clamped');
  const whole = ok(vegam.plan(path, c));
  const now = 0.4 * whole.duration();
  const rest = ok(vegam.plan(path, c, { start: whole.pathState(now), end: null }));
  near(rest.evalAt([0]).qd, whole.evalAt([now]).qd);
  assert.ok(Math.abs(rest.duration() - (whole.duration() - now)) < 0.01);

  for (const r of [
    vegam.plan(path, c, { start: { velocity: 100 } }),
    vegam.plan(path, c, { start: whole.pathState(now), duration: 20 }),
    vegam.planWaypoints(waypoints, dof, c, { end: { velocity: [1] } }),
    vegam.planWaypoints([], dof, c, { end: { position: ones(0) } }),
  ]) {
    assert.equal(r.status, 'ERR_INVALID_INPUT');
    assert.equal(r.trajectory, null);
  }
  assert.throws(() => first.jointState(-1), Error);
  for (const start of [42, 'bad', [0.5], new Float64Array([0.5])]) {
    assert.throws(() => vegam.plan(path, c, { start }), /start must be an object/);
    assert.throws(() => vegam.planWaypoints(waypoints, dof, c, { start }), /start must be an object/);
  }
  assert.throws(() => vegam.plan(path, c, { end: new Float64Array([0.5]) }), /end must be an object/);
  assert.throws(() => vegam.planWaypoints(waypoints, dof, c, { end: new Float64Array([0.5]) }), /end must be an object/);
  for (const object of [first, next, whole, rest, path, c]) object.delete();
}

// A UR5 chain (URDF origins) with a tool point; derivatives against finite differences.
const chain = new vegam.SerialChain();
chain.addRevolute([0, 0, 0.089159], [0, 0, 0], [0, 0, 1]);
chain.addRevolute([0, 0.13585, 0], [0, Math.PI / 2, 0], [0, 1, 0]);
chain.addRevolute([0, -0.1197, 0.425], [0, 0, 0], [0, 1, 0]);
chain.addRevolute([0, 0, 0.39225], [0, Math.PI / 2, 0], [0, 1, 0]);
chain.addRevolute([0, 0.093, 0], [0, 0, 0], [0, 0, 1]);
chain.addRevolute([0, 0, 0.09465], [0, 0, 0], [0, 1, 0]);
chain.addFixed([0, 0.0823, 0], [-Math.PI / 2, 0, 0]);
chain.addFixed([0, 0, 0.15], [0, 0, 0]);
assert.equal(chain.dof(), 6);
{
  // q(t) = q0 + qd t + qdd t^2/2 + qddd t^3/6; compare with central differences of the pose.
  const q0 = [0.3, -1.1, 1.2, -1.4, -1.3, 0.2], qd = [0.5, -0.3, 0.7, 0.2, -0.4, 0.9];
  const qdd = [1.0, 0.5, -0.8, 0.3, 0.6, -0.2], qddd = [3, -2, 1, 4, -1, 2];
  const qAt = (t) => q0.map((v, i) => v + qd[i] * t + qdd[i] * t * t / 2 + qddd[i] * t ** 3 / 6);
  const pos = (t) => { const m = chain.pose(qAt(t)); return [m[12], m[13], m[14]]; };
  const h = 1e-3;
  const p = [-2, -1, 0, 1, 2].map((k) => pos(k * h));
  const st = chain.toolStates(q0, qd, qdd, qddd);
  for (let a = 0; a < 3; ++a) {
    const v = (p[3][a] - p[1][a]) / (2 * h);
    const acc = (p[3][a] - 2 * p[2][a] + p[1][a]) / (h * h);
    const j = (p[4][a] - 2 * p[3][a] + 2 * p[1][a] - p[0][a]) / (2 * h ** 3);
    assert.ok(Math.abs(st[a] - p[2][a]) < 1e-12);
    assert.ok(Math.abs(st[3 + a] - v) < 1e-5, `velocity ${st[3 + a]} vs ${v}`);
    assert.ok(Math.abs(st[6 + a] - acc) < 1e-4, `acceleration ${st[6 + a]} vs ${acc}`);
    assert.ok(Math.abs(st[9 + a] - j) < 1e-2, `jerk ${st[9 + a]} vs ${j}`);
  }
  console.log('serial chain derivatives match finite differences');
}

// Blended path with tool limits active only on the first half (scale knots).
{
  const path = vegam.Path.blendedWaypoints(waypoints, dof, 0.05);
  const [s0, s1] = path.interval();
  const mid = (s0 + s1) / 2;
  const plan = (tool) => {
    const c = new vegam.Constraints();
    c.jointVelocity(ones(3));
    c.jointAcceleration(ones(8));
    c.jointJerk(ones(60));
    if (tool) {
      const scale = { s: [s0, mid, mid + 1e-3, s1], v: [1, 1, 100, 100] };
      c.toolVelocityNorm(chain, 0.5, scale);
      c.toolAccelerationNorm(chain, 2.0, scale);
      c.toolJerkNorm(chain, 20.0, scale);
    }
    const r = vegam.plan(path, c, { cycleTime: 0.004 });
    c.delete();
    assert.ok(r.ok, `${r.status}: ${r.message}`);
    return r;
  };
  const free = plan(false), slow = plan(true);
  assert.ok(slow.duration > free.duration);
  const smp = slow.trajectory.sample(0.002);
  const st = chain.toolStates(smp.q, smp.qd, smp.qdd, smp.qddd);
  let vmax = 0;
  for (let k = 0; k < smp.t.length; ++k) {
    if (smp.s[k] > mid) continue;
    vmax = Math.max(vmax, Math.hypot(st[12 * k + 3], st[12 * k + 4], st[12 * k + 5]));
  }
  assert.ok(vmax <= 0.5 * 1.01, `tool speed ${vmax}`);
  const tMid = slow.trajectory.timeAtPathPosition(mid);
  assert.ok(tMid > 0 && tMid < slow.duration);
  console.log(`blended path: ${free.duration.toFixed(3)} s free, ${slow.duration.toFixed(3)} s with tool limits on the first half (max tool speed ${vmax.toFixed(3)} m/s)`);
}

// Invalid arguments throw a JavaScript Error with the C++ message; plan() reports
// its failures in the result instead.
{
  const c = new vegam.Constraints();
  assert.throws(() => c.jointVelocity(ones(-1)), Error);
  assert.throws(() => vegam.Path.cubicSpline([1, 2, 3], 2), /multiple of dof/);
  const path = vegam.Path.cubicSpline(waypoints, dof);
  c.jointVelocity(ones(1));
  c.toolVelocityNorm(chain, 0.5);  // a 6-joint chain on a 6-joint path: fine
  const bad = new vegam.Constraints();
  bad.jointVelocity([1, 1]);  // 2 joints for a 6-joint path
  const r = vegam.plan(path, bad);
  assert.equal(r.ok, false);
  console.log(`invalid input: ${r.status} (${r.message.split('\n')[0]})`);
}

// Exact per-joint bounds() on a spline that overshoots between waypoints.
{
  const wp = [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 0.0];
  const sp = vegam.Path.cubicSpline(wp, 2);
  const spUndefBc = vegam.Path.cubicSpline(wp, 2, undefined, [0.0, 0.4, 0.8, 1.0]);
  assert.deepEqual(Array.from(spUndefBc.waypointPositions()), [0.0, 0.4, 0.8, 1.0]);
  spUndefBc.delete();
  const { lower, upper } = sp.bounds();
  assert.ok(lower instanceof Float64Array && upper instanceof Float64Array);
  assert.equal(lower.length, 2);
  assert.equal(upper.length, 2);
  assert.ok(upper[1] > 1.03, `expected overshoot on joint 1, got ${upper[1]}`);
  const s = Array.from({ length: 2001 }, (_, i) => i / 2000);
  const q = sp.eval(s, 0);
  for (let j = 0; j < 2; ++j) {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i <= 2000; ++i) {
      mn = Math.min(mn, q[2 * i + j]);
      mx = Math.max(mx, q[2 * i + j]);
    }
    assert.ok(Math.abs(lower[j] - mn) < 1e-4, `lower[${j}]: ${lower[j]} vs ${mn}`);
    assert.ok(Math.abs(upper[j] - mx) < 1e-4, `upper[${j}]: ${upper[j]} vs ${mx}`);
  }
  // Mutating SerialChain after constraint registration must not affect the constraint.
  const snapChain = new vegam.SerialChain();
  snapChain.addFixed();
  snapChain.addFixed([0, 0, 0]);
  snapChain.addRevolute([0, 0, 0], [0, 0, 0], [0, 0, 1]);
  snapChain.addFixed([1, 0, 0], [0, 0, 0]);
  const snapPath = vegam.Path.cubicSpline([0.0, 1.0], 1);
  const snapC = new vegam.Constraints();
  snapC.jointAcceleration([10]);
  snapC.toolVelocityNorm(snapChain, 0.5);
  snapChain.addRevolute([0, 0, 0], [0, 0, 0], [0, 1, 0]);
  const snapRes = vegam.plan(snapPath, snapC);
  assert.ok(snapRes.ok, `${snapRes.status}: ${snapRes.message}`);
  snapRes.trajectory.delete();
  snapC.delete();
  snapPath.delete();
  snapChain.delete();
  sp.delete();
}
console.log('ok');
