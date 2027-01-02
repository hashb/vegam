export type NumberArray = Float64Array | readonly number[];

export type ReturnCode =
  | 'OK'
  | 'ERR_UNKNOWN'
  | 'ERR_FAIL_CONTROLLABLE'
  | 'ERR_FAIL_FORWARD_PASS'
  | 'ERR_UNINITIALIZED'
  | 'ERR_FAIL_FEASIBLE'
  | 'ERR_FAIL_JERK_REFINEMENT'
  | 'ERR_LIMITS_NOT_SATISFIED'
  | 'ERR_TARGET_DURATION'
  | 'ERR_INVALID_INPUT';

export interface Bounds {
  lower: Float64Array;
  upper: Float64Array;
}

export interface ScaleKnots {
  s: NumberArray;
  v: NumberArray;
}

export interface PathState {
  position?: number | null;
  velocity?: number | null;
  acceleration?: number | null;
}

export interface JointState {
  position?: NumberArray | null;
  velocity?: NumberArray | null;
  acceleration?: NumberArray | null;
}

export interface JointStateOutput {
  position: Float64Array;
  velocity: Float64Array;
  acceleration: Float64Array;
}

export interface PathStateOutput {
  position: number;
  velocity: number;
  acceleration: number;
}

export interface EnforcementOptions {
  enabled?: boolean | null;
  maxIterations?: number | null;
  tolerance?: number | null;
  gridRefinements?: number | null;
  uniformSlowdown?: boolean | null;
  samplesPerSegment?: number | null;
}

export interface Toppra3Options {
  maxIterations?: number | null;
  tolerance?: number | null;
  zeroEndAcceleration?: boolean | null;
  stopAtFirstValid?: boolean | null;
}

export interface PlanOptions {
  start?: PathState | null;
  end?: PathState | null;
  algorithm?: 'auto' | 'toppra' | 'toppra3' | null;
  output?: 'default' | 'constAccel' | 'quinticSpline' | null;
  intervals?: number | null;
  gridpoints?: NumberArray | null;
  duration?: number | null;
  cycleTime?: number | null;
  enforcement?: boolean | EnforcementOptions | null;
  toppra3?: Toppra3Options | null;
  strict?: boolean | null;
  fastMode?: boolean | null;
}

export interface ZuegigOptions {
  start?: JointState | null;
  end?: JointState | null;
  maxPathDeviation?: number | null;
  duplicateTolerance?: number | null;
  lowerBound?: NumberArray | null;
  upperBound?: NumberArray | null;
  duration?: number | null;
  cycleTime?: number | null;
  smoothingSteps?: number | null;
}

export interface SampleBatch {
  t: Float64Array;
  s: Float64Array;
  sd: Float64Array;
  dof: number;
  q: Float64Array;
  qd: Float64Array;
  qdd: Float64Array;
  qddd: Float64Array;
}

export interface Deletable {
  delete(): void;
}

export interface SerialChain extends Deletable {
  addFixed(xyz?: NumberArray | null, rpy?: NumberArray | null): void;
  addRevolute(xyz: NumberArray | null | undefined, rpy: NumberArray | null | undefined, axis: NumberArray): void;
  addPrismatic(xyz: NumberArray | null | undefined, rpy: NumberArray | null | undefined, axis: NumberArray): void;
  dof(): number;
  pose(q: NumberArray): Float64Array;
  toolStates(
    q: NumberArray,
    qd: NumberArray,
    qdd: NumberArray,
    qddd: NumberArray,
  ): Float64Array;
}

export interface Path extends Deletable {
  smooth(tolerance: number | NumberArray): Path;
  dof(): number;
  interval(): Float64Array;
  bounds(): Bounds;
  eval(positions: number | NumberArray, order: number): Float64Array;
  waypointPositions(): Float64Array;
}

export interface Constraints extends Deletable {
  jointVelocity(limit: number | NumberArray, scale?: ScaleKnots | null): void;
  jointAcceleration(limit: number | NumberArray, scale?: ScaleKnots | null): void;
  jointJerk(limit: number | NumberArray, scale?: ScaleKnots | null): void;
  toolVelocityNorm(chain: SerialChain, limit: number, scale?: ScaleKnots | null): void;
  toolAccelerationNorm(chain: SerialChain, limit: number, scale?: ScaleKnots | null): void;
  toolJerkNorm(chain: SerialChain, limit: number, scale?: ScaleKnots | null): void;
  toolVelocity(chain: SerialChain, limit: number | NumberArray, scale?: ScaleKnots | null): void;
  toolAcceleration(
    chain: SerialChain,
    limit: number | NumberArray,
    scale?: ScaleKnots | null,
  ): void;
  toolJerk(chain: SerialChain, limit: number | NumberArray, scale?: ScaleKnots | null): void;
  size(): number;
  clear(): void;
}

export interface Trajectory extends Deletable {
  duration(): number;
  dof(): number;
  sample(dt: number): SampleBatch;
  evalAt(times: number | NumberArray): SampleBatch;
  timeAtPathPosition(s: number): number;
  waypointTimes(): Float64Array;
  bounds(): Bounds;
  jointState(t: number): JointStateOutput;
  pathState(t: number): PathStateOutput;
}

export interface PlanResult {
  ok: boolean;
  status: ReturnCode;
  message: string;
  warnings: string[];
  computeTime: number;
  timeScaling: number;
  stationary: boolean;
  limitsSatisfied: boolean;
  minimumDuration: number | null;
  maxLimitRatio: number | null;
  limitingConstraint: number | null;
  limitingPosition: number | null;
  failurePosition: number | null;
  duration: number;
  trajectory: Trajectory | null;
  bestAttempt: Trajectory | null;
}

export interface VegamModule {
  version(): string;
  SerialChain: new () => SerialChain;
  Path: {
    cubicSpline(
      waypoints: NumberArray,
      dof: number,
      bc?: 'not-a-knot' | 'clamped' | 'natural' | '' | null,
      positions?: NumberArray | null,
    ): Path;
    blendedWaypoints(waypoints: NumberArray, dof: number, tolerance: number | NumberArray): Path;
    cubicHermiteSpline(
      waypoints: NumberArray,
      derivatives: NumberArray,
      dof: number,
      positions: NumberArray,
    ): Path;
  };
  Constraints: new () => Constraints;
  /**
   * Throws Error on unknown option keys or wrong JS option types; planning failures and
   * invalid `algorithm`/`output` names are returned with `ok: false`.
   */
  plan(path: Path, constraints: Constraints, options?: PlanOptions | null): PlanResult;
  /**
   * Throws Error on unknown option keys or wrong JS option types; planning failures are
   * returned with `ok: false`.
   */
  planWaypoints(
    waypoints: NumberArray,
    dof: number,
    constraints: Constraints,
    options?: ZuegigOptions | null,
  ): PlanResult;
  removeDuplicateWaypoints(
    waypoints: NumberArray,
    dof: number,
    tolerance: number,
  ): Float64Array;
}

export default function createVegam(moduleArg?: Record<string, unknown>): Promise<VegamModule>;
