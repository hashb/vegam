// WebAssembly bindings of the vegam C++ library, written with Emscripten's
// embind. Built by CMake with -DVEGAM_BUILD_WASM=ON under emcmake; the output
// is an ES module (vegam.js) and vegam.wasm. See docs/wasm.md.
//
// Arrays cross the boundary as Float64Array (or plain arrays of numbers).
// Waypoints and samples are flattened row-major: sample i, joint j is at
// [i * dof + j].
//
// Tool constraints use SerialChain, a kinematic chain evaluated in C++ (no
// JavaScript callbacks run during a solve): its tool position and the time
// derivatives up to jerk come from a third-order Taylor expansion through the
// chain.
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <vegam/all.hpp>

namespace em = emscripten;
using namespace vegam;

namespace {

// ---------------------------------------------------------------------------
// Array conversions.

std::vector<double> toDoubles(const em::val& array) {
  if (array.isUndefined() || array.isNull()) return {};
  if (array.isNumber()) return {array.as<double>()};
  return em::convertJSArrayToNumberVector<double>(array);
}

Vector toVector(const em::val& array) {
  const std::vector<double> v = toDoubles(array);
  Vector out(static_cast<Eigen::Index>(v.size()));
  for (std::size_t i = 0; i < v.size(); ++i) out[static_cast<Eigen::Index>(i)] = v[i];
  return out;
}

// Rows of `dof` values from a flat array.
Vectors toRows(const em::val& flat, int dof) {
  if (dof <= 0) throw std::invalid_argument("dof must be positive");
  const std::vector<double> v = toDoubles(flat);
  if (v.size() % static_cast<std::size_t>(dof) != 0)
    throw std::invalid_argument("the flat array length is not a multiple of dof");
  Vectors rows(v.size() / static_cast<std::size_t>(dof), Vector(dof));
  for (std::size_t i = 0; i < rows.size(); ++i)
    for (int j = 0; j < dof; ++j) rows[i][j] = v[i * static_cast<std::size_t>(dof) + j];
  return rows;
}

em::val toFloat64Array(const double* data, std::size_t n) {
  // A copy: the view into the wasm heap is invalidated when the heap grows.
  em::val view(em::typed_memory_view(n, data));
  em::val out = em::val::global("Float64Array").new_(n);
  out.call<void>("set", view);
  return out;
}

em::val toFloat64Array(const Vector& v) {
  return toFloat64Array(v.data(), static_cast<std::size_t>(v.size()));
}

em::val toFloat64Array(const std::vector<double>& v) { return toFloat64Array(v.data(), v.size()); }

em::val flatten(const Vectors& rows) {
  std::vector<double> flat;
  if (!rows.empty()) flat.reserve(rows.size() * static_cast<std::size_t>(rows[0].size()));
  for (const Vector& r : rows) flat.insert(flat.end(), r.data(), r.data() + r.size());
  return toFloat64Array(flat);
}

// ---------------------------------------------------------------------------
// Third-order Taylor arithmetic: x(t) = c0 + c1 t + c2 t^2 + c3 t^3.

struct Jet {
  std::array<double, 4> c{0, 0, 0, 0};
  Jet() = default;
  explicit Jet(double v) { c[0] = v; }
};

inline Jet operator+(const Jet& a, const Jet& b) {
  Jet r;
  for (int k = 0; k < 4; ++k) r.c[k] = a.c[k] + b.c[k];
  return r;
}
inline Jet operator*(const Jet& a, const Jet& b) {
  Jet r;
  for (int k = 0; k < 4; ++k)
    for (int j = 0; j <= k; ++j) r.c[k] += a.c[j] * b.c[k - j];
  return r;
}
inline Jet operator*(double s, const Jet& a) {
  Jet r;
  for (int k = 0; k < 4; ++k) r.c[k] = s * a.c[k];
  return r;
}

// sin and cos of a series by the recurrences s' = c x', c' = -s x'.
void sinCos(const Jet& x, Jet& s, Jet& c) {
  s = Jet(std::sin(x.c[0]));
  c = Jet(std::cos(x.c[0]));
  for (int k = 1; k < 4; ++k) {
    double sk = 0, ck = 0;
    for (int j = 1; j <= k; ++j) {
      sk += j * x.c[j] * c.c[k - j];
      ck -= j * x.c[j] * s.c[k - j];
    }
    s.c[k] = sk / k;
    c.c[k] = ck / k;
  }
}

using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;
using JetMat3 = std::array<std::array<Jet, 3>, 3>;
using JetVec3 = std::array<Jet, 3>;

Mat3 rpyToMatrix(const Vec3& rpy) {
  return (Eigen::AngleAxisd(rpy[2], Vec3::UnitZ()) * Eigen::AngleAxisd(rpy[1], Vec3::UnitY()) *
          Eigen::AngleAxisd(rpy[0], Vec3::UnitX()))
      .toRotationMatrix();
}

// ---------------------------------------------------------------------------
// SerialChain: URDF-style chain of fixed origins and revolute or prismatic
// joints, ending at a tool point.

class SerialChain {
 public:
  struct Joint {
    Mat3 R = Mat3::Identity();  // origin rotation
    Vec3 p = Vec3::Zero();      // origin translation
    Vec3 axis = Vec3::UnitZ();
    int type = 0;  // 0 = fixed, 1 = revolute, 2 = prismatic
  };

  // A fixed transform (URDF origin xyz, rpy).
  void addFixed(const em::val& xyz, const em::val& rpy) { add(xyz, rpy, em::val::undefined(), 0); }
  // A revolute joint: origin (xyz, rpy) then rotation about `axis`.
  void addRevolute(const em::val& xyz, const em::val& rpy, const em::val& axis) {
    add(xyz, rpy, axis, 1);
  }
  // A prismatic joint: origin (xyz, rpy) then translation along `axis`.
  void addPrismatic(const em::val& xyz, const em::val& rpy, const em::val& axis) {
    add(xyz, rpy, axis, 2);
  }

  int dof() const { return m_dof; }

  // Tool pose at q: 4x4 column-major (as three.js Matrix4.fromArray).
  em::val pose(const em::val& q) const {
    const Vector qv = toVector(q);
    checkSize(qv);
    Mat3 R = Mat3::Identity();
    Vec3 p = Vec3::Zero();
    int i = 0;
    for (const Joint& j : m_joints) {
      p = p + R * j.p;
      R = R * j.R;
      if (j.type == 1) {
        R = R * Eigen::AngleAxisd(qv[i++], j.axis).toRotationMatrix();
      } else if (j.type == 2) {
        p = p + R * (j.axis * qv[i++]);
      }
    }
    std::vector<double> m(16, 0.0);
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r) m[c * 4 + r] = R(r, c);
    for (int r = 0; r < 3; ++r) m[12 + r] = p[r];
    m[15] = 1;
    return toFloat64Array(m);
  }

  // Tool point position, velocity, acceleration and jerk (12 values) from the
  // joint position and its time derivatives.
  void toolDerivatives(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd,
                       double out[12]) const {
    checkSize(q);
    JetMat3 R;
    JetVec3 p;
    for (int r = 0; r < 3; ++r) R[r][r] = Jet(1.0);
    int i = 0;
    for (const Joint& j : m_joints) {
      // p += R * j.p ; R = R * j.R
      for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) p[r] = p[r] + j.p[k] * R[r][k];
      R = mulConst(R, j.R);
      if (j.type == 0) continue;
      Jet x;
      x.c = {q[i], qd[i], 0.5 * qdd[i], qddd[i] / 6.0};
      ++i;
      if (j.type == 1) {
        // Rodrigues: Rot = I + sin K + (1 - cos) K^2.
        Jet s, c;
        sinCos(x, s, c);
        Jet omc = Jet(1.0) + (-1.0) * c;
        const Eigen::Matrix3d K = skew(j.axis);
        const Eigen::Matrix3d K2 = K * K;
        JetMat3 rot;
        for (int r = 0; r < 3; ++r)
          for (int k = 0; k < 3; ++k)
            rot[r][k] = Jet(r == k ? 1.0 : 0.0) + K(r, k) * s + K2(r, k) * omc;
        R = mul(R, rot);
      } else {
        for (int r = 0; r < 3; ++r)
          for (int k = 0; k < 3; ++k) p[r] = p[r] + j.axis[k] * (R[r][k] * x);
      }
    }
    for (int r = 0; r < 3; ++r) {
      out[r] = p[r].c[0];
      out[3 + r] = p[r].c[1];
      out[6 + r] = 2 * p[r].c[2];
      out[9 + r] = 6 * p[r].c[3];
    }
  }

  // toolDerivatives for many samples (flat arrays, `dof` per sample): returns
  // a Float64Array of 12 values per sample (position, velocity, acceleration, jerk).
  em::val toolStates(const em::val& q, const em::val& qd, const em::val& qdd,
                     const em::val& qddd) const {
    const Vectors Q = toRows(q, m_dof), QD = toRows(qd, m_dof), QDD = toRows(qdd, m_dof),
                  QDDD = toRows(qddd, m_dof);
    if (QD.size() != Q.size() || QDD.size() != Q.size() || QDDD.size() != Q.size())
      throw std::invalid_argument("toolStates: arrays of different lengths");
    std::vector<double> out(12 * Q.size());
    for (std::size_t k = 0; k < Q.size(); ++k)
      toolDerivatives(Q[k], QD[k], QDD[k], QDDD[k], &out[12 * k]);
    return toFloat64Array(out);
  }

  Vector toolVelocity(const Vector& q, const Vector& qd) const {
    const Vector z = Vector::Zero(q.size());
    double o[12];
    toolDerivatives(q, qd, z, z, o);
    return Eigen::Map<const Vector>(o + 3, 3);
  }
  Vector toolAcceleration(const Vector& q, const Vector& qd, const Vector& qdd) const {
    double o[12];
    toolDerivatives(q, qd, qdd, Vector::Zero(q.size()), o);
    return Eigen::Map<const Vector>(o + 6, 3);
  }
  Vector toolJerk(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) const {
    double o[12];
    toolDerivatives(q, qd, qdd, qddd, o);
    return Eigen::Map<const Vector>(o + 9, 3);
  }

 private:
  void add(const em::val& xyz, const em::val& rpy, const em::val& axis, int type) {
    Joint j;
    const std::vector<double> t = toDoubles(xyz), r = toDoubles(rpy);
    if (!t.empty()) {
      if (t.size() != 3) throw std::invalid_argument("xyz must have 3 values");
      j.p = Vec3(t[0], t[1], t[2]);
    }
    if (!r.empty()) {
      if (r.size() != 3) throw std::invalid_argument("rpy must have 3 values");
      j.R = rpyToMatrix(Vec3(r[0], r[1], r[2]));
    }
    j.type = type;
    if (type != 0) {
      const std::vector<double> a = toDoubles(axis);
      if (a.size() != 3) throw std::invalid_argument("axis must have 3 values");
      j.axis = Vec3(a[0], a[1], a[2]);
      if (j.axis.norm() == 0) throw std::invalid_argument("axis must be non-zero");
      j.axis.normalize();
      ++m_dof;
    }
    m_joints.push_back(j);
  }
  void checkSize(const Vector& q) const {
    if (q.size() != m_dof) throw std::invalid_argument("SerialChain: q has the wrong size");
  }
  static Mat3 skew(const Vec3& a) {
    Mat3 K;
    K << 0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0;
    return K;
  }
  static JetMat3 mul(const JetMat3& A, const JetMat3& B) {
    JetMat3 C;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        for (int k = 0; k < 3; ++k) C[r][c] = C[r][c] + A[r][k] * B[k][c];
    return C;
  }
  static JetMat3 mulConst(const JetMat3& A, const Mat3& B) {
    JetMat3 C;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        for (int k = 0; k < 3; ++k) C[r][c] = C[r][c] + B(k, c) * A[r][k];
    return C;
  }

  std::vector<Joint> m_joints;
  int m_dof = 0;
};

using SerialChainPtr = std::shared_ptr<SerialChain>;

class PathJS {
 public:
  explicit PathJS(GeometricPathPtr p) : path(std::move(p)) {}

  static PathJS cubicSpline(const em::val& waypoints, int dof, const em::val& bc,
                            const em::val& positions) {
    const Vectors wp = toRows(waypoints, dof);
    std::string bcStr;
    if (!bc.isUndefined() && !bc.isNull()) {
      if (!bc.isString()) throw std::invalid_argument("bc must be a string");
      bcStr = bc.as<std::string>();
    }
    const BoundaryCond cond(bcStr.empty() ? "not-a-knot" : bcStr.c_str());
    const Vector s = positions.isUndefined() || positions.isNull() ? Vector() : toVector(positions);
    return PathJS(PiecewisePolyPath::cubicSpline(wp, s, {cond, cond}));
  }

  // Straight lines with C2 corner blends; `tolerance` is a number or one value per joint.
  static PathJS blendedWaypoints(const em::val& waypoints, int dof, const em::val& tolerance) {
    return PathJS(PiecewisePolyPath::blendedWaypoints(toRows(waypoints, dof), toVector(tolerance)));
  }

  static PathJS cubicHermiteSpline(const em::val& waypoints, const em::val& derivatives, int dof,
                                   const em::val& positions) {
    return PathJS(PiecewisePolyPath::cubicHermiteSpline(
        toRows(waypoints, dof), toRows(derivatives, dof), toVector(positions)));
  }

  // This path smoothed within a tube of `tolerance` (a number or one value per joint).
  PathJS smooth(const em::val& tolerance) const {
    Vector d = toVector(tolerance);
    if (d.size() == 1 && path->dof() > 1) d = Vector::Constant(path->dof(), d[0]);
    return PathJS(smoothPath(path, d));
  }

  int dof() const { return path->dof(); }
  em::val interval() const {
    const Bound b = path->pathInterval();
    return toFloat64Array(std::vector<double>{b[0], b[1]});
  }
  // Exact attained per-joint `(lower, upper)` position range over interval(): {lower, upper}.
  em::val bounds() const {
    const auto pp = std::dynamic_pointer_cast<PiecewisePolyPath>(path);
    if (!pp) throw std::invalid_argument("Path.bounds() requires a piecewise polynomial path.");
    const auto [lo, hi] = pp->bounds();
    em::val out = em::val::object();
    out.set("lower", toFloat64Array(lo));
    out.set("upper", toFloat64Array(hi));
    return out;
  }
  // Derivative of the given order with respect to s at each of `positions` (flat).
  em::val eval(const em::val& positions, int order) const {
    return flatten(path->eval(toVector(positions), order));
  }
  // Path positions of the input waypoints (empty if unknown).
  em::val waypointPositions() const {
    if (auto pp = std::dynamic_pointer_cast<PiecewisePolyPath>(path))
      return toFloat64Array(pp->waypointPositions());
    return toFloat64Array(std::vector<double>{});
  }

  GeometricPathPtr path;
};

bool isPlainObject(const em::val& object) {
  if (object.isUndefined() || object.isNull()) return false;
  const em::val arrayBuffer = em::val::global("ArrayBuffer");
  // clang-format off
  const bool isArrayBuffer = object.instanceof(arrayBuffer);
  // clang-format on
  return object.typeOf().as<std::string>() == "object" && !object.isArray() &&
         !arrayBuffer.call<bool>("isView", object) && !isArrayBuffer;
}

void validateKeys(const em::val& object, std::initializer_list<const char*> allowed,
                  const char* context) {
  if (object.isUndefined() || object.isNull()) return;
  if (!isPlainObject(object))
    throw std::invalid_argument(std::string(context) + " must be a plain object");
  const em::val keys = em::val::global("Object").call<em::val>("keys", object);
  const unsigned len = keys["length"].as<unsigned>();
  for (unsigned i = 0; i < len; ++i) {
    const std::string key = keys[i].as<std::string>();
    const bool ok = std::find_if(allowed.begin(), allowed.end(),
                                 [&](const char* a) { return key == a; }) != allowed.end();
    if (!ok) {
      std::string msg = std::string("Unknown key \"") + key + "\" in " + context + " (valid: ";
      bool first = true;
      for (const char* a : allowed) {
        if (!first) msg += ", ";
        msg += a;
        first = false;
      }
      msg += ")";
      throw std::invalid_argument(msg);
    }
  }
}

// Parse optional piecewise-linear scale knots `{s: [...], v: [...]}`.
bool parseScaleKnots(const em::val& scale, Vector& sOut, Vector& vOut) {
  if (scale.isUndefined() || scale.isNull()) return false;
  validateKeys(scale, {"s", "v"}, "scale");
  const std::vector<double> s = toDoubles(scale["s"]), v = toDoubles(scale["v"]);
  if (s.empty() && v.empty()) return false;
  sOut = Eigen::Map<const Vector>(s.data(), static_cast<Eigen::Index>(s.size()));
  vOut = Eigen::Map<const Vector>(v.data(), static_cast<Eigen::Index>(v.size()));
  return true;
}

constraint::ScalarLimitFn piecewiseLinear(const em::val& scale) {
  Vector s, v;
  if (!parseScaleKnots(scale, s, v)) return nullptr;
  return constraint::piecewiseLinearScale(s, v);
}

// Symmetric limits `limit`, scaled along the path by the optional knots `scale`.
constraint::Limits limitsOf(const em::val& limit, const em::val& scale) {
  const constraint::Limits limits(toVector(limit));
  Vector s, v;
  if (!parseScaleKnots(scale, s, v)) return limits;
  return limits.scaled(s, v);
}

class ConstraintsJS {
 public:
  // Joint limits: `limit` has one value per joint (symmetric). The optional
  // knots scale it along the path.
  void jointVelocity(const em::val& limit, const em::val& scale) {
    items.push_back(std::make_shared<constraint::JointVelocity>(limitsOf(limit, scale)));
  }
  void jointAcceleration(const em::val& limit, const em::val& scale) {
    items.push_back(std::make_shared<constraint::JointAcceleration>(limitsOf(limit, scale)));
  }
  void jointJerk(const em::val& limit, const em::val& scale) {
    items.push_back(std::make_shared<constraint::JointJerk>(limitsOf(limit, scale)));
  }

  // Euclidean norm of the tool point's linear velocity, acceleration or jerk.
  // Snapshots `chain` so subsequent mutations to the SerialChain do not alter registered limits.
  void toolVelocityNorm(const SerialChainPtr& chain, double limit, const em::val& scale) {
    auto snap = snapshotChain(chain);
    auto k = [snap](const Vector& q, const Vector& qd) { return snap->toolVelocity(q, qd); };
    auto fn = piecewiseLinear(scale);
    items.push_back(
        fn ? std::make_shared<constraint::ToolVelocityNorm>(k, constraint::scaledLimit(limit, fn))
           : std::make_shared<constraint::ToolVelocityNorm>(k, limit));
  }
  void toolAccelerationNorm(const SerialChainPtr& chain, double limit, const em::val& scale) {
    auto snap = snapshotChain(chain);
    auto k = [snap](const Vector& q, const Vector& qd, const Vector& qdd) {
      return snap->toolAcceleration(q, qd, qdd);
    };
    auto fn = piecewiseLinear(scale);
    items.push_back(fn ? std::make_shared<constraint::ToolAccelerationNorm>(
                             k, constraint::scaledLimit(limit, fn))
                       : std::make_shared<constraint::ToolAccelerationNorm>(k, limit));
  }
  void toolJerkNorm(const SerialChainPtr& chain, double limit, const em::val& scale) {
    auto snap = snapshotChain(chain);
    auto k = [snap](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
      return snap->toolJerk(q, qd, qdd, qddd);
    };
    auto fn = piecewiseLinear(scale);
    items.push_back(
        fn ? std::make_shared<constraint::ToolJerkNorm>(k, constraint::scaledLimit(limit, fn))
           : std::make_shared<constraint::ToolJerkNorm>(k, limit));
  }

  // Per-axis (x, y, z) limits of the tool point (symmetric, 3 values).
  void toolVelocity(const SerialChainPtr& chain, const em::val& limit, const em::val& scale) {
    auto snap = snapshotChain(chain);
    auto k = [snap](const Vector& q, const Vector& qd) { return snap->toolVelocity(q, qd); };
    items.push_back(std::make_shared<constraint::ToolVelocity>(k, limitsOf(limit, scale)));
  }
  void toolAcceleration(const SerialChainPtr& chain, const em::val& limit, const em::val& scale) {
    auto snap = snapshotChain(chain);
    auto k = [snap](const Vector& q, const Vector& qd, const Vector& qdd) {
      return snap->toolAcceleration(q, qd, qdd);
    };
    items.push_back(std::make_shared<constraint::ToolAcceleration>(k, limitsOf(limit, scale)));
  }
  void toolJerk(const SerialChainPtr& chain, const em::val& limit, const em::val& scale) {
    auto snap = snapshotChain(chain);
    auto k = [snap](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
      return snap->toolJerk(q, qd, qdd, qddd);
    };
    items.push_back(std::make_shared<constraint::ToolJerk>(k, limitsOf(limit, scale)));
  }

  int size() const { return static_cast<int>(items.size()); }
  void clear() { items.clear(); }

  LinearConstraintPtrs items;

 private:
  static SerialChainPtr snapshotChain(const SerialChainPtr& chain) {
    if (!chain) throw std::invalid_argument("chain must not be null");
    return std::make_shared<SerialChain>(*chain);
  }
};

// ---------------------------------------------------------------------------
// Trajectory and plan().

class TrajectoryJS {
 public:
  explicit TrajectoryJS(ParameterizerPtr t) : traj(std::move(t)) {}

  double duration() const { return traj->duration(); }
  int dof() const { return traj->dof(); }

  // Samples every `dt` seconds (the last one at duration()): an object with
  // t, s (path position), sd (path velocity), dof, and q, qd, qdd, qddd flattened (dof per sample).
  em::val sample(double dt) const {
    Vector ts;
    Vectors q, qd, qdd, qddd;
    traj->sampleAtCycle(dt, ts, q, qd, qdd, qddd);
    return pack(ts, q, qd, qdd, qddd);
  }
  // The same at the given times.
  em::val evalAt(const em::val& times) const {
    const Vector ts = toVector(times);
    Vectors q, qd, qdd, qddd;
    traj->evalDerivatives(ts, q, qd, qdd, qddd);
    return pack(ts, q, qd, qdd, qddd);
  }
  // Earliest time at which the trajectory reaches path position s.
  double timeAtPathPosition(double s) const { return traj->timeAtPathPosition(s); }
  // Arrival times [s] at the path's input waypoints (empty if unavailable).
  em::val waypointTimes() const { return toFloat64Array(traj->waypointTimes()); }
  // Exact attained per-joint position range over the trajectory: {lower, upper}.
  em::val bounds() const {
    const auto pp = std::dynamic_pointer_cast<PiecewisePolyPath>(traj->geometricPath());
    if (!pp)
      throw std::invalid_argument("Trajectory.bounds() requires a piecewise polynomial path.");
    const auto [lo, hi] = pp->bounds();
    em::val out = em::val::object();
    out.set("lower", toFloat64Array(lo));
    out.set("upper", toFloat64Array(hi));
    return out;
  }
  // States at time t, to continue the trajectory: the `start` option of planWaypoints() and plan().
  em::val jointState(double t) const {
    const JointState state = traj->jointState(t);
    em::val out = em::val::object();
    out.set("position", toFloat64Array(state.position));
    out.set("velocity", toFloat64Array(state.velocity));
    out.set("acceleration", toFloat64Array(state.acceleration));
    return out;
  }
  em::val pathState(double t) const {
    const PathState state = traj->pathState(t);
    em::val out = em::val::object();
    out.set("position", state.position.value_or(0));
    out.set("velocity", state.velocity);
    out.set("acceleration", state.acceleration);
    return out;
  }

 private:
  em::val pack(const Vector& ts, const Vectors& q, const Vectors& qd, const Vectors& qdd,
               const Vectors& qddd) const {
    em::val out = em::val::object();
    out.set("t", toFloat64Array(ts));
    Vector s, sd, sdd, sddd;
    traj->evalPathPosition(ts, s, sd, sdd, sddd);
    out.set("s", toFloat64Array(s));
    out.set("sd", toFloat64Array(sd));
    out.set("dof", traj->dof());
    out.set("q", flatten(q));
    out.set("qd", flatten(qd));
    out.set("qdd", flatten(qdd));
    out.set("qddd", flatten(qddd));
    return out;
  }

  ParameterizerPtr traj;
};

// The JavaScript object for a result: see plan() below.
em::val toResult(const PlanResult& r) {
  em::val out = em::val::object();
  out.set("ok", r.ok());
  out.set("status", std::string(toString(r.status())));
  out.set("message", r.data.message);
  em::val warnings = em::val::array();
  for (const std::string& warning : r.data.warnings) warnings.call<void>("push", warning);
  out.set("warnings", warnings);
  out.set("computeTime", r.data.compute_time);
  out.set("timeScaling", r.data.time_scaling);
  out.set("stationary", r.data.stationary);
  out.set("limitsSatisfied", r.data.limits_satisfied);
  out.set("minimumDuration",
          r.data.minimum_duration ? em::val(*r.data.minimum_duration) : em::val::null());
  out.set("maxLimitRatio",
          r.data.max_limit_ratio ? em::val(*r.data.max_limit_ratio) : em::val::null());
  out.set("limitingConstraint",
          r.data.limiting_constraint ? em::val(*r.data.limiting_constraint) : em::val::null());
  out.set("limitingPosition",
          r.data.limiting_position ? em::val(*r.data.limiting_position) : em::val::null());
  out.set("failurePosition",
          r.data.failure_position ? em::val(*r.data.failure_position) : em::val::null());
  out.set("duration", r.trajectory ? r.trajectory->duration() : 0.0);
  out.set("trajectory",
          r.trajectory ? em::val(std::make_shared<TrajectoryJS>(r.trajectory)) : em::val::null());
  out.set("bestAttempt", r.best_attempt ? em::val(std::make_shared<TrajectoryJS>(r.best_attempt))
                                        : em::val::null());
  return out;
}

bool hasOption(const em::val& options, const char* k) {
  return !options.isUndefined() && !options.isNull() && !options[k].isUndefined() &&
         !options[k].isNull();
}

bool readBool(const em::val& options, const char* k) {
  const em::val value = options[k];
  if (value.typeOf().as<std::string>() != "boolean")
    throw std::invalid_argument(std::string(k) + " must be a boolean");
  return value.as<bool>();
}

double readNumber(const em::val& options, const char* k) {
  const em::val value = options[k];
  if (!value.isNumber()) throw std::invalid_argument(std::string(k) + " must be a number");
  return value.as<double>();
}

std::string readString(const em::val& options, const char* k) {
  const em::val value = options[k];
  if (!value.isString()) throw std::invalid_argument(std::string(k) + " must be a string");
  return value.as<std::string>();
}

// Options start and end of plan() and planWaypoints(): { position, velocity, acceleration }, each
// optional.
em::val stateObject(const em::val& options, const char* k) {
  const em::val object = options[k];
  if (!isPlainObject(object))
    throw std::invalid_argument(std::string(k) +
                                " must be an object with position, velocity, or acceleration");
  validateKeys(object, {"position", "velocity", "acceleration"}, k);
  return object;
}

PathState readPathState(const em::val& options, const char* k) {
  PathState state;
  if (!hasOption(options, k)) return state;
  const em::val object = stateObject(options, k);
  if (hasOption(object, "position")) state.position = readNumber(object, "position");
  if (hasOption(object, "velocity")) state.velocity = readNumber(object, "velocity");
  if (hasOption(object, "acceleration")) state.acceleration = readNumber(object, "acceleration");
  return state;
}

JointState readJointState(const em::val& options, const char* k) {
  JointState state;
  if (!hasOption(options, k)) return state;
  const em::val object = stateObject(options, k);
  if (hasOption(object, "position")) state.position = toVector(object["position"]);
  if (hasOption(object, "velocity")) state.velocity = toVector(object["velocity"]);
  if (hasOption(object, "acceleration")) state.acceleration = toVector(object["acceleration"]);
  return state;
}

int readInt(const em::val& options, const char* k) {
  // Checked as a double first: as<int>() truncates fractions and wraps large values.
  const em::val value = options[k];
  const double n = value.isNumber() ? value.as<double>() : std::nan("");
  if (!(n >= -1e6 && n <= 1e6) || n != std::floor(n))
    throw std::invalid_argument(std::string(k) + " must be an integer of at most 1e6");
  return static_cast<int>(n);
}

// plan(path, constraints, options): planning failures are reported in the returned
// status rather than thrown (wrong JS option types or unknown option keys throw Error).
// `options` (all optional):
//   start, end: states along the path { position, velocity, acceleration } (default: at rest at
//     the start and the end of the path)
//   algorithm: "auto" | "toppra" | "toppra3"
//   output: "default" | "constAccel" | "quinticSpline"
//   intervals: number of uniform grid intervals (0 = auto)
//   gridpoints: explicit gridpoints
//   duration: target duration (0 = time-optimal)
//   cycleTime: controller period to round the duration up to
//   enforcement: boolean or { enabled, maxIterations, tolerance, gridRefinements,
//     uniformSlowdown, samplesPerSegment }
//   toppra3: { maxIterations, tolerance, zeroEndAcceleration, stopAtFirstValid }
//   strict: true starts from strictPlanOptions() instead of default fast PlanOptions
//   fastMode: override PlanOptions::fast_mode explicitly
// Returns { ok, status, message, warnings, duration, computeTime, limitsSatisfied,
//           minimumDuration, trajectory | null, bestAttempt | null, limitingConstraint,
//           limitingPosition, maxLimitRatio, timeScaling }.
// `trajectory` is non-null only when `ok` is true; `bestAttempt` is populated on
// ERR_LIMITS_NOT_SATISFIED and ERR_TARGET_DURATION.
em::val planJS(const PathJS& path, const ConstraintsJS& constraints, const em::val& options) {
  validateKeys(options,
               {"algorithm", "output", "intervals", "gridpoints", "duration", "cycleTime",
                "enforcement", "toppra3", "strict", "fastMode", "start", "end"},
               "options");
  auto has = [&](const char* k) { return hasOption(options, k); };
  PlanOptions opt =
      (has("strict") && readBool(options, "strict")) ? strictPlanOptions() : fastPlanOptions();
  if (has("algorithm")) {
    const std::string a = readString(options, "algorithm");
    if (a == "toppra")
      opt.algorithm = PlanOptions::Algorithm::TOPPRA;
    else if (a == "toppra3")
      opt.algorithm = PlanOptions::Algorithm::TOPPRA3;
    else if (a == "auto")
      opt.algorithm = PlanOptions::Algorithm::Auto;
    else {
      PlanResult unknown;
      unknown.data.status = ReturnCode::ERR_INVALID_INPUT;
      unknown.data.message =
          "algorithm must be \"auto\", \"toppra\", or \"toppra3\", got \"" + a + "\".";
      return toResult(unknown);
    }
  }
  if (has("output")) {
    const std::string o = readString(options, "output");
    if (o == "default")
      opt.output = OutputType::Default;
    else if (o == "constAccel")
      opt.output = OutputType::ConstAccel;
    else if (o == "quinticSpline")
      opt.output = OutputType::QuinticSpline;
    else {
      PlanResult unknown;
      unknown.data.status = ReturnCode::ERR_INVALID_INPUT;
      unknown.data.message =
          "output must be \"default\", \"constAccel\", or \"quinticSpline\", got \"" + o + "\".";
      return toResult(unknown);
    }
  }
  if (has("intervals")) opt.intervals = readInt(options, "intervals");
  if (has("gridpoints")) opt.gridpoints = toVector(options["gridpoints"]);
  if (has("duration")) opt.duration = readNumber(options, "duration");
  if (has("cycleTime")) opt.cycle_time = readNumber(options, "cycleTime");
  if (has("enforcement")) {
    const em::val enf = options["enforcement"];
    if (enf.typeOf().as<std::string>() == "boolean") {
      opt.enforcement.enabled = enf.as<bool>();
    } else if (isPlainObject(enf)) {
      validateKeys(enf,
                   {"enabled", "maxIterations", "tolerance", "gridRefinements", "uniformSlowdown",
                    "samplesPerSegment"},
                   "enforcement");
      if (hasOption(enf, "enabled")) opt.enforcement.enabled = readBool(enf, "enabled");
      if (hasOption(enf, "maxIterations"))
        opt.enforcement.max_iterations = readInt(enf, "maxIterations");
      if (hasOption(enf, "tolerance")) opt.enforcement.tolerance = readNumber(enf, "tolerance");
      if (hasOption(enf, "gridRefinements"))
        opt.enforcement.grid_refinements = readInt(enf, "gridRefinements");
      if (hasOption(enf, "uniformSlowdown"))
        opt.enforcement.uniform_slowdown = readBool(enf, "uniformSlowdown");
      if (hasOption(enf, "samplesPerSegment"))
        opt.enforcement.samples_per_segment = readInt(enf, "samplesPerSegment");
    } else {
      throw std::invalid_argument("enforcement must be a boolean or an options object");
    }
  }
  if (has("toppra3")) {
    const em::val t3 = options["toppra3"];
    if (!isPlainObject(t3)) throw std::invalid_argument("toppra3 must be an options object");
    validateKeys(t3, {"maxIterations", "tolerance", "zeroEndAcceleration", "stopAtFirstValid"},
                 "toppra3");
    if (hasOption(t3, "maxIterations")) opt.toppra3.max_iterations = readInt(t3, "maxIterations");
    if (hasOption(t3, "tolerance")) opt.toppra3.tolerance = readNumber(t3, "tolerance");
    if (hasOption(t3, "zeroEndAcceleration"))
      opt.toppra3.zero_end_acceleration = readBool(t3, "zeroEndAcceleration");
    if (hasOption(t3, "stopAtFirstValid"))
      opt.toppra3.stop_at_first_valid = readBool(t3, "stopAtFirstValid");
  }
  if (has("fastMode")) opt.fast_mode = readBool(options, "fastMode");

  return toResult(plan(path.path, constraints.items, readPathState(options, "start"),
                       readPathState(options, "end"), opt));
}

ZuegigOptions parseZuegigOptions(const em::val& options) {
  validateKeys(options,
               {"maxPathDeviation", "duplicateTolerance", "lowerBound", "upperBound", "duration",
                "cycleTime", "smoothingSteps", "start", "end"},
               "options");
  ZuegigOptions opt;
  auto has = [&](const char* k) { return hasOption(options, k); };
  if (has("maxPathDeviation")) opt.max_path_deviation = readNumber(options, "maxPathDeviation");
  if (has("duplicateTolerance"))
    opt.duplicate_tolerance = readNumber(options, "duplicateTolerance");
  if (has("lowerBound")) opt.lower_bound = toVector(options["lowerBound"]);
  if (has("upperBound")) opt.upper_bound = toVector(options["upperBound"]);
  if (has("duration")) opt.duration = readNumber(options, "duration");
  if (has("cycleTime")) opt.cycle_time = readNumber(options, "cycleTime");
  if (has("smoothingSteps")) opt.smoothing_steps = readInt(options, "smoothingSteps");
  return opt;
}

// Options start and end are joint states { position, velocity, acceleration } with one value per
// joint (default: at rest at the first and last waypoint). The others are those of ZuegigOptions.
em::val planWaypointsJS(const em::val& flat, int dof, const ConstraintsJS& constraints,
                        const em::val& options) {
  const ZuegigOptions opt = parseZuegigOptions(options);
  const auto poses = toRows(flat, dof);
  return toResult(planWaypoints(poses, constraints.items, readJointState(options, "start"),
                                readJointState(options, "end"), opt));
}

em::val removeDuplicateWaypointsJS(const em::val& waypoints, int dof, double tolerance) {
  return flatten(removeDuplicateWaypoints(toRows(waypoints, dof), tolerance));
}

std::string versionJS() {
#ifdef VEGAM_VERSION
  return VEGAM_VERSION;
#else
  return "unknown";
#endif
}

// C++ exceptions (invalid input) surface in JavaScript as Error objects with
// the message of the exception: G<&f>::call wraps a function or member function.
[[noreturn]] void throwJsError(const char* what) {
  em::val::global("Error").new_(std::string(what)).throw_();
  std::abort();  // throw_() does not return
}

template <auto F, typename Sig = decltype(F)>
struct G;
template <auto F, typename R, typename... A>
struct G<F, R (*)(A...)> {
  static R call(A... a) {
    try {
      return F(std::forward<A>(a)...);
    } catch (const std::exception& e) {
      throwJsError(e.what());
    }
  }
};
template <auto F, typename C, typename R, typename... A>
struct G<F, R (C::*)(A...)> {
  static R call(C& self, A... a) {
    try {
      return (self.*F)(std::forward<A>(a)...);
    } catch (const std::exception& e) {
      throwJsError(e.what());
    }
  }
};
template <auto F, typename C, typename R, typename... A>
struct G<F, R (C::*)(A...) const> {
  static R call(const C& self, A... a) {
    try {
      return (self.*F)(std::forward<A>(a)...);
    } catch (const std::exception& e) {
      throwJsError(e.what());
    }
  }
};

}  // namespace

EMSCRIPTEN_BINDINGS(vegam) {
  em::function("version", &versionJS);

  em::class_<SerialChain>("SerialChain")
      .smart_ptr_constructor("SerialChain", &std::make_shared<SerialChain>)
      .function("addFixed", em::optional_override([](SerialChain& self) {
                  G<&SerialChain::addFixed>::call(self, em::val::undefined(), em::val::undefined());
                }))
      .function("addFixed", em::optional_override([](SerialChain& self, const em::val& xyz) {
                  G<&SerialChain::addFixed>::call(self, xyz, em::val::undefined());
                }))
      .function("addFixed", &G<&SerialChain::addFixed>::call)
      .function("addRevolute", &G<&SerialChain::addRevolute>::call)
      .function("addPrismatic", &G<&SerialChain::addPrismatic>::call)
      .function("dof", &G<&SerialChain::dof>::call)
      .function("pose", &G<&SerialChain::pose>::call)
      .function("toolStates", &G<&SerialChain::toolStates>::call);

  em::class_<PathJS>("Path")
      .class_function("cubicSpline", em::optional_override([](const em::val& w, int dof) {
                        return G<&PathJS::cubicSpline>::call(w, dof, em::val::undefined(),
                                                             em::val::undefined());
                      }))
      .class_function("cubicSpline",
                      em::optional_override([](const em::val& w, int dof, const em::val& bc) {
                        return G<&PathJS::cubicSpline>::call(w, dof, bc, em::val::undefined());
                      }))
      .class_function("cubicSpline", &G<&PathJS::cubicSpline>::call)
      .class_function("blendedWaypoints", &G<&PathJS::blendedWaypoints>::call)
      .class_function("cubicHermiteSpline", &G<&PathJS::cubicHermiteSpline>::call)
      .function("smooth", &G<&PathJS::smooth>::call)
      .function("dof", &G<&PathJS::dof>::call)
      .function("interval", &G<&PathJS::interval>::call)
      .function("bounds", &G<&PathJS::bounds>::call)
      .function("eval", &G<&PathJS::eval>::call)
      .function("waypointPositions", &G<&PathJS::waypointPositions>::call);

  // Each constraint takes an optional last argument `scale` = {s: [...], v: [...]}:
  // a piecewise-linear factor on the limit along the path position s.
  auto cls = em::class_<ConstraintsJS>("Constraints");
  cls.constructor<>();
#define VEGAM_JOINT(name)                                                                   \
  cls.function(#name, &G<&ConstraintsJS::name>::call);                                      \
  cls.function(#name, em::optional_override([](ConstraintsJS& self, const em::val& limit) { \
                 G<&ConstraintsJS::name>::call(self, limit, em::val::undefined());          \
               }));
#define VEGAM_TOOL(name, Limit)                                                                    \
  cls.function(#name, &G<&ConstraintsJS::name>::call);                                             \
  cls.function(                                                                                    \
      #name, em::optional_override([](ConstraintsJS& self, const SerialChainPtr& c, Limit limit) { \
        G<&ConstraintsJS::name>::call(self, c, limit, em::val::undefined());                       \
      }));
  VEGAM_JOINT(jointVelocity)
  VEGAM_JOINT(jointAcceleration)
  VEGAM_JOINT(jointJerk)
  VEGAM_TOOL(toolVelocityNorm, double)
  VEGAM_TOOL(toolAccelerationNorm, double)
  VEGAM_TOOL(toolJerkNorm, double)
  VEGAM_TOOL(toolVelocity, const em::val&)
  VEGAM_TOOL(toolAcceleration, const em::val&)
  VEGAM_TOOL(toolJerk, const em::val&)
#undef VEGAM_JOINT
#undef VEGAM_TOOL
  cls.function("size", &G<&ConstraintsJS::size>::call);
  cls.function("clear", &G<&ConstraintsJS::clear>::call);

  em::class_<TrajectoryJS>("Trajectory")
      .smart_ptr<std::shared_ptr<TrajectoryJS>>("TrajectoryPtr")
      .function("duration", &G<&TrajectoryJS::duration>::call)
      .function("dof", &G<&TrajectoryJS::dof>::call)
      .function("sample", &G<&TrajectoryJS::sample>::call)
      .function("evalAt", &G<&TrajectoryJS::evalAt>::call)
      .function("timeAtPathPosition", &G<&TrajectoryJS::timeAtPathPosition>::call)
      .function("waypointTimes", &G<&TrajectoryJS::waypointTimes>::call)
      .function("bounds", &G<&TrajectoryJS::bounds>::call)
      .function("jointState", &G<&TrajectoryJS::jointState>::call)
      .function("pathState", &G<&TrajectoryJS::pathState>::call);

  em::function("plan", &G<&planJS>::call);
  em::function("plan", em::optional_override([](const PathJS& p, const ConstraintsJS& c) {
                 return G<&planJS>::call(p, c, em::val::undefined());
               }));
  em::function("planWaypoints", &G<&planWaypointsJS>::call);
  em::function("planWaypoints",
               em::optional_override([](const em::val& w, int dof, const ConstraintsJS& c) {
                 return G<&planWaypointsJS>::call(w, dof, c, em::val::undefined());
               }));
  em::function("removeDuplicateWaypoints", &G<&removeDuplicateWaypointsJS>::call);
}
