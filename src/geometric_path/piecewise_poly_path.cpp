#include <vegam/geometric_path/piecewise_poly_path.hpp>

#include "path_columns.hpp"
#include "poly_extrema.hpp"
#include "poly_shift.hpp"

#include <algorithm>
#include <cmath>
#include <ios>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace vegam {

BoundaryCond::BoundaryCond(Type type_) : type(type_) {
  switch (type_) {
    case NotAKnot:
      order = 0;
      break;
    case Clamped:
      order = 1;
      break;
    case Natural:
      order = 2;
      break;
    case Manual:
      throw std::invalid_argument("BoundaryCond: Manual requires derivative order and values.");
  }
}

BoundaryCond::BoundaryCond(int order_, const std::vector<value_type> &values_)
    : type(Manual), order(order_) {
  values = Eigen::Map<const Vector>(values_.data(), values_.size());
  if (order != 1 && order != 2) throw std::invalid_argument("BoundaryCond order must be 1 or 2.");
}

BoundaryCond::BoundaryCond(int order_, const Vector &values_)
    : type(Manual), order(order_), values(values_) {
  if (order != 1 && order != 2) throw std::invalid_argument("BoundaryCond order must be 1 or 2.");
}

BoundaryCond::BoundaryCond(const std::string &type_) {
  if (type_ == "not-a-knot") {
    type = NotAKnot;
  } else if (type_ == "clamped") {
    type = Clamped;
    order = 1;
  } else if (type_ == "natural") {
    type = Natural;
    order = 2;
  } else {
    throw std::invalid_argument("Unknown boundary condition type: " + type_ +
                                ". Expected not-a-knot, clamped or natural.");
  }
}

BoundaryCond::BoundaryCond(const char *type_) {
  if (!type_) throw std::invalid_argument("BoundaryCond: type must not be null.");
  *this = BoundaryCond(std::string(type_));
}

PiecewisePolyPath::PiecewisePolyPath(const Matrices &coefficients,
                                     std::vector<value_type> breakpoints, Vector waypointPositions)
    : m_breakpoints(std::move(breakpoints)) {
  if (coefficients.empty())
    throw std::invalid_argument("PiecewisePolyPath needs at least a segment.");
  const Eigen::Index rows = coefficients[0].rows();
  const Eigen::Index cols = coefficients[0].cols();
  if (rows <= 0 || cols <= 0)
    throw std::invalid_argument("Coefficient matrices must be non-empty.");
  m_degree = static_cast<int>(rows) - 1;
  m_dof = m_configSize = static_cast<int>(cols);
  m_numSegments = coefficients.size();
  m_segStride = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  m_coeffsFlat.resize(m_numSegments * m_segStride);
  for (std::size_t i = 0; i < m_numSegments; ++i) {
    const Matrix &c = coefficients[i];
    if (c.rows() != rows || c.cols() != cols)
      throw std::invalid_argument("All coefficient matrices must have the same shape.");
    std::copy_n(c.data(), m_segStride, m_coeffsFlat.data() + i * m_segStride);
  }
  initialize();
  setWaypointPositions(std::move(waypointPositions));
}

void PiecewisePolyPath::setWaypointPositions(Vector waypointPositions) {
  for (Eigen::Index i = 0; i < waypointPositions.size(); ++i) {
    const value_type s = waypointPositions[i];
    if (!std::isfinite(s) || s < m_breakpoints.front() || s > m_breakpoints.back() ||
        (i > 0 && s < waypointPositions[i - 1]))
      throw std::invalid_argument("Invalid waypoint position.");
  }
  m_waypointPositions = std::move(waypointPositions);
}

PiecewisePolyPath::PiecewisePolyPath(std::vector<value_type> flatCoefficients, int degree, int dof,
                                     std::vector<value_type> breakpoints)
    : GeometricPath(dof),
      m_coeffsFlat(std::move(flatCoefficients)),
      m_breakpoints(std::move(breakpoints)),
      m_degree(degree) {
  if (m_degree < 0 || m_dof <= 0)
    throw std::invalid_argument("Coefficient matrices must be non-empty.");
  if (m_breakpoints.size() < 2)
    throw std::invalid_argument("PiecewisePolyPath needs at least a segment.");
  m_numSegments = m_breakpoints.size() - 1;
  m_segStride = (static_cast<std::size_t>(m_degree) + 1) * static_cast<std::size_t>(m_dof);
  if (m_coeffsFlat.size() != m_numSegments * m_segStride)
    throw std::invalid_argument("Coefficient buffer size does not match segments, degree and dof.");
  initialize();
}

void PiecewisePolyPath::initialize() {
  if (m_breakpoints.size() != m_numSegments + 1)
    throw std::invalid_argument("Number of breakpoints must equal number of segments + 1.");
  for (value_type b : m_breakpoints)
    if (!std::isfinite(b)) throw std::invalid_argument("Breakpoints must be finite.");
  for (std::size_t i = 0; i + 1 < m_breakpoints.size(); ++i)
    if (!(m_breakpoints[i + 1] > m_breakpoints[i]))
      throw std::invalid_argument("Breakpoints must be strictly increasing.");
  if (!Eigen::Map<const Vector>(m_coeffsFlat.data(), static_cast<Eigen::Index>(m_coeffsFlat.size()))
           .allFinite())
    throw std::invalid_argument("Coefficient matrices must contain only finite values.");
}

namespace {
constexpr int kMaxStackPolyRows = 32;

value_type fallingFactorial(int p, int order) {
  value_type f = 1;
  for (int r = 0; r < order; ++r) f *= static_cast<value_type>(p - r);
  return f;
}

void fillDerivativeScale(int degree, int order, int terms, value_type *scale) {
  for (int k = 0; k < terms; ++k) scale[k] = fallingFactorial(degree - k, order);
}

// Evaluate derivative `order` (0 <= order <= degree) of one segment into `out` (length dof).
void evalPolySegment(const value_type *segData, int degree, Eigen::Index dof, int order,
                     const value_type *scale, value_type tau, value_type *out) {
  const Eigen::Index rows = static_cast<Eigen::Index>(degree) + 1;
  if (rows == 4) {
    switch (order) {
      case 0:
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type *col = segData + j * 4;
          out[j] = ((col[0] * tau + col[1]) * tau + col[2]) * tau + col[3];
        }
        return;
      case 1:
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type *col = segData + j * 4;
          out[j] = ((3 * col[0]) * tau + 2 * col[1]) * tau + col[2];
        }
        return;
      case 2:
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type *col = segData + j * 4;
          out[j] = (6 * col[0]) * tau + 2 * col[1];
        }
        return;
      default:
        for (Eigen::Index j = 0; j < dof; ++j) out[j] = 6 * segData[j * 4];
        return;
    }
  }
  const int terms = degree + 1 - order;
  if (order == 0) {
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type *col = segData + j * rows;
      value_type v = col[0];
      for (Eigen::Index k = 1; k < rows; ++k) v = v * tau + col[k];
      out[j] = v;
    }
    return;
  }
  if (scale) {
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type *col = segData + j * rows;
      value_type v = scale[0] * col[0];
      for (int k = 1; k < terms; ++k) v = v * tau + scale[k] * col[k];
      out[j] = v;
    }
    return;
  }
  for (Eigen::Index j = 0; j < dof; ++j) {
    const value_type *col = segData + j * rows;
    value_type v = fallingFactorial(degree, order) * col[0];
    for (int k = 1; k < terms; ++k) v = v * tau + fallingFactorial(degree - k, order) * col[k];
    out[j] = v;
  }
}
}  // namespace

std::size_t PiecewisePolyPath::findSegmentIndex(value_type pos) const {
  auto it = std::upper_bound(m_breakpoints.begin() + 1, m_breakpoints.end() - 1, pos);
  return static_cast<std::size_t>(it - m_breakpoints.begin()) - 1;
}

void PiecewisePolyPath::evalSegment(std::size_t seg, value_type pos, int order,
                                    Eigen::Ref<Vector> out) const {
  if (order < 0) throw std::invalid_argument("order must be non-negative.");
  if (!std::isfinite(pos))
    throw std::invalid_argument("PiecewisePolyPath: path position must be finite.");
  if (out.size() != m_dof)
    throw std::invalid_argument("PiecewisePolyPath::evalInto: output buffer size mismatch.");
  if (pos < m_breakpoints.front() || pos > m_breakpoints.back()) {
    if (order > 0) {
      out.setZero();
      return;
    }
    pos = std::clamp(pos, m_breakpoints.front(), m_breakpoints.back());
  }
  if (order > m_degree) {
    out.setZero();
    return;
  }
  value_type scaleBuf[kMaxStackPolyRows];
  value_type *scale = nullptr;
  if (order > 0 && m_degree != 3 && m_degree + 1 - order <= kMaxStackPolyRows) {
    fillDerivativeScale(m_degree, order, m_degree + 1 - order, scaleBuf);
    scale = scaleBuf;
  }
  evalPolySegment(segmentCoefficients(seg).data(), m_degree, m_dof, order, scale,
                  pos - m_breakpoints[seg], out.data());
}

PiecewisePolyPathPtr PiecewisePolyPath::segment(value_type s0, value_type s1) const {
  const value_type lo = m_breakpoints.front(), hi = m_breakpoints.back();
  const value_type tol = 1e-12 * (hi - lo);
  if (!(s0 < s1) || !(s0 >= lo - tol) || !(s1 <= hi + tol))
    throw std::invalid_argument(
        "PiecewisePolyPath::segment: need s0 < s1 within the path interval.");
  s0 = std::max(s0, lo);
  s1 = std::min(s1, hi);
  const std::size_t first = findSegmentIndex(s0);
  std::size_t last = findSegmentIndex(s1);
  // A segment that ends at a breakpoint ends with the piece before it.
  if (last > first && !(s1 > m_breakpoints[last])) --last;
  std::vector<value_type> coeffsFlat(
      m_coeffsFlat.begin() + static_cast<std::ptrdiff_t>(first * m_segStride),
      m_coeffsFlat.begin() + static_cast<std::ptrdiff_t>((last + 1) * m_segStride));
  std::vector<value_type> breakpoints(
      m_breakpoints.begin() + static_cast<std::ptrdiff_t>(first),
      m_breakpoints.begin() + static_cast<std::ptrdiff_t>(last + 2));
  // The first piece is expanded about s0 instead of its breakpoint.
  Eigen::Map<Matrix> firstPiece(coeffsFlat.data(), m_degree + 1, m_dof);
  detail::shiftPolynomialInPlace(firstPiece, s0 - breakpoints.front());
  breakpoints.front() = s0;
  breakpoints.back() = s1;
  return std::make_shared<PiecewisePolyPath>(std::move(coeffsFlat), m_degree, m_dof,
                                             std::move(breakpoints));
}

std::pair<Vector, Vector> PiecewisePolyPath::bounds() const {
  Vector lower = Vector::Constant(m_dof, infty);
  Vector upper = Vector::Constant(m_dof, -infty);
  for (std::size_t k = 0; k < m_numSegments; ++k) {
    const auto coefficients = segmentCoefficients(k);
    const value_type h = m_breakpoints[k + 1] - m_breakpoints[k];
    for (Eigen::Index j = 0; j < m_dof; ++j) {
      const auto [segLo, segHi] = detail::polyExtrema(coefficients.col(j), h);
      lower[j] = std::min(lower[j], segLo);
      upper[j] = std::max(upper[j], segHi);
    }
  }
  return {lower, upper};
}

Vector PiecewisePolyPath::evalSingle(value_type pos, int order) const {
  Vector out(m_dof);
  evalSegment(findSegmentIndex(pos), pos, order, out);
  return out;
}

void PiecewisePolyPath::evalInto(value_type pos, int order, Eigen::Ref<Vector> out) const {
  evalSegment(findSegmentIndex(pos), pos, order, out);
}

// Calls f(i, segment) for each position i, with the segment that holds it:
// found by a linear sweep while the positions increase.
template <typename F>
void PiecewisePolyPath::forEachPosition(const Vector &positions, F &&f) const {
  std::size_t seg = 0;
  const std::size_t last = m_numSegments - 1;
  for (Eigen::Index i = 0; i < positions.size(); ++i) {
    const value_type s = positions[i];
    if (i == 0 || !(s >= positions[i - 1])) {
      seg = findSegmentIndex(s);
    } else {
      while (seg < last && s >= m_breakpoints[seg + 1]) ++seg;
    }
    f(i, seg);
  }
}

void PiecewisePolyPath::evalInto(const Vector &positions, int order, Vectors &out) const {
  const std::size_t n = static_cast<std::size_t>(positions.size());
  if (out.size() != n) out.resize(n);
  forEachPosition(positions, [&](Eigen::Index i, std::size_t seg) {
    Vector &o = out[static_cast<std::size_t>(i)];
    if (o.size() != m_dof) o.resize(m_dof);
    evalSegment(seg, positions[i], order, o);
  });
}

void PiecewisePolyPath::evalColumns(const Vector &positions, int order,
                                    Eigen::Ref<Matrix> out) const {
  if (order < 0) throw std::invalid_argument("order must be non-negative.");
  checkColumns(positions, order, out);
  if (!positions.allFinite())
    throw std::invalid_argument("PiecewisePolyPath: path positions must be finite.");
  if (order > m_degree) {
    out.setZero();
    return;
  }
  value_type scaleBuf[kMaxStackPolyRows];
  value_type *scale = nullptr;
  if (order > 0 && m_degree != 3 && m_degree + 1 - order <= kMaxStackPolyRows) {
    fillDerivativeScale(m_degree, order, m_degree + 1 - order, scaleBuf);
    scale = scaleBuf;
  }
  const value_type lo = m_breakpoints.front(), hi = m_breakpoints.back();
  const Eigen::Index stride = out.outerStride();
  value_type *base = out.data();
  forEachPosition(positions, [&](Eigen::Index i, std::size_t seg) {
    value_type *dst = base + i * stride;
    value_type pos = positions[i];
    if (pos < lo || pos > hi) {
      if (order > 0) {
        std::fill_n(dst, m_dof, value_type(0));
        return;
      }
      pos = std::clamp(pos, lo, hi);
    }
    evalPolySegment(segmentCoefficients(seg).data(), m_degree, m_dof, order, scale,
                    pos - m_breakpoints[seg], dst);
  });
}

Vectors PiecewisePolyPath::eval(const Vector &positions, int order) const {
  Vectors outputs;
  evalInto(positions, order, outputs);
  return outputs;
}

value_type PiecewisePolyPath::derivativeJump(int order, value_type *where) const {
  if (order < 0) throw std::invalid_argument("order must be non-negative.");
  const std::size_t nseg = m_numSegments;
  if (order > m_degree || nseg < 2) return 0;
  Vector left(m_dof), right(m_dof);
  Vector scale = Vector::Zero(m_dof), positions = Vector::Zero(m_dof);
  Vector slopes = Vector::Zero(m_dof);
  Matrix jumps(nseg - 1, m_dof);
  for (std::size_t k = 0; k <= nseg; ++k) {
    // One-sided limits at breakpoint k (a single one at both ends).
    const std::size_t l = k == 0 ? 0 : k - 1, r = k == nseg ? nseg - 1 : k;
    evalSegment(l, m_breakpoints[k], order, left);
    evalSegment(r, m_breakpoints[k], order, right);
    scale = scale.cwiseMax(left.cwiseAbs()).cwiseMax(right.cwiseAbs());
    if (k > 0 && k < nseg) jumps.row(k - 1) = (left - right).cwiseAbs().transpose();
    evalSegment(r, m_breakpoints[k], 0, right);
    positions = positions.cwiseMax(right.cwiseAbs());
    if (order > 1) {
      evalSegment(r, m_breakpoints[k], 1, right);
      slopes = slopes.cwiseMax(right.cwiseAbs());
    }
    // The derivative can vanish at every breakpoint (straight segments
    // joined by blends): its magnitude is also taken inside the segments.
    if (k < nseg) {
      evalSegment(k, 0.5 * (m_breakpoints[k] + m_breakpoints[k + 1]), order, right);
      scale = scale.cwiseMax(right.cwiseAbs());
    }
  }
  // A joint that does not move has derivatives made of roundoff only: its
  // jumps are measured against the roundoff of its positions as well.
  if (order > 0) {
    const value_type length = m_breakpoints.back() - m_breakpoints.front();
    scale = scale.cwiseMax(1e-6 * positions / std::pow(length, order));
    // An affine move has a nonzero slope but no true higher derivatives.
    if (order > 1) scale = scale.cwiseMax(slopes / std::pow(length, order - 1));
  }
  value_type worst = 0;
  for (std::size_t k = 0; k + 1 < nseg; ++k) {
    for (Eigen::Index j = 0; j < m_dof; ++j) {
      if (!(jumps(k, j) > worst * scale[j])) continue;
      worst = jumps(k, j) / scale[j];
      if (where) *where = m_breakpoints[k + 1];
    }
  }
  return worst;
}

Bound PiecewisePolyPath::pathInterval() const {
  return Bound{m_breakpoints.front(), m_breakpoints.back()};
}

namespace {
class ClassicLocaleGuard {
 public:
  explicit ClassicLocaleGuard(std::ios_base &stream)
      : m_stream(stream), m_previous(stream.imbue(std::locale::classic())) {}
  ~ClassicLocaleGuard() { m_stream.imbue(m_previous); }
  ClassicLocaleGuard(const ClassicLocaleGuard &) = delete;
  ClassicLocaleGuard &operator=(const ClassicLocaleGuard &) = delete;

 private:
  std::ios_base &m_stream;
  std::locale m_previous;
};
class StreamPrecisionGuard {
 public:
  StreamPrecisionGuard(std::ios_base &stream, std::streamsize precision)
      : m_stream(stream), m_previous(stream.precision(precision)) {}
  ~StreamPrecisionGuard() { m_stream.precision(m_previous); }
  StreamPrecisionGuard(const StreamPrecisionGuard &) = delete;
  StreamPrecisionGuard &operator=(const StreamPrecisionGuard &) = delete;

 private:
  std::ios_base &m_stream;
  std::streamsize m_previous;
};
}  // namespace

void PiecewisePolyPath::serialize(std::ostream &os) const {
  const ClassicLocaleGuard localeGuard(os);
  const StreamPrecisionGuard precisionGuard(os, 17);
  os << m_numSegments << ' ' << m_degree << ' ' << m_dof << '\n';
  for (value_type b : m_breakpoints) os << b << ' ';
  os << '\n';
  const Eigen::Index rows = m_degree + 1;
  for (std::size_t i = 0; i < m_numSegments; ++i) {
    const value_type *seg = segmentCoefficients(i).data();
    for (Eigen::Index r = 0; r < rows; ++r)
      for (Eigen::Index k = 0; k < m_dof; ++k) os << seg[k * rows + r] << ' ';
    os << '\n';
  }
  if (m_waypointPositions.size() > 0) {
    os << "waypoints " << m_waypointPositions.size() << '\n';
    for (Eigen::Index i = 0; i < m_waypointPositions.size(); ++i)
      os << m_waypointPositions[i] << ' ';
    os << '\n';
  }
}

PiecewisePolyPathPtr PiecewisePolyPath::deserialize(std::istream &is) {
  const ClassicLocaleGuard localeGuard(is);
  long long nsegIn = 0;
  int degree = -1, dof = 0;
  if (!(is >> nsegIn >> degree >> dof))
    throw std::runtime_error("PiecewisePolyPath: cannot read header.");
  if (nsegIn <= 0 || degree < 0 || dof <= 0)
    throw std::runtime_error("PiecewisePolyPath: invalid header dimensions.");
  const std::size_t maxElems = std::vector<value_type>().max_size();
  const unsigned long long nsegRaw = static_cast<unsigned long long>(nsegIn);
  const std::size_t degreeSz = static_cast<std::size_t>(degree);
  if (nsegRaw >= maxElems || degreeSz >= maxElems)
    throw std::runtime_error("PiecewisePolyPath: invalid header dimensions.");
  const std::size_t nseg = static_cast<std::size_t>(nsegRaw);
  const std::size_t rows = degreeSz + 1;
  const std::size_t cols = static_cast<std::size_t>(dof);
  if (cols > maxElems / rows)
    throw std::runtime_error("PiecewisePolyPath: invalid header dimensions.");
  const std::size_t segStride = rows * cols;
  if (nseg > maxElems / segStride)
    throw std::runtime_error("PiecewisePolyPath: invalid header dimensions.");
  std::vector<value_type> breakpoints;
  for (std::size_t i = 0; i <= nseg; ++i) {
    value_type b = 0;
    if (!(is >> b)) throw std::runtime_error("PiecewisePolyPath: truncated stream.");
    breakpoints.push_back(b);
  }
  std::vector<value_type> coeffsFlat;
  std::vector<value_type> rawSeg;
  for (std::size_t i = 0; i < nseg; ++i) {
    rawSeg.clear();
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t k = 0; k < cols; ++k) {
        value_type val = 0;
        if (!(is >> val)) throw std::runtime_error("PiecewisePolyPath: truncated stream.");
        rawSeg.push_back(val);
      }
    }
    const std::size_t base = coeffsFlat.size();
    coeffsFlat.resize(base + segStride);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t k = 0; k < cols; ++k) coeffsFlat[base + k * rows + r] = rawSeg[r * cols + k];
  }
  auto path = std::make_shared<PiecewisePolyPath>(std::move(coeffsFlat), degree, dof,
                                                  std::move(breakpoints));
  // Optional trailing waypoint positions (leave any following serialized path untouched, and do
  // not touch the stream at EOF lest istream::sentry set failbit).
  if (is.good()) {
    is >> std::ws;
    if (is.good() && is.peek() == 'w') {
      std::string tag;
      if (!(is >> tag) || tag != "waypoints")
        throw std::runtime_error("PiecewisePolyPath: invalid trailing section.");
      long long wpCountIn = -1;
      if (!(is >> wpCountIn) || wpCountIn < 0 ||
          static_cast<unsigned long long>(wpCountIn) >= maxElems)
        throw std::runtime_error("PiecewisePolyPath: invalid waypoint count.");
      std::vector<value_type> wpVec;
      // Do not pre-reserve wpCountIn so malformed counts fail on EOF without OOM.
      for (long long i = 0; i < wpCountIn; ++i) {
        value_type s = 0;
        if (!(is >> s))
          throw std::runtime_error("PiecewisePolyPath: truncated waypoint positions.");
        wpVec.push_back(s);
      }
      if (!wpVec.empty()) {
        Vector wp = Eigen::Map<const Vector>(wpVec.data(), static_cast<Eigen::Index>(wpVec.size()));
        path->setWaypointPositions(std::move(wp));
      }
    }
  }
  return path;
}

namespace {
// Blend midpoint deviation g(0)/2 for degree-4 (flat) and degree-6 (smooth) shapes.
constexpr value_type kFlatBlend = 3.0 / 16, kSmoothBlend = 5.0 / 32;
constexpr value_type kShortestBlend = 1e-9;

// Write coefficients (highest power first, column-major 4 x dof) of the cubic Hermite
// segment of length h with start value y0, secant slope (y1 - y0) / h, and endpoint
// derivatives (m0, m1) directly into `dst`.
void writeHermiteCoefficients(const Eigen::Ref<const Vector> &y0,
                              const Eigen::Ref<const Vector> &slope,
                              const Eigen::Ref<const Vector> &m0,
                              const Eigen::Ref<const Vector> &m1, value_type h, value_type *dst) {
  const Eigen::Index dof = y0.size();
  const value_type h2 = h * h;
  for (Eigen::Index j = 0; j < dof; ++j, dst += 4) {
    const value_type sl = slope[j], v0 = m0[j], v1 = m1[j];
    dst[0] = (v0 + v1 - 2 * sl) / h2;
    dst[1] = (3 * sl - 2 * v0 - v1) / h;
    dst[2] = v0;
    dst[3] = y0[j];
  }
}

// Tridiagonal solver A * X^T = rhs^T in place with partial pivoting (LAPACK dgtsv).
// Column i of `rhs` holds all joints at knot i contiguously.
void solveTridiagonal(value_type *dl, value_type *d, value_type *du, Matrix &rhs) {
  const Eigen::Index n = rhs.cols();
  std::vector<value_type> du2;
  Vector tmp;
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    if (std::abs(d[idx]) >= std::abs(dl[idx])) {
      if (d[idx] == 0 || !std::isfinite(d[idx]))
        throw std::runtime_error("CubicSpline: singular system.");
      const value_type fact = dl[idx] / d[idx];
      d[idx + 1] -= fact * du[idx];
      rhs.col(i + 1) -= fact * rhs.col(i);
    } else {
      if (dl[idx] == 0 || !std::isfinite(dl[idx]))
        throw std::runtime_error("CubicSpline: singular system.");
      if (du2.empty()) {
        du2.assign(static_cast<std::size_t>(n), 0.0);
        tmp.resize(rhs.rows());
      }
      const value_type fact = d[idx] / dl[idx];
      d[idx] = dl[idx];
      const value_type old_d_next = d[idx + 1];
      d[idx + 1] = du[idx] - fact * old_d_next;
      du[idx] = old_d_next;
      if (i + 2 < n) {
        du2[idx] = du[idx + 1];
        du[idx + 1] = -fact * du2[idx];
      }
      tmp = rhs.col(i);
      rhs.col(i) = rhs.col(i + 1);
      rhs.col(i + 1) = tmp - fact * rhs.col(i);
    }
  }
  const std::size_t last = static_cast<std::size_t>(n - 1);
  if (d[last] == 0 || !std::isfinite(d[last]))
    throw std::runtime_error("CubicSpline: singular system.");
  rhs.col(n - 1) /= d[last];
  rhs.col(n - 2) = (rhs.col(n - 2) - du[last - 1] * rhs.col(n - 1)) / d[last - 1];
  if (du2.empty()) {
    for (Eigen::Index i = n - 3; i >= 0; --i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      rhs.col(i) = (rhs.col(i) - du[idx] * rhs.col(i + 1)) / d[idx];
    }
  } else {
    for (Eigen::Index i = n - 3; i >= 0; --i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      rhs.col(i) = (rhs.col(i) - du[idx] * rhs.col(i + 1) - du2[idx] * rhs.col(i + 2)) / d[idx];
    }
  }
}

// Scaled Euclidean distance (neither overflows nor underflows), without allocating.
value_type scaledDistance(const Eigen::Ref<const Vector> &p, const Eigen::Ref<const Vector> &q) {
  value_type scale = 0;
  for (Eigen::Index j = 0; j < p.size(); ++j) scale = std::max(scale, std::abs(q[j] - p[j]));
  if (!(scale > 0)) return 0.0;
  if (!std::isfinite(scale)) return scale;
  value_type sum = 0;
  for (Eigen::Index j = 0; j < p.size(); ++j) {
    const value_type d = (q[j] - p[j]) / scale;
    sum += d * d;
  }
  return scale * std::sqrt(sum);
}

Matrix packWaypoints(const Vectors &waypoints, const char *who) {
  if (waypoints.empty()) return Matrix();
  const Eigen::Index dof = waypoints[0].size();
  if (dof == 0) throw std::invalid_argument(std::string(who) + ": waypoints must be non-empty.");
  const Eigen::Index n = static_cast<Eigen::Index>(waypoints.size());
  Matrix packed(dof, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    const Vector &w = waypoints[static_cast<std::size_t>(i)];
    if (w.size() != dof)
      throw std::invalid_argument(std::string(who) + ": inconsistent waypoint sizes.");
    packed.col(i) = w;
  }
  return packed;
}

// Runs of consecutive waypoints that are `close` to the first waypoint of the run.
// `kept[r]` is the waypoint that stands for run r: its first, except for the last run, which
// keeps the last waypoint so that the path still ends there. `runOf[i]` is the run of
// waypoint i.
struct WaypointRuns {
  std::vector<std::size_t> kept;
  std::vector<std::size_t> runOf;
};

template <typename Close>
WaypointRuns waypointRuns(std::size_t count, Close &&close) {
  WaypointRuns runs;
  runs.runOf.assign(count, 0);
  if (count == 0) return runs;
  runs.kept.reserve(count);
  runs.kept.push_back(0);
  for (std::size_t i = 1; i < count; ++i) {
    if (!close(runs.kept.back(), i)) runs.kept.push_back(i);
    runs.runOf[i] = runs.kept.size() - 1;
  }
  if (runs.kept.size() > 1) {
    const std::size_t last = count - 1;
    // The last waypoint can be up to the tolerance from the start of its run, so it may be
    // close to the run before: merge that run too.
    while (runs.kept.size() > 2 && close(runs.kept[runs.kept.size() - 2], last))
      runs.kept.pop_back();
    runs.kept.back() = last;
    for (std::size_t &r : runs.runOf) r = std::min(r, runs.kept.size() - 1);
  }
  return runs;
}

// Runs of waypoints within Euclidean distance `tolerance` of each other.
WaypointRuns waypointRunsWithin(const Eigen::Ref<const Matrix> &waypoints, value_type tolerance) {
  return waypointRuns(
      static_cast<std::size_t>(waypoints.cols()), [&](std::size_t a, std::size_t b) {
        return scaledDistance(waypoints.col(static_cast<Eigen::Index>(a)),
                              waypoints.col(static_cast<Eigen::Index>(b))) <= tolerance;
      });
}

void validateBlendedWaypoints(const Eigen::Ref<const Matrix> &waypoints, const Vector &tolerance,
                              const Vector &lowerBound, const Vector &upperBound,
                              value_type collinearTolerance, value_type duplicateTolerance) {
  if (waypoints.cols() < 2)
    throw std::invalid_argument("BlendedWaypoints: at least two waypoints are required.");
  const Eigen::Index dof = waypoints.rows();
  if (dof == 0 || !waypoints.allFinite())
    throw std::invalid_argument(
        "BlendedWaypoints: the waypoints must be finite vectors of the same size.");
  if ((tolerance.size() != 1 && tolerance.size() != dof) || !(tolerance.array() > 0).all())
    throw std::invalid_argument(
        "BlendedWaypoints: the tolerance must be positive, one value or one per joint.");
  if (!(collinearTolerance >= 0) || !std::isfinite(collinearTolerance))
    throw std::invalid_argument(
        "BlendedWaypoints: the collinear tolerance must be finite and not negative.");
  if (!(duplicateTolerance >= 0) || !std::isfinite(duplicateTolerance))
    throw std::invalid_argument(
        "BlendedWaypoints: the duplicate tolerance must be finite and not negative.");
  if (lowerBound.size() != 0 && lowerBound.size() != dof)
    throw std::invalid_argument("BlendedWaypoints: lowerBound must be empty or have size dof.");
  if (upperBound.size() != 0 && upperBound.size() != dof)
    throw std::invalid_argument("BlendedWaypoints: upperBound must be empty or have size dof.");
  if ((lowerBound.size() != 0 && lowerBound.hasNaN()) ||
      (upperBound.size() != 0 && upperBound.hasNaN()))
    throw std::invalid_argument("BlendedWaypoints: joint position bounds must not contain NaN.");
  if (lowerBound.size() == 0 && upperBound.size() == 0) return;
  for (Eigen::Index j = 0; j < dof; ++j) {
    const value_type lo = lowerBound.size() ? lowerBound[j] : -infty;
    const value_type hi = upperBound.size() ? upperBound[j] : infty;
    if (!(lo <= hi) || lo == infty || hi == -infty)
      throw std::invalid_argument("BlendedWaypoints: lowerBound must not exceed upperBound.");
    for (Eigen::Index i = 0; i < waypoints.cols(); ++i) {
      const value_type v = waypoints(j, i);
      if (v < lo || v > hi) {
        std::ostringstream oss;
        oss << "BlendedWaypoints: waypoint " << i << " joint " << j << " (" << v << ") is outside ["
            << lo << ", " << hi << "].";
        throw std::invalid_argument(oss.str());
      }
    }
  }
}

struct CornerMapping {
  std::vector<std::size_t> corner;
  std::vector<std::size_t> cornerOf;
  std::vector<std::size_t> lineStart;
  std::vector<value_type> offset;
};

// Collapse consecutive near-duplicate waypoints (within dupTol) and drop
// interior corners lying within collinearTolerance (and blend tolerance) of
// the line between their neighbors.
CornerMapping simplifyBlendedCorners(const Eigen::Ref<const Matrix> &waypoints,
                                     const Vector &tolerance, value_type dupTol,
                                     value_type collinearTolerance) {
  const Eigen::Index dof = waypoints.rows();
  CornerMapping map;
  WaypointRuns runs = waypointRunsWithin(waypoints, dupTol);
  map.corner = std::move(runs.kept);
  map.cornerOf = std::move(runs.runOf);
  map.lineStart.assign(map.corner.size(), 0);
  map.offset.assign(map.corner.size(), 0.0);
  if (map.corner.size() == 1) return map;

  Vector eps(dof);
  for (Eigen::Index j = 0; j < dof; ++j)
    eps[j] = std::min(collinearTolerance, tolerance[tolerance.size() == 1 ? 0 : j]);
  Vector dir(dof);
  std::vector<value_type> t;
  auto onLine = [&](std::size_t a, std::size_t b) {
    const auto p = waypoints.col(static_cast<Eigen::Index>(map.corner[a]));
    const auto q = waypoints.col(static_cast<Eigen::Index>(map.corner[b]));
    const value_type length = scaledDistance(p, q);
    if (!(length > dupTol)) return false;
    dir = (q - p) / length;
    t.clear();
    value_type previous = 0;
    for (std::size_t m = a + 1; m < b; ++m) {
      const auto pm = waypoints.col(static_cast<Eigen::Index>(map.corner[m]));
      value_type along = 0;
      for (Eigen::Index j = 0; j < dof; ++j) along += (pm[j] - p[j]) * dir[j];
      if (!(along > previous && along < length)) return false;
      for (Eigen::Index j = 0; j < dof; ++j)
        if (std::abs((pm[j] - p[j]) - along * dir[j]) > eps[j]) return false;
      t.push_back(along);
      previous = along;
    }
    return true;
  };
  std::vector<std::size_t> kept{0};
  kept.reserve(map.corner.size());
  std::size_t a = 0;
  while (a + 1 < map.corner.size()) {
    std::size_t b = a + 1;
    if (collinearTolerance > 0)
      while (b + 1 < map.corner.size() && onLine(a, b + 1)) ++b;
    if (b > a + 1) onLine(a, b);  // repopulate `t` for [a, b] after failed onLine(a, b + 1)
    for (std::size_t m = a + 1; m < b; ++m) {
      map.lineStart[m] = kept.size() - 1;
      map.offset[m] = t[m - a - 1];
    }
    map.lineStart[b] = kept.size();
    kept.push_back(b);
    a = b;
  }
  if (kept.size() < map.corner.size()) {
    std::vector<std::size_t> remaining;
    remaining.reserve(kept.size());
    for (std::size_t k : kept) remaining.push_back(map.corner[k]);
    map.corner.swap(remaining);
  }
  return map;
}

void computeBlendHalfLengths(const Matrix &u, const std::vector<value_type> &L,
                             const std::vector<value_type> &S,
                             const std::vector<std::size_t> &corner, const Vector &tolerance,
                             std::vector<value_type> &reach, std::vector<value_type> &d) {
  const std::size_t n = static_cast<std::size_t>(u.cols());
  const Eigen::Index dof = u.rows();
  reach.assign(n + 1, 0.0);
  d.assign(n + 1, 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    const Eigen::Index idx = static_cast<Eigen::Index>(i);
    reach[i] = std::numeric_limits<value_type>::infinity();
    bool turns = false;
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type change = std::abs(u(j, idx) - u(j, idx - 1));
      if (!(change > 0)) continue;
      turns = true;
      reach[i] = std::min(reach[i], tolerance[tolerance.size() == 1 ? 0 : j] / change);
    }
    if (!turns) reach[i] = 0;
    d[i] = std::min({reach[i] / kSmoothBlend, i == 1 ? L[0] : 0.5 * L[i - 1],
                     i + 1 == n ? L[n - 1] : 0.5 * L[i]});
  }
  for (std::size_t i = 1; i < n; ++i)
    d[i] =
        std::max(d[i], std::min({reach[i] / kSmoothBlend, L[i - 1] - d[i - 1], L[i] - d[i + 1]}));
  for (std::size_t i = 1; i < n; ++i)
    if (reach[i] > 0 && !(2 * d[i] > kShortestBlend * S[n])) {
      std::ostringstream oss;
      oss << "BlendedWaypoints: the blend at waypoint " << corner[i] << " would be shorter than "
          << kShortestBlend << " of the path (" << 2 * d[i] << " of " << S[n]
          << "): the tolerance is too small for this path, or the waypoint "
             "too close to the next one.";
      throw std::invalid_argument(oss.str());
    }
}

// Degree-6 blend: q(x) = w + h x (a + b) / 2 + h g(x) (b - a) / 2, x in [-1, 1],
// mixing degree-4 (flat) and degree-6 (smooth) shapes inside the corner convex hull.
void buildBlendedSegments(const Eigen::Ref<const Matrix> &waypoints,
                          const std::vector<std::size_t> &corner, const Matrix &u,
                          const std::vector<value_type> &L, const std::vector<value_type> &S,
                          const std::vector<value_type> &reach, const std::vector<value_type> &d,
                          std::vector<value_type> &coeffsFlat,
                          std::vector<value_type> &breakpoints) {
  const std::size_t n = static_cast<std::size_t>(u.cols());
  const Eigen::Index dof = u.rows();
  const std::size_t segStride = 7 * static_cast<std::size_t>(dof);
  coeffsFlat.reserve(2 * n * segStride);
  breakpoints.reserve(2 * n + 1);
  breakpoints = {0.0};
  const value_type shortest = 1e-12 * S[n];
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Index idx = static_cast<Eigen::Index>(i);
    const auto p = waypoints.col(static_cast<Eigen::Index>(corner[i]));
    const auto ui = u.col(idx);
    const value_type end = i + 1 == n ? S[n] : S[i + 1] - d[i + 1];
    if (end - breakpoints.back() > shortest) {
      const value_type ds = breakpoints.back() - S[i];
      const std::size_t base = coeffsFlat.size();
      coeffsFlat.resize(base + segStride);
      value_type *dst = coeffsFlat.data() + base;
      for (Eigen::Index j = 0; j < dof; ++j, dst += 7) {
        dst[0] = dst[1] = dst[2] = dst[3] = dst[4] = 0;
        dst[5] = ui[j];
        dst[6] = p[j] + ds * ui[j];
      }
      breakpoints.push_back(end);
    }
    if (i + 1 == n || !(d[i + 1] > 0)) continue;
    const value_type h = d[i + 1];
    const value_type invH = 1.0 / h;
    const value_type invH2 = invH * invH;
    const value_type invH3 = invH2 * invH;
    const value_type invH4 = invH2 * invH2;
    const value_type invH5 = invH4 * invH;
    const value_type mix = std::min(
        1.0, std::max(0.0, (kFlatBlend - reach[i + 1] * invH) / (kFlatBlend - kSmoothBlend)));
    const value_type g4 = -0.125 - 0.1875 * mix, g6 = 0.0625 * mix;
    // Coefficients of 0.5 * h * g(tau / h - 1) in physical distance tau = h * (x + 1)
    // from blend start (degrees 6..3).
    const value_type k0 = 0.5 * g6 * invH5;
    const value_type k1 = 0.5 * (-6 * g6) * invH4;
    const value_type k2 = 0.5 * (g4 + 15 * g6) * invH3;
    const value_type k3 = 0.5 * (-4 * g4 - 20 * g6) * invH2;
    const auto pNext = waypoints.col(static_cast<Eigen::Index>(corner[i + 1]));
    const auto uNext = u.col(idx + 1);
    const std::size_t base = coeffsFlat.size();
    coeffsFlat.resize(base + segStride);
    value_type *dst = coeffsFlat.data() + base;
    for (Eigen::Index j = 0; j < dof; ++j, dst += 7) {
      const value_type a = ui[j];
      const value_type diff = uNext[j] - a;
      dst[0] = k0 * diff;
      dst[1] = k1 * diff;
      dst[2] = k2 * diff;
      dst[3] = k3 * diff;
      dst[4] = 0;
      dst[5] = a;
      dst[6] = pNext[j] - h * a;
    }
    breakpoints.push_back(i + 2 == n && !(L[n - 1] - h > shortest) ? S[n] : S[i + 1] + h);
  }
  breakpoints.back() = S[n];
}

// Normalized chord-length positions of the waypoints on [0, 1]. Consecutive waypoints within
// kMinChordRatio of the path length would get knots so close that the spline system is
// ill-conditioned and the spline overshoots: they form one run (`runs`), and share a position.
// Uniform on [0, 1] when all waypoints coincide (then every waypoint is its own run).
Vector defaultPathPositions(const Eigen::Ref<const Matrix> &waypoints, WaypointRuns &runs) {
  const Eigen::Index n = waypoints.cols();
  if (n < 2) throw std::invalid_argument("cubicSpline: at least two waypoints are required.");
  if (waypoints.rows() == 0)
    throw std::invalid_argument("cubicSpline: waypoints must be non-empty.");
  if (!waypoints.allFinite()) throw std::invalid_argument("cubicSpline: waypoints must be finite.");
  value_type totalLength = 0.0;
  for (Eigen::Index i = 0; i + 1 < n; ++i)
    totalLength += scaledDistance(waypoints.col(i), waypoints.col(i + 1));
  runs = waypointRunsWithin(waypoints, -1);
  if (!(totalLength > 0) || !std::isfinite(totalLength)) return Vector::LinSpaced(n, 0.0, 1.0);

  constexpr value_type kMinChordRatio = 1e-6;
  runs = waypointRunsWithin(waypoints, kMinChordRatio * totalLength);
  const std::size_t m = runs.kept.size();
  if (m < 2) {  // waypoints going back and forth within the tolerance
    runs = waypointRunsWithin(waypoints, -1);
    return Vector::LinSpaced(n, 0.0, 1.0);
  }
  Vector kept(static_cast<Eigen::Index>(m));
  kept[0] = 0.0;
  for (std::size_t k = 1; k < m; ++k)
    kept[static_cast<Eigen::Index>(k)] =
        kept[static_cast<Eigen::Index>(k - 1)] +
        scaledDistance(waypoints.col(static_cast<Eigen::Index>(runs.kept[k - 1])),
                       waypoints.col(static_cast<Eigen::Index>(runs.kept[k])));
  // Divide rather than multiply by the reciprocal: x * (1 / x) is not always 1.0 (49 is a
  // counterexample), and the last position must be exactly 1.0 so the path ends at s = 1.
  Vector positions(n);
  const value_type total = kept[static_cast<Eigen::Index>(m - 1)];
  for (Eigen::Index i = 0; i < n; ++i)
    positions[i] = kept[static_cast<Eigen::Index>(runs.runOf[static_cast<std::size_t>(i)])] / total;
  return positions;
}

}  // namespace

namespace detail {

std::vector<std::size_t> uniqueWaypointIndices(const Eigen::Ref<const Matrix> &waypoints,
                                               const Vector &tolerance) {
  const Eigen::Index n = waypoints.cols();
  const Eigen::Index dof = n == 0 ? 0 : waypoints.rows();
  if (n > 0 && dof == 0)
    throw std::invalid_argument("removeDuplicateWaypoints: waypoints must be non-empty.");
  if (n > 0 && !waypoints.allFinite())
    throw std::invalid_argument("removeDuplicateWaypoints: waypoints must be finite.");
  if (tolerance.size() != 1 && tolerance.size() != dof)
    throw std::invalid_argument("removeDuplicateWaypoints: tolerance must have size 1 or dof.");
  if (tolerance.hasNaN() || (tolerance.array() < 0).any())
    throw std::invalid_argument("removeDuplicateWaypoints: tolerance must be non-negative.");
  const bool scalarTol = tolerance.size() == 1;
  const value_type tol0 = scalarTol ? tolerance[0] : 0;
  WaypointRuns runs = waypointRuns(static_cast<std::size_t>(n), [&](std::size_t a, std::size_t b) {
    const auto pa = waypoints.col(static_cast<Eigen::Index>(a));
    const auto pb = waypoints.col(static_cast<Eigen::Index>(b));
    if (scalarTol) {
      for (Eigen::Index j = 0; j < dof; ++j)
        if (std::abs(pb[j] - pa[j]) > tol0) return false;
      return true;
    }
    for (Eigen::Index j = 0; j < dof; ++j)
      if (std::abs(pb[j] - pa[j]) > tolerance[j]) return false;
    return true;
  });
  if (runs.kept.size() == 1 && waypoints.col(0) != waypoints.col(n - 1))
    runs.kept.push_back(static_cast<std::size_t>(n - 1));
  return runs.kept;
}

}  // namespace detail

Vectors removeDuplicateWaypoints(const Vectors &waypoints, const Vector &tolerance,
                                 std::vector<std::size_t> *indices) {
  const Matrix packed = packWaypoints(waypoints, "removeDuplicateWaypoints");
  std::vector<std::size_t> keptIdx = detail::uniqueWaypointIndices(packed, tolerance);
  Vectors kept;
  kept.reserve(keptIdx.size());
  for (std::size_t k : keptIdx) kept.push_back(waypoints[k]);
  if (indices) *indices = std::move(keptIdx);
  return kept;
}

Vectors removeDuplicateWaypoints(const Vectors &waypoints, value_type tolerance,
                                 std::vector<std::size_t> *indices) {
  return removeDuplicateWaypoints(waypoints, Vector::Constant(1, tolerance), indices);
}

PiecewisePolyPathPtr PiecewisePolyPath::cubicHermiteSpline(const Vectors &waypoints,
                                                           const Vectors &derivatives,
                                                           const Vector &pathPositions) {
  const Eigen::Index n = pathPositions.size();
  if (n < 2 || static_cast<Eigen::Index>(waypoints.size()) != n ||
      static_cast<Eigen::Index>(derivatives.size()) != n)
    throw std::invalid_argument(
        "cubicHermiteSpline: waypoints, derivatives and pathPositions must have the "
        "same size (>= 2).");
  const Eigen::Index dof = waypoints[0].size();
  if (dof == 0) throw std::invalid_argument("cubicHermiteSpline: waypoints must be non-empty.");
  for (Eigen::Index i = 0; i < n; ++i) {
    const std::size_t iu = static_cast<std::size_t>(i);
    if (waypoints[iu].size() != dof || derivatives[iu].size() != dof)
      throw std::invalid_argument("cubicHermiteSpline: inconsistent waypoint or derivative sizes.");
    if (!waypoints[iu].allFinite() || !derivatives[iu].allFinite())
      throw std::invalid_argument("cubicHermiteSpline: waypoints and derivatives must be finite.");
    if (!std::isfinite(pathPositions[i]))
      throw std::invalid_argument("cubicHermiteSpline: pathPositions must be finite.");
  }
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    const value_type ds = pathPositions[i + 1] - pathPositions[i];
    if (!(ds > 0) || !std::isfinite(ds))
      throw std::invalid_argument("cubicHermiteSpline: pathPositions must be strictly increasing.");
  }
  const std::size_t segStride = 4 * static_cast<std::size_t>(dof);
  std::vector<value_type> coeffsFlat(static_cast<std::size_t>(n - 1) * segStride);
  Vector slope(dof);
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    const std::size_t iu = static_cast<std::size_t>(i);
    const value_type h = pathPositions[i + 1] - pathPositions[i];
    slope = (waypoints[iu + 1] - waypoints[iu]) / h;
    writeHermiteCoefficients(waypoints[iu], slope, derivatives[iu], derivatives[iu + 1], h,
                             coeffsFlat.data() + iu * segStride);
  }
  std::vector<value_type> breakpoints(pathPositions.data(), pathPositions.data() + n);
  auto path = std::make_shared<PiecewisePolyPath>(std::move(coeffsFlat), 3, static_cast<int>(dof),
                                                  std::move(breakpoints));
  path->m_waypointPositions = pathPositions;
  return path;
}

Matrices detail::segmentMatrices(const PiecewisePolyPath &path) {
  Matrices out(path.numSegments());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = path.segmentCoefficients(i);
  return out;
}

PiecewisePolyPathPtr detail::PathColumns::blendedWaypoints(
    const Eigen::Ref<const Matrix> &waypoints, const Vector &tolerance,
    const BlendedWaypointsOptions &options) {
  validateBlendedWaypoints(waypoints, tolerance, options.lower_bound, options.upper_bound,
                           options.collinear_tolerance, options.duplicate_tolerance);
  const Eigen::Index dof = waypoints.rows();
  const Eigen::Index count = waypoints.cols();

  value_type rawLength = 0;
  for (Eigen::Index i = 1; i < count; ++i)
    rawLength += scaledDistance(waypoints.col(i - 1), waypoints.col(i));
  // Degenerate case where all waypoints coincide (or collapse within dupTol): constant
  // degree-1 path over [0, 1].
  auto constantPath = [&]() {
    std::vector<value_type> coeffsFlat(2 * static_cast<std::size_t>(dof), 0.0);
    for (Eigen::Index j = 0; j < dof; ++j)
      coeffsFlat[static_cast<std::size_t>(j) * 2 + 1] = waypoints(j, 0);
    auto path = std::make_shared<PiecewisePolyPath>(std::move(coeffsFlat), 1, static_cast<int>(dof),
                                                    std::vector<value_type>{0.0, 1.0});
    path->m_waypointPositions = Vector::Zero(count);
    return path;
  };
  if (!(rawLength > 0)) return constantPath();

  const value_type minBlendTol = tolerance.minCoeff();
  const value_type dupTol =
      std::max(1e-12 * rawLength, std::min(options.duplicate_tolerance * rawLength, minBlendTol));
  const CornerMapping map =
      simplifyBlendedCorners(waypoints, tolerance, dupTol, options.collinear_tolerance);
  if (map.corner.size() == 1) return constantPath();

  const std::size_t n = map.corner.size() - 1;
  Matrix u(dof, static_cast<Eigen::Index>(n));
  std::vector<value_type> L(n), S(n + 1, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const auto p0 = waypoints.col(static_cast<Eigen::Index>(map.corner[i]));
    const auto p1 = waypoints.col(static_cast<Eigen::Index>(map.corner[i + 1]));
    L[i] = scaledDistance(p0, p1);
    u.col(static_cast<Eigen::Index>(i)) = (p1 - p0) / L[i];
    S[i + 1] = S[i] + L[i];
  }

  std::vector<value_type> reach, d;
  computeBlendHalfLengths(u, L, S, map.corner, tolerance, reach, d);

  std::vector<value_type> coeffsFlat;
  std::vector<value_type> breakpoints;
  buildBlendedSegments(waypoints, map.corner, u, L, S, reach, d, coeffsFlat, breakpoints);

  auto path = std::make_shared<PiecewisePolyPath>(std::move(coeffsFlat), 6, static_cast<int>(dof),
                                                  std::move(breakpoints));
  path->m_waypointPositions.resize(count);
  for (Eigen::Index i = 0; i < count; ++i) {
    const std::size_t c = map.cornerOf[static_cast<std::size_t>(i)];
    path->m_waypointPositions[i] = S[map.lineStart[c]] + map.offset[c];
  }
  return path;
}

PiecewisePolyPathPtr PiecewisePolyPath::blendedWaypoints(const Vectors &waypoints,
                                                         const Vector &tolerance,
                                                         const BlendedWaypointsOptions &options) {
  if (waypoints.size() < 2)
    throw std::invalid_argument("BlendedWaypoints: at least two waypoints are required.");
  const Matrix packed = packWaypoints(waypoints, "BlendedWaypoints");
  return detail::PathColumns::blendedWaypoints(packed, tolerance, options);
}

PiecewisePolyPathPtr PiecewisePolyPath::blendedWaypoints(const Vectors &waypoints,
                                                         value_type tolerance,
                                                         const BlendedWaypointsOptions &options) {
  return blendedWaypoints(waypoints, Vector::Constant(1, tolerance), options);
}

PiecewisePolyPathPtr detail::PathColumns::cubicSpline(const Eigen::Ref<const Matrix> &waypoints,
                                                      const Eigen::Ref<const Vector> &pathPositions,
                                                      BoundaryCondFull bc) {
  const Eigen::Index n = pathPositions.size();
  if (n < 2 || waypoints.cols() != n)
    throw std::invalid_argument(
        "cubicSpline: waypoints and pathPositions must have the same size (>= 2).");
  if (!pathPositions.allFinite())
    throw std::invalid_argument("cubicSpline: pathPositions must be finite.");
  const Eigen::Index dof = waypoints.rows();
  if (dof == 0) throw std::invalid_argument("cubicSpline: waypoints must be non-empty.");
  if (!waypoints.allFinite()) throw std::invalid_argument("cubicSpline: waypoints must be finite.");
  for (int e = 0; e < 2; ++e) {
    if (bc[e].type == BoundaryCond::Clamped || bc[e].type == BoundaryCond::Natural)
      bc[e].values = Vector::Zero(dof);
    if (bc[e].type != BoundaryCond::NotAKnot) {
      if (bc[e].order != 1 && bc[e].order != 2)
        throw std::invalid_argument("cubicSpline: boundary condition order must be 1 or 2.");
      if (bc[e].values.size() != dof)
        throw std::invalid_argument("cubicSpline: boundary condition values must have size dof.");
      if (!bc[e].values.allFinite())
        throw std::invalid_argument("cubicSpline: boundary condition values must be finite.");
    }
  }

  Vector dx = pathPositions.tail(n - 1) - pathPositions.head(n - 1);
  if (!(dx.array() > 0).all() || !dx.allFinite())
    throw std::invalid_argument("cubicSpline: pathPositions must be strictly increasing.");
  Matrix slope(dof, n - 1);
  for (Eigen::Index i = 0; i + 1 < n; ++i)
    slope.col(i) = (waypoints.col(i + 1) - waypoints.col(i)) / dx[i];

  // Same special cases as scipy.interpolate.CubicSpline.
  if (n == 2) {
    for (int e = 0; e < 2; ++e)
      if (bc[e].type == BoundaryCond::NotAKnot) {
        bc[e].type = BoundaryCond::Manual;
        bc[e].order = 1;
        bc[e].values = slope.col(0);
      }
  }

  // Tridiagonal system for knot slopes (each column holds all joints at a knot).
  const std::size_t nu = static_cast<std::size_t>(n);
  std::vector<value_type> tridiag(3 * nu, 0.0);
  value_type *dl = tridiag.data();
  value_type *diag = dl + nu;
  value_type *du = diag + nu;
  Matrix s(dof, n);
  const bool parabola =
      n == 3 && bc[0].type == BoundaryCond::NotAKnot && bc[1].type == BoundaryCond::NotAKnot;
  for (Eigen::Index i = 1; i + 1 < n; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    dl[idx - 1] = dx[i];
    diag[idx] = 2 * (dx[i - 1] + dx[i]);
    du[idx] = dx[i - 1];
    s.col(i) = 3 * (dx[i] * slope.col(i - 1) + dx[i - 1] * slope.col(i));
  }
  if (parabola) {
    diag[0] = 1;
    du[0] = 1;
    s.col(0) = 2 * slope.col(0);
    dl[1] = 1;
    diag[2] = 1;
    s.col(2) = 2 * slope.col(1);
  } else {
    switch (bc[0].type) {
      case BoundaryCond::NotAKnot: {
        const value_type ds = pathPositions[2] - pathPositions[0];
        diag[0] = dx[1];
        du[0] = ds;
        s.col(0) = ((dx[0] + 2 * ds) * dx[1] * slope.col(0) + dx[0] * dx[0] * slope.col(1)) / ds;
        break;
      }
      default:
        if (bc[0].order == 1) {
          diag[0] = 1;
          s.col(0) = bc[0].values;
        } else {
          diag[0] = 2;
          du[0] = 1;
          s.col(0) = 3 * slope.col(0) - 0.5 * dx[0] * bc[0].values;
        }
    }
    const Eigen::Index l = n - 1;
    const std::size_t lu = static_cast<std::size_t>(l);
    switch (bc[1].type) {
      case BoundaryCond::NotAKnot: {
        const value_type ds = pathPositions[l] - pathPositions[l - 2];
        dl[lu - 1] = ds;
        diag[lu] = dx[l - 2];
        s.col(l) = (dx[l - 1] * dx[l - 1] * slope.col(l - 2) +
                    (2 * ds + dx[l - 1]) * dx[l - 2] * slope.col(l - 1)) /
                   ds;
        break;
      }
      default:
        if (bc[1].order == 1) {
          diag[lu] = 1;
          s.col(l) = bc[1].values;
        } else {
          dl[lu - 1] = 1;
          diag[lu] = 2;
          s.col(l) = 3 * slope.col(l - 1) + 0.5 * dx[l - 1] * bc[1].values;
        }
    }
  }

  solveTridiagonal(dl, diag, du, s);

  const std::size_t segStride = 4 * static_cast<std::size_t>(dof);
  std::vector<value_type> coeffsFlat((nu - 1) * segStride);
  std::vector<value_type> breakpoints(pathPositions.data(), pathPositions.data() + n);
  for (Eigen::Index i = 0; i + 1 < n; ++i)
    writeHermiteCoefficients(waypoints.col(i), slope.col(i), s.col(i), s.col(i + 1), dx[i],
                             coeffsFlat.data() + static_cast<std::size_t>(i) * segStride);
  auto path = std::make_shared<PiecewisePolyPath>(std::move(coeffsFlat), 3, static_cast<int>(dof),
                                                  std::move(breakpoints));
  path->m_waypointPositions = pathPositions;
  return path;
}

PiecewisePolyPathPtr detail::PathColumns::cubicSpline(const Eigen::Ref<const Matrix> &waypoints,
                                                      BoundaryCondFull bc) {
  WaypointRuns runs;
  const Vector positions = defaultPathPositions(waypoints, runs);
  if (static_cast<Eigen::Index>(runs.kept.size()) == waypoints.cols())
    return cubicSpline(waypoints, positions, std::move(bc));
  // The spline goes through one waypoint of each run of near-duplicates.
  const Eigen::Index m = static_cast<Eigen::Index>(runs.kept.size());
  Matrix kept(waypoints.rows(), m);
  Vector keptPositions(m);
  for (Eigen::Index k = 0; k < m; ++k) {
    const Eigen::Index src = static_cast<Eigen::Index>(runs.kept[static_cast<std::size_t>(k)]);
    kept.col(k) = waypoints.col(src);
    keptPositions[k] = positions[src];
  }
  auto path = cubicSpline(kept, keptPositions, std::move(bc));
  path->m_waypointPositions = positions;
  return path;
}

PiecewisePolyPathPtr PiecewisePolyPath::cubicSpline(const Vectors &waypoints,
                                                    const Vector &pathPositions,
                                                    BoundaryCondFull bc) {
  if (pathPositions.size() == 0) {
    if (waypoints.size() < 2)
      throw std::invalid_argument("cubicSpline: at least two waypoints are required.");
    return detail::PathColumns::cubicSpline(packWaypoints(waypoints, "cubicSpline"), std::move(bc));
  }
  const Eigen::Index n = pathPositions.size();
  if (n < 2 || static_cast<Eigen::Index>(waypoints.size()) != n)
    throw std::invalid_argument(
        "cubicSpline: waypoints and pathPositions must have the same size (>= 2).");
  return detail::PathColumns::cubicSpline(packWaypoints(waypoints, "cubicSpline"), pathPositions,
                                          std::move(bc));
}

}  // namespace vegam
