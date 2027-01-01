#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace vegam::detail::zuegig {

struct WaypointsSectionLimits;
struct Reach;

//! Limits of the state of a DoF at a waypoint
struct WaypointsStateBounds {
  double v_min, v_max;
  double a_min, a_max;
};

//! Accelerations at a waypoint from which the velocity does not have to exceed the limits of the
//! sections before and after it
std::pair<double, double> acceleration_range(const WaypointsSectionLimits& prev,
                                             const WaypointsSectionLimits& next,
                                             const WaypointsStateBounds& bounds, double v);

//! Optimizer on the exact sets of reachable states
/*!
 * The variables are the durations of the sections and the states at the waypoints. For a fixed
 * duration, the states that a DoF can connect are a convex set with a closed form (see reach.hpp),
 * which gives six constraints per section and DoF. Another four keep the distance that a DoF needs
 * to turn around within the position limits.
 *
 * A sequence of linear programs in trust regions minimizes the total duration, plus a penalty for
 * the violation of the constraints. So the start does not need to be feasible, and a fast one that
 * is not leads to better results than a slow one that is. The sets are curved, and have corners
 * where phases of the motion vanish. If a step leaves them, the program is solved again with
 * additional tangents at the end of the step, which is a cutting-plane method for the states. The
 * steps are curved, so that the speed can change a lot even if the sections are very short.
 */
class WaypointsExact {
 public:
  //! How a DoF turns around next to a position limit
  enum class Turning {
    //! Stop there. The DoF can then wait as long as necessary, so it can follow slower ones.
    AtRest,
    Fastest  //!< accelerate as fast as possible into the other direction, which needs less space
  };
  void set_turning(Turning turning) { turning_ = turning; }

  //! Set the positions [(sections + 1) x dofs], the limits [sections x dofs], and the bounds of the
  //! states [(sections + 1) x dofs, without the first and last row]. They need to stay valid.
  void set_problem(size_t sections, size_t dofs, const double* pos,
                   const WaypointsSectionLimits* limits, const WaypointsStateBounds* bounds);

  //! Keep the DoFs together within a distance of the straight lines between the waypoints, for each
  //! section. The distance is that of a polynomial between the states, because the profiles are not
  //! known yet. Null for no limit.
  void set_tube(const double* max_distance) { tube_ = max_distance; }
  void tube_distances(const double* v, const double* a, const double* h, double* distance);

  //! Improve the durations h and the states in rows 1..S-1 of v and a. Returns the total duration,
  //! or infinity if the constraints could not be satisfied.
  /*!
   * The cost of the distance from the given states, relative to the duration, keeps the DoFs that
   * do not limit the duration from drifting away. A fine search stays closer to the limits, for a
   * start that only needs small changes.
   */
  double solve(size_t max_steps, double stay_close, double* v, double* a, double* h,
               bool fine = false);
  //! Whether the last solution did not need the additional steps to remove a violation
  bool converged() const { return converged_; }
  //! Sum of the violations of the solution, in units of time
  double violation() const { return cur_.violation; }

 private:
  static constexpr size_t kMaxRows =
      10;  // constraints per section and DoF, the last 4 for position limits

  static constexpr size_t kTubeRows = 2;  // per section, for its first and second half

  struct Point {
    std::vector<double> v, a;       // [(S + 1) * D]
    std::vector<double> h;          // [S]
    std::vector<double> c;          // [S * D * R] constraints c <= 0, in units of time
    std::vector<double> grad;       // [S * D * R * 5] by (h, v0, a0, v1, a1)
    std::vector<double> tube;       // [S * kTubeRows] constraints for the distance from the path
    std::vector<double> tube_grad;  // [S * kTubeRows * (1 + 2X)] by h and both states
    double duration;                // sum of h
    double violation;               // sum of the largest violation in each section
  };

  //! Tangent of a constraint at other states
  struct Cut {
    size_t unit, row;  // section * D + DoF
    double x[4];       // states (v0, a0, v1, a1)
    double c, grad[5];
    double lambda;
  };

  //! Row g * x - e <= b of the linear program with slack s and multiplier l, for x = (h, v0, a0,
  //! v1, a1)
  struct Row {
    double g[5], b;
    double s, l, ds, dl, comp;
    Cut* cut;
  };
  //! Row g * (v, a) <= b at a waypoint
  struct StateRow {
    double g[2], b;
    double s, l, ds, dl, comp;
  };
  //! Row of a tube constraint, which couples the DoFs: g * x - e <= b for x = (h, states at both
  //! ends)
  struct TubeRow {
    size_t section;
    const double* g;
    double b;
    double s, l, ds, dl, comp;
  };
  //! Variables of a section: change h of the duration, and largest violation e, with -lower <= h <=
  //! upper and e >= 0
  struct Section {
    double h, e, dh, de;
    double b[3], s[3], l[3], ds[3], dl[3], comp[3];
    double hh, he, ee;  // normal equations
    double z[3];        // their factor
    double r[2];        // right side
  };
  //! Normal equations of a section and DoF
  struct Normal {
    double states[10];     // lower triangle by (v0, a0, v1, a1)
    double section[4][2];  // between them and (h, e)
  };
  //! Factor of a DoF at a waypoint, and its coupling to the previous waypoint
  struct Link {
    double l00, l10, l11, m[2][2];
  };

  size_t S{0}, D{0}, X{0};
  size_t R{6};  // constraints per section and DoF
  Turning turning_{Turning::AtRest};
  const double* pos_{nullptr};
  const double* tube_{nullptr};
  const WaypointsSectionLimits* limits_{nullptr};
  const WaypointsStateBounds* bounds_{nullptr};
  Point cur_, trial_, best_, start_;
  bool converged_{false};
  std::vector<double> anchor_;  // [(S + 1) * X] from cur_ to start_, in units of scale_
  double anchor_cost_{0.0};
  std::vector<double> shortest_;  // [S] durations at the largest velocity
  std::vector<double> units_;     // [S] durations for the units of the constraints
  std::vector<double> turn_;      // [S * 2 * D] times to turn into the direction of a section
  std::vector<double> scale_;     // [(S + 1) * X] size of a step for (v, a)
  std::vector<Cut> cuts_;
  std::vector<double> tube_shift_;  // [S * kTubeRows] second-order correction
  double penalty_{0.0};

  // Linear program, in units of scale_
  std::vector<Row> rows_;
  std::vector<size_t> first_row_;  // [S * D + 1]
  std::vector<StateRow> state_rows_;
  std::vector<TubeRow> tube_rows_;
  std::vector<size_t> first_tube_row_;   // [S + 1]
  std::vector<double> tube_g_;           // [S * kTubeRows * (1 + 2X)]
  std::vector<size_t> first_state_row_;  // [S * D + 1], empty for the first section
  std::vector<Section> sections_;
  std::vector<double> y_, dy_, rhs_;  // [(S + 1) * X]
  std::vector<Normal> normals_;       // [S * D]
  std::vector<Link> links_;           // [S * D]
  // Blocks: [X * X] per waypoint, and between it and the next one. Chains: diag_ is [2S * 2S] for
  // the sections.
  std::vector<double> diag_, off_;
  std::vector<double> coupling_;  // of the states to h and e of the sections
  std::vector<double> section_rhs_;

  double merit(const Point& p) const { return p.duration + penalty_ * p.violation; }
  void evaluate_section(size_t k, size_t d, const double* x, Reach* out) const;
  void evaluate(Point& p) const;
  void set_turn_times();
  double evaluate_tube(size_t k, size_t half, double h, const double* v, const double* a,
                       double* grad, bool distance = false) const;
  void add_tube_row(size_t k, const double* grad, double c, double radius, double*& g);
  double times_step(const TubeRow& r, double h, const double* x) const;
  void evaluate_cut(Cut& cut) const;
  void stretch(Cut& cut, double factor) const;
  double planned_value(size_t k, size_t first, size_t last, double value, const double* grad) const;
  bool add_cuts();
  void project(Point& p) const;
  void set_scales();
  void take_step();

  void add_row(size_t k, size_t d, const double* grad, double c, double radius, Cut* cut);
  void build_program(double radius);
  void start_program(double radius);
  template <size_t N>
  bool solve_program(double radius);
  bool run_program(double radius);
  //! Whether factorize_chains() is faster than factorize_blocks()
  bool use_chains() const { return !tube_ && S * S < (3 + D) * X * X / 4; }
  void assemble();
  void factorize_chains();
  void solve_chains();
  template <size_t N>
  void factorize_blocks();
  template <size_t N>
  void solve_blocks();
  template <size_t N>
  std::pair<double, double> newton_step();
};

}  // namespace vegam::detail::zuegig
