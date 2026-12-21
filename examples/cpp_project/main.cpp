// Plan a jerk-limited motion with vegam::plan and stream it at 250 Hz.
//
// The program builds a path through waypoints, plans the fastest motion within
// joint velocity, acceleration and jerk limits, with the duration rounded up to
// a whole number of 4 ms controller ticks, and prints the setpoints as CSV
// (pass a file name to write them there instead).
#include <cmath>
#include <fstream>
#include <iostream>
#include <vegam/all.hpp>

using namespace vegam;

int main(int argc, char** argv) {
  const int dof = 6;
  const double rows[4][dof] = {{0.0, -1.2, 1.4, -1.6, -1.5, 0.0},
                               {0.6, -1.0, 1.0, -1.2, -1.2, 0.4},
                               {1.2, -0.6, 0.4, -1.4, -1.0, 0.9},
                               {1.6, -0.9, 0.9, -1.8, -1.4, 1.2}};
  Vectors waypoints;
  for (const auto& row : rows) waypoints.push_back(Eigen::Map<const Vector>(row, dof));

  // Straight lines through the waypoints with corners rounded within 0.05 rad
  // per joint (PiecewisePolyPath::cubicSpline gives a spline instead).
  auto path = PiecewisePolyPath::blendedWaypoints(waypoints, 0.05);

  const Vector vlim = Vector::Constant(dof, 2.0), alim = Vector::Constant(dof, 8.0),
               jlim = Vector::Constant(dof, 60.0);
  LinearConstraintPtrs constraints{std::make_shared<constraint::JointVelocity>(vlim),
                                   std::make_shared<constraint::JointAcceleration>(alim),
                                   std::make_shared<constraint::JointJerk>(jlim)};

  const PlanOptions options = defaultPlanOptions().withCycleTime(0.004);  // 250 Hz
  const PlanResult result = plan(path, constraints, options);
  if (!result.ok()) {
    std::cerr << "planning failed: " << result.data.message << "\n";
    return 1;
  }
  const Parameterizer& traj = *result.trajectory;
  std::cerr << "duration " << traj.duration() << " s ("
            << std::lround(traj.duration() / options.cycle_time) << " ticks), computed in "
            << 1000 * result.data.compute_time << " ms\nwaypoints reached at";
  const Vector& waypoint_positions = path->waypointPositions();
  for (Eigen::Index i = 0; i < waypoint_positions.size(); ++i)
    std::cerr << " " << traj.timeAtPathPosition(waypoint_positions[i]);
  std::cerr << " s\n";

  Vector times;
  Vectors q, qd, qdd, qddd;
  traj.sampleAtCycle(options.cycle_time, times, q, qd, qdd, qddd);

  std::ofstream file;
  if (argc > 1) file.open(argv[1]);
  std::ostream& out = argc > 1 ? file : std::cout;
  out << "t";
  for (int j = 0; j < dof; ++j) out << ",q" << j + 1;
  for (int j = 0; j < dof; ++j) out << ",qd" << j + 1;
  out << "\n";
  for (Eigen::Index k = 0; k < times.size(); ++k) {
    out << times[k];
    for (int j = 0; j < dof; ++j) out << "," << q[k][j];
    for (int j = 0; j < dof; ++j) out << "," << qd[k][j];
    out << "\n";
  }
  std::cerr << times.size() << " setpoints written\n";
  return 0;
}
