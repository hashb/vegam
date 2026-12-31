// Multi-waypoint jerk-limited trajectory optimization with vegam::planWaypoints().
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <vegam/all.hpp>

using namespace vegam;

namespace {

void report(const char* label, const PlanResult& result, const Vector& vlim, const Vector& alim,
            const Vector& jlim) {
  const auto& traj = *result.trajectory;
  const double duration = traj.duration();
  const Vector ts = Vector::LinSpaced(1001, 0.0, duration);
  const Vectors qd = traj.eval(ts, 1), qdd = traj.eval(ts, 2), qddd = traj.eval(ts, 3);
  value_type vmax = 0.0, amax = 0.0, jmax = 0.0;
  for (Eigen::Index i = 0; i < ts.size(); ++i) {
    vmax = std::max(vmax, qd[i].cwiseQuotient(vlim).cwiseAbs().maxCoeff());
    amax = std::max(amax, qdd[i].cwiseQuotient(alim).cwiseAbs().maxCoeff());
    jmax = std::max(jmax, qddd[i].cwiseQuotient(jlim).cwiseAbs().maxCoeff());
  }
  std::cout << label << ": " << duration << " s\n"
            << "  waypoint times: " << traj.waypointTimes().transpose() << " s\n"
            << "  max |v|/vlim = " << vmax << ", max |a|/alim = " << amax
            << ", max |j|/jlim = " << jmax << "\n";
}

}  // namespace

int main() {
  const int dof = 6;
  Vectors waypoints;
  for (int i = 0; i < 6; ++i) {
    Vector q(dof);
    for (int j = 0; j < dof; ++j) q[j] = std::sin(0.7 * i + 0.4 * j) * (1.0 + 0.1 * j);
    waypoints.push_back(q);
  }
  const Vector vlim = Vector::Constant(dof, 2.0);
  const Vector alim = Vector::Constant(dof, 5.0);
  const Vector jlim = Vector::Constant(dof, 30.0);
  const LinearConstraintPtrs constraints{
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
  };

  const PlanResult free_result = planWaypoints(waypoints, constraints);
  if (!free_result.ok()) {
    std::cerr << "planWaypoints() failed: " << free_result.data.message << "\n";
    return 1;
  }
  report("planWaypoints (unconstrained)", free_result, vlim, alim, jlim);

  const PlanResult bounded_result = planWaypoints(
      waypoints, constraints, ZuegigOptions().withMaxPathDeviation(0.05).withCycleTime(0.004));
  if (!bounded_result.ok()) {
    std::cerr << "planWaypoints() bounded failed: " << bounded_result.data.message << "\n";
    return 1;
  }
  report("planWaypoints (max_path_deviation=0.05, cycle_time=0.004)", bounded_result, vlim, alim,
         jlim);
  return 0;
}
