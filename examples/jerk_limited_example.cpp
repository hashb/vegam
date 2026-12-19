// Jerk-limited time parameterization of a 6-DOF path, compared with the
// second-order (TOPP-RA) solution.
#include <iostream>
#include <vegam/all.hpp>

using namespace vegam;

int main() {
  const int dof = 6;
  Vectors waypoints;
  for (int i = 0; i < 6; ++i) {
    Vector q(dof);
    for (int j = 0; j < dof; ++j) q[j] = std::sin(0.7 * i + 0.4 * j) * (1 + 0.1 * j);
    waypoints.push_back(q);
  }
  auto path = PiecewisePolyPath::cubicSpline(waypoints, Vector::LinSpaced(6, 0, 1),
                                             {BoundaryCond::Clamped, BoundaryCond::Clamped});

  const Vector vlim = Vector::Constant(dof, 2.0);
  const Vector alim = Vector::Constant(dof, 5.0);
  const Vector jlim = Vector::Constant(dof, 30.0);
  LinearConstraintPtrs constraints{std::make_shared<constraint::JointVelocity>(vlim),
                                   std::make_shared<constraint::JointAcceleration>(alim)};

  PlanOptions options;
  options.intervals = 100;

  // Second-order (TOPP-RA)
  algorithm::TOPPRA toppra(path, constraints, options);
  if (toppra.computePathParameterization() != ReturnCode::OK) {
    std::cerr << toppra.parameterizationData().message;
    return 1;
  }
  std::cout << "TOPP-RA duration (no jerk limit): " << toppra.makeParameterizer()->duration()
            << " s\n";

  // Third-order (TOPPRA3)
  constraints.push_back(std::make_shared<constraint::JointJerk>(jlim));
  algorithm::TOPPRA3 algo(path, constraints, options);
  if (algo.computePathParameterization() != ReturnCode::OK) {
    std::cerr << algo.parameterizationData().message;
    return 1;
  }
  const ParameterizationData& data = algo.parameterizationData();
  // Equivalent to algo.makeParameterizer(): the output trajectory uses the
  // optimized path velocities and accelerations.
  parameterizer::QuinticSpline traj(path, data.gridpoints, data.pathVelocities(),
                                    data.path_accelerations);
  std::cout << "TOPPRA3 duration (jerk limited): " << traj.duration() << " s\n"
            << "  max limit ratio: " << data.max_limit_ratio.value_or(-1) << "\n";

  const Vector ts = Vector::LinSpaced(2001, 0, traj.duration());
  const Vectors qd = traj.eval(ts, 1), qdd = traj.eval(ts, 2), qddd = traj.eval(ts, 3);
  value_type vmax = 0, amax = 0, jmax = 0;
  for (Eigen::Index i = 0; i < ts.size(); ++i) {
    vmax = std::max(vmax, (qd[i].cwiseQuotient(vlim)).cwiseAbs().maxCoeff());
    amax = std::max(amax, (qdd[i].cwiseQuotient(alim)).cwiseAbs().maxCoeff());
    jmax = std::max(jmax, (qddd[i].cwiseQuotient(jlim)).cwiseAbs().maxCoeff());
  }
  std::cout << "  max |v|/vlim = " << vmax << ", max |a|/alim = " << amax
            << ", max |j|/jlim = " << jmax << "\n";
  return 0;
}
