// Jerk-limited UR5e path parameterization with Pinocchio dynamics/kinematics callbacks.
// Build with -DVEGAM_BUILD_PINOCCHIO_EXAMPLES=ON; run: ./build/vegam_ur5e_pinocchio [urdf]
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <chrono>
#include <iostream>
#include <vegam/all.hpp>

using namespace vegam;

#ifndef VEGAM_UR5E_URDF
#define VEGAM_UR5E_URDF "examples/ur5e/ur5e.urdf"
#endif

int main(int argc, char** argv) {
  const std::string urdf = argc > 1 ? argv[1] : VEGAM_UR5E_URDF;
  pinocchio::Model model;
  pinocchio::urdf::buildModel(urdf, model);
  const pinocchio::FrameIndex tool = model.getFrameId("tool0");
  {  // 5 kg point-mass payload (the rated UR5e payload) at the tool frame
    const pinocchio::Frame& frame = model.frames[tool];
    model.inertias[frame.parentJoint] += frame.placement.act(
        pinocchio::Inertia(5.0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero()));
  }
  pinocchio::Data data(model);
  const int dof = model.nv;

  Vectors waypoints;
  const double wp[5][6] = {{0.0, -1.57, 1.57, -1.57, -1.57, 0.0},
                           {0.8, -1.2, 1.9, -2.2, -1.2, 0.5},
                           {1.6, -0.9, 1.2, -1.9, -1.8, 1.0},
                           {2.2, -1.5, 0.8, -0.9, -1.4, 1.5},
                           {2.8, -2.0, 1.4, -1.0, -1.6, 2.0}};
  for (const auto& w : wp) waypoints.push_back(Eigen::Map<const Vector>(w, 6));
  auto path = PiecewisePolyPath::cubicSpline(waypoints, Vector::LinSpaced(5, 0, 1),
                                             {BoundaryCond::Clamped, BoundaryCond::Clamped});

  auto inverseDynamics = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    return Vector(pinocchio::rnea(model, data, q, qd, qdd));
  };
  auto toolVelocity = [&](const Vector& q, const Vector& qd) {
    pinocchio::forwardKinematics(model, data, q, qd);
    return Vector(
        pinocchio::getFrameVelocity(model, data, tool, pinocchio::LOCAL_WORLD_ALIGNED).toVector());
  };
  auto toolAcceleration = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    // Classical (not spatial) acceleration: second time derivative of tool position.
    pinocchio::forwardKinematics(model, data, q, qd, qdd);
    return Vector(
        pinocchio::getFrameClassicalAcceleration(model, data, tool, pinocchio::LOCAL_WORLD_ALIGNED)
            .toVector());
  };

  const Vector vlim = model.velocityLimit;           // rad/s, from the URDF
  const Vector alim = Vector::Constant(dof, 15.0);   // rad/s^2
  const Vector jlim = Vector::Constant(dof, 150.0);  // rad/s^3
  const Vector tauLim = 0.8 * model.effortLimit;     // N m
  const Vector toolVlim = Vector::Constant(3, 1.0);  // m/s on x, y, z
  const Vector toolAlim = Vector::Constant(3, 4.0);  // m/s^2 on x, y, z

  auto pcVel = std::make_shared<constraint::JointVelocity>(vlim);
  auto pcAcc = std::make_shared<constraint::JointAcceleration>(alim);
  auto pcJerk = std::make_shared<constraint::JointJerk>(jlim);
  auto pcTorque = std::make_shared<constraint::JointTorque>(inverseDynamics, tauLim);
  // Only the linear axes {0, 1, 2} of the 6D tool twist and acceleration are
  // constrained; the angular ones are free.
  const constraint::ToolVelocity::Axes linear{0, 1, 2};
  auto pcToolVel = std::make_shared<constraint::ToolVelocity>(toolVelocity, toolVlim, linear);
  auto pcToolAcc =
      std::make_shared<constraint::ToolAcceleration>(toolAcceleration, toolAlim, linear);

  struct Case {
    const char* name;
    LinearConstraintPtrs constraints;
  };
  const Case cases[] = {
      {"joint velocity, acceleration, jerk", {pcVel, pcAcc, pcJerk}},
      {"+ joint torque", {pcVel, pcAcc, pcJerk, pcTorque}},
      {"+ tool velocity and acceleration", {pcVel, pcAcc, pcJerk, pcTorque, pcToolVel, pcToolAcc}},
  };
  PlanOptions options;
  options.intervals = 100;
  for (const Case& c : cases) {
    const auto t0 = std::chrono::steady_clock::now();
    algorithm::TOPPRA3 algo(path, c.constraints, options);
    const ReturnCode code = algo.computePathParameterization();
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (code != ReturnCode::OK) {
      std::cout << c.name << ": failed: " << algo.parameterizationData().message << "\n";
      continue;
    }
    const ParameterizerPtr traj = algo.makeParameterizer();
    const ParameterizationData& d = algo.parameterizationData();

    // Check the output against the robot model.
    const Vector ts = Vector::LinSpaced(2001, 0, traj->duration());
    const Vectors q = traj->eval(ts, 0), qd = traj->eval(ts, 1), qdd = traj->eval(ts, 2);
    double vr = 0, ar = 0, tr = 0, vtool = 0, atool = 0;
    for (Eigen::Index i = 0; i < ts.size(); ++i) {
      vr = std::max(vr, qd[i].cwiseQuotient(vlim).cwiseAbs().maxCoeff());
      ar = std::max(ar, qdd[i].cwiseQuotient(alim).cwiseAbs().maxCoeff());
      tr = std::max(
          tr, inverseDynamics(q[i], qd[i], qdd[i]).cwiseQuotient(tauLim).cwiseAbs().maxCoeff());
      vtool = std::max(vtool, toolVelocity(q[i], qd[i]).head<3>().cwiseAbs().maxCoeff());
      atool =
          std::max(atool, toolAcceleration(q[i], qd[i], qdd[i]).head<3>().cwiseAbs().maxCoeff());
    }
    std::cout << c.name << ":\n  duration " << traj->duration() << " s, computed in " << ms
              << " ms, limits satisfied: " << (d.limits_satisfied ? "yes" : "no") << "\n"
              << "  max |qd|/vlim " << vr << ", |qdd|/alim " << ar << ", |tau|/tau_lim " << tr
              << "\n  max tool velocity per axis " << vtool << " m/s, tool acceleration per axis "
              << atool << " m/s^2\n";
  }
  return 0;
}
