#include "aba.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NANO_HAVE_RBDL
#include <array>
#include <rbdl/rbdl.h>

using namespace RigidBodyDynamics;
using namespace RigidBodyDynamics::Math;
#endif

namespace {

constexpr float kFiniteTestDt = 1.0f / 120.0f;
constexpr float kVecTolerance = 1.0e-5f;
constexpr float kQuatTolerance = 1.0e-5f;
constexpr float kClosureTolerance = 1.0e-4f;

#ifdef NANO_HAVE_RBDL
constexpr float kRbdlQddTolerance = 2.0e-3f;
constexpr float kRoundTripTolerance = 2.0e-3f;
constexpr float kSimStateTolerance = 6.0e-2f;
constexpr float kSimPoseTolerance = 8.0e-2f;
constexpr float kSimTorqueTolerance = 5.0e-1f;
#endif

struct TestFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

static Mat3 boxInertia(float mass, const Vec3 &h) {
  const float hx = h.x(), hy = h.y(), hz = h.z();
  const float Ixx = (mass / 3.0f) * (hy * hy + hz * hz);
  const float Iyy = (mass / 3.0f) * (hx * hx + hz * hz);
  const float Izz = (mass / 3.0f) * (hx * hx + hy * hy);
  Mat3 I = Mat3::Zero();
  I(0, 0) = Ixx;
  I(1, 1) = Iyy;
  I(2, 2) = Izz;
  return I;
}

static bool isFiniteQuat(const Quat &q) {
  return std::isfinite(q.w()) && std::isfinite(q.x()) &&
         std::isfinite(q.y()) && std::isfinite(q.z());
}

static bool isFiniteVec3(const Vec3 &v) {
  return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

static bool isFiniteSpatial(const SpatialVec &v) {
  return v.array().isFinite().all();
}

static float quatDistance(const Quat &a, const Quat &b) {
  return std::abs(1.0f - std::abs(a.normalized().dot(b.normalized())));
}

[[noreturn]] static void fail(const std::string &message) {
  throw TestFailure(message);
}

static void expect(bool condition, const std::string &message) {
  if (!condition) {
    fail(message);
  }
}

static void expectNear(float actual,
                       float expected,
                       float tolerance,
                       const std::string &message) {
  if (std::abs(actual - expected) > tolerance) {
    char buffer[512];
    std::snprintf(buffer,
                  sizeof(buffer),
                  "%s (actual=% .6f expected=% .6f tol=% .6f)",
                  message.c_str(),
                  actual,
                  expected,
                  tolerance);
    fail(buffer);
  }
}

static void expectVecNear(const Vec3 &actual,
                          const Vec3 &expected,
                          float tolerance,
                          const std::string &message) {
  const float error = (actual - expected).norm();
  if (error > tolerance) {
    char buffer[512];
    std::snprintf(buffer,
                  sizeof(buffer),
                  "%s (err=% .6e tol=% .6e)",
                  message.c_str(),
                  error,
                  tolerance);
    fail(buffer);
  }
}

static void expectQuatNear(const Quat &actual,
                           const Quat &expected,
                           float tolerance,
                           const std::string &message) {
  const float error = quatDistance(actual, expected);
  if (error > tolerance) {
    char buffer[512];
    std::snprintf(buffer,
                  sizeof(buffer),
                  "%s (err=% .6e tol=% .6e)",
                  message.c_str(),
                  error,
                  tolerance);
    fail(buffer);
  }
}

static void expectFinite(float value, const std::string &message) {
  if (!std::isfinite(value)) {
    fail(message);
  }
}

static ABAWorld makeThreeLinkWorld() {
  ABAWorld world;
  world.gravity = Vec3(0.0f, 0.0f, -9.81f);

  ReducedLink l1, l2, l3;
  l1.mass = 1.2f;
  l2.mass = 1.0f;
  l3.mass = 0.8f;
  l1.halfExtents = Vec3(0.08f, 0.08f, 0.45f);
  l2.halfExtents = Vec3(0.07f, 0.07f, 0.40f);
  l3.halfExtents = Vec3(0.06f, 0.06f, 0.32f);
  l1.inertiaBody = boxInertia(l1.mass, l1.halfExtents);
  l2.inertiaBody = boxInertia(l2.mass, l2.halfExtents);
  l3.inertiaBody = boxInertia(l3.mass, l3.halfExtents);

  l1.parent = -1;
  l2.parent = 0;
  l3.parent = 1;
  l1.configureRevolute(Vec3(1.0f, 0.0f, 0.0f), Vec3::Zero(),
                       Vec3(0.0f, 0.0f, -0.45f));
  l2.configureRevolute(Vec3(1.0f, 0.0f, 0.0f), Vec3(0.0f, 0.0f, -0.45f),
                       Vec3(0.0f, 0.0f, -0.40f));
  l3.configureRevolute(Vec3(1.0f, 0.0f, 0.0f), Vec3(0.0f, 0.0f, -0.40f),
                       Vec3(0.0f, 0.0f, -0.32f));

  world.addLink(l1);
  world.addLink(l2);
  world.addLink(l3);

  ReducedRevoluteJoint j1, j2, j3;
  j1.limitLower = -1.3f;
  j1.limitUpper = 1.3f;
  j1.kp = 24.0f;
  j1.kd = 4.0f;

  j2.limitLower = -1.5f;
  j2.limitUpper = 1.5f;
  j2.kp = 20.0f;
  j2.kd = 3.5f;

  j3.limitLower = -1.6f;
  j3.limitUpper = 1.6f;
  j3.kp = 16.0f;
  j3.kd = 3.0f;

  world.addRevoluteJoint(j1);
  world.addRevoluteJoint(j2);
  world.addRevoluteJoint(j3);
  world.forwardKinematics();
  world.computeLinkVelocities();
  return world;
}

static void setThreeLinkTargets(ABAWorld &world, float t) {
  // Keep all test paths on the same reference trajectory.
  world.setJointTarget(0, 0.7f * std::sin(0.8f * t));
  world.setJointTarget(1, 0.6f * std::sin(1.2f * t + 0.4f));
  world.setJointTarget(2, 0.5f * std::sin(1.6f * t + 0.9f));
}

static void syncNanoState(ABAWorld &world,
                          const Eigen::VectorXf &q,
                          const Eigen::VectorXf &qd) {
  // ABA relies on FK/twist caches matching the q/qd inputs before qdd queries.
  for (int i = 0; i < world.dofCount(); ++i) {
    world.joints[i].q = q(i);
    world.joints[i].qd = qd(i);
  }
  world.forwardKinematics();
  world.computeLinkVelocities();
}

static void testInitialKinematicsFinite() {
  ABAWorld world = makeThreeLinkWorld();

  for (int i = 0; i < world.linkCount(); ++i) {
    expect(isFiniteVec3(world.linkPoseWorld[i].p),
           "initial pose position must be finite");
    expect(isFiniteQuat(world.linkPoseWorld[i].q),
           "initial pose orientation must be finite");
    expect(isFiniteSpatial(world.linkTwistLocal[i]),
           "initial link twist must be finite");
  }
}

static void testForwardDynamicsFinite() {
  ABAWorld world = makeThreeLinkWorld();
  const int n = world.dofCount();
  Eigen::VectorXf q(n), qd(n), tau(n);
  q << 0.2f, -0.1f, 0.3f;
  qd << 0.0f, 0.0f, 0.0f;
  tau.setZero();

  syncNanoState(world, q, qd);
  const Eigen::VectorXf qdd = world.forwardDynamicsABA(q, qd, tau);
  for (int i = 0; i < n; ++i) {
    expectFinite(qdd(i), "forwardDynamicsABA qdd must be finite");
  }
}

static void testStepSmokeFinite() {
  ABAWorld world = makeThreeLinkWorld();

  for (int step = 0; step < 120; ++step) {
    const float t = step * kFiniteTestDt;
    setThreeLinkTargets(world, t);
    world.step(kFiniteTestDt);

    for (int i = 0; i < world.dofCount(); ++i) {
      expectFinite(world.joints[i].q, "joint q must stay finite");
      expectFinite(world.joints[i].qd, "joint qd must stay finite");
      expectFinite(world.joints[i].qdd, "joint qdd must stay finite");
    }

    for (int i = 0; i < world.linkCount(); ++i) {
      expect(isFiniteVec3(world.linkPoseWorld[i].p),
             "stepped pose position must stay finite");
      expect(isFiniteQuat(world.linkPoseWorld[i].q),
             "stepped pose orientation must stay finite");
      expect(isFiniteSpatial(world.linkTwistLocal[i]),
             "stepped link twist must stay finite");
    }
  }
}

static void testNoImmediateLimitTeleport() {
  ABAWorld world = makeThreeLinkWorld();

  for (int step = 0; step < 3; ++step) {
    const float t = step * kFiniteTestDt;
    setThreeLinkTargets(world, t);
    world.step(kFiniteTestDt);
  }

  for (int i = 0; i < world.dofCount(); ++i) {
    const auto &j = world.joints[i];
    const bool atLower = std::abs(j.q - j.limitLower) < 1e-5f;
    const bool atUpper = std::abs(j.q - j.limitUpper) < 1e-5f;
    expect(!(atLower || atUpper),
           "joint should not teleport to a hard limit within the first few steps");
  }
}

static void testRelativePoseAtZero() {
  ABAWorld world = makeThreeLinkWorld();
  const Transform3 rel = world.jointRelativeTransform(1);
  const Vec3 expectedTranslation = world.links[1].eVector + world.links[1].dVector;
  const Quat expectedRotation = Quat::Identity();

  expectVecNear(rel.p,
                expectedTranslation,
                kVecTolerance,
                "relative translation at zero angle must match");
  expectQuatNear(rel.q,
                 expectedRotation,
                 kQuatTolerance,
                 "relative rotation at zero angle must be identity");
  expectVecNear(world.jointRelativeTranslation(1),
                rel.p,
                kVecTolerance,
                "jointRelativeTranslation must match jointRelativeTransform");
  expectQuatNear(world.jointRelativeRotation(1),
                 rel.q,
                 kQuatTolerance,
                 "jointRelativeRotation must match jointRelativeTransform");
}

static void testRelativePoseTracksAngle() {
  ABAWorld world = makeThreeLinkWorld();
  constexpr float kHalfPi = 1.57079632679f;
  world.joints[1].q = kHalfPi;
  world.forwardKinematics();

  const Transform3 rel = world.jointRelativeTransform(1);
  const Quat expectedRotation =
      Quat(Eigen::AngleAxisf(world.joints[1].q,
                             normalizedOrZero(world.links[1].axisTop)))
          .normalized();
  const Vec3 expectedTranslation =
      world.links[1].eVector + rotate(expectedRotation, world.links[1].dVector);

  expectQuatNear(rel.q,
                 expectedRotation,
                 kQuatTolerance,
                 "relative rotation must track joint angle");
  expectVecNear(rel.p,
                expectedTranslation,
                kVecTolerance,
                "relative translation must track rotated child COM offset");
  expect((rel.p - (world.links[1].eVector + world.links[1].dVector)).norm() > 1.0e-4f,
         "relative translation should change when the joint rotates");
}

static void testJointClosureAndSmokeStep() {
  ABAWorld world = makeThreeLinkWorld();
  float maxClosure = 0.0f;

  for (int step = 0; step < 240; ++step) {
    const float t = step * kFiniteTestDt;
    world.setJointTarget(0, 0.4f * std::sin(0.7f * t));
    world.setJointTarget(1, 0.3f * std::sin(1.1f * t + 0.3f));
    world.setJointTarget(2, 0.2f * std::sin(1.6f * t + 0.5f));
    world.step(kFiniteTestDt);

    for (int j = 0; j < world.jointCount(); ++j) {
      maxClosure = std::max(maxClosure, world.jointClosureError(j));
      expectFinite(world.joints[j].q, "joint q must stay finite");
      expectFinite(world.joints[j].qd, "joint qd must stay finite");
      expectFinite(world.joints[j].qdd, "joint qdd must stay finite");
    }
  }

  expect(maxClosure < kClosureTolerance,
         "joint closure error must stay below tolerance");
}

#ifdef NANO_HAVE_RBDL
static Vector3d toRbdlVec3(const Vec3 &v) {
  return Vector3d(v.x(), v.y(), v.z());
}

static Matrix3d toRbdlMat3(const Mat3 &m) {
  Matrix3d out = Matrix3d::Zero();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out(r, c) = m(r, c);
    }
  }
  return out;
}

struct RbdlWorld {
  Model model;
  std::array<unsigned int, 3> bodyIds = {0, 0, 0};
};

static RbdlWorld makeRbdlModelFromNano(const ABAWorld &nano) {
  // Build the RBDL chain from the same inertias and joint geometry as Nano.
  RbdlWorld out;
  out.model.gravity = toRbdlVec3(nano.gravity);

  for (int i = 0; i < nano.linkCount(); ++i) {
    const ReducedLink &link = nano.links[i];
    const unsigned int parentId =
        (link.parent < 0) ? 0u : out.bodyIds[link.parent];
    const Vec3 jointOffset =
        (link.parent < 0) ? link.eVector
                          : (nano.links[link.parent].dVector + link.eVector);

    const Body body(link.mass, toRbdlVec3(link.dVector),
                    toRbdlMat3(link.inertiaBody));
    const Joint joint(JointTypeRevoluteX);

    out.bodyIds[i] =
        out.model.AddBody(parentId, Xtrans(toRbdlVec3(jointOffset)), joint, body);
  }

  return out;
}

static Eigen::VectorXf rbdlForwardDynamics(Model &model,
                                           const ABAWorld &nano,
                                           const Eigen::VectorXf &q,
                                           const Eigen::VectorXf &qd,
                                           const Eigen::VectorXf &tau) {
  VectorNd Q = VectorNd::Zero(model.q_size);
  VectorNd QDot = VectorNd::Zero(model.qdot_size);
  VectorNd Tau = VectorNd::Zero(model.qdot_size);
  VectorNd QDDot = VectorNd::Zero(model.qdot_size);

  for (int i = 0; i < nano.dofCount(); ++i) {
    Q[i] = q(i);
    QDot[i] = qd(i);
    Tau[i] = tau(i);
  }

  ForwardDynamics(model, Q, QDot, Tau, QDDot);

  Eigen::VectorXf qdd(nano.dofCount());
  for (int i = 0; i < nano.dofCount(); ++i) {
    qdd(i) = static_cast<float>(QDDot[i]);
  }
  return qdd;
}

static Eigen::VectorXf rbdlInverseDynamics(Model &model,
                                           const ABAWorld &nano,
                                           const Eigen::VectorXf &q,
                                           const Eigen::VectorXf &qd,
                                           const Eigen::VectorXf &qdd) {
  VectorNd Q = VectorNd::Zero(model.q_size);
  VectorNd QDot = VectorNd::Zero(model.qdot_size);
  VectorNd QDDot = VectorNd::Zero(model.qdot_size);
  VectorNd Tau = VectorNd::Zero(model.qdot_size);

  for (int i = 0; i < nano.dofCount(); ++i) {
    Q[i] = q(i);
    QDot[i] = qd(i);
    QDDot[i] = qdd(i);
  }

  InverseDynamics(model, Q, QDot, QDDot, Tau);

  Eigen::VectorXf tau(nano.dofCount());
  for (int i = 0; i < nano.dofCount(); ++i) {
    tau(i) = static_cast<float>(Tau[i]);
  }
  return tau;
}

static void expectQddAgreement(const char *caseName,
                               const Eigen::VectorXf &actual,
                               const Eigen::VectorXf &expected,
                               float tolerance) {
  for (int i = 0; i < actual.size(); ++i) {
    char label[256];
    std::snprintf(label,
                  sizeof(label),
                  "%s joint %d qdd mismatch",
                  caseName,
                  i + 1);
    expectNear(actual(i), expected(i), tolerance, label);
  }
}

static void runRbdlCompareCase(const char *caseName,
                               const Eigen::VectorXf &q,
                               const Eigen::VectorXf &qd,
                               const Eigen::VectorXf &tau,
                               const Vec3 &gravity) {
  // Compare a single static state against RBDL with identical inputs.
  ABAWorld nano = makeThreeLinkWorld();
  nano.gravity = gravity;
  syncNanoState(nano, q, qd);
  RbdlWorld rbdl = makeRbdlModelFromNano(nano);
  rbdl.model.gravity = toRbdlVec3(gravity);

  const Eigen::VectorXf nanoQdd = nano.forwardDynamicsABA(q, qd, tau);
  const Eigen::VectorXf rbdlQdd =
      rbdlForwardDynamics(rbdl.model, nano, q, qd, tau);
  expectQddAgreement(caseName, nanoQdd, rbdlQdd, kRbdlQddTolerance);
}

static void testRbdlCompareCases() {
  Eigen::VectorXf q(3), qd(3), tau(3);

  q << 0.0f, 0.0f, 0.0f;
  qd << 0.0f, 0.0f, 0.0f;
  tau << 0.0f, 0.0f, 0.0f;
  runRbdlCompareCase("Case 1: zero state, zero torque", q, qd, tau,
                     Vec3(0.0f, 0.0f, -9.81f));

  q << 0.2f, -0.1f, 0.3f;
  qd << 0.0f, 0.0f, 0.0f;
  tau << 0.0f, 0.0f, 0.0f;
  runRbdlCompareCase("Case 2: displaced pose, zero velocity, zero torque",
                     q, qd, tau, Vec3(0.0f, 0.0f, -9.81f));

  q << 0.2f, -0.1f, 0.3f;
  qd << 0.0f, 0.0f, 0.0f;
  tau << 1.0f, -0.5f, 0.25f;
  runRbdlCompareCase("Case 3: displaced pose, applied torque", q, qd, tau,
                     Vec3(0.0f, 0.0f, -9.81f));

  q << 0.3f, 0.2f, -0.4f;
  qd << 0.5f, -0.2f, 0.4f;
  tau << 0.0f, 0.0f, 0.0f;
  runRbdlCompareCase("Case 4: moving chain under gravity", q, qd, tau,
                     Vec3(0.0f, 0.0f, -9.81f));

  q << 0.2f, -0.1f, 0.3f;
  qd << 0.0f, 0.0f, 0.0f;
  tau << 1.0f, -0.5f, 0.25f;
  runRbdlCompareCase("Case 5: displaced pose, applied torque, zero gravity",
                     q, qd, tau, Vec3::Zero());

  q << 0.2f, -0.1f, 0.3f;
  qd << 0.0f, 0.0f, 0.0f;
  tau << 0.0f, 0.0f, 0.0f;
  runRbdlCompareCase(
      "Case 6: displaced pose, zero velocity, zero torque, zero gravity",
      q, qd, tau, Vec3::Zero());

  q << 0.0f, 0.0f, 0.0f;
  qd << 0.0f, 0.0f, 0.0f;
  tau << 1.0f, 0.0f, 0.0f;
  runRbdlCompareCase("Case 7: zero pose, joint 1 torque only, zero gravity",
                     q, qd, tau, Vec3::Zero());

  q << 0.0f, 0.0f, 0.0f;
  qd << 0.0f, 0.0f, 0.0f;
  tau << 0.0f, 1.0f, 0.0f;
  runRbdlCompareCase("Case 8: zero pose, joint 2 torque only, zero gravity",
                     q, qd, tau, Vec3::Zero());

  q << 0.3f, 0.2f, -0.4f;
  qd << 0.5f, -0.2f, 0.4f;
  tau << 0.0f, 0.0f, 0.0f;
  runRbdlCompareCase("Case 9: moving chain, zero gravity", q, qd, tau,
                     Vec3::Zero());
}

static void testRbdlInverseDynamicsRoundTrip() {
  ABAWorld nano = makeThreeLinkWorld();
  Eigen::VectorXf q(3), qd(3), qddDesired(3);
  q << 0.25f, -0.15f, 0.35f;
  qd << 0.4f, -0.1f, 0.3f;
  qddDesired << 1.2f, -2.4f, 3.6f;

  syncNanoState(nano, q, qd);
  RbdlWorld rbdl = makeRbdlModelFromNano(nano);
  const Eigen::VectorXf tau =
      rbdlInverseDynamics(rbdl.model, nano, q, qd, qddDesired);
  const Eigen::VectorXf nanoQdd = nano.forwardDynamicsABA(q, qd, tau);
  expectQddAgreement("Case 10: RBDL inverse dynamics tau -> Nano forward dynamics",
                     nanoQdd,
                     qddDesired,
                     kRoundTripTolerance);
}

struct RbdlSim {
  Model model;
  std::array<unsigned int, 3> bodyIds = {0, 0, 0};
  VectorNd q;
  VectorNd qd;
};

static RbdlSim makeThreeLinkRbdlWorld() {
  RbdlSim sim;
  sim.model.gravity = Vector3d(0.0, 0.0, -9.81);

  ABAWorld nanoTemplate = makeThreeLinkWorld();
  RbdlWorld rbdlTemplate = makeRbdlModelFromNano(nanoTemplate);
  sim.model = rbdlTemplate.model;
  sim.bodyIds = rbdlTemplate.bodyIds;

  sim.q = VectorNd::Zero(sim.model.q_size);
  sim.qd = VectorNd::Zero(sim.model.qdot_size);
  return sim;
}

static Quat matToQuat(const Matrix3d &R) {
  Eigen::Quaterniond q(R);
  q.normalize();
  return Quat(static_cast<float>(q.w()), static_cast<float>(q.x()),
              static_cast<float>(q.y()), static_cast<float>(q.z()));
}

static float pdTorque(const ReducedRevoluteJoint &joint, float q, float qd,
                      float target) {
  return joint.kp * (target - q) - joint.kd * qd;
}

static bool writeRbdlSideBySideCsv(const char *path) {
  ABAWorld nano = makeThreeLinkWorld();
  RbdlSim rbdl = makeThreeLinkRbdlWorld();

  FILE *csv = std::fopen(path, "w");
  if (!csv) {
    return false;
  }

  std::fprintf(
      csv,
      "t,"
      "nano_q1,nano_qd1,nano_tau1,nano_q2,nano_qd2,nano_tau2,nano_q3,nano_qd3,nano_tau3,"
      "rbdl_q1,rbdl_qd1,rbdl_tau1,rbdl_q2,rbdl_qd2,rbdl_tau2,rbdl_q3,rbdl_qd3,rbdl_tau3,"
      "nano_l1x,nano_l1y,nano_l1z,nano_l1qw,nano_l1qx,nano_l1qy,nano_l1qz,"
      "nano_l2x,nano_l2y,nano_l2z,nano_l2qw,nano_l2qx,nano_l2qy,nano_l2qz,"
      "nano_l3x,nano_l3y,nano_l3z,nano_l3qw,nano_l3qx,nano_l3qy,nano_l3qz,"
      "rbdl_l1x,rbdl_l1y,rbdl_l1z,rbdl_l1qw,rbdl_l1qx,rbdl_l1qy,rbdl_l1qz,"
      "rbdl_l2x,rbdl_l2y,rbdl_l2z,rbdl_l2qw,rbdl_l2qx,rbdl_l2qy,rbdl_l2qz,"
      "rbdl_l3x,rbdl_l3y,rbdl_l3z,rbdl_l3qw,rbdl_l3qx,rbdl_l3qy,rbdl_l3qz\n");

  for (int step = 0; step < 120 * 10; ++step) {
    // Export the same long-horizon closed-loop run used by the side-by-side test.
    const float t = step * kFiniteTestDt;
    setThreeLinkTargets(nano, t);
    nano.step(kFiniteTestDt);

    VectorNd tau = VectorNd::Zero(rbdl.model.qdot_size);
    for (int i = 0; i < nano.dofCount(); ++i) {
      tau[i] = pdTorque(nano.joints[i],
                        static_cast<float>(rbdl.q[i]),
                        static_cast<float>(rbdl.qd[i]),
                        nano.joints[i].targetQ);
    }

    VectorNd qdd = VectorNd::Zero(rbdl.model.qdot_size);
    ForwardDynamics(rbdl.model, rbdl.q, rbdl.qd, tau, qdd);
    rbdl.qd += kFiniteTestDt * qdd;
    rbdl.q += kFiniteTestDt * rbdl.qd;

    Vec3 rbdlPos[3];
    Quat rbdlQuat[3];
    for (int i = 0; i < nano.dofCount(); ++i) {
      const Vector3d pos = CalcBodyToBaseCoordinates(
          rbdl.model, rbdl.q, rbdl.bodyIds[i], toRbdlVec3(nano.links[i].dVector),
          false);
      const Matrix3d rot = CalcBodyWorldOrientation(
          rbdl.model, rbdl.q, rbdl.bodyIds[i], false).transpose();
      rbdlPos[i] =
          Vec3(static_cast<float>(pos.x()), static_cast<float>(pos.y()),
               static_cast<float>(pos.z()));
      rbdlQuat[i] = matToQuat(rot);
    }

    std::fprintf(
        csv,
        "%.4f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
        t,
        nano.joints[0].q, nano.joints[0].qd, nano.joints[0].tauCmd,
        nano.joints[1].q, nano.joints[1].qd, nano.joints[1].tauCmd,
        nano.joints[2].q, nano.joints[2].qd, nano.joints[2].tauCmd,
        static_cast<float>(rbdl.q[0]), static_cast<float>(rbdl.qd[0]),
        static_cast<float>(tau[0]), static_cast<float>(rbdl.q[1]),
        static_cast<float>(rbdl.qd[1]), static_cast<float>(tau[1]),
        static_cast<float>(rbdl.q[2]), static_cast<float>(rbdl.qd[2]),
        static_cast<float>(tau[2]),
        nano.linkPoseWorld[0].p.x(), nano.linkPoseWorld[0].p.y(),
        nano.linkPoseWorld[0].p.z(), nano.linkPoseWorld[0].q.w(),
        nano.linkPoseWorld[0].q.x(), nano.linkPoseWorld[0].q.y(),
        nano.linkPoseWorld[0].q.z(), nano.linkPoseWorld[1].p.x(),
        nano.linkPoseWorld[1].p.y(), nano.linkPoseWorld[1].p.z(),
        nano.linkPoseWorld[1].q.w(), nano.linkPoseWorld[1].q.x(),
        nano.linkPoseWorld[1].q.y(), nano.linkPoseWorld[1].q.z(),
        nano.linkPoseWorld[2].p.x(), nano.linkPoseWorld[2].p.y(),
        nano.linkPoseWorld[2].p.z(), nano.linkPoseWorld[2].q.w(),
        nano.linkPoseWorld[2].q.x(), nano.linkPoseWorld[2].q.y(),
        nano.linkPoseWorld[2].q.z(), rbdlPos[0].x(), rbdlPos[0].y(),
        rbdlPos[0].z(), rbdlQuat[0].w(), rbdlQuat[0].x(), rbdlQuat[0].y(),
        rbdlQuat[0].z(), rbdlPos[1].x(), rbdlPos[1].y(), rbdlPos[1].z(),
        rbdlQuat[1].w(), rbdlQuat[1].x(), rbdlQuat[1].y(), rbdlQuat[1].z(),
        rbdlPos[2].x(), rbdlPos[2].y(), rbdlPos[2].z(), rbdlQuat[2].w(),
        rbdlQuat[2].x(), rbdlQuat[2].y(), rbdlQuat[2].z());
  }

  std::fclose(csv);
  return true;
}

static void testRbdlSideBySideSimulation() {
  ABAWorld nano = makeThreeLinkWorld();
  RbdlSim rbdl = makeThreeLinkRbdlWorld();

  for (int step = 0; step < 120 * 10; ++step) {
    // This is a trajectory-consistency check, not a single-state ABA check.
    const float t = step * kFiniteTestDt;
    setThreeLinkTargets(nano, t);
    nano.step(kFiniteTestDt);

    VectorNd tau = VectorNd::Zero(rbdl.model.qdot_size);
    for (int i = 0; i < nano.dofCount(); ++i) {
      tau[i] = pdTorque(nano.joints[i],
                        static_cast<float>(rbdl.q[i]),
                        static_cast<float>(rbdl.qd[i]),
                        nano.joints[i].targetQ);
    }

    VectorNd qdd = VectorNd::Zero(rbdl.model.qdot_size);
    ForwardDynamics(rbdl.model, rbdl.q, rbdl.qd, tau, qdd);
    rbdl.qd += kFiniteTestDt * qdd;
    rbdl.q += kFiniteTestDt * rbdl.qd;

    for (int i = 0; i < nano.dofCount(); ++i) {
      char label[256];
      std::snprintf(label, sizeof(label), "side-by-side sim joint %d q mismatch", i + 1);
      expectNear(nano.joints[i].q,
                 static_cast<float>(rbdl.q[i]),
                 kSimStateTolerance,
                 label);

      std::snprintf(label, sizeof(label), "side-by-side sim joint %d qd mismatch", i + 1);
      expectNear(nano.joints[i].qd,
                 static_cast<float>(rbdl.qd[i]),
                 kSimStateTolerance,
                 label);

      std::snprintf(label, sizeof(label), "side-by-side sim joint %d tau mismatch", i + 1);
      expectNear(nano.joints[i].tauCmd,
                 static_cast<float>(tau[i]),
                 kSimTorqueTolerance,
                 label);

      const Vec3 &localCom = nano.links[i].dVector;
      const Vector3d rbdlPos = CalcBodyToBaseCoordinates(
          rbdl.model, rbdl.q, rbdl.bodyIds[i], toRbdlVec3(localCom), false);
      const Matrix3d rbdlRot = CalcBodyWorldOrientation(
          rbdl.model, rbdl.q, rbdl.bodyIds[i], false).transpose();
      const Quat rbdlQuat = matToQuat(rbdlRot);

      std::snprintf(label, sizeof(label), "side-by-side sim link %d position mismatch", i + 1);
      expectVecNear(nano.linkPoseWorld[i].p,
                    Vec3(static_cast<float>(rbdlPos.x()),
                         static_cast<float>(rbdlPos.y()),
                         static_cast<float>(rbdlPos.z())),
                    kSimPoseTolerance,
                    label);

      std::snprintf(label, sizeof(label), "side-by-side sim link %d orientation mismatch", i + 1);
      expectQuatNear(nano.linkPoseWorld[i].q,
                     rbdlQuat,
                     kSimPoseTolerance,
                     label);
    }
  }
}
#endif

using TestFn = void (*)();

static bool runTest(const char *name, TestFn fn) {
  std::printf("[ RUN      ] %s\n", name);
  try {
    fn();
    std::printf("[       OK ] %s\n", name);
    return true;
  } catch (const TestFailure &error) {
    std::printf("[  FAILED  ] %s: %s\n", name, error.what());
    return false;
  }
}

} // namespace

int main(int argc, char **argv) {
#ifdef NANO_HAVE_RBDL
  if (argc >= 2 && std::string(argv[1]) == "--write-side-by-side-csv") {
    // Reuse the test binary as a deterministic CSV exporter for visualization.
    const char *path =
        (argc >= 3) ? argv[2] : "logs/sim_output_rbdl_vs_nano.csv";
    if (!writeRbdlSideBySideCsv(path)) {
      std::fprintf(stderr, "Failed to write CSV: %s\n", path);
      return 1;
    }
    std::printf("Wrote %s\n", path);
    return 0;
  }
#else
  if (argc >= 2 && std::string(argv[1]) == "--write-side-by-side-csv") {
    std::fprintf(stderr,
                 "CSV export requires nanophysics_test_aba to be built with RBDL support.\n");
    return 1;
  }
#endif

  std::vector<std::pair<const char *, TestFn>> tests = {
      {"initial_kinematics_finite", testInitialKinematicsFinite},
      {"forward_dynamics_finite", testForwardDynamicsFinite},
      {"step_smoke_finite", testStepSmokeFinite},
      {"no_immediate_limit_teleport", testNoImmediateLimitTeleport},
      {"relative_pose_at_zero", testRelativePoseAtZero},
      {"relative_pose_tracks_angle", testRelativePoseTracksAngle},
      {"joint_closure_and_smoke_step", testJointClosureAndSmokeStep},
#ifdef NANO_HAVE_RBDL
      {"rbdl_compare_cases", testRbdlCompareCases},
      {"rbdl_inverse_dynamics_round_trip", testRbdlInverseDynamicsRoundTrip},
      {"rbdl_side_by_side_simulation", testRbdlSideBySideSimulation},
#endif
  };

  int failures = 0;
  for (const auto &test : tests) {
    if (!runTest(test.first, test.second)) {
      ++failures;
    }
  }

#ifdef NANO_HAVE_RBDL
  const char *rbdlStatus = "enabled";
#else
  const char *rbdlStatus = "disabled";
#endif

  std::printf("\nRan %zu ABA tests (RBDL %s).\n", tests.size(), rbdlStatus);
  if (failures != 0) {
    std::printf("%d test(s) failed.\n", failures);
    return 1;
  }

  std::printf("All ABA tests passed.\n");
  return 0;
}
