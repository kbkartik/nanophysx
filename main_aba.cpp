// =============================================================================
// main_aba.cpp — reduced-coordinate 3-link revolute arm demo using ABA
// =============================================================================
// This demo uses the same articulation model as featherstone.h, but computes
// forward dynamics with the articulated-body algorithm in aba.h:
//   q, qd, tau -> ABA -> qdd -> integrate -> FK
//
// No contacts in this path. The dense-solve reduced-coordinate demo remains in
// main_featherstone.cpp for side-by-side comparison.
// =============================================================================
#include "aba.h"
#include <cmath>
#include <cstdio>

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

int main() {
  ABAWorld world;
  world.gravity = Vec3(0.0f, 0.0f, -9.81f);

  ReducedLink l1, l2, l3;

  // Link mass and body-frame inertia properties.
  l1.mass = 1.2f;
  l2.mass = 1.0f;
  l3.mass = 0.8f;
  l1.halfExtents = Vec3(0.08f, 0.08f, 0.45f);
  l2.halfExtents = Vec3(0.07f, 0.07f, 0.40f);
  l3.halfExtents = Vec3(0.06f, 0.06f, 0.32f);
  l1.inertiaBody = boxInertia(l1.mass, l1.halfExtents);
  l2.inertiaBody = boxInertia(l2.mass, l2.halfExtents);
  l3.inertiaBody = boxInertia(l3.mass, l3.halfExtents);

  // Link topology and inboard joint geometry. parent = -1 means fixed world/base.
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

  // Joint limits and simple PD gains.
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

  const float dt = 1.0f / 120.0f;
  const int numSteps = 120 * 10;

  FILE *csv = fopen("sim_output_aba.csv", "w");
  fprintf(csv,
          "t,"
          "q1,qd1,target1,tau_cmd1,tau_limit1,"
          "q2,qd2,target2,tau_cmd2,tau_limit2,"
          "q3,qd3,target3,tau_cmd3,tau_limit3,"
          "l1x,l1y,l1z,l1qw,l1qx,l1qy,l1qz,"
          "l2x,l2y,l2z,l2qw,l2qx,l2qy,l2qz\n");

  printf("NanoPhysics — ABA reduced-coordinate arm\n");
  printf("========================================\n");
  printf("%-7s %-9s %-9s %-9s\n", "t(s)", "q1(rad)", "q2(rad)", "q3(rad)");
  printf("%-7s %-9s %-9s %-9s\n", "-----", "-------", "-------", "-------");

  for (int step = 0; step < numSteps; ++step) {
    const float t = step * dt;

    world.setJointTarget(0, 0.7f * std::sin(0.8f * t));
    world.setJointTarget(1, 0.6f * std::sin(1.2f * t + 0.4f));
    world.setJointTarget(2, 0.5f * std::sin(1.6f * t + 0.9f));

    world.step(dt);

    const auto &j1n = world.joints[0];
    const auto &j2n = world.joints[1];
    const auto &j3n = world.joints[2];
    const auto &l1w = world.linkPoseWorld[0];
    const auto &l2w = world.linkPoseWorld[1];
    const auto &l3w = world.linkPoseWorld[2];

    fprintf(csv,
            "%.4f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
            t,
            j1n.q, j1n.qd, j1n.targetQ, j1n.tauCmd, j1n.tauLimit,
            j2n.q, j2n.qd, j2n.targetQ, j2n.tauCmd, j2n.tauLimit,
            j3n.q, j3n.qd, j3n.targetQ, j3n.tauCmd, j3n.tauLimit,
            l1w.p.x(), l1w.p.y(), l1w.p.z(), l1w.q.w(), l1w.q.x(), l1w.q.y(),
            l1w.q.z(), l2w.p.x(), l2w.p.y(), l2w.p.z(), l2w.q.w(), l2w.q.x(),
            l2w.q.y(), l2w.q.z(), l3w.p.x(), l3w.p.y(), l3w.p.z(), l3w.q.w(),
            l3w.q.x(), l3w.q.y(), l3w.q.z());

    if (step % 40 == 0) {
      printf("%-7.2f %-9.4f %-9.4f %-9.4f\n", t, j1n.q, j2n.q, j3n.q);
    }
  }

  fclose(csv);
  printf("\nSimulation complete. Output written to sim_output_aba.csv\n");
  printf("Visualise with: python3 visualize_featherstone.py sim_output_aba.csv\n");
  return 0;
}
