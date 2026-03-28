// =============================================================================
// main_maximal_articulation.cpp — maximal-coordinate articulated-joint demo
// =============================================================================
// Scene:
//   - base link fixed in the air
//   - child link connected by a motorized revolute joint (X axis only)
//   - hard angle limits enabled
//
// Output:
//   CSV is written for visualization and includes base+child transforms and
//   joint target/current angle.
// =============================================================================
#include "maximal_world.h"
#include <cstdio>
#include <cmath>

int main() {
  PhysicsWorld world;

  // Base (static): small cube fixed in air.
  RigidBody base = makeBox(1.0f, Vec3(0.2f, 0.2f, 0.2f));
  base.position = Vec3(0.0f, 0.0f, 2.0f);
  base.inverseMass = 0.0f;
  base.linearMomentum = Vec3::Zero();
  base.angularMomentum = Vec3::Zero();
  base.computeAuxiliaries();

  // Child (dynamic): long box (link) hanging from base.
  RigidBody link = makeBox(1.0f, Vec3(0.1f, 0.1f, 0.6f));
  const Vec3 baseAnchorWorld = base.position + Vec3(0.0f, 0.0f, -0.2f);
  link.position = baseAnchorWorld + Vec3(0.0f, 0.0f, -0.6f);
  link.computeAuxiliaries();

  world.addBody(base); // index 0
  world.addBody(link); // index 1

  RevoluteJointX joint;
  joint.parent = 0;
  joint.child = 1;
  joint.parentAnchorLocal = Vec3(0.0f, 0.0f, -0.2f);
  joint.childAnchorLocal = Vec3(0.0f, 0.0f, 0.6f);
  joint.motorEnabled = true;
  joint.motorTargetAngle = 0.0f;
  joint.limitsEnabled = true;
  joint.lowerAngle = -1.0f;
  joint.upperAngle = 1.0f;
  joint.maxMotorImpulse = 0.22f;
  world.addJoint(joint);

  const float dt = 1.0f / 120.0f;
  const int numSteps = 120 * 8;

  FILE *csv = fopen("sim_output_maximal_articulation.csv", "w");
  fprintf(csv,
          "t,bx,by,bz,bqw,bqx,bqy,bqz,cx,cy,cz,cqw,cqx,cqy,cqz,target,angle\n");

  printf("NanoPhysics — revolute joint (X axis) demo\n");
  printf("===========================================\n");
  printf("%-7s %-10s %-10s %-10s %-9s\n", "t(s)", "target(rad)", "angle(rad)",
         "link_z(m)", "limit");
  printf("%-7s %-10s %-10s %-10s %-9s\n", "-----", "----------", "---------",
         "---------", "-----");

  for (int step = 0; step < numSteps; ++step) {
    const float t = step * dt;

    // Scripted target trajectory.
    world.joints[0].motorTargetAngle = 0.8f * std::sin(1.2f * t);
    world.step(dt);

    const RigidBody &baseNow = world.bodies[0];
    const RigidBody &childNow = world.bodies[1];
    const float angle = revoluteAngleX(world.joints[0], world.bodies);
    const bool atLimit =
        (angle <= world.joints[0].lowerAngle + 1e-2f) ||
        (angle >= world.joints[0].upperAngle - 1e-2f);

    fprintf(csv,
            "%.4f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f\n",
            t, baseNow.position.x(), baseNow.position.y(), baseNow.position.z(),
            baseNow.orientation.w(), baseNow.orientation.x(),
            baseNow.orientation.y(), baseNow.orientation.z(),
            childNow.position.x(), childNow.position.y(), childNow.position.z(),
            childNow.orientation.w(), childNow.orientation.x(),
            childNow.orientation.y(), childNow.orientation.z(),
            world.joints[0].motorTargetAngle, angle);

    if (step % 40 == 0) {
      printf("%-7.2f %-10.4f %-10.4f %-10.4f %-9s\n", t,
             world.joints[0].motorTargetAngle, angle, childNow.position.z(),
             atLimit ? "yes" : "no");
    }
  }

  fclose(csv);
  printf("\nSimulation complete. Output written to sim_output_maximal_articulation.csv\n");
  printf("Visualise with: python3 visualize_maximal_articulation.py sim_output_maximal_articulation.csv\n");
  return 0;
}
