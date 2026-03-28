// =============================================================================
// maximal_world.h — Maximal-coordinate simulation world
// =============================================================================
// PhysicsWorld owns maximal-coordinate rigid bodies and orchestrates each step.
//
// Step pipeline (Baraff section 3 — dydt / Compute_Force_and_Torque):
//   1. Apply gravity:  F_gravity = M·g  (Baraff sec. 5.2, eq. 5-4)
//   2. Integrate:  advance P, L → compute new v, ω, x, q
//   3. Solve joints: sequential impulses (pivot + angular lock + motor/limits)
//   4. Clear force/torque accumulators
// =============================================================================
#pragma once
#include "maximal_articulation_solver.h"
#include <vector>

struct PhysicsWorld {

  Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f); // [m/s²], Z-up world
  std::vector<RigidBody> bodies;
  std::vector<RevoluteJointX> joints;

  void addBody(RigidBody b) { bodies.push_back(b); }
  void addJoint(const RevoluteJointX &j) { joints.push_back(j); }

  // ── Advance simulation by dt seconds ─────────────────────────────────────
  void step(float dt) {

    // 1. Apply gravity — F = M·g  (only to dynamic bodies)
    //    Baraff section 5.2: "The net force Fg = M·g"
    for (auto &body : bodies) {
      if (body.inverseMass > 0.0f)
        body.applyForce(gravity * body.mass);
    }

    // 2. Integrate: forces/torques → updated P, L → v, ω → x, q
    for (auto &body : bodies)
      body.integrate(dt);

    // 3. Solve articulated joints
    if (!joints.empty())
      solveJoints(bodies, joints, dt);

    // 4. Clear accumulators — gravity is re-accumulated fresh each step
    for (auto &body : bodies)
      body.clearAccumulators();
  }
};
