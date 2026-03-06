// =============================================================================
// world.h — NanoPhysics Simulation World
// =============================================================================
// PhysicsWorld owns all RigidBody objects and orchestrates each step.
//
// Step pipeline (Baraff section 3 — dydt / Compute_Force_and_Torque):
//   1. Apply gravity:  F_gravity = M·g  (Baraff sec. 5.2, eq. 5-4)
//   2. Integrate:  advance P, L → compute new v, ω, x, q
//   3. Collision detection: box-vs-ground corners (collision.h)
//   4. Solve contacts: impulses + Baumgarte correction (solver.h)
//   5. Clear force/torque accumulators
// =============================================================================
#pragma once
#include "solver.h"
#include <vector>

struct PhysicsWorld {

  Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f); // [m/s²], Z-up world
  std::vector<RigidBody> bodies;

  void addBody(RigidBody b) { bodies.push_back(b); }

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

    // 3. Collision detection — generate contact list for this step
    std::vector<ContactPoint> contacts;
    for (auto &body : bodies)
      if (body.inverseMass > 0.0f)
        generateBoxGroundContacts(&body, contacts);

    // 4. Resolve contacts (velocity impulses + positional correction)
    solveContacts(contacts);

    // 5. Clear accumulators — gravity is re-accumulated fresh each step
    for (auto &body : bodies)
      body.clearAccumulators();
  }
};
