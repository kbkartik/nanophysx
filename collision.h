// =============================================================================
// collision.h — NanoPhysics Collision Detection
// =============================================================================
// Detects contact between a rotating box and the infinite ground plane (z = 0).
//
// ALGORITHM: Box-vs-Plane vertex test
//   A box has 8 corners. We transform each corner from body space to world
//   space using the body's position and orientation. Any corner with y < 0 is
//   below the ground — we record it as a contact point.
//
// This is the simplest correct approach for box-vs-plane. A full Bullet engine
// would use the Separating Axis Theorem (SAT) or GJK for general shapes.
// =============================================================================
#pragma once
#include "rigidbody.h"
#include <array>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// ContactPoint — everything the solver needs to resolve one contact
// ─────────────────────────────────────────────────────────────────────────────
struct ContactPoint {
  Vec3 worldPoint;   // Contact position in world space
  Vec3 normal;       // Points FROM body B (ground) TOWARD body A (cube).
                     // For ground plane this is always (0,1,0).
  float penetration; // How far the bodies are overlapping (metres, positive).
  RigidBody *bodyA;  // The dynamic body (cube)
  RigidBody *bodyB;  // nullptr for static ground (infinite mass)
};

// ─────────────────────────────────────────────────────────────────────────────
// generateBoxGroundContacts
//   Tests all 8 corners of `box` against the ground plane z = 0.
//   Appends any penetrating contacts to `contacts`.
//   Returns the number of new contacts added.
// ─────────────────────────────────────────────────────────────────────────────
inline int generateBoxGroundContacts(RigidBody *box,
                                     std::vector<ContactPoint> &contacts) {
  // The 8 corners of the box in LOCAL (body) space, using ± half-extents
  Vec3 h = box->halfExtents;
  std::array<Vec3, 8> localCorners = {
      Vec3(h.x(), h.y(), h.z()),   Vec3(-h.x(), h.y(), h.z()),
      Vec3(h.x(), -h.y(), h.z()),  Vec3(-h.x(), -h.y(), h.z()),
      Vec3(h.x(), h.y(), -h.z()),  Vec3(-h.x(), h.y(), -h.z()),
      Vec3(h.x(), -h.y(), -h.z()), Vec3(-h.x(), -h.y(), -h.z())};

  int numAdded = 0;
  const Vec3 groundNormal{0.0f, 0.0f, 1.0f}; // plane normal points up (+Z)

  for (int i = 0; i < 8; i++) {
    // Transform corner to world space:
    //   world = position + rotate(localCorner)
    Vec3 worldCorner = box->position + rotate(box->orientation, localCorners[i]);

    // If z < 0 the corner is below the ground plane -> contact.
    float depth = -worldCorner.z(); // positive when penetrating
    if (depth > 0.0f) {
      ContactPoint cp;
      cp.worldPoint = worldCorner;
      cp.normal = groundNormal;
      cp.penetration = depth;
      cp.bodyA = box;
      cp.bodyB = nullptr; // ground is static
      contacts.push_back(cp);
      numAdded++;
    }
  }
  return numAdded;
}
