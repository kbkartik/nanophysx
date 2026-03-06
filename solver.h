// =============================================================================
// solver.h — NanoPhysics Contact Solver (Sequential Impulse Method)
// =============================================================================
// Resolves collisions via the impulse formula from Baraff section 8-18:
//
//         j = -(1+ε) · v_rel·n̂
//             ─────────────────────────────────────────────────────────────
//             1/M_a + 1/M_b + n̂·(I_a⁻¹(r_a×n̂)×r_a + I_b⁻¹(r_b×n̂)×r_b)
//
// For the ground (static, infinite mass): 1/M_b = 0, I_b⁻¹ = 0.
//
// After velocity impulses, Baumgarte positional correction prevents sinking:
//   Δx += baumgarte * max(penetration - slop, 0) / (1/M_a) * n̂
// =============================================================================
#pragma once
#include "collision.h"

static constexpr float RESTITUTION = 0.3f;
static constexpr float BAUMGARTE = 0.2f;
static constexpr float PENETRATION_SLOP = 0.005f;
static constexpr int SOLVER_ITERATIONS = 10;

// ─────────────────────────────────────────────────────────────────────────────
// resolveContact — apply one velocity impulse for a single ContactPoint.
//   The impulse changes P and L, which then yield new v and ω via auxiliary
//   variable recomputation (done at top of next step).
// ─────────────────────────────────────────────────────────────────────────────
inline void resolveContact(const ContactPoint &cp, float restitution) {
  RigidBody *a = cp.bodyA;

  // Lever arm: from CoM to contact point  (= r_a in Baraff)
  Vec3 rA = cp.worldPoint - a->position;

  // Velocity of the contact point on body A:
  //   ṗ_a = v + ω × r_a        (Baraff eq. 8-1 / 2-17)
  Vec3 vA = a->linearVelocity + cross(a->angularVelocity, rA);
  // Body B = ground → contact point velocity = 0

  // Relative normal velocity v_rel = n̂ · (ṗ_a - ṗ_b)   (Baraff eq. 8-3)
  float vRelNormal = dot(vA, cp.normal);

  // Only resolve if bodies are approaching (v_rel < 0)
  if (vRelNormal >= 0.0f)
    return;

  // ── Denominator (Baraff eq. 8-18) ──────────────────────────────────────
  // Linear part: 1/M_a  (+ 1/M_b = 0 for static ground)
  float invMassSum = a->inverseMass;

  // Angular part for A: n̂ · (I_a⁻¹(r_a×n̂) × r_a)
  Vec3 rACrossN = cross(rA, cp.normal);
  Vec3 angTermA = cross(a->I_inv * rACrossN, rA);
  float denom = invMassSum + dot(angTermA, cp.normal);

  // ── Impulse magnitude j  (Baraff eq. 8-18) ───────────────────────────────
  float j = -(1.0f + restitution) * vRelNormal / denom;
  if (j < 0.0f)
    return;

  // ── Apply impulse to P and L  (Baraff eq. 8-5, 8-6) ─────────────────────
  a->applyImpulse(cp.normal * j, rA);

  // Immediately recompute v and ω so subsequent iterations see updated state
  a->computeAuxiliaries();
}

// ─────────────────────────────────────────────────────────────────────────────
// correctPosition — Baumgarte positional correction.
//   Pushes penetrating bodies apart directly (not via force).
//   Without this, gravity slowly sinks dynamic bodies through static surfaces.
// ─────────────────────────────────────────────────────────────────────────────
inline void correctPosition(const ContactPoint &cp) {
  RigidBody *a = cp.bodyA;
  float correction = std::max(cp.penetration - PENETRATION_SLOP, 0.0f) *
                     BAUMGARTE * a->inverseMass;
  a->position += cp.normal * correction;
}

// ─────────────────────────────────────────────────────────────────────────────
// solveContacts — main entry: position correction + iterated velocity impulses
// ─────────────────────────────────────────────────────────────────────────────
inline void solveContacts(std::vector<ContactPoint> &contacts,
                          int iterations = SOLVER_ITERATIONS,
                          float restitution = RESTITUTION) {
  for (auto &cp : contacts)
    correctPosition(cp);

  for (int iter = 0; iter < iterations; iter++)
    for (auto &cp : contacts)
      resolveContact(cp, restitution);
}
