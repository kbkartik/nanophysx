// =============================================================================
// maximal_articulation_solver.h — Maximal-coordinate solver utilities
// =============================================================================
// Joint solver for the maximal-coordinate articulated demo.
// This path enforces the revolute joint with sequential impulses and does not
// include box-ground contact handling.
// =============================================================================
#pragma once
#include "maximal_joint.h"
#include <algorithm>

static constexpr int JOINT_SOLVER_ITERATIONS = 20;
static constexpr float JOINT_BAUMGARTE = 0.25f;
static constexpr float JOINT_ANGULAR_BAUMGARTE = 0.2f;
static constexpr float JOINT_LIMIT_BAUMGARTE = 0.25f;

inline void applyLinearImpulseIfDynamic(RigidBody *body, const Vec3 &impulse,
                                        const Vec3 &r) {
  if (body->inverseMass == 0.0f)
    return;
  body->applyImpulse(impulse, r);
  body->computeAuxiliaries();
}

inline void applyAngularImpulseIfDynamic(RigidBody *body,
                                         const Vec3 &angularImpulse) {
  if (body->inverseMass == 0.0f)
    return;
  body->applyAngularImpulse(angularImpulse);
  body->computeAuxiliaries();
}

inline Mat3 invInertiaForSolve(const RigidBody *body) {
  return (body->inverseMass == 0.0f) ? Mat3::Zero() : body->I_inv;
}

// ─────────────────────────────────────────────────────────────────────────────
// resolveRevoluteJointXOneIteration
//   One sequential-impulse iteration for a 1-DOF revolute joint around X.
// ─────────────────────────────────────────────────────────────────────────────
inline void resolveRevoluteJointXOneIteration(const RevoluteJointX &joint,
                                              std::vector<RigidBody> &bodies,
                                              float dt) {
  RigidBody *a = &bodies[joint.parent];
  RigidBody *b = &bodies[joint.child];

  const Vec3 anchorA = worldAnchor(*a, joint.parentAnchorLocal);
  const Vec3 anchorB = worldAnchor(*b, joint.childAnchorLocal);
  const Vec3 rA = anchorA - a->position;
  const Vec3 rB = anchorB - b->position;

  const Vec3 axisX = worldAxis(*a, joint.parentAxisXLocal);
  const Vec3 axisY = worldAxis(*a, joint.parentAxisYLocal);
  const Vec3 axisZ = worldAxis(*a, joint.parentAxisZLocal);
  const Vec3 axisXChild = worldAxis(*b, joint.childAxisXLocal);
  const Mat3 invIA = invInertiaForSolve(a);
  const Mat3 invIB = invInertiaForSolve(b);

  // 1) Pivot coincidence (3 translational constraints at the anchor).
  const Vec3 posError = anchorB - anchorA;
  const Vec3 pivotAxes[3] = {axisX, axisY, axisZ};

  for (int i = 0; i < 3; ++i) {
    const Vec3 &n = pivotAxes[i];
    const Vec3 vA = a->linearVelocity + cross(a->angularVelocity, rA);
    const Vec3 vB = b->linearVelocity + cross(b->angularVelocity, rB);
    const Vec3 relV = vB - vA;
    const float cDot = dot(relV, n);
    const float bias = (JOINT_BAUMGARTE / dt) * dot(posError, n);

    const float linearTerm = a->inverseMass + b->inverseMass;
    const float angA = dot(cross(invIA * cross(rA, n), rA), n);
    const float angB = dot(cross(invIB * cross(rB, n), rB), n);
    const float k = linearTerm + angA + angB;
    if (k < 1e-8f)
      continue;

    const float lambda = -(cDot + bias) / k;
    const Vec3 impulse = n * lambda;
    applyLinearImpulseIfDynamic(a, -impulse, rA);
    applyLinearImpulseIfDynamic(b, impulse, rB);
  }

  // 2) Lock angular DOFs around Y and Z (only X rotation stays free).
  const Vec3 axisAlignError = cross(axisX, axisXChild);
  const Vec3 lockAxes[2] = {axisY, axisZ};
  for (int i = 0; i < 2; ++i) {
    const Vec3 &n = lockAxes[i];
    const Vec3 wRel = b->angularVelocity - a->angularVelocity;
    const float cDot = dot(wRel, n);
    const float bias = (JOINT_ANGULAR_BAUMGARTE / dt) * dot(axisAlignError, n);

    const float k = dot(invIA * n, n) + dot(invIB * n, n);
    if (k < 1e-8f)
      continue;

    const float lambda = -(cDot + bias) / k;
    const Vec3 angImpulse = n * lambda;
    applyAngularImpulseIfDynamic(a, -angImpulse);
    applyAngularImpulseIfDynamic(b, angImpulse);
  }

  // 3) Motor along X (position target -> desired angular velocity).
  const float theta = revoluteAngleX(joint, bodies);
  const Vec3 wRelMotor = b->angularVelocity - a->angularVelocity;
  const float omega = dot(wRelMotor, axisX);
  const float kMotor = dot(invIA * axisX, axisX) + dot(invIB * axisX, axisX);
  if (kMotor > 1e-8f && joint.motorEnabled) {
    const float omegaTarget =
        joint.motorKp * (joint.motorTargetAngle - theta) - joint.motorKd * omega;
    const float cDot = omega - omegaTarget;
    float lambda = -cDot / kMotor;
    lambda = std::max(-joint.maxMotorImpulse,
                      std::min(joint.maxMotorImpulse, lambda));

    const Vec3 angImpulse = axisX * lambda;
    applyAngularImpulseIfDynamic(a, -angImpulse);
    applyAngularImpulseIfDynamic(b, angImpulse);
  }

  // 4) Hard joint limits (unilateral angular impulses on X).
  if (!joint.limitsEnabled || kMotor < 1e-8f)
    return;

  const Vec3 wRelLimit = b->angularVelocity - a->angularVelocity;
  const float omegaLimit = dot(wRelLimit, axisX);

  if (theta < joint.lowerAngle) {
    const float bias = (JOINT_LIMIT_BAUMGARTE / dt) * (theta - joint.lowerAngle);
    float lambda = -(omegaLimit + bias) / kMotor;
    lambda = std::max(0.0f, lambda); // push angle upward only
    const Vec3 angImpulse = axisX * lambda;
    applyAngularImpulseIfDynamic(a, -angImpulse);
    applyAngularImpulseIfDynamic(b, angImpulse);
  } else if (theta > joint.upperAngle) {
    const float bias = (JOINT_LIMIT_BAUMGARTE / dt) * (theta - joint.upperAngle);
    float lambda = -(omegaLimit + bias) / kMotor;
    lambda = std::min(0.0f, lambda); // push angle downward only
    const Vec3 angImpulse = axisX * lambda;
    applyAngularImpulseIfDynamic(a, -angImpulse);
    applyAngularImpulseIfDynamic(b, angImpulse);
  }
}

inline void solveJoints(std::vector<RigidBody> &bodies,
                        std::vector<RevoluteJointX> &joints, float dt,
                        int iterations = JOINT_SOLVER_ITERATIONS) {
  for (int iter = 0; iter < iterations; ++iter)
    for (const auto &joint : joints)
      resolveRevoluteJointXOneIteration(joint, bodies, dt);
}
