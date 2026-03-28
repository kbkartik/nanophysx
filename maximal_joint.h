// =============================================================================
// maximal_joint.h — Revolute joint helpers for maximal articulation
// =============================================================================
#pragma once
#include "maximal_articulation.h"
#include <vector>

// Single-axis revolute joint:
// - pivot points on parent/child must coincide
// - relative rotation allowed only around local X axis
struct RevoluteJointX {
  int parent = -1;
  int child = -1;

  // Anchor points in local body coordinates.
  Vec3 parentAnchorLocal = Vec3::Zero();
  Vec3 childAnchorLocal = Vec3::Zero();

  // Joint frame axes in local coordinates (kept explicit for readability).
  Vec3 parentAxisXLocal = Vec3(1.0f, 0.0f, 0.0f);
  Vec3 parentAxisYLocal = Vec3(0.0f, 1.0f, 0.0f);
  Vec3 parentAxisZLocal = Vec3(0.0f, 0.0f, 1.0f);
  Vec3 childAxisXLocal = Vec3(1.0f, 0.0f, 0.0f);
  Vec3 childAxisYLocal = Vec3(0.0f, 1.0f, 0.0f);

  // Motor settings (position target).
  bool motorEnabled = true;
  float motorTargetAngle = 0.0f;  // radians
  float motorKp = 18.0f;          // target velocity gain from angle error
  float motorKd = 3.5f;           // velocity damping
  float maxMotorImpulse = 0.25f;  // impulse per solver iteration

  // Hard limits.
  bool limitsEnabled = true;
  float lowerAngle = -1.0f;  // radians
  float upperAngle = 1.0f;   // radians
};

inline Vec3 worldAnchor(const RigidBody &b, const Vec3 &anchorLocal) {
  return b.position + rotate(b.orientation, anchorLocal);
}

inline Vec3 worldAxis(const RigidBody &b, const Vec3 &axisLocal) {
  return normalizedOrZero(rotate(b.orientation, axisLocal));
}

inline float revoluteAngleX(const RevoluteJointX &j, const std::vector<RigidBody> &bodies) {
  const RigidBody &a = bodies[j.parent];
  const RigidBody &b = bodies[j.child];

  const Vec3 axisX = worldAxis(a, j.parentAxisXLocal);
  const Vec3 yA = worldAxis(a, j.parentAxisYLocal);
  const Vec3 yB = worldAxis(b, j.childAxisYLocal);

  const float sinTheta = dot(cross(yA, yB), axisX);
  const float cosTheta = dot(yA, yB);
  return std::atan2(sinTheta, cosTheta);
}
