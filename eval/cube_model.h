#pragma once

#include "rigidbody.h"

// Canonical cube used by the hand-cube scenes. Units: mass kg, dimensions m.
static constexpr float CUBE_MASS = 0.05f;
static constexpr float CUBE_SIDE_LENGTH = 0.025f;
static constexpr float CUBE_HALF_EXTENT = 0.5f * CUBE_SIDE_LENGTH;
static constexpr float CUBE_NOMINAL_POSITION_X = 0.0f;
static constexpr float CUBE_NOMINAL_POSITION_Y = 0.0f;
static constexpr float CUBE_NOMINAL_POSITION_Z = CUBE_HALF_EXTENT;

// Create the canonical cube at its ground-aligned spawn pose.
inline RigidBody makeCubeModel() {
	RigidBody cube;
	cube.properties = makeBoxBodyProperties(CUBE_MASS, Vec3::Constant(CUBE_HALF_EXTENT));
	Transform3 pose = identityTransform3();
	pose.p = Vec3(CUBE_NOMINAL_POSITION_X, CUBE_NOMINAL_POSITION_Y, CUBE_NOMINAL_POSITION_Z);
	setRigidBodyState(cube, pose, Vec3::Zero(), Vec3::Zero());
	return cube;
}
