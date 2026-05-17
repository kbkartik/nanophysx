// =============================================================================
// mixed_contact_setup.h - shared setup helpers for mixed contact demos/tests
// =============================================================================
#pragma once

#include "mixed_contact_world.h"

inline Mat3 contactDemoBoxInertia(float mass, const Vec3& h) {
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

inline ABAWorld makeThreeLinkContactArm() {
	ABAWorld arm;
	arm.gravity = Vec3(0.0f, 0.0f, -9.81f);
	arm.basePoseWorld.p = Vec3(0.0f, 0.0f, 2.5f);

	// A compact hanging arm with box-shaped links, useful because every link can
	// participate in the same OBB contact path as rigid boxes.
	ReducedLink l1, l2, l3;
	l1.mass = 1.2f;
	l2.mass = 1.0f;
	l3.mass = 0.8f;
	l1.halfExtents = Vec3(0.08f, 0.08f, 0.45f);
	l2.halfExtents = Vec3(0.07f, 0.07f, 0.40f);
	l3.halfExtents = Vec3(0.06f, 0.06f, 0.32f);
	l1.inertiaBody = contactDemoBoxInertia(l1.mass, l1.halfExtents);
	l2.inertiaBody = contactDemoBoxInertia(l2.mass, l2.halfExtents);
	l3.inertiaBody = contactDemoBoxInertia(l3.mass, l3.halfExtents);

	l1.parent = -1;
	l2.parent = 0;
	l3.parent = 1;
	l1.configureRevolute(Vec3(1.0f, 0.0f, 0.0f), Vec3::Zero(),
						 Vec3(0.0f, 0.0f, -0.45f));
	l2.configureRevolute(Vec3(1.0f, 0.0f, 0.0f), Vec3(0.0f, 0.0f, -0.45f),
						 Vec3(0.0f, 0.0f, -0.40f));
	l3.configureRevolute(Vec3(1.0f, 0.0f, 0.0f), Vec3(0.0f, 0.0f, -0.40f),
						 Vec3(0.0f, 0.0f, -0.32f));

	arm.addLink(l1);
	arm.addLink(l2);
	arm.addLink(l3);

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

	arm.addRevoluteJoint(j1);
	arm.addRevoluteJoint(j2);
	arm.addRevoluteJoint(j3);
	// Start near the lower limit so the controller immediately drives visible
	// motion toward the rigid box and ground.
	arm.joints[0].q = arm.joints[0].limitLower;
	arm.joints[0].targetQ = 0.0f;
	arm.forwardKinematics();
	arm.computeLinkVelocities();
	return arm;
}

inline RigidBody makeGroundedContactBox(float mass = 2.0f,
										float halfExtent = 0.35f) {
	RigidBody box = makeCube(mass, halfExtent);
	// Put the box exactly on the ground, slightly offset from the arm base.
	box.position = Vec3(0.0f, -0.5f, halfExtent);
	box.computeAuxiliaries();
	return box;
}

inline MixedContactWorld makeMixedContactDemoWorld() {
	MixedContactWorld world;
	world.gravity = Vec3(0.0f, 0.0f, -9.81f);
	world.articulation = makeThreeLinkContactArm();
	world.addBox(makeGroundedContactBox());
	return world;
}
