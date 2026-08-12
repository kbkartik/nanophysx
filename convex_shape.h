#pragma once

#include "spatial_math.h"

// A convex core is the exact shape before spherical rounding is applied.
// Segment plus margin is a capsule. Cylinder plus margin is a rounded cylinder.
enum class ConvexCoreType {
	Segment,
	Box,
	Cylinder,
};

struct ConvexShape {
	ConvexCoreType coreType = ConvexCoreType::Box;
	Transform3 localPose;
	Vec3 halfExtents = Vec3::Zero();
	float halfLength = 0.0f;
	float radius = 0.0f;
	float margin = 0.0f;
};

inline ConvexShape makeBoxCollisionShape(
	const Vec3& halfExtents, const Transform3& localPose = {}) {
	ConvexShape shape;
	shape.coreType = ConvexCoreType::Box;
	shape.localPose = localPose;
	shape.halfExtents = halfExtents;
	return shape;
}

inline ConvexShape makeCapsuleCollisionShape(
	float halfLength, float radius, const Transform3& localPose = {}) {
	ConvexShape shape;
	shape.coreType = ConvexCoreType::Segment;
	shape.localPose = localPose;
	shape.halfLength = halfLength;
	shape.margin = radius;
	return shape;
}

inline ConvexShape makeCylinderCollisionShape(
	float halfLength, float radius, const Transform3& localPose = {}) {
	ConvexShape shape;
	shape.coreType = ConvexCoreType::Cylinder;
	shape.localPose = localPose;
	shape.halfLength = halfLength;
	shape.radius = radius;
	return shape;
}

inline ConvexShape makeRoundedCylinderCollisionShape(
	float halfLength, float radius, float roundingRadius, const Transform3& localPose = {}) {
	ConvexShape shape = makeCylinderCollisionShape(halfLength, radius, localPose);
	shape.margin = roundingRadius;
	return shape;
}

inline Transform3 composeTransforms(const Transform3& parent, const Transform3& local) {
	Transform3 world;
	world.p = transformPoint(parent, local.p);
	world.q = (parent.q * local.q).normalized();
	return world;
}
