#pragma once

#include "spatial_math.h"

// A convex core is the exact shape before spherical rounding is applied.
// Segment plus margin is a capsule.
enum class ConvexCoreType {
	Segment,
	Box,
};

struct ConvexShape {
	ConvexCoreType coreType = ConvexCoreType::Box;
	Vec3 halfExtents = Vec3::Zero();
	float halfLength = 0.0f;
	float margin = 0.0f;
	float contactOffset = SHAPE_CONTACT_OFFSET;
	float restOffset = SHAPE_REST_OFFSET;
	ContactMaterial material;
};

inline ConvexShape makeBoxCollisionShape(const Vec3& halfExtents) {
	ConvexShape shape;
	shape.coreType = ConvexCoreType::Box;
	shape.halfExtents = halfExtents;
	return shape;
}

inline ConvexShape makeCapsuleCollisionShape(float halfLength, float radius) {
	ConvexShape shape;
	shape.coreType = ConvexCoreType::Segment;
	shape.halfLength = halfLength;
	shape.margin = radius;
	return shape;
}
