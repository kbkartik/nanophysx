// =============================================================================
// collision.h - NanoPhysics collision detection
// =============================================================================
// Collision detection emits ContactPoint rows. The per-contact math lives in
// contact_resolution.h; solver.h runs the PGS contact solve.
// =============================================================================
#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "contact_resolution.h"

struct OrientedBox {
	Vec3 centerWorld = Vec3::Zero();
	Mat3 boxToWorldR = Mat3::Identity();
	Vec3 halfExtents = Vec3::Zero();
	ContactBody body;
};

struct ObbSatResult {
	bool intersects = false;
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	float penetration = 0.0f;
};

inline OrientedBox makeRigidBodyObb(RigidBody* body) {
	OrientedBox box;
	box.centerWorld = body->position;
	box.boxToWorldR = quatToMat3(body->orientation);
	box.halfExtents = body->halfExtents;
	box.body = makeRigidContactBody(body);
	return box;
}

inline OrientedBox makeArticulationLinkObb(ABAWorld* articulation, int linkId) {
	const Transform3& linkPose = articulation->linkPoseWorld[linkId];
	const ReducedLink& link = articulation->links[linkId];

	OrientedBox box;
	box.centerWorld = linkPose.p;
	box.boxToWorldR = quatToMat3(linkPose.q);
	box.halfExtents = link.halfExtents;
	box.body = makeArticulationLinkContactBody(articulation, linkId);
	return box;
}

inline std::array<Vec3, 8> boxLocalCorners(const Vec3& halfExtents) {
	const Vec3& h = halfExtents;
	return {Vec3(h.x(), h.y(), h.z()), Vec3(-h.x(), h.y(), h.z()),
			Vec3(h.x(), -h.y(), h.z()), Vec3(-h.x(), -h.y(), h.z()),
			Vec3(h.x(), h.y(), -h.z()), Vec3(-h.x(), h.y(), -h.z()),
			Vec3(h.x(), -h.y(), -h.z()), Vec3(-h.x(), -h.y(), -h.z())};
}

inline std::array<Vec3, 8> boxWorldCorners(const OrientedBox& box) {
	std::array<Vec3, 8> corners = boxLocalCorners(box.halfExtents);
	for (Vec3& corner : corners) {
		corner = box.centerWorld + box.boxToWorldR * corner;
	}
	return corners;
}

inline std::array<Vec3, 8> rigidBodyBoxWorldCorners(RigidBody* body) {
	return boxWorldCorners(makeRigidBodyObb(body));
}

inline std::array<Vec3, 8>
articulationLinkBoxWorldCorners(ABAWorld* articulation, int linkId) {
	return boxWorldCorners(makeArticulationLinkObb(articulation, linkId));
}

inline ContactPoint makeGroundContact(const ContactBody& body,
									  const Vec3& pointWorld,
									  float penetration) {
	// Ground is the fixed z = 0 plane; +Z is the separating normal.
	ContactPoint contact;
	contact.bodyA = body;
	contact.bodyB = makeStaticContactBody();
	contact.pointWorld = pointWorld;
	contact.normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	contact.contactToWorldR = buildContactToWorldR(contact.normalWorld);
	contact.penetration = penetration;
	return contact;
}

inline int generateBoxGroundContacts(RigidBody* box,
									 std::vector<ContactPoint>& contacts) {
	int numAdded = 0;
	const std::array<Vec3, 8> corners = rigidBodyBoxWorldCorners(box);

	// Emit one row per penetrating corner. This is simple but gives the solver a
	// usable support patch for boxes resting on the plane.
	for (const Vec3& corner : corners) {
		const float depth = -corner.z();
		if (depth > 0.0f) {
			contacts.push_back(
				makeGroundContact(makeRigidContactBody(box), corner, depth));
			++numAdded;
		}
	}

	return numAdded;
}

inline int generateArticulationLinkGroundContacts(ABAWorld* articulation,
												  int linkId,
												  std::vector<ContactPoint>& contacts) {
	int numAdded = 0;
	const std::array<Vec3, 8> corners =
		articulationLinkBoxWorldCorners(articulation, linkId);

	for (const Vec3& corner : corners) {
		const float depth = -corner.z();
		if (depth > 0.0f) {
			contacts.push_back(makeGroundContact(
				makeArticulationLinkContactBody(articulation, linkId), corner,
				depth));
			++numAdded;
		}
	}

	return numAdded;
}

inline int generateAbaGroundContacts(ABAWorld* articulation,
									 std::vector<ContactPoint>& contacts) {
	int numAdded = 0;
	for (int linkId = 0; linkId < articulation->linkCount(); ++linkId) {
		numAdded +=
			generateArticulationLinkGroundContacts(articulation, linkId, contacts);
	}
	return numAdded;
}

inline Vec3 obbAxis(const OrientedBox& box, int axis) {
	return box.boxToWorldR.col(axis);
}

inline float obbProjectedRadius(const OrientedBox& box, const Vec3& axisWorld) {
	return box.halfExtents.x() * std::abs(dot(axisWorld, obbAxis(box, 0))) +
		   box.halfExtents.y() * std::abs(dot(axisWorld, obbAxis(box, 1))) +
		   box.halfExtents.z() * std::abs(dot(axisWorld, obbAxis(box, 2)));
}

inline bool pointInsideObb(const Vec3& pointWorld,
						   const OrientedBox& box,
						   float tolerance = 1.0e-4f) {
	const Vec3 pointLocal =
		box.boxToWorldR.transpose() * (pointWorld - box.centerWorld);
	return std::abs(pointLocal.x()) <= box.halfExtents.x() + tolerance &&
		   std::abs(pointLocal.y()) <= box.halfExtents.y() + tolerance &&
		   std::abs(pointLocal.z()) <= box.halfExtents.z() + tolerance;
}

inline Vec3 supportPoint(const OrientedBox& box, const Vec3& directionWorld) {
	Vec3 local = Vec3::Zero();
	for (int axis = 0; axis < 3; ++axis) {
		local(axis) = (dot(directionWorld, obbAxis(box, axis)) >= 0.0f)
						  ? box.halfExtents(axis)
						  : -box.halfExtents(axis);
	}
	return box.centerWorld + box.boxToWorldR * local;
}

inline bool testObbSatAxis(const OrientedBox& a,
						   const OrientedBox& b,
						   const Vec3& axisCandidate,
						   ObbSatResult& best) {
	const float axisLen2 = axisCandidate.squaredNorm();
	if (axisLen2 < 1.0e-12f) {
		return true;
	}

	Vec3 axis = axisCandidate / std::sqrt(axisLen2);
	const Vec3 centerDelta = a.centerWorld - b.centerWorld;
	const float centerDistance = std::abs(dot(centerDelta, axis));
	const float radiusSum =
		obbProjectedRadius(a, axis) + obbProjectedRadius(b, axis);
	const float overlap = radiusSum - centerDistance;
	if (overlap < 0.0f) {
		return false;
	}

	if (!best.intersects || overlap < best.penetration) {
		// Keep the minimum-overlap axis as the contact normal candidate.
		if (dot(axis, centerDelta) < 0.0f) {
			axis = -axis;
		}
		best.intersects = true;
		best.normalWorld = axis;
		best.penetration = overlap;
	}

	return true;
}

inline ObbSatResult computeObbSat(const OrientedBox& a, const OrientedBox& b) {
	ObbSatResult best;

	// Full OBB SAT: 3 face axes from each box plus 9 edge-cross-edge axes.
	for (int axis = 0; axis < 3; ++axis) {
		if (!testObbSatAxis(a, b, obbAxis(a, axis), best))
			return {};
		if (!testObbSatAxis(a, b, obbAxis(b, axis), best))
			return {};
	}

	for (int axisA = 0; axisA < 3; ++axisA) {
		for (int axisB = 0; axisB < 3; ++axisB) {
			if (!testObbSatAxis(a, b, cross(obbAxis(a, axisA), obbAxis(b, axisB)),
								best))
				return {};
		}
	}

	return best;
}

inline ContactPoint makeObbContactPoint(const OrientedBox& a,
										const OrientedBox& b,
										const Vec3& pointWorld,
										const ObbSatResult& sat) {
	ContactPoint contact;
	contact.bodyA = a.body;
	contact.bodyB = b.body;
	contact.pointWorld = pointWorld;
	contact.normalWorld = sat.normalWorld;
	contact.contactToWorldR = buildContactToWorldR(contact.normalWorld);
	contact.penetration = sat.penetration;
	return contact;
}

inline int generateObbContacts(const OrientedBox& a,
							   const OrientedBox& b,
							   std::vector<ContactPoint>& contacts) {
	const ObbSatResult sat = computeObbSat(a, b);
	if (!sat.intersects) {
		return 0;
	}

	int numAdded = 0;
	const std::array<Vec3, 8> cornersA = boxWorldCorners(a);
	const std::array<Vec3, 8> cornersB = boxWorldCorners(b);

	// Use contained corners as a small manifold; fall back to a support midpoint
	// for edge/edge style intersections where no corner lies inside.
	for (const Vec3& corner : cornersA) {
		if (pointInsideObb(corner, b)) {
			contacts.push_back(makeObbContactPoint(a, b, corner, sat));
			++numAdded;
		}
	}

	for (const Vec3& corner : cornersB) {
		if (pointInsideObb(corner, a)) {
			contacts.push_back(makeObbContactPoint(a, b, corner, sat));
			++numAdded;
		}
	}

	if (numAdded == 0) {
		const Vec3 pointA = supportPoint(a, -sat.normalWorld);
		const Vec3 pointB = supportPoint(b, sat.normalWorld);
		contacts.push_back(
			makeObbContactPoint(a, b, 0.5f * (pointA + pointB), sat));
		++numAdded;
	}

	return numAdded;
}

inline int generateArticulationLinkBoxContacts(ABAWorld* articulation,
											   int linkId,
											   RigidBody* box,
											   std::vector<ContactPoint>& contacts) {
	return generateObbContacts(makeArticulationLinkObb(articulation, linkId),
							   makeRigidBodyObb(box), contacts);
}

inline int generateAbaBoxContacts(ABAWorld* articulation,
								  RigidBody* box,
								  std::vector<ContactPoint>& contacts) {
	int numAdded = 0;
	for (int linkId = 0; linkId < articulation->linkCount(); ++linkId) {
		numAdded +=
			generateArticulationLinkBoxContacts(articulation, linkId, box, contacts);
	}
	return numAdded;
}
