#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "contact_resolution.h"

// Collision detection emits ContactPoint rows; contact_resolution.h prepares
// those rows and solver.h resolves them.

struct OrientedBox {
	Vec3 centerWorld = Vec3::Zero();
	Mat3 boxToWorldR = Mat3::Identity();
	Vec3 halfExtents = Vec3::Zero();
	ContactBody body;
	ContactMaterial material;
};

struct CollisionCandidatePair {
	ContactBody bodyA;
	ContactBody bodyB;
};

struct ObbSatResult {
	bool intersects = false;
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	float penetration = 0.0f;
	bool referenceFaceOnA = true;
	int referenceAxis = 0;

	bool hasEdgeFeature = false;
	Vec3 edgeNormalWorld = Vec3(0.0f, 0.0f, 1.0f);
	float edgePenetration = 0.0f;
	int edgeAxisA = 0;
	int edgeAxisB = 0;
};

inline OrientedBox makeRigidBodyObb(RigidBody* body) {
	OrientedBox box;
	box.centerWorld = body->position;
	box.boxToWorldR = quatToMat3(body->orientation);
	box.halfExtents = body->properties.halfExtents;
	box.body = makeRigidContactBody(body);
	box.material = body->properties.material;
	return box;
}

inline OrientedBox makeArticulationLinkObb(Articulation* articulation, int linkId) {
	const Transform3& linkPose = articulation->links[linkId].poseWorld;
	const Link& link = articulation->links[linkId];

	OrientedBox box;
	box.centerWorld = linkPose.p;
	box.boxToWorldR = quatToMat3(linkPose.q);
	box.halfExtents = link.properties.halfExtents;
	box.body = makeArticulationLinkContactBody(articulation, linkId);
	box.material = link.properties.material;
	return box;
}

inline std::array<Vec3, 8> boxLocalCorners(const Vec3& halfExtents) {
	const Vec3& h = halfExtents;
	return {Vec3(h.x(), h.y(), h.z()),
		Vec3(-h.x(), h.y(), h.z()),
		Vec3(h.x(), -h.y(), h.z()),
		Vec3(-h.x(), -h.y(), h.z()),
		Vec3(h.x(), h.y(), -h.z()),
		Vec3(-h.x(), h.y(), -h.z()),
		Vec3(h.x(), -h.y(), -h.z()),
		Vec3(-h.x(), -h.y(), -h.z())};
}

inline std::array<Vec3, 8> boxWorldCorners(const OrientedBox& box) {
	std::array<Vec3, 8> corners = boxLocalCorners(box.halfExtents);
	for (Vec3& corner : corners) {
		corner = box.centerWorld + box.boxToWorldR * corner;
	}
	return corners;
}

inline void setContactMaterial(
	ContactPoint& contact, const ContactMaterial& materialA, const ContactMaterial& materialB) {
	const ContactMaterial combined = combineContactMaterials(materialA, materialB);
	contact.muStatic = combined.staticFriction;
	contact.muDynamic = combined.dynamicFriction;
	contact.restitution = combined.restitution;
}

inline ContactPoint makeGroundContact(const ContactBody& body,
	const Vec3& pointWorld,
	float penetration,
	const ContactMaterial& bodyMaterial,
	const ContactMaterial& groundMaterial) {
	// Ground is the fixed z = 0 plane; +Z is the separating normal.
	ContactPoint contact;
	contact.bodyA = body;
	contact.bodyB = makeStaticContactBody();
	contact.maxNormalImpulse = defaultMaxContactImpulse(contact.bodyA, contact.bodyB);
	setContactMaterial(contact, bodyMaterial, groundMaterial);
	contact.pointWorld = pointWorld;
	contact.normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	contact.pointBWorld = pointWorld + contact.normalWorld * penetration;
	contact.penetration = penetration;
	return contact;
}

inline int generateBoxGroundContacts(RigidBody* box,
	std::vector<ContactPoint>& contacts,
	const ContactMaterial& groundMaterial = {}) {
	int numAdded = 0;
	const std::array<Vec3, 8> corners = boxWorldCorners(makeRigidBodyObb(box));

	// Emit one row per penetrating corner. This is simple but gives the solver a
	// usable support patch for boxes resting on the plane.
	for (const Vec3& corner : corners) {
		const float depth = -corner.z();
		if (depth > 0.0f) {
			contacts.push_back(makeGroundContact(makeRigidContactBody(box),
				corner,
				depth,
				box->properties.material,
				groundMaterial));
			++numAdded;
		}
	}

	return numAdded;
}

inline int generateArticulationLinkGroundContacts(Articulation* articulation,
	int linkId,
	std::vector<ContactPoint>& contacts,
	const ContactMaterial& groundMaterial = {}) {
	int numAdded = 0;
	const std::array<Vec3, 8> corners =
		boxWorldCorners(makeArticulationLinkObb(articulation, linkId));

	for (const Vec3& corner : corners) {
		const float depth = -corner.z();
		if (depth > 0.0f) {
			contacts.push_back(
				makeGroundContact(makeArticulationLinkContactBody(articulation, linkId),
					corner,
					depth,
					articulation->links[linkId].properties.material,
					groundMaterial));
			++numAdded;
		}
	}

	return numAdded;
}

inline Vec3 obbAxis(const OrientedBox& box, int axis) {
	return box.boxToWorldR.col(axis);
}

inline float obbProjectedRadius(const OrientedBox& box, const Vec3& axisWorld) {
	return box.halfExtents.x() * std::abs(dot(axisWorld, obbAxis(box, 0)))
		+ box.halfExtents.y() * std::abs(dot(axisWorld, obbAxis(box, 1)))
		+ box.halfExtents.z() * std::abs(dot(axisWorld, obbAxis(box, 2)));
}

inline bool testObbSatAxis(const OrientedBox& a,
	const OrientedBox& b,
	const Vec3& axisCandidate,
	bool isFaceAxis,
	bool faceOnA,
	int axisA,
	int axisB,
	ObbSatResult& best) {
	const float axisLen2 = axisCandidate.squaredNorm();
	if (axisLen2 < MIN_SAT_AXIS_SQUARED_NORM) {
		return true;
	}

	Vec3 axis = axisCandidate / std::sqrt(axisLen2);
	const Vec3 centerDelta = a.centerWorld - b.centerWorld;
	const float centerDistance = std::abs(dot(centerDelta, axis));
	const float radiusSum = obbProjectedRadius(a, axis) + obbProjectedRadius(b, axis);
	const float overlap = radiusSum - centerDistance;
	if (overlap < 0.0f) {
		return false;
	}

	if (dot(axis, centerDelta) < 0.0f) {
		axis = -axis;
	}

	if (isFaceAxis && (!best.intersects || overlap < best.penetration)) {
		best.intersects = true;
		best.normalWorld = axis;
		best.penetration = overlap;
		best.referenceFaceOnA = faceOnA;
		best.referenceAxis = faceOnA ? axisA : axisB;
	}

	if (!isFaceAxis && (!best.hasEdgeFeature || overlap < best.edgePenetration)) {
		best.hasEdgeFeature = true;
		best.edgeNormalWorld = axis;
		best.edgePenetration = overlap;
		best.edgeAxisA = axisA;
		best.edgeAxisB = axisB;
	}

	return true;
}

inline ObbSatResult computeObbSat(const OrientedBox& a, const OrientedBox& b) {
	ObbSatResult best;

	// SAT checks face normals from both boxes and all edge-cross-edge axes.
	for (int axis = 0; axis < 3; ++axis) {
		if (!testObbSatAxis(a, b, obbAxis(a, axis), true, true, axis, -1, best))
			return {};
		if (!testObbSatAxis(a, b, obbAxis(b, axis), true, false, -1, axis, best))
			return {};
	}

	for (int axisA = 0; axisA < 3; ++axisA) {
		for (int axisB = 0; axisB < 3; ++axisB) {
			if (!testObbSatAxis(a,
					b,
					cross(obbAxis(a, axisA), obbAxis(b, axisB)),
					false,
					false,
					axisA,
					axisB,
					best))
				return {};
		}
	}

	return best;
}

inline ContactPoint makeObbContactPoint(const OrientedBox& a,
	const OrientedBox& b,
	const Vec3& pointAWorld,
	const Vec3& pointBWorld,
	const Vec3& normalWorld) {
	ContactPoint contact;
	contact.bodyA = a.body;
	contact.bodyB = b.body;
	contact.maxNormalImpulse = defaultMaxContactImpulse(contact.bodyA, contact.bodyB);
	setContactMaterial(contact, a.material, b.material);
	contact.pointWorld = pointAWorld;
	contact.pointBWorld = pointBWorld;
	contact.normalWorld = normalizedOrZero(normalWorld);
	contact.penetration = std::max(-dot(pointAWorld - pointBWorld, contact.normalWorld), 0.0f);
	return contact;
}

inline std::array<Vec3, 4> boxFaceVertices(
	const OrientedBox& box, int faceAxis, const Vec3& outwardWorld) {
	const int tangentAxis0 = (faceAxis + 1) % 3;
	const int tangentAxis1 = (faceAxis + 2) % 3;
	const Vec3 faceNormal = obbAxis(box, faceAxis);
	const float faceSign = dot(faceNormal, outwardWorld) >= 0.0f ? 1.0f : -1.0f;
	const Vec3 faceCenter = box.centerWorld + faceNormal * (faceSign * box.halfExtents(faceAxis));
	const Vec3 tangent0 = obbAxis(box, tangentAxis0) * box.halfExtents(tangentAxis0);
	const Vec3 tangent1 = obbAxis(box, tangentAxis1) * box.halfExtents(tangentAxis1);

	return {faceCenter - tangent0 - tangent1,
		faceCenter + tangent0 - tangent1,
		faceCenter + tangent0 + tangent1,
		faceCenter - tangent0 + tangent1};
}

inline std::vector<Vec3> clipPolygonAgainstPlane(
	const std::vector<Vec3>& polygon, const Vec3& planeNormal, float planeOffset) {
	std::vector<Vec3> clipped;
	if (polygon.empty()) {
		return clipped;
	}

	clipped.reserve(polygon.size() + 1);
	Vec3 previous = polygon.back();
	float previousDistance = dot(planeNormal, previous) - planeOffset;
	bool previousInside = previousDistance <= POINT_INSIDE_OBB_TOLERANCE;

	for (const Vec3& current : polygon) {
		const float currentDistance = dot(planeNormal, current) - planeOffset;
		const bool currentInside = currentDistance <= POINT_INSIDE_OBB_TOLERANCE;

		if (currentInside != previousInside) {
			const float denominator = previousDistance - currentDistance;
			const float t = previousDistance / denominator;
			clipped.push_back(previous + t * (current - previous));
		}
		if (currentInside) {
			clipped.push_back(current);
		}

		previous = current;
		previousDistance = currentDistance;
		previousInside = currentInside;
	}

	return clipped;
}

inline int generateObbFaceContacts(const OrientedBox& a,
	const OrientedBox& b,
	const ObbSatResult& sat,
	std::vector<ContactPoint>& contacts) {
	const OrientedBox& reference = sat.referenceFaceOnA ? a : b;
	const OrientedBox& incident = sat.referenceFaceOnA ? b : a;
	const Vec3 referenceOutward = sat.referenceFaceOnA ? -sat.normalWorld : sat.normalWorld;
	const Vec3 referenceCenter =
		reference.centerWorld + referenceOutward * reference.halfExtents(sat.referenceAxis);

	const int referenceTangentAxis0 = (sat.referenceAxis + 1) % 3;
	const int referenceTangentAxis1 = (sat.referenceAxis + 2) % 3;
	const Vec3 referenceTangent0 = obbAxis(reference, referenceTangentAxis0);
	const Vec3 referenceTangent1 = obbAxis(reference, referenceTangentAxis1);

	const Vec3 incidentOutward = -referenceOutward;
	int incidentAxis = 0;
	float bestAlignment = std::abs(dot(incidentOutward, obbAxis(incident, 0)));
	for (int axis = 1; axis < 3; ++axis) {
		const float alignment = std::abs(dot(incidentOutward, obbAxis(incident, axis)));
		if (alignment > bestAlignment) {
			bestAlignment = alignment;
			incidentAxis = axis;
		}
	}

	const std::array<Vec3, 4> incidentVertices =
		boxFaceVertices(incident, incidentAxis, incidentOutward);
	std::vector<Vec3> polygon(incidentVertices.begin(), incidentVertices.end());
	polygon = clipPolygonAgainstPlane(polygon,
		referenceTangent0,
		dot(referenceTangent0, referenceCenter) + reference.halfExtents(referenceTangentAxis0));
	polygon = clipPolygonAgainstPlane(polygon,
		-referenceTangent0,
		dot(-referenceTangent0, referenceCenter) + reference.halfExtents(referenceTangentAxis0));
	polygon = clipPolygonAgainstPlane(polygon,
		referenceTangent1,
		dot(referenceTangent1, referenceCenter) + reference.halfExtents(referenceTangentAxis1));
	polygon = clipPolygonAgainstPlane(polygon,
		-referenceTangent1,
		dot(-referenceTangent1, referenceCenter) + reference.halfExtents(referenceTangentAxis1));

	int numAdded = 0;
	for (const Vec3& incidentPoint : polygon) {
		const float separation = dot(incidentPoint - referenceCenter, referenceOutward);
		if (separation > POINT_INSIDE_OBB_TOLERANCE) {
			continue;
		}

		const Vec3 referencePoint = incidentPoint - referenceOutward * separation;
		const Vec3 pointA = sat.referenceFaceOnA ? referencePoint : incidentPoint;
		const Vec3 pointB = sat.referenceFaceOnA ? incidentPoint : referencePoint;
		contacts.push_back(makeObbContactPoint(a, b, pointA, pointB, sat.normalWorld));
		++numAdded;
	}

	return numAdded;
}

struct BoxEdgeSegment {
	Vec3 point0 = Vec3::Zero();
	Vec3 point1 = Vec3::Zero();
};

inline BoxEdgeSegment supportEdge(
	const OrientedBox& box, int edgeAxis, const Vec3& supportDirectionWorld) {
	Vec3 local = Vec3::Zero();
	for (int axis = 0; axis < 3; ++axis) {
		if (axis != edgeAxis) {
			local(axis) = dot(supportDirectionWorld, obbAxis(box, axis)) >= 0.0f
				? box.halfExtents(axis)
				: -box.halfExtents(axis);
		}
	}

	local(edgeAxis) = -box.halfExtents(edgeAxis);
	const Vec3 point0 = box.centerWorld + box.boxToWorldR * local;
	local(edgeAxis) = box.halfExtents(edgeAxis);
	const Vec3 point1 = box.centerWorld + box.boxToWorldR * local;
	return {point0, point1};
}

inline void closestPointsBetweenSegments(
	const BoxEdgeSegment& edgeA, const BoxEdgeSegment& edgeB, Vec3& pointA, Vec3& pointB) {
	const Vec3 directionA = edgeA.point1 - edgeA.point0;
	const Vec3 directionB = edgeB.point1 - edgeB.point0;
	const Vec3 startDelta = edgeA.point0 - edgeB.point0;
	const float lengthA2 = dot(directionA, directionA);
	const float lengthB2 = dot(directionB, directionB);
	const float directionBStart = dot(directionB, startDelta);
	float parameterA = 0.0f;
	float parameterB = 0.0f;

	if (lengthA2 <= MIN_SAT_AXIS_SQUARED_NORM && lengthB2 <= MIN_SAT_AXIS_SQUARED_NORM) {
		pointA = edgeA.point0;
		pointB = edgeB.point0;
		return;
	}

	if (lengthA2 <= MIN_SAT_AXIS_SQUARED_NORM) {
		parameterB = std::clamp(directionBStart / lengthB2, 0.0f, 1.0f);
	} else {
		const float directionAStart = dot(directionA, startDelta);
		if (lengthB2 <= MIN_SAT_AXIS_SQUARED_NORM) {
			parameterA = std::clamp(-directionAStart / lengthA2, 0.0f, 1.0f);
		} else {
			const float directionsDot = dot(directionA, directionB);
			const float denominator = lengthA2 * lengthB2 - directionsDot * directionsDot;
			if (denominator > MIN_SAT_AXIS_SQUARED_NORM) {
				parameterA = std::clamp(
					(directionsDot * directionBStart - directionAStart * lengthB2) / denominator,
					0.0f,
					1.0f);
			}

			parameterB = (directionsDot * parameterA + directionBStart) / lengthB2;
			if (parameterB < 0.0f) {
				parameterB = 0.0f;
				parameterA = std::clamp(-directionAStart / lengthA2, 0.0f, 1.0f);
			} else if (parameterB > 1.0f) {
				parameterB = 1.0f;
				parameterA = std::clamp((directionsDot - directionAStart) / lengthA2, 0.0f, 1.0f);
			}
		}
	}

	pointA = edgeA.point0 + directionA * parameterA;
	pointB = edgeB.point0 + directionB * parameterB;
}

inline int generateObbEdgeContact(const OrientedBox& a,
	const OrientedBox& b,
	const ObbSatResult& sat,
	std::vector<ContactPoint>& contacts) {
	if (!sat.hasEdgeFeature) {
		return 0;
	}

	const BoxEdgeSegment edgeA = supportEdge(a, sat.edgeAxisA, -sat.edgeNormalWorld);
	const BoxEdgeSegment edgeB = supportEdge(b, sat.edgeAxisB, sat.edgeNormalWorld);
	Vec3 pointA;
	Vec3 pointB;
	closestPointsBetweenSegments(edgeA, edgeB, pointA, pointB);
	contacts.push_back(makeObbContactPoint(a, b, pointA, pointB, sat.edgeNormalWorld));
	return 1;
}

inline int generateObbContacts(
	const OrientedBox& a, const OrientedBox& b, std::vector<ContactPoint>& contacts) {
	const ObbSatResult sat = computeObbSat(a, b);
	if (!sat.intersects) {
		return 0;
	}

	const int faceContacts = generateObbFaceContacts(a, b, sat, contacts);
	if (faceContacts > 0) {
		return faceContacts;
	}

	return generateObbEdgeContact(a, b, sat, contacts);
}

inline int generateArticulationLinkBoxContacts(
	Articulation* articulation, int linkId, RigidBody* box, std::vector<ContactPoint>& contacts) {
	return generateObbContacts(
		makeArticulationLinkObb(articulation, linkId), makeRigidBodyObb(box), contacts);
}

inline int generateArticulationSelfCollisionCandidatePairs(
	Articulation* articulation, std::vector<CollisionCandidatePair>& candidatePairs) {
	for (const std::array<int, 2>& linkPair : articulation->selfCollisionLinkPairs) {
		candidatePairs.push_back({makeArticulationLinkContactBody(articulation, linkPair[0]),
			makeArticulationLinkContactBody(articulation, linkPair[1])});
	}
	return static_cast<int>(articulation->selfCollisionLinkPairs.size());
}

inline int generateArticulationBoxGroundCandidatePairs(Articulation* articulation,
	RigidBody* box,
	std::vector<CollisionCandidatePair>& candidatePairs) {
	int numAdded = 0;
	const ContactBody boxBody = makeRigidContactBody(box);
	const ContactBody groundBody = makeStaticContactBody();

	for (int linkId = 0; linkId < articulation->linkCount(); ++linkId) {
		if (articulation->links[linkId].isVirtual) {
			continue;
		}
		candidatePairs.push_back({makeArticulationLinkContactBody(articulation, linkId), boxBody});
		++numAdded;
	}

	candidatePairs.push_back({boxBody, groundBody});
	++numAdded;

	for (int linkId = 0; linkId < articulation->linkCount(); ++linkId) {
		if (articulation->links[linkId].isVirtual) {
			continue;
		}
		candidatePairs.push_back(
			{makeArticulationLinkContactBody(articulation, linkId), groundBody});
		++numAdded;
	}

	numAdded += generateArticulationSelfCollisionCandidatePairs(articulation, candidatePairs);

	return numAdded;
}

inline int generateCandidatePairContacts(const CollisionCandidatePair& candidatePair,
	std::vector<ContactPoint>& contacts,
	const ContactMaterial& groundMaterial = {}) {
	const ContactBody& bodyA = candidatePair.bodyA;
	const ContactBody& bodyB = candidatePair.bodyB;
	if (bodyA.type == ContactBodyType::ArticulationLink
		&& bodyB.type == ContactBodyType::ArticulationLink
		&& bodyA.articulation == bodyB.articulation) {
		return generateObbContacts(makeArticulationLinkObb(bodyA.articulation, bodyA.linkId),
			makeArticulationLinkObb(bodyB.articulation, bodyB.linkId),
			contacts);
	}

	if (bodyA.type == ContactBodyType::ArticulationLink
		&& bodyB.type == ContactBodyType::RigidBody) {
		return generateArticulationLinkBoxContacts(
			bodyA.articulation, bodyA.linkId, bodyB.rigid, contacts);
	}

	if (bodyA.type == ContactBodyType::RigidBody && bodyB.type == ContactBodyType::Static) {
		return generateBoxGroundContacts(bodyA.rigid, contacts, groundMaterial);
	}

	if (bodyA.type == ContactBodyType::ArticulationLink && bodyB.type == ContactBodyType::Static) {
		return generateArticulationLinkGroundContacts(
			bodyA.articulation, bodyA.linkId, contacts, groundMaterial);
	}

	return 0;
}

inline int generateCandidatePairContacts(const std::vector<CollisionCandidatePair>& candidatePairs,
	std::vector<ContactPoint>& contacts,
	const ContactMaterial& groundMaterial = {}) {
	int numAdded = 0;
	for (const CollisionCandidatePair& candidatePair : candidatePairs) {
		numAdded += generateCandidatePairContacts(candidatePair, contacts, groundMaterial);
	}
	return numAdded;
}
