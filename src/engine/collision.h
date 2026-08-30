#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "contact_resolution.h"
#include "convex_collision.h"

// Collision detection emits ContactPoint rows; contact_resolution.h prepares
// those rows and solver.h resolves them.

struct CollisionCandidatePair {
	ContactBody bodyA;
	ContactBody bodyB;
};

inline void setContactMaterial(
	ContactPoint& contact, const ContactMaterial& materialA, const ContactMaterial& materialB) {
	const ContactMaterial combined = combineContactMaterials(materialA, materialB);
	contact.muStatic = combined.staticFriction;
	contact.muDynamic = combined.dynamicFriction;
	contact.restitution = combined.restitution;
}

inline const BodyProperties& collisionBodyProperties(const ContactBody& body) {
	if (body.type == ContactBodyType::RigidBody) {
		return body.rigid->properties;
	}
	return body.articulation->links[body.linkId].properties;
}

inline Transform3 collisionBodyPose(const ContactBody& body) {
	// Collision geometry is centered in the body/link frame, so its pose is T_WB/T_WL.
	if (body.type == ContactBodyType::RigidBody) {
		return {body.rigid->position, body.rigid->orientation};
	}
	return body.articulation->links[body.linkId].poseWorld;
}

inline ContactPoint makeConvexContactPoint(const ContactBody& bodyA,
	const ContactBody& bodyB,
	const ContactMaterial& materialA,
	const ContactMaterial& materialB,
	float restDistance,
	const ContactCandidate& candidate) {
	ContactPoint contact;
	contact.bodyA = bodyA;
	contact.bodyB = bodyB;
	contact.maxNormalImpulse = defaultMaxContactImpulse(bodyA, bodyB);
	setContactMaterial(contact, materialA, materialB);
	contact.pointAWorld = candidate.pointAWorld;
	contact.pointBWorld = candidate.pointBWorld;
	contact.normalWorld = candidate.normalWorld;
	contact.separation = candidate.separation;
	contact.restDistance = restDistance;
	contact.penetration = std::max(restDistance - candidate.separation, 0.0f);
	return contact;
}

inline int generateBodyPairContacts(const ContactBody& bodyA,
	const ContactBody& bodyB,
	std::vector<ContactPoint>& contacts,
	std::vector<ContactCandidate>& candidates) {
	const BodyProperties& propertiesA = collisionBodyProperties(bodyA);
	const BodyProperties& propertiesB = collisionBodyProperties(bodyB);
	const Transform3 poseA = collisionBodyPose(bodyA);
	const Transform3 poseB = collisionBodyPose(bodyB);
	const ConvexShape& shapeA = propertiesA.collisionShape;
	const ConvexShape& shapeB = propertiesB.collisionShape;
	candidates.clear();
	const float contactDistance = shapeA.contactOffset + shapeB.contactOffset;
	const float restDistance = shapeA.restOffset + shapeB.restOffset;
	generateConvexContactCandidates(shapeA, poseA, shapeB, poseB, contactDistance, candidates);
	for (const ContactCandidate& candidate : candidates) {
		contacts.push_back(makeConvexContactPoint(
			bodyA, bodyB, shapeA.material, shapeB.material, restDistance, candidate));
	}
	return static_cast<int>(candidates.size());
}

inline int generateGroundContacts(const ContactBody& body,
	std::vector<ContactPoint>& contacts,
	const Vec3& groundNormal,
	float groundOffset,
	const ContactMaterial& groundMaterial,
	std::vector<ContactCandidate>& candidates) {
	const BodyProperties& properties = collisionBodyProperties(body);
	const Transform3 pose = collisionBodyPose(body);
	const ContactBody ground = makeStaticContactBody();
	const ConvexShape& shape = properties.collisionShape;
	candidates.clear();
	generateConvexPlaneContactCandidates(
		shape, pose, groundNormal, groundOffset, shape.contactOffset, candidates);
	for (const ContactCandidate& candidate : candidates) {
		contacts.push_back(makeConvexContactPoint(
			body, ground, shape.material, groundMaterial, shape.restOffset, candidate));
	}
	return static_cast<int>(candidates.size());
}

inline int generateArticulationSelfCollisionCandidatePairs(
	Articulation* articulation, std::vector<CollisionCandidatePair>& candidatePairs) {
	for (const std::array<int, 2>& linkPair : articulation->selfCollisionLinkPairs) {
		candidatePairs.push_back({makeArticulationLinkContactBody(articulation, linkPair[0]),
			makeArticulationLinkContactBody(articulation, linkPair[1])});
	}
	return static_cast<int>(articulation->selfCollisionLinkPairs.size());
}

inline int generateCandidatePairs(Articulation* articulation,
	RigidBody* rigidBody,
	std::vector<CollisionCandidatePair>& candidatePairs) {
	int numAdded = 0;
	const ContactBody rigidBodyContact = makeRigidContactBody(rigidBody);
	const ContactBody groundBody = makeStaticContactBody();

	for (int linkId = 0; linkId < articulation->linkCount(); ++linkId) {
		if (articulation->links[linkId].isVirtual) {
			continue;
		}
		candidatePairs.push_back(
			{makeArticulationLinkContactBody(articulation, linkId), rigidBodyContact});
		++numAdded;
	}

	candidatePairs.push_back({rigidBodyContact, groundBody});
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
	const Vec3& groundNormal,
	float groundOffset,
	const ContactMaterial& groundMaterial,
	std::vector<ContactCandidate>& candidates) {
	if (candidatePair.bodyB.type == ContactBodyType::Static) {
		return generateGroundContacts(
			candidatePair.bodyA, contacts, groundNormal, groundOffset, groundMaterial, candidates);
	}
	return generateBodyPairContacts(candidatePair.bodyA, candidatePair.bodyB, contacts, candidates);
}

inline int generateCandidatePairContacts(const std::vector<CollisionCandidatePair>& candidatePairs,
	std::vector<ContactPoint>& contacts,
	const Vec3& groundNormal,
	float groundOffset,
	const ContactMaterial& groundMaterial,
	std::vector<ContactCandidate>& candidates) {
	int numAdded = 0;
	for (const CollisionCandidatePair& candidatePair : candidatePairs) {
		numAdded += generateCandidatePairContacts(
			candidatePair, contacts, groundNormal, groundOffset, groundMaterial, candidates);
	}
	return numAdded;
}
