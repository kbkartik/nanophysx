#pragma once

#include <algorithm>
#include <vector>

#include "collision.h"
#include "convex_collision.h"

inline const BodyProperties* collisionBodyProperties(const ContactBody& body) {
	if (body.type == ContactBodyType::RigidBody) {
		return &body.rigid->properties;
	}
	if (body.type == ContactBodyType::ArticulationLink) {
		return &body.articulation->links[body.linkId].properties;
	}
	return nullptr;
}

inline Transform3 collisionBodyPose(const ContactBody& body) {
	if (body.type == ContactBodyType::RigidBody) {
		return {body.rigid->position, body.rigid->orientation};
	}
	return body.articulation->links[body.linkId].poseWorld;
}

inline ContactPoint makeConvexContactPoint(const ContactBody& bodyA,
	const ContactBody& bodyB,
	const ContactMaterial& materialA,
	const ContactMaterial& materialB,
	const ContactCandidate& candidate) {
	ContactPoint contact;
	contact.bodyA = bodyA;
	contact.bodyB = bodyB;
	contact.maxNormalImpulse = defaultMaxContactImpulse(bodyA, bodyB);
	setContactMaterial(contact, materialA, materialB);
	contact.pointWorld = candidate.pointAWorld;
	contact.pointBWorld = candidate.pointBWorld;
	contact.normalWorld = candidate.normalWorld;
	contact.penetration = std::max(-candidate.separation, 0.0f);
	return contact;
}

inline int generateConvexBodyPairContacts(
	const ContactBody& bodyA, const ContactBody& bodyB, std::vector<ContactPoint>& contacts) {
	const BodyProperties& propertiesA = *collisionBodyProperties(bodyA);
	const BodyProperties& propertiesB = *collisionBodyProperties(bodyB);
	const Transform3 poseA = collisionBodyPose(bodyA);
	const Transform3 poseB = collisionBodyPose(bodyB);
	int numAdded = 0;
	for (const ConvexShape& shapeA : propertiesA.collisionShapes) {
		for (const ConvexShape& shapeB : propertiesB.collisionShapes) {
			std::vector<ContactCandidate> candidates;
			generateConvexContactCandidates(shapeA, poseA, shapeB, poseB, 0.0f, candidates);
			for (const ContactCandidate& candidate : candidates) {
				contacts.push_back(makeConvexContactPoint(
					bodyA, bodyB, propertiesA.material, propertiesB.material, candidate));
				++numAdded;
			}
		}
	}
	return numAdded;
}

inline int generateConvexGroundContacts(const ContactBody& body,
	std::vector<ContactPoint>& contacts,
	const ContactMaterial& groundMaterial) {
	const BodyProperties& properties = *collisionBodyProperties(body);
	const Transform3 pose = collisionBodyPose(body);
	const ContactBody ground = makeStaticContactBody();
	int numAdded = 0;
	for (const ConvexShape& shape : properties.collisionShapes) {
		std::vector<ContactCandidate> candidates;
		generateConvexPlaneContactCandidates(
			shape, pose, Vec3(0.0f, 0.0f, 1.0f), 0.0f, 0.0f, candidates);
		for (const ContactCandidate& candidate : candidates) {
			contacts.push_back(makeConvexContactPoint(
				body, ground, properties.material, groundMaterial, candidate));
			++numAdded;
		}
	}
	return numAdded;
}

inline int generateConvexCandidatePairContacts(const CollisionCandidatePair& candidatePair,
	std::vector<ContactPoint>& contacts,
	const ContactMaterial& groundMaterial = {}) {
	if (candidatePair.bodyB.type == ContactBodyType::Static) {
		return generateConvexGroundContacts(candidatePair.bodyA, contacts, groundMaterial);
	}
	return generateConvexBodyPairContacts(candidatePair.bodyA, candidatePair.bodyB, contacts);
}

inline int generateConvexCandidatePairContacts(
	const std::vector<CollisionCandidatePair>& candidatePairs,
	std::vector<ContactPoint>& contacts,
	const ContactMaterial& groundMaterial = {}) {
	int numAdded = 0;
	for (const CollisionCandidatePair& candidatePair : candidatePairs) {
		numAdded += generateConvexCandidatePairContacts(candidatePair, contacts, groundMaterial);
	}
	return numAdded;
}
