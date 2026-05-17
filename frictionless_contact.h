#pragma once

#include <algorithm>
#include <cmath>

#include "aba.h"
#include "rigidbody.h"
#include "solver.h"

enum class ContactBodyType {
	Static,
	RigidBox,
	AbaLink,
};

struct ContactBodyRef {
	ContactBodyType type = ContactBodyType::Static;

	RigidBody* rigid = nullptr;

	ABAWorld* articulation = nullptr;
	int linkId = -1;
};

struct ContactPointRef {
	ContactBodyRef bodyA;
	ContactBodyRef bodyB;

	Vec3 pointWorld = Vec3::Zero();
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	Mat3 contactToWorldR = Mat3::Identity();

	float penetration = 0.0f;

	float lambda = 0.0f;
	float tangentLambda0 = 0.0f;
	float tangentLambda1 = 0.0f;
	float muStatic = STATIC_FRICTION;
	float muDynamic = DYNAMIC_FRICTION;
	Mat3 effectiveInvMassContact = Mat3::Zero();
	float effectiveInvMass = 0.0f;
	float bias = 0.0f;

	int cacheManifoldIndex = -1;
	int cachePointIndex = -1;
	int cacheFrictionPatchIndex = -1;
	int cacheFrictionAnchorIndex = -1;
};

// Contact rows are expressed in a tiny contact frame: X/Y are tangents and Z is
// the normal direction solved by the frictionless PGS path.
// Build an orthonormal contact frame whose +Z axis is the contact normal.
// The returned matrix rotates vectors from contact frame into world frame.
inline Mat3 buildContactToWorldR(const Vec3& normalWorld) {
	const Vec3 z = normalizedOrZero(normalWorld);
	if (z.squaredNorm() == 0.0f) {
		return Mat3::Identity();
	}

	const Vec3 fallback = (std::abs(z.z()) < 0.9f) ? Vec3(0.0f, 0.0f, 1.0f)
												   : Vec3(1.0f, 0.0f, 0.0f);
	const Vec3 x = normalizedOrZero(cross(fallback, z));
	const Vec3 y = cross(z, x);

	Mat3 contactToWorldR = Mat3::Identity();
	contactToWorldR.col(0) = x;
	contactToWorldR.col(1) = y;
	contactToWorldR.col(2) = z;
	return contactToWorldR;
}

inline Mat3 buildContactToWorldR(const Vec3& normalWorld,
								 const Vec3& tangentHintWorld) {
	const Vec3 z = normalizedOrZero(normalWorld);
	if (z.squaredNorm() == 0.0f) {
		return Mat3::Identity();
	}

	Vec3 x = tangentHintWorld - z * dot(z, tangentHintWorld);
	if (x.squaredNorm() <= 1.0e-4f) {
		return buildContactToWorldR(normalWorld);
	}

	x = normalizedOrZero(x);
	const Vec3 y = cross(z, x);

	Mat3 contactToWorldR = Mat3::Identity();
	contactToWorldR.col(0) = x;
	contactToWorldR.col(1) = y;
	contactToWorldR.col(2) = z;
	return contactToWorldR;
}

inline ContactBodyRef makeStaticContactBodyRef() {
	ContactBodyRef body;
	body.type = ContactBodyType::Static;
	return body;
}

inline ContactBodyRef makeRigidBoxContactBodyRef(RigidBody* rigid) {
	ContactBodyRef body;
	body.type = ContactBodyType::RigidBox;
	body.rigid = rigid;
	return body;
}

inline ContactBodyRef makeAbaLinkContactBodyRef(ABAWorld* articulation,
												int linkId) {
	ContactBodyRef body;
	body.type = ContactBodyType::AbaLink;
	body.articulation = articulation;
	body.linkId = linkId;
	return body;
}

inline Mat3 computeRigidBodyKi(const RigidBody& body, const Vec3& pointWorld,
							   const Mat3& contactToWorldR) {
	Mat3 K = Mat3::Zero();

	// K maps a contact-space impulse to the contact-point velocity change caused
	// by both linear and angular response of this rigid body.
	const Mat3 worldToContactR = contactToWorldR.transpose();
	const Vec3 r = pointWorld - body.position;

	for (int col = 0; col < 3; ++col) {
		Vec3 impulseContact = Vec3::Zero();
		impulseContact(col) = 1.0f;

		const Vec3 impulseWorld = contactToWorldR * impulseContact;
		const Vec3 deltaLinearWorld = body.inverseMass * impulseWorld;
		const Vec3 deltaAngularWorld = body.I_inv * cross(r, impulseWorld);
		const Vec3 deltaPointWorld = deltaLinearWorld + cross(deltaAngularWorld, r);

		K.col(col) = worldToContactR * deltaPointWorld;
	}

	return K;
}

inline Mat3 computeAbaLinkKi(ABAWorld& articulation, int linkId,
							 const Vec3& pointWorld,
							 const Mat3& contactToWorldR) {
	// Convert the contact frame into the link frame so ABA can compute the
	// multibody impulse response at this point.
	const Transform3& linkPose = articulation.linkPoseWorld[linkId];
	const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
	const Mat3 contactToLinkR = worldToLinkR * contactToWorldR;
	const Vec3 contactToLinkOriginInLink =
		worldToLinkR * (linkPose.p - pointWorld);

	return articulation.compMultibodyKi(linkId, contactToLinkR,
										contactToLinkOriginInLink);
}

inline Mat3 computeBodyKi(const ContactBodyRef& body, const Vec3& pointWorld,
						  const Mat3& contactToWorldR) {
	switch (body.type) {
		case ContactBodyType::Static:
			return Mat3::Zero();

		case ContactBodyType::RigidBox:
			return computeRigidBodyKi(*body.rigid, pointWorld, contactToWorldR);

		case ContactBodyType::AbaLink:
			return computeAbaLinkKi(*body.articulation, body.linkId, pointWorld,
									contactToWorldR);
	}

	return Mat3::Zero();
}

inline Vec3 bodyPointVelocityWorld(const ContactBodyRef& body,
								   const Vec3& pointWorld);

inline void prepareContactPointRef(ContactPointRef& contact, float dt,
								   float baumgarte = 0.2f,
								   float penetrationSlop = 0.005f) {
	const Vec3 velocityA =
		bodyPointVelocityWorld(contact.bodyA, contact.pointWorld);
	const Vec3 velocityB =
		bodyPointVelocityWorld(contact.bodyB, contact.pointWorld);
	contact.contactToWorldR =
		buildContactToWorldR(contact.normalWorld, velocityA - velocityB);

	const Mat3 K =
		computeBodyKi(contact.bodyA, contact.pointWorld,
					  contact.contactToWorldR) +
		computeBodyKi(contact.bodyB, contact.pointWorld, contact.contactToWorldR);
	contact.effectiveInvMassContact = K;

	const Vec3 normalInContact(0.0f, 0.0f, 1.0f);
	contact.effectiveInvMass = dot(normalInContact, K * normalInContact);

	// Baumgarte turns penetration depth into a target separating velocity.
	if (dt > 0.0f) {
		contact.bias =
			baumgarte * std::max(contact.penetration - penetrationSlop, 0.0f) / dt;
	} else {
		contact.bias = 0.0f;
	}
}

inline Vec3 rigidBodyPointVelocityWorld(const RigidBody& body,
										const Vec3& pointWorld) {
	const Vec3 r = pointWorld - body.position;
	return body.linearVelocity + cross(body.angularVelocity, r);
}

inline Vec3 abaLinkPointVelocityWorld(const ABAWorld& articulation, int linkId,
									  const Vec3& pointWorld) {
	const Transform3& linkPose = articulation.linkPoseWorld[linkId];
	const SpatialVec twistLocal = articulation.linkTwistLocal[linkId];

	const Vec3 angularWorld =
		rotate(linkPose.q, spatialMotionAngular(twistLocal));
	const Vec3 linearWorld = rotate(linkPose.q, spatialMotionLinear(twistLocal));
	const Vec3 r = pointWorld - linkPose.p;
	return linearWorld + cross(angularWorld, r);
}

inline Vec3 bodyPointVelocityWorld(const ContactBodyRef& body,
								   const Vec3& pointWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return Vec3::Zero();

		case ContactBodyType::RigidBox:
			return rigidBodyPointVelocityWorld(*body.rigid, pointWorld);

		case ContactBodyType::AbaLink:
			return abaLinkPointVelocityWorld(*body.articulation, body.linkId,
											 pointWorld);
	}

	return Vec3::Zero();
}

inline Vec3 relativeContactVelocityContact(const ContactPointRef& contact) {
	const Vec3 velocityA =
		bodyPointVelocityWorld(contact.bodyA, contact.pointWorld);
	const Vec3 velocityB =
		bodyPointVelocityWorld(contact.bodyB, contact.pointWorld);
	const Vec3 relativeWorld = velocityA - velocityB;
	return contact.contactToWorldR.transpose() * relativeWorld;
}

inline float relativeNormalVelocity(const ContactPointRef& contact) {
	return relativeContactVelocityContact(contact).z();
}

inline float computeFrictionlessDeltaLambda(const ContactPointRef& contact) {
	if (contact.effectiveInvMass <= 1e-8f) {
		return 0.0f;
	}
	const float jv1 = relativeNormalVelocity(contact);
	return (contact.bias - jv1) / contact.effectiveInvMass;
}

inline float updateFrictionlessLambda(ContactPointRef& contact) {
	const float oldLambda = contact.lambda;
	const float correctiveDeltaLambda = computeFrictionlessDeltaLambda(contact);
	// Accumulated normal impulse is unilateral: contacts can push, not pull.
	contact.lambda = std::max(0.0f, oldLambda + correctiveDeltaLambda);
	return contact.lambda - oldLambda;
}

inline float clampPGSFrictionImpulse(float proposed, float staticLimit,
									 float dynamicLimit) {
	if (std::abs(proposed) <= staticLimit) {
		return proposed;
	}
	return std::clamp(proposed, -dynamicLimit, dynamicLimit);
}

inline float computePGSFrictionDelta(float tangentVelocity,
									 float tangentEffectiveInvMass) {
	if (tangentEffectiveInvMass <= 1e-8f) {
		return 0.0f;
	}
	return -tangentVelocity / tangentEffectiveInvMass;
}

inline Vec3 updateFrictionPGSLambda(ContactPointRef& contact) {
	const float oldLambda0 = contact.tangentLambda0;
	const float oldLambda1 = contact.tangentLambda1;

	if (contact.lambda <= 0.0f) {
		contact.tangentLambda0 = 0.0f;
		contact.tangentLambda1 = 0.0f;
		return Vec3(-oldLambda0, -oldLambda1, 0.0f);
	}

	const Vec3 velocityContact = relativeContactVelocityContact(contact);
	const Mat3& K = contact.effectiveInvMassContact;

	const float proposed0 =
		oldLambda0 + computePGSFrictionDelta(velocityContact.x(), K(0, 0));
	const float proposed1 =
		oldLambda1 + computePGSFrictionDelta(velocityContact.y(), K(1, 1));

	const float staticLimit = std::max(0.0f, contact.muStatic * contact.lambda);
	const float dynamicLimit = std::max(0.0f, contact.muDynamic * contact.lambda);

	contact.tangentLambda0 =
		clampPGSFrictionImpulse(proposed0, staticLimit, dynamicLimit);
	contact.tangentLambda1 =
		clampPGSFrictionImpulse(proposed1, staticLimit, dynamicLimit);

	return Vec3(contact.tangentLambda0 - oldLambda0,
				contact.tangentLambda1 - oldLambda1, 0.0f);
}

inline Vec3 normalImpulseContact(float deltaLambda) {
	return Vec3(0.0f, 0.0f, deltaLambda);
}

inline void applyBodyImpulse(ContactBodyRef& body, const Vec3& pointWorld,
							 const Mat3& contactToWorldR,
							 const Vec3& impulseContact) {
	switch (body.type) {
		case ContactBodyType::Static:
			return;

		case ContactBodyType::RigidBox: {
			const Vec3 impulseWorld = contactToWorldR * impulseContact;
			const Vec3 r = pointWorld - body.rigid->position;
			body.rigid->applyImpulse(impulseWorld, r);
			body.rigid->computeAuxiliaries();
			return;
		}

		case ContactBodyType::AbaLink: {
			const Transform3& linkPose = body.articulation->linkPoseWorld[body.linkId];
			const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
			const Mat3 contactToLinkR = worldToLinkR * contactToWorldR;
			const Vec3 contactToLinkOriginInLink =
				worldToLinkR * (linkPose.p - pointWorld);

			const SpatialVec impulseInContact =
				makeSpatialForce(impulseContact, Vec3::Zero());
			const SpatialMat spatialTransContactToLink =
				getSpatialTransformationMat(contactToLinkR, contactToLinkOriginInLink);
			const SpatialVec impulseInLink =
				spatialTransContactToLink * impulseInContact;
			body.articulation->applyImpulseToJointVelocities(body.linkId,
															 impulseInLink);
			return;
		}
	}
}

inline void applyContactImpulse(ContactPointRef& contact,
								const Vec3& impulseContact) {
	applyBodyImpulse(contact.bodyA, contact.pointWorld, contact.contactToWorldR,
					 impulseContact);
	applyBodyImpulse(contact.bodyB, contact.pointWorld, contact.contactToWorldR,
					 -impulseContact);
}

inline void applyFrictionlessContactImpulse(ContactPointRef& contact,
											float deltaLambda) {
	applyContactImpulse(contact, normalImpulseContact(deltaLambda));
}

inline void prepareContactPointRefs(std::vector<ContactPointRef>& contacts,
									float dt, float baumgarte = 0.2f,
									float penetrationSlop = 0.005f) {
	for (ContactPointRef& contact : contacts) {
		prepareContactPointRef(contact, dt, baumgarte, penetrationSlop);
	}
}

inline void solveFrictionlessContactsPGS(std::vector<ContactPointRef>& contacts,
										 float dt, int iterations,
										 float baumgarte = 0.2f,
										 float penetrationSlop = 0.005f) {
	prepareContactPointRefs(contacts, dt, baumgarte, penetrationSlop);

	for (int iter = 0; iter < iterations; ++iter) {
		for (ContactPointRef& contact : contacts) {
			// Sequentially apply only the lambda delta; previous rows have already
			// changed body velocities in-place.
			const float deltaLambda = updateFrictionlessLambda(contact);
			applyFrictionlessContactImpulse(contact, deltaLambda);
		}
	}
}
