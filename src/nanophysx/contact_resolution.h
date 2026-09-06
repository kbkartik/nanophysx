#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "aba.h"
#include "contact_data.h"
#include "rigidbody.h"

/*
Collision detection emits ContactPoint rows. Each row stores one witness on each
body, and the solver should push along normalWorld until the relative normal
velocity is non-penetrating.

The iterative solvers measure current relative velocity, compute the impulse
change for one row, clamp the accumulated impulse to legal contact/friction
limits, and apply only the impulse delta immediately.

The manifold layer in contact_manifold.h builds on this file by preserving
lambdas between frames for warm starting. This file intentionally keeps the core
row math direct and visible. Signed separation lets contacts inside the
contact-offset shell approach their rest distance without hovering.

Mini glossary:
- normalLambda: accumulated normal impulse. The solver updates totals, then applies
  only the delta each iteration.
- K: effective inverse mass; maps contact impulse to contact velocity change.
- bias: target separating velocity used to correct visible overlap.
*/

// Build an orthonormal tangent basis that can follow the current slip direction.

inline void buildWorldTangents(const Vec3& normalWorld,
	const Vec3& tangentHintWorld,
	Vec3& tangent0World,
	Vec3& tangent1World) {
	const Vec3 n = normalizedOrZero(normalWorld);
	if (n.squaredNorm() == 0.0f) {
		tangent0World = Vec3(1.0f, 0.0f, 0.0f);
		tangent1World = Vec3(0.0f, 1.0f, 0.0f);
		return;
	}

	// Prefer a tangent aligned with current slip velocity when possible. This
	// makes cached tangent impulses project more predictably frame to frame.
	Vec3 x = tangentHintWorld - n * dot(n, tangentHintWorld);
	if (x.squaredNorm() <= MIN_TANGENT_SQUARED_NORM) {
		const Vec3 fallback =
			(std::abs(n.z()) < 0.9f) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(1.0f, 0.0f, 0.0f);
		x = cross(fallback, n);
	}

	tangent0World = normalizedOrZero(x);
	tangent1World = cross(n, tangent0World);
}

// Build lightweight handles that let one contact row address different body types.

inline ContactBody makeStaticContactBody() {
	ContactBody body;
	body.type = ContactBodyType::Static;
	return body;
}

inline ContactBody makeRigidContactBody(RigidBody* rigid) {
	ContactBody body;
	body.type = ContactBodyType::RigidBody;
	body.rigid = rigid;
	return body;
}

inline ContactBody makeArticulationLinkContactBody(Articulation* articulation, int linkId) {
	ContactBody body;
	body.type = ContactBodyType::ArticulationLink;
	body.articulation = articulation;
	body.linkId = linkId;
	return body;
}

inline float bodyMaxContactImpulse(const ContactBody& body) {
	switch (body.type) {
		case ContactBodyType::Static:
			return std::numeric_limits<float>::infinity();

		case ContactBodyType::RigidBody:
			return std::max(0.0f, body.rigid->properties.maxContactImpulse);

		case ContactBodyType::ArticulationLink:
			return std::max(
				0.0f, body.articulation->links[body.linkId].properties.maxContactImpulse);
	}

	return std::numeric_limits<float>::infinity();
}

inline float defaultMaxContactImpulse(const ContactBody& bodyA, const ContactBody& bodyB) {
	return std::min(bodyMaxContactImpulse(bodyA), bodyMaxContactImpulse(bodyB));
}

inline float bodyCfm(const ContactBody& body) {
	return body.type == ContactBodyType::ArticulationLink
		? body.articulation->links[body.linkId].cfm
		: 0.0f;
}

// Compute point-level effective inverse mass matrices.

inline Mat3 computeRigidBodyEffectiveMass(const RigidBody& body, const Vec3& pointWorld) {
	Mat3 K = Mat3::Zero();

	// K maps a world-space impulse to the contact-point velocity change caused
	// by both linear and angular response of this rigid body.
	const Vec3 r = pointWorld - body.position;

	// Probe one unit impulse along each world axis. The resulting point
	// velocity changes become the columns of K.
	for (int col = 0; col < 3; ++col) {
		Vec3 impulseWorld = Vec3::Zero();
		impulseWorld(col) = 1.0f;

		const Vec3 deltaLinearWorld = body.inverseMass * impulseWorld;
		const Vec3 deltaAngularWorld = body.I_inv * cross(r, impulseWorld);
		const Vec3 deltaPointWorld = deltaLinearWorld + cross(deltaAngularWorld, r);

		K.col(col) = deltaPointWorld;
	}

	return K;
}

inline float effectiveInvMassAlong(const Mat3& effectiveInvMassMatrix, const Vec3& direction) {
	return dot(direction, effectiveInvMassMatrix * direction);
}

inline Mat3 computeArticulationLinkEffectiveMass(
	Articulation& articulation, int linkId, const Vec3& pointWorld, ArticulationScratch& scratch) {
	const Transform3& linkPose = articulation.links[linkId].poseWorld;
	const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
	const Vec3 worldOriginToLinkOriginInLink = worldToLinkR * (linkPose.p - pointWorld);

	// worldToLinkR asks ABA for a response matrix expressed in world axes:
	// world impulse at pointWorld -> world velocity change at pointWorld.
	return computeArticulationPointEffectiveInverseMass(
		articulation, linkId, worldToLinkR, worldOriginToLinkOriginInLink, scratch);
}

inline Mat3 computeBodyEffectiveMass(
	const ContactBody& body, const Vec3& pointWorld, ArticulationScratch& scratch) {
	switch (body.type) {
		case ContactBodyType::Static:
			return Mat3::Zero();

		case ContactBodyType::RigidBody:
			return computeRigidBodyEffectiveMass(*body.rigid, pointWorld);

		case ContactBodyType::ArticulationLink:
			return computeArticulationLinkEffectiveMass(
				*body.articulation, body.linkId, pointWorld, scratch);
	}

	return Mat3::Zero();
}

// Query one direction without constructing a point response matrix.
inline float bodyImpulseResponseAlong(const ContactBody& body,
	const Vec3& pointWorld,
	const Vec3& direction,
	const std::vector<LinkImpulseResponseBasis>& responses) {
	if (body.type == ContactBodyType::Static) {
		return 0.0f;
	}
	if (body.type == ContactBodyType::RigidBody) {
		const Vec3 r = pointWorld - body.rigid->position;
		const Vec3 deltaLinearWorld = body.rigid->inverseMass * direction;
		const Vec3 deltaAngularWorld = body.rigid->I_inv * cross(r, direction);
		return dot(direction, deltaLinearWorld + cross(deltaAngularWorld, r));
	}
	return computeCachedNormalResponse(
		*body.articulation, body.linkId, pointWorld, direction, responses);
}

inline float contactConstraintResponseAlong(
	const ContactPoint& contact, const Vec3& direction, const ArticulationScratch& scratch) {
	if (scratch.contactResponseMode == ContactResponseMode::KMatrix) {
		return effectiveInvMassAlong(contact.effectiveInvMassMatrixWorld, direction) + contact.cfm;
	}
	return bodyImpulseResponseAlong(
			   contact.bodyA, contact.pointAWorld, direction, scratch.impulseResponseBasis)
		+ bodyImpulseResponseAlong(
			contact.bodyB, contact.pointBWorld, direction, scratch.impulseResponseBasis)
		+ contact.cfm;
}

// Prepare the normal and tangent responses for contacts and friction anchors.
// PhysX-parity approximation if we use K matrix: summing the two responses is exact only for
// independent systems. For two links of one articulation, the +j/-j relative
// response is K_AA - K_AB - K_BA + K_BB and requires a coupled self-response.
inline void prepareContactResponse(ContactPoint& contact, ArticulationScratch& scratch) {
	// Summing responses preserves the existing approximation for two links of one articulation.
	if (scratch.contactResponseMode == ContactResponseMode::KMatrix) {
		contact.effectiveInvMassMatrixWorld =
			computeBodyEffectiveMass(contact.bodyA, contact.pointAWorld, scratch)
			+ computeBodyEffectiveMass(contact.bodyB, contact.pointBWorld, scratch);
	} else {
		contact.effectiveInvMassMatrixWorld.setZero();
	}
	contact.cfm = std::max(bodyCfm(contact.bodyA), bodyCfm(contact.bodyB));
	contact.effectiveInvMassNormal =
		contactConstraintResponseAlong(contact, contact.normalWorld, scratch);
	contact.effectiveInvMassTangent0 =
		contactConstraintResponseAlong(contact, contact.tangent0World, scratch);
	contact.effectiveInvMassTangent1 =
		contactConstraintResponseAlong(contact, contact.tangent1World, scratch);
}

// Measure world-space velocity at the contact point for each body type.

inline Vec3 rigidBodyPointVelocityWorld(const RigidBody& body, const Vec3& pointWorld) {
	const Vec3 r = pointWorld - body.position;
	return body.linearVelocity + cross(body.angularVelocity, r);
}

inline Vec3 articulationLinkPointVelocityWorld(
	const Articulation& articulation, int linkId, const Vec3& pointWorld) {
	const Transform3& linkPose = articulation.links[linkId].poseWorld;
	const SpatialVec twistLocal = articulation.links[linkId].twistLocal;

	const Vec3 angularWorld = rotate(linkPose.q, spatialMotionAngular(twistLocal));
	const Vec3 linearWorld = rotate(linkPose.q, spatialMotionLinear(twistLocal));
	const Vec3 r = pointWorld - linkPose.p;
	return linearWorld + cross(angularWorld, r);
}

inline Vec3 bodyPointVelocityWorld(const ContactBody& body, const Vec3& pointWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return Vec3::Zero();

		case ContactBodyType::RigidBody:
			return rigidBodyPointVelocityWorld(*body.rigid, pointWorld);

		case ContactBodyType::ArticulationLink:
			return articulationLinkPointVelocityWorld(*body.articulation, body.linkId, pointWorld);
	}

	return Vec3::Zero();
}

inline void prepareContactPoint(ContactPoint& contact,
	float dt,
	ArticulationScratch& scratch,
	float baumgarte,
	float penetrationSlop,
	float restitutionVelocityThreshold,
	float maximumDepenetrationVelocity) {
	// Tangents are rebuilt during preparation so they can follow current
	// relative motion while staying orthogonal to the collision normal.
	const Vec3 velocityA = bodyPointVelocityWorld(contact.bodyA, contact.pointAWorld);
	const Vec3 velocityB = bodyPointVelocityWorld(contact.bodyB, contact.pointBWorld);
	contact.normalWorld = normalizedOrZero(contact.normalWorld);
	buildWorldTangents(
		contact.normalWorld, velocityA - velocityB, contact.tangent0World, contact.tangent1World);

	prepareContactResponse(contact, scratch);

	// Penetrating contacts use Baumgarte correction. Separated contacts inside
	// the contact-offset shell may close only as far as the rest distance.
	if (dt > 0.0f) {
		if (contact.separation < contact.restDistance) {
			const float penetrationBias =
				baumgarte * std::max(contact.penetration - penetrationSlop, 0.0f) / dt;
			contact.bias = std::min(penetrationBias, maximumDepenetrationVelocity);
		} else {
			contact.bias = -(contact.separation - contact.restDistance) / dt;
		}
	} else {
		contact.bias = 0.0f;
	}

	const float preSolverNormalVelocity = dot(velocityA - velocityB, contact.normalWorld);
	const bool reachesRestDistance = contact.separation <= contact.restDistance
		|| (dt > 0.0f
			&& contact.separation - contact.restDistance + dt * preSolverNormalVelocity < 0.0f);
	const bool bounceActive = contact.restitution > 0.0f && reachesRestDistance
		&& preSolverNormalVelocity < -restitutionVelocityThreshold;
	contact.restitutionTargetVelocity =
		bounceActive ? -contact.restitution * preSolverNormalVelocity : 0.0f;
	contact.normalTargetVelocity = bounceActive ? contact.restitutionTargetVelocity : contact.bias;
}

inline Vec3 relativeContactVelocityWorld(const ContactPoint& contact) {
	const Vec3 velocityA = bodyPointVelocityWorld(contact.bodyA, contact.pointAWorld);
	const Vec3 velocityB = bodyPointVelocityWorld(contact.bodyB, contact.pointBWorld);
	return velocityA - velocityB;
}

inline float relativeNormalVelocity(const ContactPoint& contact) {
	return dot(relativeContactVelocityWorld(contact), contact.normalWorld);
}

// Update accumulated solver impulses while enforcing contact/friction limits.

inline float updateNormalLambda(ContactPoint& contact) {
	const float oldNormalLambda = contact.normalLambda;

	float correctiveDeltaLambda = 0.0f;
	if (contact.effectiveInvMassNormal > MIN_EFFECTIVE_INVERSE_MASS) {
		// Solve one scalar row:
		//   K * deltaLambda + currentNormalVelocity = targetNormalVelocity
		// so:
		//   deltaLambda = (targetNormalVelocity - currentNormalVelocity) / K
		const float currentNormalVelocity = relativeNormalVelocity(contact);
		correctiveDeltaLambda =
			(contact.normalTargetVelocity - currentNormalVelocity) / contact.effectiveInvMassNormal;
	}

	// Accumulated normal impulse is unilateral and independently capped per point.
	const float maxNormalImpulse = std::max(0.0f, contact.maxNormalImpulse);
	contact.normalLambda =
		std::clamp(oldNormalLambda + correctiveDeltaLambda, 0.0f, maxNormalImpulse);
	return contact.normalLambda - oldNormalLambda;
}

inline float clampFrictionImpulse(float proposed, float staticLimit, float dynamicLimit) {
	// Inside the static cone, friction can exactly cancel tangent motion. Once
	// outside it, clamp to the smaller dynamic sliding limit.
	if (std::abs(proposed) <= staticLimit) {
		return proposed;
	}
	return std::clamp(proposed, -dynamicLimit, dynamicLimit);
}

inline Vec3 updateFrictionLambda(ContactPoint& contact,
	const Vec3& tangentWorld,
	float tangentEffectiveInvMass,
	float frictionBias,
	float& frictionLambda,
	bool& staticFrictionBroken) {
	const float oldFrictionLambda = frictionLambda;
	if (contact.normalLambda <= 0.0f) {
		frictionLambda = 0.0f;
		return tangentWorld * -oldFrictionLambda;
	}

	const Vec3 velocityWorld = relativeContactVelocityWorld(contact);

	float deltaLambda = 0.0f;
	if (tangentEffectiveInvMass > MIN_EFFECTIVE_INVERSE_MASS) {
		deltaLambda = -(dot(velocityWorld, tangentWorld) + frictionBias) / tangentEffectiveInvMass;
	}

	const float staticLimit = std::max(0.0f, contact.muStatic * contact.normalLambda);
	const float dynamicLimit = std::max(0.0f, contact.muDynamic * contact.normalLambda);
	const float proposed = oldFrictionLambda + deltaLambda;
	staticFrictionBroken = staticFrictionBroken || std::abs(proposed) > staticLimit;
	frictionLambda = clampFrictionImpulse(proposed, staticLimit, dynamicLimit);

	return tangentWorld * (frictionLambda - oldFrictionLambda);
}

// Apply contact impulse deltas to the addressed simulation object.

inline void applyBodyImpulse(ContactBody& body,
	const Vec3& pointWorld,
	const Vec3& impulseWorld,
	ArticulationScratch& scratch) {
	switch (body.type) {
		case ContactBodyType::Static:
			return;

		case ContactBodyType::RigidBody: {
			const Vec3 r = pointWorld - body.rigid->position;
			body.rigid->applyImpulse(impulseWorld, r);
			return;
		}

		case ContactBodyType::ArticulationLink: {
			// ABA consumes spatial impulses in link-local coordinates, so convert
			// the world impulse through the world-to-link spatial transform.
			const Transform3& linkPose = body.articulation->links[body.linkId].poseWorld;
			const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
			const Vec3 worldOriginToLinkOriginInLink = worldToLinkR * (linkPose.p - pointWorld);

			const SpatialVec impulseInWorld = makeSpatialForce(impulseWorld, Vec3::Zero());
			const SpatialMat spatialTransWorldToLink =
				getSpatialTransformationMat(worldToLinkR, worldOriginToLinkOriginInLink);
			const SpatialVec impulseInLink = spatialTransWorldToLink * impulseInWorld;
			applyImpulseToJointVelocities(*body.articulation,
				body.linkId,
				impulseInLink,
				scratch.aba,
				scratch.impulseResponse);
			return;
		}
	}
}

inline void applyContactImpulse(
	ContactPoint& contact, const Vec3& impulseWorld, ArticulationScratch& scratch) {
	applyBodyImpulse(contact.bodyA, contact.pointAWorld, impulseWorld, scratch);
	applyBodyImpulse(contact.bodyB, contact.pointBWorld, -impulseWorld, scratch);
}

// Prepare all contact rows for the current solver step.

inline void prepareContactPoints(std::vector<ContactPoint>& contacts,
	float dt,
	ArticulationScratch& scratch,
	float baumgarte,
	float penetrationSlop,
	float restitutionVelocityThreshold,
	float maximumDepenetrationVelocity) {
	for (ContactPoint& contact : contacts) {
		prepareContactPoint(contact,
			dt,
			scratch,
			baumgarte,
			penetrationSlop,
			restitutionVelocityThreshold,
			maximumDepenetrationVelocity);
	}
}
