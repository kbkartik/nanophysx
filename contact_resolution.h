#pragma once

#include <algorithm>
#include <cmath>

#include "aba.h"
#include "rigidbody.h"
#include "solver_config.h"

// -----------------------------------------------------------------------------
// Contact constraints in one page.
//
// Collision detection emits ContactPoint rows. Each row says: bodyA and bodyB
// overlap at pointWorld, and the solver should push along normalWorld until the
// relative normal velocity is non-penetrating. Projected Gauss-Seidel (PGS)
// solves those rows by repeatedly:
//   1. measuring relative velocity at the contact point,
//   2. computing the impulse change that would fix that one row,
//   3. clamping the accumulated impulse to legal contact/friction limits,
//   4. applying only the impulse delta to the bodies immediately.
//
// The manifold layer in contact_manifold.h builds on this file by preserving
// lambdas between frames for warm starting. This file intentionally keeps the
// core row math direct and visible.
//
// Mini glossary:
// - normalLambda: accumulated normal impulse. PGS updates totals, then applies
//   only the delta each iteration.
// - K: effective inverse mass. It maps impulse at the contact point to velocity
//   change at that same point.
// - bias: target separating velocity used to correct visible overlap.
// - PGS: Projected Gauss-Seidel; solve one row, clamp it, apply it immediately,
//   then move to the next row.
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// Contact data
// -----------------------------------------------------------------------------

enum class ContactBodyType {
	Static,
	RigidBody,
	ArticulationLink,
};

// A body participating in contact. Static bodies are immovable; rigid boxes use
// maximal coordinates; articulation links are reduced-coordinate links inside ABAWorld.
struct ContactBody {
	ContactBodyType type = ContactBodyType::Static;

	// Valid when type == RigidBody.
	RigidBody* rigid = nullptr;

	// Valid when type == ArticulationLink.
	ABAWorld* articulation = nullptr;
	int linkId = -1;
};

// One scalar normal constraint plus two optional tangent friction directions.
// Collision detection fills the geometric fields; prepareContactPoint() fills
// the solver fields; the PGS loop updates the lambdas.
struct ContactPoint {
	// normalWorld points from bodyB toward bodyA. A positive normal impulse pushes
	// bodyA along +normalWorld and bodyB along -normalWorld.
	ContactBody bodyA;
	ContactBody bodyB;

	// Contact position and separating normal, both in world space.
	Vec3 pointWorld = Vec3::Zero();
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	Vec3 tangent0World = Vec3(1.0f, 0.0f, 0.0f);
	Vec3 tangent1World = Vec3(0.0f, 1.0f, 0.0f);

	// Positive depth means the shapes overlap along normalWorld.
	float penetration = 0.0f;

	// Accumulated normal impulse. PGS stores the total impulse, not just the most
	// recent delta, so unilateral clamping is stable across iterations.
	float normalLambda = 0.0f;
	// Accumulated friction impulses along tangent0World and tangent1World.
	float frictionLambda0 = 0.0f;
	float frictionLambda1 = 0.0f;
	// Coulomb friction coefficients used by the friction solve.
	float muStatic = STATIC_FRICTION;
	float muDynamic = DYNAMIC_FRICTION;
	// K maps world-space impulse at pointWorld to world-space velocity change
	// at that same point.
	Mat3 effectiveInvMassMatrixWorld = Mat3::Zero();
	// Normal component of K, used by the normal contact row.
	float effectiveInvMassNormal = 0.0f;
	// Target separating velocity from Baumgarte position correction.
	float bias = 0.0f;

	// Backpointers into ContactManifoldCache, or -1 when this contact is uncached.
	int cacheManifoldIndex = -1;
	int cachePointIndex = -1;
	int cacheFrictionPatchIndex = -1;
	int cacheFrictionAnchorIndex = -1;
};

// -----------------------------------------------------------------------------
// Tangent construction
// -----------------------------------------------------------------------------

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
	if (x.squaredNorm() <= 1.0e-4f) {
		const Vec3 fallback = (std::abs(n.z()) < 0.9f)
								  ? Vec3(0.0f, 0.0f, 1.0f)
								  : Vec3(1.0f, 0.0f, 0.0f);
		x = cross(fallback, n);
	}

	tangent0World = normalizedOrZero(x);
	tangent1World = cross(n, tangent0World);
}

// -----------------------------------------------------------------------------
// Contact body constructors
// -----------------------------------------------------------------------------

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

inline ContactBody makeArticulationLinkContactBody(ABAWorld* articulation,
												   int linkId) {
	ContactBody body;
	body.type = ContactBodyType::ArticulationLink;
	body.articulation = articulation;
	body.linkId = linkId;
	return body;
}

// -----------------------------------------------------------------------------
// Effective mass
// -----------------------------------------------------------------------------

inline Mat3 computeRigidBodyEffectiveMass(const RigidBody& body,
										  const Vec3& pointWorld) {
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

inline float effectiveInvMassAlong(const Mat3& effectiveInvMassMatrix,
								   const Vec3& direction) {
	return dot(direction, effectiveInvMassMatrix * direction);
}

inline Mat3 computeArticulationLinkEffectiveMass(ABAWorld& articulation,
												 int linkId,
												 const Vec3& pointWorld) {
	const Transform3& linkPose = articulation.linkPoseWorld[linkId];
	const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
	const Vec3 worldOriginToLinkOriginInLink =
		worldToLinkR * (linkPose.p - pointWorld);

	// worldToLinkR asks ABA for a response matrix expressed in world axes:
	// world impulse at pointWorld -> world velocity change at pointWorld.
	return articulation.compMultibodyKi(linkId, worldToLinkR,
										worldOriginToLinkOriginInLink);
}

inline Mat3 computeBodyEffectiveMass(const ContactBody& body,
									 const Vec3& pointWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return Mat3::Zero();

		case ContactBodyType::RigidBody:
			return computeRigidBodyEffectiveMass(*body.rigid, pointWorld);

		case ContactBodyType::ArticulationLink:
			return computeArticulationLinkEffectiveMass(*body.articulation, body.linkId,
														pointWorld);
	}

	return Mat3::Zero();
}

// -----------------------------------------------------------------------------
// Contact point velocity
// -----------------------------------------------------------------------------

inline Vec3 rigidBodyPointVelocityWorld(const RigidBody& body,
										const Vec3& pointWorld) {
	const Vec3 r = pointWorld - body.position;
	return body.linearVelocity + cross(body.angularVelocity, r);
}

inline Vec3 articulationLinkPointVelocityWorld(const ABAWorld& articulation,
											   int linkId,
											   const Vec3& pointWorld) {
	const Transform3& linkPose = articulation.linkPoseWorld[linkId];
	const SpatialVec twistLocal = articulation.linkTwistLocal[linkId];

	const Vec3 angularWorld =
		rotate(linkPose.q, spatialMotionAngular(twistLocal));
	const Vec3 linearWorld = rotate(linkPose.q, spatialMotionLinear(twistLocal));
	const Vec3 r = pointWorld - linkPose.p;
	return linearWorld + cross(angularWorld, r);
}

inline Vec3 bodyPointVelocityWorld(const ContactBody& body,
								   const Vec3& pointWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return Vec3::Zero();

		case ContactBodyType::RigidBody:
			return rigidBodyPointVelocityWorld(*body.rigid, pointWorld);

		case ContactBodyType::ArticulationLink:
			return articulationLinkPointVelocityWorld(*body.articulation, body.linkId,
													  pointWorld);
	}

	return Vec3::Zero();
}

inline void prepareContactPoint(ContactPoint& contact, float dt,
								float baumgarte = 0.2f,
								float penetrationSlop = 0.005f) {
	// Tangents are rebuilt during preparation so they can follow current
	// relative motion while staying orthogonal to the collision normal.
	const Vec3 velocityA =
		bodyPointVelocityWorld(contact.bodyA, contact.pointWorld);
	const Vec3 velocityB =
		bodyPointVelocityWorld(contact.bodyB, contact.pointWorld);
	contact.normalWorld = normalizedOrZero(contact.normalWorld);
	buildWorldTangents(contact.normalWorld, velocityA - velocityB,
					   contact.tangent0World, contact.tangent1World);

	const Mat3 K =
		computeBodyEffectiveMass(contact.bodyA, contact.pointWorld) +
		computeBodyEffectiveMass(contact.bodyB, contact.pointWorld);
	contact.effectiveInvMassMatrixWorld = K;

	contact.effectiveInvMassNormal =
		effectiveInvMassAlong(K, contact.normalWorld);

	// Baumgarte turns penetration depth into a target separating velocity. The
	// slop prevents tiny overlaps from generating jittery correction impulses.
	if (dt > 0.0f) {
		contact.bias =
			baumgarte * std::max(contact.penetration - penetrationSlop, 0.0f) / dt;
	} else {
		contact.bias = 0.0f;
	}
}

inline Vec3 relativeContactVelocityWorld(const ContactPoint& contact) {
	const Vec3 velocityA =
		bodyPointVelocityWorld(contact.bodyA, contact.pointWorld);
	const Vec3 velocityB =
		bodyPointVelocityWorld(contact.bodyB, contact.pointWorld);
	return velocityA - velocityB;
}

inline float relativeNormalVelocity(const ContactPoint& contact) {
	return dot(relativeContactVelocityWorld(contact), contact.normalWorld);
}

// -----------------------------------------------------------------------------
// PGS lambda updates
// -----------------------------------------------------------------------------

inline float updateNormalLambda(ContactPoint& contact) {
	const float oldNormalLambda = contact.normalLambda;

	float correctiveDeltaLambda = 0.0f;
	if (contact.effectiveInvMassNormal > 1e-8f) {
		// Solve one scalar row:
		//   K * deltaLambda + currentNormalVelocity = bias
		// so:
		//   deltaLambda = (bias - currentNormalVelocity) / K
		const float currentNormalVelocity = relativeNormalVelocity(contact);
		correctiveDeltaLambda =
			(contact.bias - currentNormalVelocity) / contact.effectiveInvMassNormal;
	}

	// Accumulated normal impulse is unilateral: contacts can push, not pull.
	contact.normalLambda =
		std::max(0.0f, oldNormalLambda + correctiveDeltaLambda);
	return contact.normalLambda - oldNormalLambda;
}

inline float clampPGSFrictionImpulse(float proposed, float staticLimit,
									 float dynamicLimit) {
	// Inside the static cone, friction can exactly cancel tangent motion. Once
	// outside it, clamp to the smaller dynamic sliding limit.
	if (std::abs(proposed) <= staticLimit) {
		return proposed;
	}
	return std::clamp(proposed, -dynamicLimit, dynamicLimit);
}

inline Vec3 updateFrictionPGSLambda(ContactPoint& contact) {
	const float oldFrictionLambda0 = contact.frictionLambda0;
	const float oldFrictionLambda1 = contact.frictionLambda1;

	if (contact.normalLambda <= 0.0f) {
		contact.frictionLambda0 = 0.0f;
		contact.frictionLambda1 = 0.0f;
		return Vec3(-oldFrictionLambda0, -oldFrictionLambda1, 0.0f);
	}

	const Vec3 velocityWorld = relativeContactVelocityWorld(contact);
	const Mat3& K = contact.effectiveInvMassMatrixWorld;

	// The simple friction path solves the two tangent rows independently using
	// the diagonal of K. This is approximate but easy to inspect.
	const float tangent0EffectiveInvMass =
		effectiveInvMassAlong(K, contact.tangent0World);
	const float tangent1EffectiveInvMass =
		effectiveInvMassAlong(K, contact.tangent1World);

	float deltaLambda0 = 0.0f;
	if (tangent0EffectiveInvMass > 1e-8f) {
		deltaLambda0 =
			-dot(velocityWorld, contact.tangent0World) /
			tangent0EffectiveInvMass;
	}

	float deltaLambda1 = 0.0f;
	if (tangent1EffectiveInvMass > 1e-8f) {
		deltaLambda1 =
			-dot(velocityWorld, contact.tangent1World) /
			tangent1EffectiveInvMass;
	}

	const float proposed0 = oldFrictionLambda0 + deltaLambda0;
	const float proposed1 = oldFrictionLambda1 + deltaLambda1;

	const float staticLimit = std::max(0.0f, contact.muStatic * contact.normalLambda);
	const float dynamicLimit = std::max(0.0f, contact.muDynamic * contact.normalLambda);

	contact.frictionLambda0 =
		clampPGSFrictionImpulse(proposed0, staticLimit, dynamicLimit);
	contact.frictionLambda1 =
		clampPGSFrictionImpulse(proposed1, staticLimit, dynamicLimit);

	return contact.tangent0World *
			   (contact.frictionLambda0 - oldFrictionLambda0) +
		   contact.tangent1World *
			   (contact.frictionLambda1 - oldFrictionLambda1);
}

// -----------------------------------------------------------------------------
// Impulse application
// -----------------------------------------------------------------------------

inline void applyBodyImpulse(ContactBody& body, const Vec3& pointWorld,
							 const Vec3& impulseWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return;

		case ContactBodyType::RigidBody: {
			const Vec3 r = pointWorld - body.rigid->position;
			body.rigid->applyImpulse(impulseWorld, r);
			body.rigid->computeAuxiliaries();
			return;
		}

		case ContactBodyType::ArticulationLink: {
			// ABA consumes spatial impulses in link-local coordinates, so convert
			// the world impulse through the world-to-link spatial transform.
			const Transform3& linkPose = body.articulation->linkPoseWorld[body.linkId];
			const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
			const Vec3 worldOriginToLinkOriginInLink =
				worldToLinkR * (linkPose.p - pointWorld);

			const SpatialVec impulseInWorld =
				makeSpatialForce(impulseWorld, Vec3::Zero());
			const SpatialMat spatialTransWorldToLink =
				getSpatialTransformationMat(worldToLinkR,
											worldOriginToLinkOriginInLink);
			const SpatialVec impulseInLink =
				spatialTransWorldToLink * impulseInWorld;
			body.articulation->applyImpulseToJointVelocities(body.linkId,
															 impulseInLink);
			return;
		}
	}
}

inline void applyContactImpulse(ContactPoint& contact,
								const Vec3& impulseWorld) {
	applyBodyImpulse(contact.bodyA, contact.pointWorld, impulseWorld);
	applyBodyImpulse(contact.bodyB, contact.pointWorld, -impulseWorld);
}

inline void applyNormalContactImpulse(ContactPoint& contact, float deltaLambda) {
	applyContactImpulse(contact, contact.normalWorld * deltaLambda);
}

// -----------------------------------------------------------------------------
// Solver entrypoints
// -----------------------------------------------------------------------------

inline void prepareContactPoints(std::vector<ContactPoint>& contacts,
								 float dt, float baumgarte = 0.2f,
								 float penetrationSlop = 0.005f) {
	for (ContactPoint& contact : contacts) {
		prepareContactPoint(contact, dt, baumgarte, penetrationSlop);
	}
}
