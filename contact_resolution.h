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
// - contact frame: local coordinates at the contact where X/Y are tangents and
//   Z is the contact normal.
// - lambda: accumulated impulse for one solver row. PGS updates totals, then
//   applies only the delta each iteration.
// - K: effective inverse mass. It maps impulse at the contact point to velocity
//   change at that same point.
// - bias: target separating velocity used to correct visible overlap.
// - PGS: Projected Gauss-Seidel; solve one row, clamp it, apply it immediately,
//   then move to the next row.
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// Contact data
// -----------------------------------------------------------------------------

constexpr int CONTACT_TANGENT0_AXIS = 0;
constexpr int CONTACT_TANGENT1_AXIS = 1;
constexpr int CONTACT_NORMAL_AXIS = 2;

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
	// Columns are contact-frame X tangent, Y tangent, and Z normal in world space.
	Mat3 contactToWorldR = Mat3::Identity();

	// Positive depth means the shapes overlap along normalWorld.
	float penetration = 0.0f;

	// Accumulated normal impulse. PGS stores the total impulse, not just the most
	// recent delta, so unilateral clamping is stable across iterations.
	float lambda = 0.0f;
	// Accumulated friction impulses along contact-frame X and Y.
	float tangentLambda0 = 0.0f;
	float tangentLambda1 = 0.0f;
	// Coulomb friction coefficients used by the friction solve.
	float muStatic = STATIC_FRICTION;
	float muDynamic = DYNAMIC_FRICTION;
	// K maps contact-space impulse to contact-space velocity change.
	Mat3 effectiveInvMassContact = Mat3::Zero();
	// Normal component of K, used by the normal contact row.
	float effectiveInvMass = 0.0f;
	// Target separating velocity from Baumgarte position correction.
	float bias = 0.0f;

	// Backpointers into ContactManifoldCache, or -1 when this contact is uncached.
	int cacheManifoldIndex = -1;
	int cachePointIndex = -1;
	int cacheFrictionPatchIndex = -1;
	int cacheFrictionAnchorIndex = -1;
};

// -----------------------------------------------------------------------------
// Contact frame construction
// -----------------------------------------------------------------------------

// Contact rows are expressed in a tiny contact frame: X/Y are tangents and Z is
// the normal direction solved by the PGS normal row.
// Build an orthonormal contact frame whose +Z axis is the contact normal. If
// tangentHintWorld is usable, contact-frame +X follows that hint projected onto
// the tangent plane; otherwise +X is any stable perpendicular direction.
// The returned matrix rotates vectors from contact frame into world frame.
inline Mat3 buildContactToWorldR(const Vec3& normalWorld,
								 const Vec3& tangentHintWorld = Vec3::Zero()) {
	const Vec3 z = normalizedOrZero(normalWorld);
	if (z.squaredNorm() == 0.0f) {
		return Mat3::Identity();
	}

	// Prefer a tangent aligned with current slip velocity when possible. This
	// makes cached tangent impulses project more predictably frame to frame.
	Vec3 x = tangentHintWorld - z * dot(z, tangentHintWorld);
	if (x.squaredNorm() <= 1.0e-4f) {
		const Vec3 fallback = (std::abs(z.z()) < 0.9f)
								  ? Vec3(0.0f, 0.0f, 1.0f)
								  : Vec3(1.0f, 0.0f, 0.0f);
		x = cross(fallback, z);
	}

	x = normalizedOrZero(x);
	const Vec3 y = cross(z, x);

	Mat3 contactToWorldR = Mat3::Identity();
	contactToWorldR.col(0) = x;
	contactToWorldR.col(1) = y;
	contactToWorldR.col(2) = z;
	return contactToWorldR;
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
										  const Vec3& pointWorld,
										  const Mat3& contactToWorldR) {
	Mat3 K = Mat3::Zero();

	// K maps a contact-space impulse to the contact-point velocity change caused
	// by both linear and angular response of this rigid body.
	const Mat3 worldToContactR = contactToWorldR.transpose();
	const Vec3 r = pointWorld - body.position;

	// Probe one unit impulse along each contact axis. The resulting point
	// velocity changes become the columns of K.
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

inline Mat3 computeArticulationLinkEffectiveMass(ABAWorld& articulation,
												 int linkId,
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

inline Mat3 computeBodyEffectiveMass(const ContactBody& body,
									 const Vec3& pointWorld,
									 const Mat3& contactToWorldR) {
	switch (body.type) {
		case ContactBodyType::Static:
			return Mat3::Zero();

		case ContactBodyType::RigidBody:
			return computeRigidBodyEffectiveMass(*body.rigid, pointWorld,
												 contactToWorldR);

		case ContactBodyType::ArticulationLink:
			return computeArticulationLinkEffectiveMass(*body.articulation, body.linkId,
														pointWorld, contactToWorldR);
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
	// The contact frame is rebuilt during preparation so its tangent axes can
	// follow the current relative motion while Z remains the collision normal.
	const Vec3 velocityA =
		bodyPointVelocityWorld(contact.bodyA, contact.pointWorld);
	const Vec3 velocityB =
		bodyPointVelocityWorld(contact.bodyB, contact.pointWorld);
	contact.contactToWorldR =
		buildContactToWorldR(contact.normalWorld, velocityA - velocityB);

	const Mat3 K =
		computeBodyEffectiveMass(contact.bodyA, contact.pointWorld,
								 contact.contactToWorldR) +
		computeBodyEffectiveMass(contact.bodyB, contact.pointWorld,
								 contact.contactToWorldR);
	contact.effectiveInvMassContact = K;

	// The normal row uses the Z axis of the contact frame, so its scalar
	// effective inverse mass is K's normal-normal entry.
	contact.effectiveInvMass = K(CONTACT_NORMAL_AXIS, CONTACT_NORMAL_AXIS);

	// Baumgarte turns penetration depth into a target separating velocity. The
	// slop prevents tiny overlaps from generating jittery correction impulses.
	if (dt > 0.0f) {
		contact.bias =
			baumgarte * std::max(contact.penetration - penetrationSlop, 0.0f) / dt;
	} else {
		contact.bias = 0.0f;
	}
}

inline Vec3 relativeContactVelocityContact(const ContactPoint& contact) {
	const Vec3 velocityA =
		bodyPointVelocityWorld(contact.bodyA, contact.pointWorld);
	const Vec3 velocityB =
		bodyPointVelocityWorld(contact.bodyB, contact.pointWorld);
	const Vec3 relativeWorld = velocityA - velocityB;
	return contact.contactToWorldR.transpose() * relativeWorld;
}

inline float relativeNormalVelocity(const ContactPoint& contact) {
	return relativeContactVelocityContact(contact).z();
}

// -----------------------------------------------------------------------------
// PGS lambda updates
// -----------------------------------------------------------------------------

inline float updateNormalLambda(ContactPoint& contact) {
	const float oldLambda = contact.lambda;

	float correctiveDeltaLambda = 0.0f;
	if (contact.effectiveInvMass > 1e-8f) {
		// Solve one scalar row:
		//   K * deltaLambda + currentNormalVelocity = bias
		// so:
		//   deltaLambda = (bias - currentNormalVelocity) / K
		const float currentNormalVelocity = relativeNormalVelocity(contact);
		correctiveDeltaLambda =
			(contact.bias - currentNormalVelocity) / contact.effectiveInvMass;
	}

	// Accumulated normal impulse is unilateral: contacts can push, not pull.
	contact.lambda = std::max(0.0f, oldLambda + correctiveDeltaLambda);
	return contact.lambda - oldLambda;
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
	const float oldLambda0 = contact.tangentLambda0;
	const float oldLambda1 = contact.tangentLambda1;

	if (contact.lambda <= 0.0f) {
		contact.tangentLambda0 = 0.0f;
		contact.tangentLambda1 = 0.0f;
		return Vec3(-oldLambda0, -oldLambda1, 0.0f);
	}

	const Vec3 velocityContact = relativeContactVelocityContact(contact);
	const Mat3& K = contact.effectiveInvMassContact;

	// The simple friction path solves the two tangent rows independently using
	// the diagonal of K. This is approximate but easy to inspect.
	const float tangent0EffectiveInvMass =
		K(CONTACT_TANGENT0_AXIS, CONTACT_TANGENT0_AXIS);
	const float tangent1EffectiveInvMass =
		K(CONTACT_TANGENT1_AXIS, CONTACT_TANGENT1_AXIS);

	float deltaLambda0 = 0.0f;
	if (tangent0EffectiveInvMass > 1e-8f) {
		deltaLambda0 =
			-velocityContact.x() / tangent0EffectiveInvMass;
	}

	float deltaLambda1 = 0.0f;
	if (tangent1EffectiveInvMass > 1e-8f) {
		deltaLambda1 =
			-velocityContact.y() / tangent1EffectiveInvMass;
	}

	const float proposed0 = oldLambda0 + deltaLambda0;
	const float proposed1 = oldLambda1 + deltaLambda1;

	const float staticLimit = std::max(0.0f, contact.muStatic * contact.lambda);
	const float dynamicLimit = std::max(0.0f, contact.muDynamic * contact.lambda);

	contact.tangentLambda0 =
		clampPGSFrictionImpulse(proposed0, staticLimit, dynamicLimit);
	contact.tangentLambda1 =
		clampPGSFrictionImpulse(proposed1, staticLimit, dynamicLimit);

	return Vec3(contact.tangentLambda0 - oldLambda0,
				contact.tangentLambda1 - oldLambda1, 0.0f);
}

// -----------------------------------------------------------------------------
// Impulse application
// -----------------------------------------------------------------------------

inline void applyBodyImpulse(ContactBody& body, const Vec3& pointWorld,
							 const Mat3& contactToWorldR,
							 const Vec3& impulseContact) {
	switch (body.type) {
		case ContactBodyType::Static:
			return;

		case ContactBodyType::RigidBody: {
			const Vec3 impulseWorld = contactToWorldR * impulseContact;
			const Vec3 r = pointWorld - body.rigid->position;
			body.rigid->applyImpulse(impulseWorld, r);
			body.rigid->computeAuxiliaries();
			return;
		}

		case ContactBodyType::ArticulationLink: {
			// ABA consumes spatial impulses in link-local coordinates, so convert
			// the contact impulse through the contact-to-link spatial transform.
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

inline void applyContactImpulse(ContactPoint& contact,
								const Vec3& impulseContact) {
	applyBodyImpulse(contact.bodyA, contact.pointWorld, contact.contactToWorldR,
					 impulseContact);
	applyBodyImpulse(contact.bodyB, contact.pointWorld, contact.contactToWorldR,
					 -impulseContact);
}

inline void applyNormalContactImpulse(ContactPoint& contact, float deltaLambda) {
	applyContactImpulse(contact, Vec3(0.0f, 0.0f, deltaLambda));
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
