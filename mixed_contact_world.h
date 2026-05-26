// =============================================================================
// mixed_contact_world.h - ABA articulation + rigid boxes contact world
// =============================================================================
// This world gathers all contact rows into one PGS solve:
//   - articulation links vs ground
//   - rigid boxes vs ground
//   - articulation links vs rigid boxes
// =============================================================================
#pragma once

#include <algorithm>
#include <vector>

#include "aba.h"
#include "collision.h"
#include "contact_manifold.h"
#include "rigidbody.h"
#include "solver.h"

struct MixedRigidPoseState {
	Vec3 position = Vec3::Zero();
	Quat orientation = Quat::Identity();
};

struct MixedContactStats {
	int totalContacts = 0;
	int abaGroundContacts = 0;
	int boxGroundContacts = 0;
	int abaBoxContacts = 0;
};

struct MixedContactDiagnostics {
	float maxPenetration = 0.0f;
	float totalLambda = 0.0f;
	float maxLambda = 0.0f;
	float abaGroundLambda = 0.0f;
	float boxGroundLambda = 0.0f;
	float abaBoxLambda = 0.0f;
	float abaGroundMaxPenetration = 0.0f;
	float boxGroundMaxPenetration = 0.0f;
	float abaBoxMaxPenetration = 0.0f;
	float totalFrictionImpulse = 0.0f;
	float maxFrictionImpulse = 0.0f;
	int frictionPatchCount = 0;
	int frictionAnchorCount = 0;
	float firstBoxLinearMomentumNorm = 0.0f;
	float firstBoxVerticalVelocity = 0.0f;
	float lastJointQd = 0.0f;
};

inline bool isBodyStatic(const ContactBody& body) {
	return body.type == ContactBodyType::Static;
}

inline bool isBodyRigid(const ContactBody& body) {
	return body.type == ContactBodyType::RigidBody;
}

inline bool isBodyArticulationLink(const ContactBody& body) {
	return body.type == ContactBodyType::ArticulationLink;
}

inline bool isRigidGroundContact(const ContactPoint& contact) {
	return (isBodyRigid(contact.bodyA) && isBodyStatic(contact.bodyB)) ||
		   (isBodyStatic(contact.bodyA) && isBodyRigid(contact.bodyB));
}

inline bool isArticulationGroundContact(const ContactPoint& contact) {
	return (isBodyArticulationLink(contact.bodyA) && isBodyStatic(contact.bodyB)) ||
		   (isBodyStatic(contact.bodyA) && isBodyArticulationLink(contact.bodyB));
}

inline bool isArticulationRigidContact(const ContactPoint& contact) {
	return (isBodyArticulationLink(contact.bodyA) && isBodyRigid(contact.bodyB)) ||
		   (isBodyRigid(contact.bodyA) && isBodyArticulationLink(contact.bodyB));
}

struct MixedContactWorld {
	Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);
	ABAWorld articulation;
	std::vector<RigidBody> boxes;
	ContactManifoldCache contactManifoldCache;
	MixedContactStats lastStats;
	MixedContactDiagnostics lastDiagnostics;
	float staticFriction = STATIC_FRICTION;
	float dynamicFriction = DYNAMIC_FRICTION;

	void addBox(const RigidBody& box) { boxes.push_back(box); }

	void updateStats(const std::vector<ContactPoint>& contacts) {
		// Stats are intentionally cheap counters for tests and CSV logging.
		lastStats = {};
		for (const ContactPoint& contact : contacts) {
			if (isArticulationGroundContact(contact)) {
				++lastStats.abaGroundContacts;
			} else if (isRigidGroundContact(contact)) {
				++lastStats.boxGroundContacts;
			} else if (isArticulationRigidContact(contact)) {
				++lastStats.abaBoxContacts;
			}
		}
		lastStats.totalContacts = static_cast<int>(contacts.size());
	}

	std::vector<ContactPoint> generateContacts() {
		std::vector<ContactPoint> contacts;

		// All contact generators emit the same ContactPoint rows, so rigid and
		// articulated contacts can be solved together.
		generateAbaGroundContacts(&articulation, contacts);

		for (RigidBody& box : boxes) {
			if (box.inverseMass > 0.0f) {
				generateBoxGroundContacts(&box, contacts);
			}
			generateAbaBoxContacts(&articulation, &box, contacts);
		}

		for (ContactPoint& contact : contacts) {
			contact.muStatic = staticFriction;
			contact.muDynamic = dynamicFriction;
		}

		updateStats(contacts);
		return contacts;
	}

	void updateDiagnostics(const std::vector<ContactPoint>& contacts) {
		// Diagnostics summarize the solved rows after PGS has written lambdas back
		// into the contacts.
		lastDiagnostics = {};

		for (const ContactPoint& contact : contacts) {
			lastDiagnostics.maxPenetration =
				std::max(lastDiagnostics.maxPenetration, contact.penetration);
			lastDiagnostics.totalLambda += contact.normalLambda;
			lastDiagnostics.maxLambda =
				std::max(lastDiagnostics.maxLambda, contact.normalLambda);

			if (isArticulationGroundContact(contact)) {
				lastDiagnostics.abaGroundLambda += contact.normalLambda;
				lastDiagnostics.abaGroundMaxPenetration = std::max(
					lastDiagnostics.abaGroundMaxPenetration, contact.penetration);
			} else if (isRigidGroundContact(contact)) {
				lastDiagnostics.boxGroundLambda += contact.normalLambda;
				lastDiagnostics.boxGroundMaxPenetration = std::max(
					lastDiagnostics.boxGroundMaxPenetration, contact.penetration);
			} else if (isArticulationRigidContact(contact)) {
				lastDiagnostics.abaBoxLambda += contact.normalLambda;
				lastDiagnostics.abaBoxMaxPenetration =
					std::max(lastDiagnostics.abaBoxMaxPenetration, contact.penetration);
			}
		}

		for (const ContactManifold& manifold : contactManifoldCache.manifolds) {
			lastDiagnostics.frictionPatchCount +=
				static_cast<int>(manifold.frictionPatches.size());
			for (const CachedFrictionPatch& patch : manifold.frictionPatches) {
				lastDiagnostics.frictionAnchorCount += patch.anchorCount;
				for (int anchorIndex = 0; anchorIndex < patch.anchorCount;
					 ++anchorIndex) {
					const float impulse =
						patch.anchors[anchorIndex].tangentImpulseWorld.norm();
					lastDiagnostics.totalFrictionImpulse += impulse;
					lastDiagnostics.maxFrictionImpulse =
						std::max(lastDiagnostics.maxFrictionImpulse, impulse);
				}
			}
		}

		if (!boxes.empty()) {
			const RigidBody& box = boxes[0];
			lastDiagnostics.firstBoxLinearMomentumNorm = box.linearMomentum.norm();
			lastDiagnostics.firstBoxVerticalVelocity = box.linearVelocity.z();
		}

		if (articulation.dofCount() > 0) {
			lastDiagnostics.lastJointQd =
				articulation.joints[articulation.dofCount() - 1].qd;
		}
	}

	void step(float dt, int solverIterations = SOLVER_ITERATIONS,
			  float baumgarte = BAUMGARTE,
			  float penetrationSlop = PENETRATION_SLOP) {
		articulation.gravity = gravity;

		const int n = articulation.dofCount();
		Eigen::VectorXf qStart = Eigen::VectorXf::Zero(n);
		Eigen::VectorXf qdStart = Eigen::VectorXf::Zero(n);
		for (int i = 0; i < n; ++i) {
			qStart(i) = articulation.joints[i].q;
			qdStart(i) = articulation.joints[i].qd;
		}

		std::vector<MixedRigidPoseState> boxStartPoses(boxes.size());
		for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
			boxStartPoses[i].position = boxes[i].position;
			boxStartPoses[i].orientation = boxes[i].orientation;
		}

		for (RigidBody& box : boxes) {
			if (box.inverseMass > 0.0f) {
				box.applyForce(gravity * box.mass);
			}
		}

		const Eigen::VectorXf tau = articulation.buildAppliedTau();
		const Eigen::VectorXf qdd =
			articulation.forwardDynamicsABA(qStart, qdStart, tau);
		articulation.integrateJointVelocities(qdd, dt);

		for (RigidBody& box : boxes) {
			box.integrateVelocities(dt);
		}

		// Predict poses for collision detection. The PGS solve below writes contact
		// impulses into rigid momenta and articulation joint velocities.
		articulation.integrateJointPositions(dt);
		articulation.forwardKinematics();
		articulation.computeLinkVelocities();
		for (RigidBody& box : boxes) {
			box.integratePosition(dt);
		}

		std::vector<ContactPoint> contacts = generateContacts();
		solvePGSContacts(contactManifoldCache, contacts, dt, solverIterations,
						 baumgarte, penetrationSlop);
		updateStats(contacts);
		updateDiagnostics(contacts);

		// Rewind only configuration/poses. Keep corrected velocities and momenta.
		// This avoids double-advancing positions while preserving the impulse
		// solve.
		for (int i = 0; i < n; ++i) {
			articulation.joints[i].q = qStart(i);
		}
		articulation.forwardKinematics();
		articulation.computeLinkVelocities();

		for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
			boxes[i].position = boxStartPoses[i].position;
			boxes[i].orientation = boxStartPoses[i].orientation;
			boxes[i].computeAuxiliaries();
		}

		// Advance final poses once from the frame-start configuration using the
		// velocities corrected by the contact solve.
		articulation.integrateJointPositions(dt);
		articulation.forwardKinematics();
		articulation.computeLinkVelocities();
		for (RigidBody& box : boxes) {
			box.integratePosition(dt);
		}

		for (RigidBody& box : boxes) {
			box.clearAccumulators();
		}
	}
};
