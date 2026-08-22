#pragma once

#include <cassert>
#include <cmath>

#include "collision.h"
#include "config.h"
#include "contact_manifold.h"
#include "contact_resolution.h"
#include "joint_drive.h"
#include "joint_friction.h"
#include "joint_limit.h"
#include "joint_velocity_limit.h"

/*
PGS solves one constraint row at a time and immediately exposes each velocity
change to the rows that follow. Contact normals, friction anchors, joint drives,
joint friction, and joint position/velocity limits share the same iteration loop.
*/

struct PGSSolveState {
	std::vector<FrictionAnchorSolverRow> frictionRows;
	ImplicitDriveState jointDrives;
	JointFrictionState jointFriction;
	JointLimitState jointLimits;
	JointVelocityLimitState jointVelocityLimits;
	Eigen::VectorXf velocityBeforeConstraints;
};

struct PGSSolveResult {
	Eigen::VectorXf postPositionPhaseJointVelocities;
	Vec3 postPositionPhaseLinearVelocity = Vec3::Zero();
	Vec3 postPositionPhaseAngularVelocity = Vec3::Zero();
};

enum class StepStatus {
	Ok = 0,
	NonFiniteState = 1,
};

enum class ContactSolveGroup {
	Dynamic,
	Static,
};

inline ContactSolveGroup contactSolveGroup(const ContactPoint& contact) {
	return contact.bodyA.type == ContactBodyType::Static
			|| contact.bodyB.type == ContactBodyType::Static
		? ContactSolveGroup::Static
		: ContactSolveGroup::Dynamic;
}

inline bool sameContactPatch(const ContactPoint& a, const ContactPoint& b) {
	return a.cacheManifoldIndex >= 0 && a.cacheFrictionPatchIndex >= 0
		&& a.cacheManifoldIndex == b.cacheManifoldIndex
		&& a.cacheFrictionPatchIndex == b.cacheFrictionPatchIndex;
}

inline std::vector<FrictionAnchorSolverRow> prepareContactSolve(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	float dt,
	const PGSSolverSettings& settings) {
	manifolds.updateContacts(contacts);
	prepareContactPoints(contacts,
		dt,
		settings.contactBaumgarte,
		settings.contactPenetrationSlop,
		settings.restitutionVelocityThreshold,
		settings.maximumDepenetrationVelocity);
	manifolds.applyNormalWarmStart(contacts);

	std::vector<FrictionAnchorSolverRow> frictionRows =
		manifolds.createFrictionAnchorSolverRows(contacts, dt);
	manifolds.applyFrictionAnchorWarmStart(frictionRows);
	return frictionRows;
}

inline void solveFrictionAnchorRow(FrictionAnchorSolverRow& row) {
	row.staticFrictionBroken = false;
	const Vec3 deltaFrictionLambda0 = updateFrictionLambda(row.contact,
		row.contact.tangent0World,
		row.contact.frictionBias0,
		row.contact.frictionLambda0,
		row.staticFrictionBroken);
	applyContactImpulse(row.contact, deltaFrictionLambda0);

	const Vec3 deltaFrictionLambda1 = updateFrictionLambda(row.contact,
		row.contact.tangent1World,
		row.contact.frictionBias1,
		row.contact.frictionLambda1,
		row.staticFrictionBroken);
	applyContactImpulse(row.contact, deltaFrictionLambda1);
}

inline void solveContactGroup(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	std::vector<FrictionAnchorSolverRow>& frictionRows,
	ContactSolveGroup group) {
	int patchStart = 0;
	while (patchStart < static_cast<int>(contacts.size())) {
		int patchEnd = patchStart + 1;
		while (patchEnd < static_cast<int>(contacts.size())
			&& sameContactPatch(contacts[patchStart], contacts[patchEnd])) {
			++patchEnd;
		}

		const ContactPoint& firstContact = contacts[patchStart];
		if (contactSolveGroup(firstContact) == group) {
			for (int contactIndex = patchStart; contactIndex < patchEnd; ++contactIndex) {
				ContactPoint& contact = contacts[contactIndex];
				const float deltaLambda = updateNormalLambda(contact);
				applyContactImpulse(contact, contact.normalWorld * deltaLambda);
			}

			for (FrictionAnchorSolverRow& row : frictionRows) {
				if (row.manifoldIndex == firstContact.cacheManifoldIndex
					&& row.patchIndex == firstContact.cacheFrictionPatchIndex) {
					manifolds.refreshFrictionAnchorNormalLambda(row, contacts);
					solveFrictionAnchorRow(row);
				}
			}
		}

		patchStart = patchEnd;
	}
}

inline PGSSolveState preparePGSSolve(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	float dt,
	const PGSSolverSettings& settings) {
	PGSSolveState state;
	state.velocityBeforeConstraints = Eigen::VectorXf::Zero(articulation.dofCount());
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			state.velocityBeforeConstraints(joint.dofOffset + localDof) = joint.qd[localDof];
		}
	}

	const ABAScratch scratch = prepareABAScratch(articulation);
	updateArticulationLinkCfm(articulation, scratch);
	state.jointDrives = prepareImplicitDrive(articulation, dt, scratch);
	state.jointFriction = prepareJointFriction(articulation, dt, scratch);
	state.jointLimits = prepareJointLimits(articulation, scratch);
	state.jointVelocityLimits = prepareJointVelocityLimits(articulation, scratch);
	state.frictionRows = prepareContactSolve(manifolds, contacts, dt, settings);
	return state;
}

inline void solvePGSIteration(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	PGSSolveState& state,
	float dt,
	bool velocityIteration,
	const PGSSolverSettings& settings) {
	// PhysX grasping order applies joint targets before dynamic and static contacts.
	solveImplicitDriveIteration(articulation, state.jointDrives);
	solveJointFrictionIteration(articulation, state.jointFriction);
	solveJointLimitIteration(
		articulation, state.jointLimits, dt, velocityIteration, settings.jointLimitErp);
	solveContactGroup(manifolds, contacts, state.frictionRows, ContactSolveGroup::Dynamic);
	solveContactGroup(manifolds, contacts, state.frictionRows, ContactSolveGroup::Static);
	solveJointVelocityLimitIteration(articulation, state.jointVelocityLimits);
}

inline void beginVelocityPhase(std::vector<ContactPoint>& contacts, PGSSolveState& state) {
	for (ContactPoint& contact : contacts) {
		contact.normalTargetVelocity = contact.restitutionTargetVelocity > 0.0f
			? contact.restitutionTargetVelocity
			: std::min(contact.bias, 0.0f);
	}
	for (FrictionAnchorSolverRow& row : state.frictionRows) {
		row.contact.frictionBias0 = 0.0f;
		row.contact.frictionBias1 = 0.0f;
	}
}

inline void finishPGSSolve(ContactManifoldCache& manifolds,
	const std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	const PGSSolveState& state,
	float dt) {
	// Finish contact solve.
	manifolds.finishFrame(contacts, state.frictionRows);
	if (dt <= 0.0f || state.velocityBeforeConstraints.size() != articulation.dofCount()) {
		return;
	}
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			joint.setAcceleration(localDof,
				joint.qdd[localDof]
					+ (joint.qd[localDof] - state.velocityBeforeConstraints(globalDof)) / dt);
		}
	}
	articulation.updateKinematics();
}

// Solve prepared contacts and articulation-internal rows without advancing poses.
inline PGSSolveResult solvePGSConstraints(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	float dt,
	const PGSSolverSettings& settings = {},
	const RigidBody* rigidBody = nullptr) {
	assert(settings.positionIterations >= 1);
	assert(settings.velocityIterations >= 1);
	PGSSolveState state = preparePGSSolve(manifolds, contacts, articulation, dt, settings);
	PGSSolveResult result;

	for (int iteration = 0; iteration < settings.positionIterations; ++iteration) {
		solvePGSIteration(manifolds, contacts, articulation, state, dt, false, settings);
	}

	// Position iterations produce the velocities used to advance poses.
	result.postPositionPhaseJointVelocities = Eigen::VectorXf::Zero(articulation.dofCount());
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			result.postPositionPhaseJointVelocities(joint.dofOffset + localDof) =
				joint.qd[localDof];
		}
	}
	if (rigidBody != nullptr) {
		result.postPositionPhaseLinearVelocity = rigidBody->linearVelocity;
		result.postPositionPhaseAngularVelocity = rigidBody->angularVelocity;
	}

	beginVelocityPhase(contacts, state);
	for (int iteration = 0; iteration < settings.velocityIterations; ++iteration) {
		solvePGSIteration(manifolds, contacts, articulation, state, dt, true, settings);
	}

	finishPGSSolve(manifolds, contacts, articulation, state, dt);
	return result;
}

inline bool finiteArticulationState(const Articulation& articulation) {
	if (!articulation.basePoseWorld.p.allFinite()
		|| !articulation.basePoseWorld.q.coeffs().allFinite()) {
		return false;
	}
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		if (!link.poseWorld.p.allFinite() || !link.poseWorld.q.coeffs().allFinite()
			|| !link.twistLocal.allFinite() || !joint.qQuat.coeffs().allFinite()) {
			return false;
		}
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (!std::isfinite(joint.q[localDof]) || !std::isfinite(joint.qd[localDof])
				|| !std::isfinite(joint.qdd[localDof]) || !std::isfinite(joint.tau[localDof])
				|| !std::isfinite(joint.targetQ[localDof])
				|| !std::isfinite(joint.targetQd[localDof])) {
				return false;
			}
		}
	}
	return true;
}

inline bool finiteRigidBodyState(const RigidBody& body) {
	return body.position.allFinite() && body.orientation.coeffs().allFinite()
		&& body.linearMomentum.allFinite() && body.angularMomentum.allFinite()
		&& std::isfinite(body.inverseMass) && body.inverseInertiaBody.allFinite()
		&& body.linearVelocity.allFinite() && body.angularVelocity.allFinite()
		&& body.I_inv.allFinite() && body.forceAccum.allFinite() && body.torqueAccum.allFinite();
}

inline bool finiteContactState(const std::vector<ContactPoint>& contacts) {
	for (const ContactPoint& contact : contacts) {
		if (!contact.pointBWorld.allFinite() || !std::isfinite(contact.normalLambda)) {
			return false;
		}
	}
	return true;
}

inline void clearTransientState(
	ContactManifoldCache& manifolds, Articulation& articulation, RigidBody& rigidBody) {
	manifolds.clear();
	rigidBody.clearAccumulators();
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			joint.setAcceleration(localDof, 0.0f);
			joint.setAppliedForce(localDof, 0.0f);
		}
	}
}

// Advance one articulation and one rigid body on the ground.
// Integrate velocities before PGS constraints and poses afterward.
inline StepStatus stepPGS(ContactManifoldCache& manifolds,
	Articulation& articulation,
	RigidBody& rigidBody,
	const SimulationSettings& settings = {}) {
	const float dt = settings.physicsDt;
	const Vec3& gravity = settings.gravity;
	manifolds.settings = settings.contactManifold;
	preScaleJointVelocitiesToLimits(articulation);
	rigidBody.updateDerivedQuantities();

	rigidBody.applyForce(rigidBody.properties.mass * gravity);
	Eigen::VectorXf appliedForces = Eigen::VectorXf::Zero(articulation.dofCount());
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			appliedForces(joint.dofOffset + localDof) = joint.tau[localDof];
		}
	}

	const ABAScratch scratch = prepareABAScratch(articulation);
	const Eigen::VectorXf accelerations =
		forwardDynamicsABA(articulation, appliedForces, gravity, scratch);
	articulation.integrateJointVelocities(accelerations, dt);
	rigidBody.integrateVelocities(dt, settings.rigidBodyMomentumDampingRate);
	articulation.updateKinematics();

	std::vector<CollisionCandidatePair> candidatePairs;
	generateCandidatePairs(&articulation, &rigidBody, candidatePairs);
	std::vector<ContactPoint> contacts;
	generateCandidatePairContacts(candidatePairs, contacts, settings.groundMaterial);
	const PGSSolveResult solveResult =
		solvePGSConstraints(manifolds, contacts, articulation, dt, settings.pgs, &rigidBody);

	// Integrate positions with position phase velocities, not velocity phase velocities.
	articulation.integrateJointPositions(dt, solveResult.postPositionPhaseJointVelocities);
	rigidBody.integratePose(dt,
		solveResult.postPositionPhaseLinearVelocity,
		solveResult.postPositionPhaseAngularVelocity);
	articulation.updateKinematics();

	rigidBody.clearAccumulators();
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			joint.setAppliedForce(localDof, 0.0f);
		}
	}
	return finiteArticulationState(articulation) && finiteRigidBodyState(rigidBody)
			&& finiteContactState(contacts)
		? StepStatus::Ok
		: StepStatus::NonFiniteState;
}
