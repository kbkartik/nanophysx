#pragma once

#include "collision.h"
#include "config.h"
#include "contact_manifold.h"
#include "contact_resolution.h"
#include "joint_drive.h"
#include "joint_limit.h"

/*
PGS solves one constraint row at a time and immediately exposes each velocity
change to the rows that follow. Contact normals, friction anchors, joint drives,
and joint limits therefore share the same iteration loop.
*/

struct PGSSolverSettings {
	int positionIterations = SOLVER_POSITION_ITERATIONS;
	int velocityIterations = SOLVER_VELOCITY_ITERATIONS;
	float contactBaumgarte = BAUMGARTE;
	float contactPenetrationSlop = PENETRATION_SLOP;
	float jointLimitErp = JOINT_LIMIT_ERP;
};

struct ContactSolveState {
	std::vector<FrictionAnchorSolverRow> frictionRows;
};

struct PGSSolveState {
	ContactSolveState contacts;
	ImplicitDriveState jointDrives;
	JointLimitState jointLimits;
	Eigen::VectorXf velocityBeforeConstraints;
};

inline ContactSolveState prepareContactSolve(ContactManifoldCache& manifolds,
    std::vector<ContactPoint>& contacts,
    float dt,
    const PGSSolverSettings& settings) {
	manifolds.updateContacts(contacts);
	prepareContactPoints(contacts, dt, settings.contactBaumgarte, settings.contactPenetrationSlop);
	manifolds.applyNormalWarmStart(contacts);

	ContactSolveState state;
	state.frictionRows = manifolds.createFrictionAnchorSolverRows(contacts, dt);
	manifolds.applyFrictionAnchorWarmStart(state.frictionRows);
	return state;
}

inline void solveContactIteration(ContactManifoldCache& manifolds,
    std::vector<ContactPoint>& contacts,
    ContactSolveState& state) {
	for (ContactPoint& contact : contacts) {
		const float deltaLambda = updateNormalLambda(contact);
		applyContactImpulse(contact, contact.normalWorld * deltaLambda);
	}

	manifolds.refreshFrictionAnchorNormalLambdas(state.frictionRows, contacts);
	for (FrictionAnchorSolverRow& row : state.frictionRows) {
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
}

inline void beginVelocityPhase(std::vector<ContactPoint>& contacts, ContactSolveState& state) {
	for (ContactPoint& contact : contacts) {
		contact.normalTargetVelocity = contact.restitutionTargetVelocity;
	}
	for (FrictionAnchorSolverRow& row : state.frictionRows) {
		row.contact.frictionBias0 = 0.0f;
		row.contact.frictionBias1 = 0.0f;
	}
}

inline void finishContactSolve(ContactManifoldCache& manifolds,
    const std::vector<ContactPoint>& contacts,
    const ContactSolveState& state) {
	manifolds.finishFrame(contacts, state.frictionRows);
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
	state.jointDrives = prepareImplicitDrive(articulation, dt, scratch);
	state.jointLimits = prepareJointLimits(articulation, scratch);
	state.contacts = prepareContactSolve(manifolds, contacts, dt, settings);
	return state;
}

inline void solvePGSIteration(ContactManifoldCache& manifolds,
    std::vector<ContactPoint>& contacts,
    Articulation& articulation,
    PGSSolveState& state,
    float dt,
    bool velocityIteration,
    const PGSSolverSettings& settings) {
	solveContactIteration(manifolds, contacts, state.contacts);
	solveImplicitDriveIteration(articulation, state.jointDrives);
	solveJointLimitIteration(
	    articulation, state.jointLimits, dt, velocityIteration, settings.jointLimitErp);
}

inline void beginVelocityPhase(std::vector<ContactPoint>& contacts, PGSSolveState& state) {
	beginVelocityPhase(contacts, state.contacts);
}

inline void finishPGSSolve(ContactManifoldCache& manifolds,
    const std::vector<ContactPoint>& contacts,
    Articulation& articulation,
    const PGSSolveState& state,
    float dt) {
	finishContactSolve(manifolds, contacts, state.contacts);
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
inline void solvePGSConstraints(ContactManifoldCache& manifolds,
    std::vector<ContactPoint>& contacts,
    Articulation& articulation,
    float dt,
    const PGSSolverSettings& settings = {}) {
	PGSSolveState state = preparePGSSolve(manifolds, contacts, articulation, dt, settings);

	for (int iteration = 0; iteration < settings.positionIterations; ++iteration) {
		solvePGSIteration(manifolds, contacts, articulation, state, dt, false, settings);
	}

	beginVelocityPhase(contacts, state);
	for (int iteration = 0; iteration < settings.velocityIterations; ++iteration) {
		solvePGSIteration(manifolds, contacts, articulation, state, dt, true, settings);
	}

	finishPGSSolve(manifolds, contacts, articulation, state, dt);
}

// Advance the fixed first scene: one articulation, one rigid box, and z = 0 ground.
inline void stepArticulationBoxGroundPGS(ContactManifoldCache& manifolds,
    Articulation& articulation,
    RigidBody& box,
    std::vector<ContactPoint>& contacts,
    float dt,
    const Vec3& gravity = Vec3(0.0f, 0.0f, GRAVITY_ACCELERATION),
    const PGSSolverSettings& settings = {}) {
	articulation.updateKinematics();
	box.computeAuxiliaries();

	box.applyForce(box.properties.mass * gravity);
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
	box.integrateVelocities(dt);
	articulation.updateKinematics();

	std::vector<CollisionCandidatePair> candidatePairs;
	generateArticulationBoxGroundCandidatePairs(&articulation, &box, candidatePairs);
	contacts.clear();
	generateCandidatePairContacts(candidatePairs, contacts);
	solvePGSConstraints(manifolds, contacts, articulation, dt, settings);

	articulation.integrateJointPositions(dt);
	box.integratePosition(dt);
	articulation.updateKinematics();
	box.computeAuxiliaries();

	box.clearAccumulators();
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			joint.setAppliedForce(localDof, 0.0f);
		}
	}
}
