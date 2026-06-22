#pragma once

#include "config.h"
#include "contact_manifold.h"
#include "contact_resolution.h"

/*
PGS is the simple sequential impulse solver used by the examples. It solves
normal impulses at contact points, solves friction at persistent manifold
anchors, and writes solved impulses back to the manifold cache for warm starting
next frame.
*/

struct ContactSolverSettings {
	int positionIterations = SOLVER_POSITION_ITERATIONS;
	int velocityIterations = SOLVER_VELOCITY_ITERATIONS;
	float baumgarte = BAUMGARTE;
	float penetrationSlop = PENETRATION_SLOP;
};

struct ContactSolveState {
	std::vector<FrictionAnchorSolverRow> frictionRows;
};

inline ContactSolveState prepareContactSolve(ContactManifoldCache& manifolds,
    std::vector<ContactPoint>& contacts,
    float dt,
    const ContactSolverSettings& settings) {
	manifolds.updateContacts(contacts);
	prepareContactPoints(contacts, dt, settings.baumgarte, settings.penetrationSlop);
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
		const Vec3 deltaFrictionLambda = updateFrictionLambda(row.contact);
		applyContactImpulse(row.contact, deltaFrictionLambda);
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
