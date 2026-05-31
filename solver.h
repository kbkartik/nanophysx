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

inline void solvePGSContacts(ContactManifoldCache& manifolds,
    std::vector<ContactPoint>& contacts,
    float dt,
    int iterations,
    float baumgarte = BAUMGARTE,
    float penetrationSlop = PENETRATION_SLOP) {
	manifolds.updateContacts(contacts);
	prepareContactPoints(contacts, dt, baumgarte, penetrationSlop);
	manifolds.applyNormalWarmStart(contacts);

	std::vector<FrictionAnchorSolverRow> frictionAnchorRows =
	    manifolds.createFrictionAnchorSolverRows(contacts, dt);
	manifolds.applyFrictionAnchorWarmStart(frictionAnchorRows);

	for (int iter = 0; iter < iterations; ++iter) {
		for (ContactPoint& contact : contacts) {
			const float deltaLambda = updateNormalLambda(contact);
			applyContactImpulse(contact, contact.normalWorld * deltaLambda);
		}

		manifolds.refreshFrictionAnchorNormalLambdas(frictionAnchorRows, contacts);
		for (FrictionAnchorSolverRow& solveRow : frictionAnchorRows) {
			const Vec3 deltaFrictionLambda = updateFrictionLambda(solveRow.contact);
			applyContactImpulse(solveRow.contact, deltaFrictionLambda);
		}
	}

	manifolds.finishFrame(contacts, frictionAnchorRows);
}
