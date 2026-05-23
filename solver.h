#pragma once

#include "contact_manifold.h"
#include "contact_resolution.h"
#include "solver_config.h"

// -----------------------------------------------------------------------------
// Public contact solver entrypoint.
//
// PGS is the simple sequential impulse solver used by the examples. It solves
// normal impulses at contact points, solves friction at persistent manifold
// anchors, and writes the solved impulses back to the manifold cache for warm
// starting next frame.
// -----------------------------------------------------------------------------

inline void solvePGSContacts(
	ContactManifoldCache& manifolds, std::vector<ContactPoint>& contacts, float dt,
	int iterations, float baumgarte = BAUMGARTE,
	float penetrationSlop = PENETRATION_SLOP) {
	manifolds.updateContacts(contacts);
	prepareContactPoints(contacts, dt, baumgarte, penetrationSlop);
	manifolds.applyNormalWarmStart(contacts);

	std::vector<FrictionAnchorRef> frictionAnchors =
		manifolds.makeFrictionAnchorRefs(contacts, dt, manifolds.warmStartFactor);
	manifolds.applyFrictionAnchorWarmStart(frictionAnchors);

	for (int iter = 0; iter < iterations; ++iter) {
		for (ContactPoint& contact : contacts) {
			const float deltaLambda = updateNormalLambda(contact);
			applyNormalContactImpulse(contact, deltaLambda);
		}

		manifolds.refreshFrictionAnchorNormalLimits(frictionAnchors, contacts);
		for (FrictionAnchorRef& anchorRef : frictionAnchors) {
			const Vec3 deltaFrictionLambda =
				updateFrictionPGSLambda(anchorRef.contact);
			applyContactImpulse(anchorRef.contact, deltaFrictionLambda);
		}
	}

	manifolds.finishFrame(contacts, frictionAnchors);
}
