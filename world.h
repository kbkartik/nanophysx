// =============================================================================
// world.h — NanoPhysics Simulation World
// =============================================================================
// PhysicsWorld owns all RigidBody objects and orchestrates each step.
//
// Step pipeline (Baraff section 3 — dydt / Compute_Force_and_Torque):
//   1. Apply gravity:  F_gravity = M·g  (Baraff sec. 5.2, eq. 5-4)
//   2. Integrate velocities, then predict poses
//   3. Collision detection at predicted poses: emit ContactPointRef rows
//   4. Solve contacts: PGS normal impulses plus patch-anchor friction
//   5. Rewind poses, advance once with corrected velocities
//   6. Clear force/torque accumulators
// =============================================================================
#pragma once
#include <vector>

#include "collision.h"
#include "contact_cache.h"
#include "frictionless_contact.h"
#include "solver.h"

struct RigidBodyPoseState {
	Vec3 position = Vec3::Zero();
	Quat orientation = Quat::Identity();
};

struct PhysicsWorld {
	Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);  // [m/s²], Z-up world
	std::vector<RigidBody> bodies;
	ContactCache contactCache;
	float staticFriction = STATIC_FRICTION;
	float dynamicFriction = DYNAMIC_FRICTION;

	void addBody(RigidBody b) { bodies.push_back(b); }

	// ── Advance simulation by dt seconds ─────────────────────────────────────
	void step(float dt) {
		// 1. Apply gravity — F = M·g  (only to dynamic bodies)
		//    Baraff section 5.2: "The net force Fg = M·g"
		for (auto& body : bodies) {
			if (body.inverseMass > 0.0f)
				body.applyForce(gravity * body.mass);
		}

		std::vector<RigidBodyPoseState> frameStartPoses(bodies.size());
		for (int i = 0; i < static_cast<int>(bodies.size()); ++i) {
			frameStartPoses[i].position = bodies[i].position;
			frameStartPoses[i].orientation = bodies[i].orientation;
		}

		// 2. Integrate velocities, then predict poses for contact detection.
		for (auto& body : bodies) {
			body.integrateVelocities(dt);
			body.integratePosition(dt);
		}

		// 3. Collision detection — generate contact rows for this step
		std::vector<ContactPointRef> contacts;
		for (auto& body : bodies)
			if (body.inverseMass > 0.0f)
				generateBoxGroundContacts(&body, contacts);

		for (ContactPointRef& contact : contacts) {
			contact.muStatic = staticFriction;
			contact.muDynamic = dynamicFriction;
		}

		// 4. Resolve contacts through the shared PGS path with friction anchors.
		solveContactsPGSWithFrictionAndCache(contactCache, contacts, dt,
											 SOLVER_ITERATIONS, BAUMGARTE,
											 PENETRATION_SLOP);

		// 5. Rewind predicted poses, then advance once with corrected velocities.
		for (int i = 0; i < static_cast<int>(bodies.size()); ++i) {
			bodies[i].position = frameStartPoses[i].position;
			bodies[i].orientation = frameStartPoses[i].orientation;
			bodies[i].computeAuxiliaries();
			bodies[i].integratePosition(dt);
		}

		// 6. Clear accumulators — gravity is re-accumulated fresh each step
		for (auto& body : bodies)
			body.clearAccumulators();
	}
};
