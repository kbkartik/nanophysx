/*
PhysicsWorld owns the rigid bodies and runs the single-body contact demo.

Step pipeline:
1. Apply gravity to force accumulators.
2. Integrate velocities, then predict poses for collision detection.
3. Generate ContactPoint rows from predicted poses.
4. Solve contacts with PGS normal impulses and patch-anchor friction.
5. Rewind poses, then advance once with corrected velocities.
6. Clear accumulators so the next frame starts clean.
*/
#pragma once
#include <vector>

#include "collision.h"
#include "contact_manifold.h"
#include "solver.h"

struct RigidBodyPoseState {
	Vec3 position = Vec3::Zero();
	Quat orientation = Quat::Identity();
};

struct PhysicsWorld {
	Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);  // [m/s²], Z-up world
	std::vector<RigidBody> bodies;
	ContactManifoldCache contactManifoldCache;
	float staticFriction = STATIC_FRICTION;
	float dynamicFriction = DYNAMIC_FRICTION;

	void addBody(RigidBody b) {
		bodies.push_back(b);
	}

	// Advance one simulation step.
	void step(float dt) {
		// Gravity is accumulated like any other force, and only dynamic bodies
		// receive it.
		for (auto& body : bodies) {
			if (body.inverseMass > 0.0f)
				body.applyForce(gravity * body.mass);
		}

		std::vector<RigidBodyPoseState> frameStartPoses(bodies.size());
		for (int i = 0; i < static_cast<int>(bodies.size()); ++i) {
			frameStartPoses[i].position = bodies[i].position;
			frameStartPoses[i].orientation = bodies[i].orientation;
		}

		// Predict poses from current velocities before asking collision for rows.
		for (auto& body : bodies) {
			body.integrateVelocities(dt);
			body.integratePosition(dt);
		}

		// Predicted poses are used only to discover contact rows for this step.
		std::vector<ContactPoint> contacts;
		for (auto& body : bodies)
			if (body.inverseMass > 0.0f)
				generateBoxGroundContacts(&body, contacts);

		for (ContactPoint& contact : contacts) {
			contact.muStatic = staticFriction;
			contact.muDynamic = dynamicFriction;
		}

		// Resolve contacts through the shared PGS path with friction anchors.
		solvePGSContacts(
		    contactManifoldCache, contacts, dt, SOLVER_ITERATIONS, BAUMGARTE, PENETRATION_SLOP);

		// Rewind predicted poses, then advance once with corrected velocities.
		for (int i = 0; i < static_cast<int>(bodies.size()); ++i) {
			bodies[i].position = frameStartPoses[i].position;
			bodies[i].orientation = frameStartPoses[i].orientation;
			bodies[i].computeAuxiliaries();
			bodies[i].integratePosition(dt);
		}

		// Gravity is re-accumulated fresh each step.
		for (auto& body : bodies)
			body.clearAccumulators();
	}
};
