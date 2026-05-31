/*
PhysicsWorld owns maximal-coordinate rigid bodies and runs the articulated demo.

Step pipeline:
1. Apply gravity to dynamic bodies.
2. Integrate momenta, recompute velocities, then advance pose.
3. Solve revolute joints with sequential impulses.
4. Clear accumulators so the next frame starts clean.
*/
#pragma once
#include <vector>

#include "maximal_articulation_solver.h"

struct PhysicsWorld {
	Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);  // [m/s²], Z-up world
	std::vector<RigidBody> bodies;
	std::vector<RevoluteJointX> joints;

	void addBody(RigidBody b) {
		bodies.push_back(b);
	}
	void addJoint(const RevoluteJointX& j) {
		joints.push_back(j);
	}

	// Advance one simulation step.
	void step(float dt) {
		// Gravity is accumulated like any other force, and only dynamic bodies
		// receive it.
		for (auto& body : bodies) {
			if (body.inverseMass > 0.0f)
				body.applyForce(gravity * body.mass);
		}

		// Integration follows the maximal-coordinate state order: forces update
		// momenta, momenta update velocities, velocities update pose.
		for (auto& body : bodies)
			body.integrate(dt);

		// Joint constraints are velocity corrections applied after unconstrained motion.
		if (!joints.empty())
			solveJoints(bodies, joints, dt);

		// Gravity is re-accumulated fresh each step.
		for (auto& body : bodies)
			body.clearAccumulators();
	}
};
