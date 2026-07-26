#pragma once

#include <cmath>

#include "config.h"
#include "spatial_math.h"

// Physical and box-collision properties shared by free rigid bodies and
// articulated links. Their runtime pose and velocity state remains separate.
struct BodyProperties {
	float mass = 0.0f;				  // units: kg
	Mat3 inertiaBody = Mat3::Zero();  // units: kg*m^2
	Vec3 halfExtents = Vec3::Zero();  // units: m
	float maxContactImpulse = 0.0f;	  // units: N*s
};

// Create the physical properties of a uniform box.
inline BodyProperties makeBoxBodyProperties(float mass, const Vec3& halfExtents) {
	BodyProperties properties;
	properties.mass = mass;
	properties.halfExtents = halfExtents;
	properties.inertiaBody(0, 0) =
		mass * (halfExtents.y() * halfExtents.y() + halfExtents.z() * halfExtents.z()) / 3.0f;
	properties.inertiaBody(1, 1) =
		mass * (halfExtents.x() * halfExtents.x() + halfExtents.z() * halfExtents.z()) / 3.0f;
	properties.inertiaBody(2, 2) =
		mass * (halfExtents.x() * halfExtents.x() + halfExtents.y() * halfExtents.y()) / 3.0f;
	properties.maxContactImpulse = MAX_CONTACT_IMPULSE;
	return properties;
}

/*
RigidBody follows Baraff's "Rigid Body Simulation I" state layout:

  Y(t) = [x(t), q(t), P(t), L(t)]
  x: center of mass in world space
  q: unit quaternion orientation
  P: linear momentum
  L: angular momentum

Auxiliary velocity and inertia values are recomputed from that state, and
integration uses symplectic Euler: update momenta, recompute velocities, then
advance position and orientation.
*/

struct RigidBody {
	BodyProperties properties;

	// Primary state.
	Vec3 position = Vec3::Zero();
	Quat orientation = Quat::Identity();
	Vec3 linearMomentum = Vec3::Zero();
	Vec3 angularMomentum = Vec3::Zero();

	// Derived inverse properties.
	float inverseMass = 1.0f;
	Mat3 inverseInertiaBody = Mat3::Identity();

	// Derived quantities from the current state.
	Vec3 linearVelocity = Vec3::Zero();
	Vec3 angularVelocity = Vec3::Zero();
	Mat3 I_inv = Mat3::Zero();

	Vec3 forceAccum = Vec3::Zero();
	Vec3 torqueAccum = Vec3::Zero();

	// Recompute velocities and world inverse inertia from the primary state.
	void computeAuxiliaries() {
		orientation = orientation.normalized();
		inverseMass = properties.mass > 0.0f ? 1.0f / properties.mass : 0.0f;
		inverseInertiaBody = inverseOrZero(properties.inertiaBody);

		Mat3 R = quatToMat3(orientation);
		I_inv = R * inverseInertiaBody * R.transpose();

		linearVelocity = linearMomentum * inverseMass;
		angularVelocity = I_inv * angularMomentum;
	}

	void applyForce(const Vec3& f) {
		forceAccum += f;
	}

	// An impulse changes momenta immediately; r is the world lever arm from COM.
	void applyImpulse(const Vec3& j, const Vec3& r) {
		linearMomentum += j;
		angularMomentum += cross(r, j);
	}

	void integrateVelocities(float dt) {
		if (inverseMass == 0.0f)
			return;

		linearMomentum += forceAccum * dt;
		angularMomentum += torqueAccum * dt;

		// Mild timestep-independent momentum damping limits long-term numerical drift.
		const float damping = std::exp(-RIGID_BODY_MOMENTUM_DAMPING_RATE * dt);
		linearMomentum *= damping;
		angularMomentum *= damping;

		computeAuxiliaries();
	}

	void integratePosition(float dt) {
		if (inverseMass == 0.0f)
			return;

		position += linearVelocity * dt;

		// Integrate qdot = 0.5 * [0, angularVelocity] * q.
		Quat omegaQuat(0.f, angularVelocity.x(), angularVelocity.y(), angularVelocity.z());
		Quat qdot = omegaQuat * orientation;
		orientation.w() += 0.5f * dt * qdot.w();
		orientation.x() += 0.5f * dt * qdot.x();
		orientation.y() += 0.5f * dt * qdot.y();
		orientation.z() += 0.5f * dt * qdot.z();
		orientation = orientation.normalized();
		computeAuxiliaries();
	}

	void integrate(float dt) {
		integrateVelocities(dt);
		integratePosition(dt);
	}

	void clearAccumulators() {
		forceAccum = Vec3::Zero();
		torqueAccum = Vec3::Zero();
	}
};

/*
Create a uniform cube. The inertia tensor uses the solid-box formula with full
side length 2 * halfExtent; off-diagonal terms are zero by symmetry.
*/
inline RigidBody makeCube(float mass, float halfExtent) {
	RigidBody body;
	body.properties.mass = mass;
	body.properties.halfExtents = Vec3(halfExtent, halfExtent, halfExtent);
	body.orientation = Quat::Identity();

	float side = 2.0f * halfExtent;
	float side2 = side * side;

	float I = (mass * side2) / 6.0f;

	body.properties.inertiaBody = Mat3::Identity() * I;

	body.computeAuxiliaries();
	return body;
}
