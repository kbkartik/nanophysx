#pragma once
#include "spatial_math.h"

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
	// Primary state.
	Vec3 position = Vec3::Zero();
	Quat orientation = Quat::Identity();
	Vec3 linearMomentum = Vec3::Zero();
	Vec3 angularMomentum = Vec3::Zero();

	// Constant body properties.
	float mass = 1.0f;
	float inverseMass = 1.0f;

	// Body-space inertia is constant; world-space inverse inertia is derived.
	Mat3 I_body = Mat3::Zero();
	Mat3 I_body_inv = Mat3::Zero();

	Vec3 halfExtents = Vec3(0.5f, 0.5f, 0.5f);

	// Derived quantities from the current state.
	Vec3 linearVelocity = Vec3::Zero();
	Vec3 angularVelocity = Vec3::Zero();
	Mat3 I_inv = Mat3::Zero();

	Vec3 forceAccum = Vec3::Zero();
	Vec3 torqueAccum = Vec3::Zero();

	// Recompute velocities and world inverse inertia from the primary state.
	void computeAuxiliaries() {
		orientation = orientation.normalized();

		Mat3 R = quatToMat3(orientation);
		I_inv = R * I_body_inv * R.transpose();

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

		// Mild linear damping limits long-term drift from
		// floating-point noise. A real engine would expose this as a property.
		linearMomentum *= 0.999f;
		angularMomentum *= 0.999f;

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
	body.mass = mass;
	body.inverseMass = 1.0f / mass;
	body.halfExtents = Vec3(halfExtent, halfExtent, halfExtent);
	body.orientation = Quat::Identity();

	float side = 2.0f * halfExtent;
	float side2 = side * side;

	float I = (mass * side2) / 6.0f;

	body.I_body = Mat3::Identity() * I;
	body.I_body_inv = inverseOrZero(body.I_body);

	body.computeAuxiliaries();
	return body;
}
