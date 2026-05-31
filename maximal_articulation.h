#pragma once
#include "spatial_math.h"

/*
Maximal-coordinate rigid body state following Baraff's formulation:

  Y(t) = [x(t), q(t), P(t), L(t)]

Forces and torques update momenta first; auxiliary velocities are recomputed
from the new momenta; the pose is then advanced with symplectic Euler.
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

	// Instant angular impulse (used by joint motors/limits).
	void applyAngularImpulse(const Vec3& jAngular) {
		angularMomentum += jAngular;
	}

	void integrate(float dt) {
		if (inverseMass == 0.0f)
			return;

		linearMomentum += forceAccum * dt;
		angularMomentum += torqueAccum * dt;

		// Mild linear damping limits long-term drift from
		// floating-point noise. A real engine would expose this as a property.
		linearMomentum *= 0.999f;
		angularMomentum *= 0.999f;

		computeAuxiliaries();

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

	void clearAccumulators() {
		forceAccum = Vec3::Zero();
		torqueAccum = Vec3::Zero();
	}
};

// Uniform-density box with arbitrary half-extents.
inline RigidBody makeBox(float mass, const Vec3& halfExtents) {
	RigidBody body;
	body.mass = mass;
	body.inverseMass = 1.0f / mass;
	body.halfExtents = halfExtents;
	body.orientation = Quat::Identity();

	const float hx = halfExtents.x();
	const float hy = halfExtents.y();
	const float hz = halfExtents.z();
	const float hx2 = hx * hx;
	const float hy2 = hy * hy;
	const float hz2 = hz * hz;

	// For full lengths (2hx,2hy,2hz):
	// Ixx = (m/12) * ((2hy)^2 + (2hz)^2) = (m/3) * (hy^2 + hz^2), etc.
	const float Ixx = (mass / 3.0f) * (hy2 + hz2);
	const float Iyy = (mass / 3.0f) * (hx2 + hz2);
	const float Izz = (mass / 3.0f) * (hx2 + hy2);

	body.I_body = Mat3::Zero();
	body.I_body(0, 0) = Ixx;
	body.I_body(1, 1) = Iyy;
	body.I_body(2, 2) = Izz;
	body.I_body_inv = inverseOrZero(body.I_body);

	body.computeAuxiliaries();
	return body;
}

inline RigidBody makeCube(float mass, float halfExtent) {
	return makeBox(mass, Vec3(halfExtent, halfExtent, halfExtent));
}
