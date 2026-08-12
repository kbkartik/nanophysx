#pragma once

#include <cmath>
#include <vector>

#include "config.h"
#include "convex_shape.h"
#include "spatial_math.h"

// Physical and collision properties shared by free bodies and articulated links.
// Their runtime pose and velocity state remains separate.
struct BodyProperties {
	float mass = 0.0f;				  // units: kg
	Mat3 inertiaBody = Mat3::Zero();  // units: kg*m^2
	std::vector<ConvexShape> collisionShapes;
	ContactMaterial material;
	float maxContactImpulse = 0.0f;	 // units: N*s
};

// Create the physical properties of a uniform box.
inline BodyProperties makeBoxBodyProperties(float mass, const Vec3& halfExtents) {
	BodyProperties properties;
	properties.mass = mass;
	properties.collisionShapes.push_back(makeBoxCollisionShape(halfExtents));
	properties.inertiaBody(0, 0) =
		mass * (halfExtents.y() * halfExtents.y() + halfExtents.z() * halfExtents.z()) / 3.0f;
	properties.inertiaBody(1, 1) =
		mass * (halfExtents.x() * halfExtents.x() + halfExtents.z() * halfExtents.z()) / 3.0f;
	properties.inertiaBody(2, 2) =
		mass * (halfExtents.x() * halfExtents.x() + halfExtents.y() * halfExtents.y()) / 3.0f;
	properties.maxContactImpulse = MAX_CONTACT_IMPULSE;
	return properties;
}

// Create the physical properties of a uniform capsule aligned with local z.
inline BodyProperties makeCapsuleBodyProperties(float mass, float halfLength, float radius) {
	BodyProperties properties;
	properties.mass = mass;
	properties.collisionShapes.push_back(makeCapsuleCollisionShape(halfLength, radius));

	constexpr float pi = 3.14159265358979323846f;
	const float radiusSquared = radius * radius;
	const float cylinderVolume = 2.0f * pi * radiusSquared * halfLength;
	const float capsVolume = 4.0f * pi * radiusSquared * radius / 3.0f;
	const float density = mass / (cylinderVolume + capsVolume);
	const float cylinderMass = density * cylinderVolume;
	const float capsMass = density * capsVolume;

	const float transverseInertia =
		cylinderMass * (0.25f * radiusSquared + halfLength * halfLength / 3.0f)
		+ capsMass * (0.4f * radiusSquared + 0.75f * halfLength * radius + halfLength * halfLength);
	properties.inertiaBody(0, 0) = transverseInertia;
	properties.inertiaBody(1, 1) = transverseInertia;
	properties.inertiaBody(2, 2) =
		0.5f * cylinderMass * radiusSquared + 0.4f * capsMass * radiusSquared;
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

Derived velocity and inertia values are updated from that state, and
integration uses symplectic Euler: update momenta, recompute velocities, then
advance position and orientation.
*/

struct RigidBody {
	BodyProperties properties;

	// Primary state.
	Vec3 position = Vec3::Zero();  // units: m
	Quat orientation = Quat::Identity();
	Vec3 linearMomentum = Vec3::Zero();	  // units: kg*m/s
	Vec3 angularMomentum = Vec3::Zero();  // units: kg*m^2/s

	// Derived inverse properties.
	float inverseMass = 0.0f;				 // units: 1/kg
	Mat3 inverseInertiaBody = Mat3::Zero();	 // units: 1/(kg*m^2)

	// Derived quantities from the current state.
	Vec3 linearVelocity = Vec3::Zero();	  // units: m/s
	Vec3 angularVelocity = Vec3::Zero();  // units: rad/s
	Mat3 I_inv = Mat3::Zero();			  // units: 1/(kg*m^2)

	Vec3 forceAccum = Vec3::Zero();	  // units: N
	Vec3 torqueAccum = Vec3::Zero();  // units: N*m

	void updateVelocities() {
		linearVelocity = linearMomentum * inverseMass;
		angularVelocity = I_inv * angularMomentum;
	}

	void updateWorldInverseInertia() {
		Mat3 R = quatToMat3(orientation);
		I_inv = R * inverseInertiaBody * R.transpose();
	}

	// Update all quantities derived from physical properties and primary state.
	void updateDerivedQuantities() {
		orientation = orientation.normalized();
		inverseMass = properties.mass > 0.0f ? 1.0f / properties.mass : 0.0f;
		inverseInertiaBody = inverseOrZero(properties.inertiaBody);
		updateWorldInverseInertia();
		updateVelocities();
	}

	void applyForce(const Vec3& f) {
		forceAccum += f;
	}

	// An impulse changes momenta immediately; r is the world lever arm from COM.
	void applyImpulse(const Vec3& j, const Vec3& r) {
		linearMomentum += j;
		angularMomentum += cross(r, j);
		updateVelocities();
	}

	void integrateVelocities(
		float dt, float momentumDampingRate = RIGID_BODY_MOMENTUM_DAMPING_RATE) {
		if (inverseMass == 0.0f)
			return;

		linearMomentum += forceAccum * dt;
		angularMomentum += torqueAccum * dt;

		// Mild timestep-independent momentum damping limits long-term numerical drift.
		const float damping = std::exp(-momentumDampingRate * dt);
		linearMomentum *= damping;
		angularMomentum *= damping;

		updateVelocities();
	}

	void integratePose(float dt,
		const Vec3& postPositionPhaseLinearVelocity,
		const Vec3& postPositionPhaseAngularVelocity) {
		if (inverseMass == 0.0f)
			return;

		position += postPositionPhaseLinearVelocity * dt;

		// Integrate qdot = 0.5 * [0, angularVelocity] * q.
		Quat omegaQuat(0.f,
			postPositionPhaseAngularVelocity.x(),
			postPositionPhaseAngularVelocity.y(),
			postPositionPhaseAngularVelocity.z());
		Quat qdot = omegaQuat * orientation;
		orientation.w() += 0.5f * dt * qdot.w();
		orientation.x() += 0.5f * dt * qdot.x();
		orientation.y() += 0.5f * dt * qdot.y();
		orientation.z() += 0.5f * dt * qdot.z();
		orientation = orientation.normalized();
		updateWorldInverseInertia();
		updateVelocities();
	}

	void clearAccumulators() {
		forceAccum = Vec3::Zero();
		torqueAccum = Vec3::Zero();
	}
};
