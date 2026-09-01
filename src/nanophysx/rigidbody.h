#pragma once

#include <cassert>
#include <cmath>

#include "convex_shape.h"
#include "spatial_math.h"

// Physical and collision properties shared by free bodies and articulated links.
// The body/link frame origin is the center of mass, and the centered collision
// shape uses the same frame; there is no independent shape-local pose.
// Runtime pose and velocity state remains separate.
struct BodyProperties {
	float mass = 0.0f;				  // units: kg
	Mat3 inertiaBody = Mat3::Zero();  // In body axes about COM; units: kg*m^2.
	ConvexShape collisionShape;
	float maxContactImpulse = 0.0f;	 // units: N*s
};

// Create the physical properties of a uniform box.
inline BodyProperties makeBoxBodyProperties(float mass, const Vec3& halfExtents) {
	BodyProperties properties;
	properties.mass = mass;
	properties.collisionShape = makeBoxCollisionShape(halfExtents);
	properties.inertiaBody(0, 0) =
		mass * (halfExtents.y() * halfExtents.y() + halfExtents.z() * halfExtents.z()) / 3.0f;
	properties.inertiaBody(1, 1) =
		mass * (halfExtents.x() * halfExtents.x() + halfExtents.z() * halfExtents.z()) / 3.0f;
	properties.inertiaBody(2, 2) =
		mass * (halfExtents.x() * halfExtents.x() + halfExtents.y() * halfExtents.y()) / 3.0f;
	properties.maxContactImpulse = 5.0f;
	return properties;
}

// Create the physical properties of a uniform capsule aligned with local z.
inline BodyProperties makeCapsuleBodyProperties(float mass, float halfLength, float radius) {
	BodyProperties properties;
	properties.mass = mass;
	properties.collisionShape = makeCapsuleCollisionShape(halfLength, radius);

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
	properties.maxContactImpulse = 5.0f;
	return properties;
}

/*
RigidBody follows Baraff's "Rigid Body Simulation I" state layout:

  Y(t) = [x(t), q(t), P(t), L(t)]
  x = p_WB: center of mass in world coordinates
  q = q_WB: body components -> world components
  P: linear momentum resolved in world
  L: angular momentum resolved in world

Derived velocity and inertia values are updated from that state, and
integration uses symplectic Euler: update momenta, recompute velocities, then
advance position and orientation.
*/

struct RigidBody {
	BodyProperties properties;

	// Primary state.
	Vec3 position = Vec3::Zero();		  // p_WB, world coordinates; units: m.
	Quat orientation = Quat::Identity();  // q_WB: body -> world.
	Vec3 linearMomentum = Vec3::Zero();	  // World; units: kg*m/s.
	Vec3 angularMomentum = Vec3::Zero();  // World; units: kg*m^2/s.

	// Derived inverse properties.
	float inverseMass = 0.0f;				 // units: 1/kg
	Mat3 inverseInertiaBody = Mat3::Zero();	 // Body frame; units: 1/(kg*m^2).

	// Derived quantities from the current state.
	Vec3 linearVelocity = Vec3::Zero();	  // World; units: m/s.
	Vec3 angularVelocity = Vec3::Zero();  // World; units: rad/s.
	Mat3 I_inv = Mat3::Zero();			  // World axes; units: 1/(kg*m^2).

	Vec3 forceAccum = Vec3::Zero();	  // World; units: N.
	Vec3 torqueAccum = Vec3::Zero();  // World about COM; units: N*m.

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

	void integrateVelocities(float dt, float momentumDampingRate) {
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

		// angular velocity is world-resolved: qdot_WB = 0.5 * [0, omega_W] * q_WB.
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

struct RigidBodyState {
	Transform3 pose = identityTransform3();	 // T_WB.
	Vec3 linearVelocity = Vec3::Zero();		 // World.
	Vec3 angularVelocity = Vec3::Zero();	 // World.
};

inline RigidBodyState rigidBodyState(const RigidBody& body) {
	RigidBodyState state;
	state.pose.p = body.position;
	state.pose.q = body.orientation;
	state.linearVelocity = body.linearVelocity;
	state.angularVelocity = body.angularVelocity;
	return state;
}

inline void setRigidBodyState(RigidBody& body,
	const Transform3& pose,
	const Vec3& linearVelocity,
	const Vec3& angularVelocity) {
	assert(pose.p.allFinite());
	assert(pose.q.coeffs().allFinite());
	assert(pose.q.squaredNorm() > 0.0f);
	assert(linearVelocity.allFinite());
	assert(angularVelocity.allFinite());
	body.position = pose.p;
	body.orientation = pose.q.normalized();
	body.updateDerivedQuantities();
	body.linearMomentum = body.properties.mass * linearVelocity;
	const Mat3 rotation = quatToMat3(body.orientation);
	body.angularMomentum =
		rotation * body.properties.inertiaBody * rotation.transpose() * angularVelocity;
	body.updateVelocities();
}
