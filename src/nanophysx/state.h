#pragma once

#include "spatial_math.h"
#include "types.h"

namespace nanophysx {

// State access and derived rigid body updates.

// Free body pose and momenta belong to Data. Velocities are derived from them.
inline void updateRigidBodyVelocities(Simulation& sim) {
	const Data& data = sim.data;
	DerivedData& derived_data = sim.derived_data;
	derived_data.rigidLinearVelocityWorld = data.rigidLinearMomentumWorld * derived_data.rigidInverseMass;
	derived_data.rigidAngularVelocityWorld = derived_data.rigidInverseInertiaWorld * data.rigidAngularMomentumWorld;
}

inline void updateRigidBodyWorldInverseInertia(Simulation& sim) {
	const Mat3 R = quatToMat3(sim.data.rigidPoseWorld.q);
	sim.derived_data.rigidInverseInertiaWorld = R * sim.derived_data.rigidInverseInertiaBody * R.transpose();
}

// Refresh after an explicit pose edit and at the existing step boundaries.
inline void updateRigidBodyPose(Simulation& sim) {
	sim.data.rigidPoseWorld.q = unitQuaternion(sim.data.rigidPoseWorld.q);
	updateRigidBodyWorldInverseInertia(sim);
	updateRigidBodyVelocities(sim);
}

// Call after construction or a change to mass or body inertia.
inline void updateRigidBodyProperties(Simulation& sim) {
	const Body& body = sim.model.bodies.back();
	sim.derived_data.rigidInverseMass = 1.0f / body.mass;
	// Centered boxes and capsules have positive diagonal principal moments.
	sim.derived_data.rigidInverseInertiaBody = body.inertiaBody.diagonal().cwiseInverse().asDiagonal();
}

inline void setRigidBodyMomentaFromVelocities(
	Data& data, const Body& body, const Vec3& linearVelocity, const Vec3& angularVelocity) {
	data.rigidLinearMomentumWorld = body.mass * linearVelocity;
	const Mat3 rotation = quatToMat3(data.rigidPoseWorld.q);
	data.rigidAngularMomentumWorld = rotation * body.inertiaBody * rotation.transpose() * angularVelocity;
}

inline void clearRigidBodyForces(Data& data) {
	data.rigidForceWorld = Vec3::Zero();
	data.rigidTorqueWorld = Vec3::Zero();
}

inline void setJointVelocity(Simulation& sim, int i, float value) {
	sim.data.qd(i) = sim.model.joints[i].dofLocked ? 0.0f : value;
}

inline void setJointAcceleration(Simulation& sim, int i, float value) {
	sim.data.qdd(i) = sim.model.joints[i].dofLocked ? 0.0f : value;
}

inline void setJointPositionTargets(Simulation& sim, const Eigen::Ref<const Eigen::VectorXf>& positions) {
	int active = 0;
	for (int i = 0; i < static_cast<int>(sim.model.joints.size()); ++i) {
		if (!sim.model.joints[i].dofLocked) {
			sim.data.targetQ(i) = positions(active++);
		}
	}
}

inline void activeJointValues(
	const Simulation& sim, const Eigen::VectorXf& values, Eigen::Ref<Eigen::VectorXf> result) {
	int active = 0;
	for (int i = 0; i < static_cast<int>(sim.model.joints.size()); ++i) {
		if (!sim.model.joints[i].dofLocked) {
			result(active++) = values(i);
		}
	}
}

inline void jointPositionLimits(const Simulation& sim, bool lower, Eigen::Ref<Eigen::VectorXf> result) {
	int active = 0;
	for (const Joint& joint : sim.model.joints) {
		if (!joint.dofLocked) {
			result(active++) = lower ? joint.limitLower : joint.limitUpper;
		}
	}
}

}  // namespace nanophysx
