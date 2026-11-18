#pragma once

#include <limits>
#include <tuple>
#include <vector>

#include "solver.h"

namespace nanophysx {

// Parent-on-child [force; torque] at the child joint origin in child axes, in N and Nm.
inline SpatialVec linkIncomingJointForce(const Simulation& sim, int linkId) {
	const Quat worldToChild = sim.derived_data.linkPoseWorld[linkId].q.conjugate();
	const SpatialVec& world = sim.data.linkIncomingJointForceWorld[linkId];
	const Vec3 force = rotate(worldToChild, world.head<3>());
	return makeSpatialForce(
		force, rotate(worldToChild, world.tail<3>()) + cross(sim.model.joints[linkId].jointToChildCom, force));
}

// Normal samples use world xyz. Joint wrench samples use world force then torque.
// Both histories share their sensor order and index. Positions are sensor by point by xyz.
inline std::tuple<StepStatus, int, float> stepWithContactSensors(Simulation& sim,
	int decimation,
	const std::vector<int>& linkIds,
	float* normalForceSamples,
	float* jointWrenchSamples,
	int historyLength,
	int sampleIndex,
	float* contactPositions,
	int pointCapacity) {
	const int sensorCount = linkIds.size();
	const int rigidBody = jointCount(sim.model);
	float maximumPenetration = 0.0f;
	Eigen::MatrixXf forces, positions;
	for (int step = 0; step < decimation; ++step) {
		const StepStatus status = sim.step();
		if (status != StepStatus::Ok) {
			return {status, sampleIndex, maximumPenetration};
		}
		// Query current geometry after integration, including steps outside the force history.
		for (int link : linkIds) {
			computeConvexWitnessWorld(sim.settings,
				sim.model.bodies[link],
				bodyPose(sim, link),
				sim.model.bodies[rigidBody],
				bodyPose(sim, rigidBody),
				sim.collision);
			if (!sim.collision.witnessValid)
				return {StepStatus::NonFiniteState, sampleIndex, maximumPenetration};
			maximumPenetration = std::max(maximumPenetration, -sim.collision.witnessSeparation);
		}
		// Earlier samples would be overwritten before this action's observation is read.
		if (step >= decimation - historyLength) {
			const bool collectPositions = pointCapacity > 0 && step == decimation - 1;
			for (int sensor = 0; sensor < sensorCount; ++sensor) {
				const int link = linkIds[sensor];
				const SpatialVec localWrench = linkIncomingJointForce(sim, link);
				const Quat& orientation = sim.derived_data.linkPoseWorld[link].q;
				Eigen::Map<SpatialVec> wrench(jointWrenchSamples + (sampleIndex * sensorCount + sensor) * 6);
				wrench = makeSpatialForce(
					rotate(orientation, localWrench.head<3>()), rotate(orientation, localWrench.tail<3>()));
				articulationRigidBodyContacts(sim, link, forces, positions, collectPositions);
				Eigen::Map<Vec3> sample(normalForceSamples + (sampleIndex * sensorCount + sensor) * 3);
				sample.setZero();
				for (int contact = 0; contact < forces.rows(); ++contact) {
					sample += forces.row(contact).transpose();
				}
				if (collectPositions) {
					for (int point = 0; point < pointCapacity; ++point) {
						for (int axis = 0; axis < 3; ++axis) {
							contactPositions[(sensor * pointCapacity + point) * 3 + axis] = point < positions.rows()
								? positions(point, axis)
								: std::numeric_limits<float>::quiet_NaN();
						}
					}
				}
			}
		}
		sampleIndex = (sampleIndex + 1) % historyLength;
	}
	return {StepStatus::Ok, sampleIndex, maximumPenetration};
}

}  // namespace nanophysx
