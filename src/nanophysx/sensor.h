#pragma once

#include <limits>
#include <utility>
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

// Samples are history by sensor by xyz. Contact positions are sensor by point by xyz.
inline std::pair<StepStatus, int> stepWithContactSensors(Simulation& sim,
	int decimation,
	const std::vector<int>& linkIds,
	float* normalForceSamples,
	int historyLength,
	int sampleIndex,
	float* contactPositions,
	int pointCapacity) {
	const int sensorCount = linkIds.size();
	Eigen::MatrixXf forces, positions;
	for (int step = 0; step < decimation; ++step) {
		const StepStatus status = sim.step();
		if (status != StepStatus::Ok) {
			return {status, sampleIndex};
		}
		// Earlier samples would be overwritten before this action's observation is read.
		if (step >= decimation - historyLength) {
			for (int sensor = 0; sensor < sensorCount; ++sensor) {
				articulationRigidBodyContacts(sim, linkIds[sensor], forces, positions);
				Eigen::Map<Vec3> sample(normalForceSamples + (sampleIndex * sensorCount + sensor) * 3);
				sample.setZero();
				for (int contact = 0; contact < forces.rows(); ++contact) {
					sample += forces.row(contact).transpose();
				}
				if (step == decimation - 1) {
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
	return {StepStatus::Ok, sampleIndex};
}

}  // namespace nanophysx
