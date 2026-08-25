#pragma once

#include <Eigen/SVD>
#include <algorithm>
#include <cassert>
#include <vector>

#include "aba.h"

// The controller divides these values by the physics timestep when forming
// the desired twist.
static constexpr float OSC_POSITION_ERROR_TO_TWIST_GAIN = 0.001f;
static constexpr float OSC_ORIENTATION_ERROR_TO_TWIST_GAIN = 0.001f;
static constexpr float OSC_TARGET_INTEGRATION_DT = 0.002f;
static constexpr float OSC_POSITION_GAIN = 25.0f;
static constexpr float OSC_POSITION_DAMPING = 10.0f;
static constexpr float OSC_ORIENTATION_GAIN = 50.0f;
static constexpr float OSC_ORIENTATION_DAMPING = 14.142136f;
static constexpr float OSC_PSEUDOINVERSE_THRESHOLD = 1.0e-4f;
static constexpr bool OSC_NULLSPACE_ENABLED = false;
static constexpr float OSC_NULLSPACE_GAIN = 0.03f;
static constexpr float OSC_NULLSPACE_DAMPING = 0.006f;
static constexpr float OSC_MAX_JOINT_TORQUE = 0.05f;

struct OperationalSpaceTarget {
	int linkId = -1;
	Vec3 pointInLink = Vec3::Zero();		  // units: m
	Vec3 targetPositionWorld = Vec3::Zero();  // units: m
	Quat targetOrientationWorld = Quat::Identity();
	bool trackOrientation = false;
};

struct OperationalSpaceSettings {
	float positionErrorToTwistGain = OSC_POSITION_ERROR_TO_TWIST_GAIN;
	float orientationErrorToTwistGain = OSC_ORIENTATION_ERROR_TO_TWIST_GAIN;
	float targetIntegrationDt = OSC_TARGET_INTEGRATION_DT;	// units: s
	float positionGain = OSC_POSITION_GAIN;
	float positionDamping = OSC_POSITION_DAMPING;
	float orientationGain = OSC_ORIENTATION_GAIN;
	float orientationDamping = OSC_ORIENTATION_DAMPING;
	float pseudoinverseThreshold = OSC_PSEUDOINVERSE_THRESHOLD;
	bool enableNullspace = OSC_NULLSPACE_ENABLED;
	Eigen::VectorXf homePosition;  // units: rad
	float nullspaceGain = OSC_NULLSPACE_GAIN;
	float nullspaceDamping = OSC_NULLSPACE_DAMPING;
	float maxJointTorque = OSC_MAX_JOINT_TORQUE;  // units: N*m
	Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);	  // units: m/s^2
};

inline std::vector<int> operationalSpaceTaskOffsets(
	const std::vector<OperationalSpaceTarget>& targets) {
	std::vector<int> offsets(targets.size() + 1, 0);
	for (int targetIndex = 0; targetIndex < static_cast<int>(targets.size()); ++targetIndex) {
		offsets[targetIndex + 1] =
			offsets[targetIndex] + (targets[targetIndex].trackOrientation ? 6 : 3);
	}
	return offsets;
}

inline Eigen::VectorXf generalizedJointPositions(const Articulation& articulation) {
	Eigen::VectorXf positions = Eigen::VectorXf::Zero(articulation.dofCount());
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		if (joint.type == JointType::Spherical) {
			const JointVector components =
				articulation.sphericalRotationVectorComponents(joint.childLink, joint.qQuat);
			for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
				positions(joint.dofOffset + localDof) = components(localDof);
			}
		} else {
			positions(joint.dofOffset) = joint.q[0];
		}
	}
	return positions;
}

inline Eigen::VectorXf generalizedJointVelocities(const Articulation& articulation) {
	Eigen::VectorXf velocities = Eigen::VectorXf::Zero(articulation.dofCount());
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			velocities(joint.dofOffset + localDof) = joint.qd[localDof];
		}
	}
	return velocities;
}

inline Eigen::MatrixXf operationalSpaceJacobian(const Articulation& articulation,
	const OperationalSpaceTarget& target,
	const std::vector<int>& activeDofs) {
	const int taskDofCount = target.trackOrientation ? 6 : 3;
	Eigen::MatrixXf jacobian = Eigen::MatrixXf::Zero(taskDofCount, activeDofs.size());
	std::vector<int> activeIndex(articulation.dofCount(), -1);
	for (int activeDof = 0; activeDof < static_cast<int>(activeDofs.size()); ++activeDof) {
		activeIndex[activeDofs[activeDof]] = activeDof;
	}

	const Vec3 pointWorld =
		transformPoint(articulation.links[target.linkId].poseWorld, target.pointInLink);
	for (int linkId = target.linkId; linkId >= 0;
		linkId = articulation.links[linkId].joint.parentLink) {
		const Link& link = articulation.links[linkId];
		const Joint& joint = link.joint;
		const Vec3 jointPositionWorld =
			link.poseWorld.p - rotate(link.poseWorld.q, joint.jointToChildCom);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			const int globalDof = joint.dofOffset + localDof;
			const int activeDof = activeIndex[globalDof];
			const Vec3 axisWorld =
				rotate(link.poseWorld.q, spatialMotionAngular(joint.motionSubspace(localDof)));
			jacobian.block<3, 1>(0, activeDof) = cross(axisWorld, pointWorld - jointPositionWorld);
			if (target.trackOrientation) {
				jacobian.block<3, 1>(3, activeDof) = axisWorld;
			}
		}
	}
	return jacobian;
}

inline Eigen::MatrixXf operationalSpaceJacobian(const Articulation& articulation,
	const std::vector<OperationalSpaceTarget>& targets,
	const std::vector<int>& activeDofs) {
	const std::vector<int> taskOffsets = operationalSpaceTaskOffsets(targets);
	Eigen::MatrixXf jacobian = Eigen::MatrixXf::Zero(taskOffsets.back(), activeDofs.size());
	for (int targetIndex = 0; targetIndex < static_cast<int>(targets.size()); ++targetIndex) {
		const int taskDofCount = taskOffsets[targetIndex + 1] - taskOffsets[targetIndex];
		jacobian.block(taskOffsets[targetIndex], 0, taskDofCount, activeDofs.size()) =
			operationalSpaceJacobian(articulation, targets[targetIndex], activeDofs);
	}
	return jacobian;
}

inline Eigen::MatrixXf operationalSpacePseudoInverse(
	const Eigen::MatrixXf& matrix, float threshold) {
	Eigen::JacobiSVD<Eigen::MatrixXf> svd(matrix, Eigen::ComputeFullU | Eigen::ComputeFullV);
	svd.setThreshold(threshold);
	return svd.solve(Eigen::MatrixXf::Identity(matrix.rows(), matrix.cols()));
}

inline Eigen::MatrixXf operationalSpaceTaskInverseMassFromImpulses(const Articulation& articulation,
	const std::vector<OperationalSpaceTarget>& targets,
	const std::vector<int>& activeDofs,
	const ABAScratch& scratch,
	Eigen::MatrixXf* inverseMassJacobianTranspose = nullptr) {
	const std::vector<int> taskOffsets = operationalSpaceTaskOffsets(targets);
	const int taskDofCount = taskOffsets.back();
	Eigen::MatrixXf taskInverseMass = Eigen::MatrixXf::Zero(taskDofCount, taskDofCount);
	if (inverseMassJacobianTranspose != nullptr) {
		*inverseMassJacobianTranspose = Eigen::MatrixXf::Zero(activeDofs.size(), taskDofCount);
	}
	std::vector<SpatialMat> taskToLink(targets.size());
	std::vector<SpatialMat> linkToTask(targets.size());
	for (int targetIndex = 0; targetIndex < static_cast<int>(targets.size()); ++targetIndex) {
		const OperationalSpaceTarget& target = targets[targetIndex];
		const Link& link = articulation.links[target.linkId];
		const Vec3 pointWorld = transformPoint(link.poseWorld, target.pointInLink);
		const Mat3 worldToLinkRotation = quatToMat3(link.poseWorld.q.conjugate());
		const Vec3 worldOriginToLinkOriginInLink =
			worldToLinkRotation * (link.poseWorld.p - pointWorld);
		taskToLink[targetIndex] =
			getSpatialTransformationMat(worldToLinkRotation, worldOriginToLinkOriginInLink);
		linkToTask[targetIndex] =
			getInverseSpatialTransformationMat(worldToLinkRotation, worldOriginToLinkOriginInLink);
	}

	for (int sourceTargetIndex = 0; sourceTargetIndex < static_cast<int>(targets.size());
		++sourceTargetIndex) {
		const OperationalSpaceTarget& sourceTarget = targets[sourceTargetIndex];
		const int sourceTaskDofCount =
			taskOffsets[sourceTargetIndex + 1] - taskOffsets[sourceTargetIndex];
		for (int sourceTaskDof = 0; sourceTaskDof < sourceTaskDofCount; ++sourceTaskDof) {
			Vec3 forceWorld = Vec3::Zero();
			Vec3 torqueWorld = Vec3::Zero();
			if (sourceTaskDof < 3) {
				forceWorld(sourceTaskDof) = 1.0f;
			} else {
				torqueWorld(sourceTaskDof - 3) = 1.0f;
			}
			const int taskDof = taskOffsets[sourceTargetIndex] + sourceTaskDof;
			const SpatialVec impulseInLink =
				taskToLink[sourceTargetIndex] * makeSpatialForce(forceWorld, torqueWorld);
			const ImpulseResponseResult impulseResponse =
				propagateImpulseLocal(articulation, sourceTarget.linkId, impulseInLink, scratch);
			if (inverseMassJacobianTranspose != nullptr) {
				for (int activeDof = 0; activeDof < static_cast<int>(activeDofs.size());
					++activeDof) {
					(*inverseMassJacobianTranspose)(activeDof, taskDof) =
						impulseResponse.jointDeltaVelocity(activeDofs[activeDof]);
				}
			}
			for (int targetIndex = 0; targetIndex < static_cast<int>(targets.size());
				++targetIndex) {
				const SpatialVec taskDeltaVelocity = linkToTask[targetIndex]
					* impulseResponse.linkDeltaVelocities[targets[targetIndex].linkId];
				taskInverseMass.block<3, 1>(taskOffsets[targetIndex], taskDof) =
					spatialMotionLinear(taskDeltaVelocity);
				if (targets[targetIndex].trackOrientation) {
					taskInverseMass.block<3, 1>(taskOffsets[targetIndex] + 3, taskDof) =
						spatialMotionAngular(taskDeltaVelocity);
				}
			}
		}
	}
	return taskInverseMass;
}

inline Eigen::VectorXf computeOperationalSpaceTorques(Articulation& articulation,
	const std::vector<OperationalSpaceTarget>& targets,
	const OperationalSpaceSettings& settings = {}) {
	assert(!targets.empty());
	for (const OperationalSpaceTarget& target : targets) {
		assert(target.linkId >= 0 && target.linkId < articulation.linkCount());
	}
	assert(settings.targetIntegrationDt > 0.0f);
	assert(settings.pseudoinverseThreshold > 0.0f);
	assert(settings.maxJointTorque > 0.0f);

	const ABAScratch scratch = prepareABAScratch(articulation);
	const std::vector<int> activeDofs = activeDofIndices(articulation);
	const int activeDofCount = static_cast<int>(activeDofs.size());
	Eigen::VectorXf torques = Eigen::VectorXf::Zero(articulation.dofCount());
	if (activeDofCount == 0) {
		return torques;
	}

	const Eigen::VectorXf velocities = generalizedJointVelocities(articulation);
	const Eigen::VectorXf bias =
		computeJointSpaceBiasForces(articulation, settings.gravity, scratch);
	Eigen::VectorXf activeVelocities(activeDofCount);
	Eigen::VectorXf activeBias = Eigen::VectorXf::Zero(activeDofCount);
	for (int activeDof = 0; activeDof < activeDofCount; ++activeDof) {
		activeVelocities(activeDof) = velocities(activeDofs[activeDof]);
		activeBias(activeDof) = bias(activeDofs[activeDof]);
	}

	const std::vector<int> taskOffsets = operationalSpaceTaskOffsets(targets);
	const Eigen::MatrixXf jacobian = operationalSpaceJacobian(articulation, targets, activeDofs);
	Eigen::MatrixXf inverseMassJacobianTranspose;
	const Eigen::MatrixXf taskInverseMass =
		operationalSpaceTaskInverseMassFromImpulses(articulation,
			targets,
			activeDofs,
			scratch,
			settings.enableNullspace ? &inverseMassJacobianTranspose : nullptr);
	const Eigen::VectorXf taskVelocity = jacobian * activeVelocities;
	Eigen::VectorXf desiredTwist = Eigen::VectorXf::Zero(jacobian.rows());
	Eigen::VectorXf taskAcceleration = Eigen::VectorXf::Zero(jacobian.rows());
	for (int targetIndex = 0; targetIndex < static_cast<int>(targets.size()); ++targetIndex) {
		const OperationalSpaceTarget& target = targets[targetIndex];
		const int taskOffset = taskOffsets[targetIndex];
		const Vec3 pointWorld =
			transformPoint(articulation.links[target.linkId].poseWorld, target.pointInLink);
		desiredTwist.segment<3>(taskOffset) = settings.positionErrorToTwistGain
			* (target.targetPositionWorld - pointWorld) / settings.targetIntegrationDt;
		taskAcceleration.segment<3>(taskOffset) =
			settings.positionGain * desiredTwist.segment<3>(taskOffset)
			- settings.positionDamping * taskVelocity.segment<3>(taskOffset);
		if (target.trackOrientation) {
			const Quat orientationError = target.targetOrientationWorld
				* articulation.links[target.linkId].poseWorld.q.conjugate();
			desiredTwist.segment<3>(taskOffset + 3) = settings.orientationErrorToTwistGain
				* rotationVectorFromQuat(orientationError) / settings.targetIntegrationDt;
			taskAcceleration.segment<3>(taskOffset + 3) =
				settings.orientationGain * desiredTwist.segment<3>(taskOffset + 3)
				- settings.orientationDamping * taskVelocity.segment<3>(taskOffset + 3);
		}
	}

	const Eigen::MatrixXf taskInertia =
		operationalSpacePseudoInverse(taskInverseMass, settings.pseudoinverseThreshold);
	Eigen::VectorXf activeTorques = jacobian.transpose() * taskInertia * taskAcceleration;

	if (settings.enableNullspace) {
		assert(settings.homePosition.size() == activeDofCount);
		const Eigen::VectorXf positions = generalizedJointPositions(articulation);
		Eigen::VectorXf activePositions(activeDofCount);
		for (int activeDof = 0; activeDof < activeDofCount; ++activeDof) {
			activePositions(activeDof) = positions(activeDofs[activeDof]);
		}
		const Eigen::MatrixXf dynamicallyConsistentInverse =
			inverseMassJacobianTranspose * taskInertia;
		const Eigen::MatrixXf nullspaceProjector =
			Eigen::MatrixXf::Identity(activeDofCount, activeDofCount)
			- jacobian.transpose() * dynamicallyConsistentInverse.transpose();
		const Eigen::VectorXf tauHome =
			settings.nullspaceGain * (settings.homePosition - activePositions)
			- settings.nullspaceDamping * activeVelocities;
		activeTorques += nullspaceProjector * tauHome;
	}

	activeTorques += activeBias;
	for (int activeDof = 0; activeDof < activeDofCount; ++activeDof) {
		torques(activeDofs[activeDof]) =
			std::clamp(activeTorques(activeDof), -settings.maxJointTorque, settings.maxJointTorque);
	}
	return torques;
}
