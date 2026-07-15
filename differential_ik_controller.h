#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cassert>
#include <vector>

#include "aba.h"

struct DifferentialIkPointTarget {
	int linkId = -1;
	Vec3 pointInLink = Vec3::Zero();
	Vec3 targetPositionWorld = Vec3::Zero();
};

struct DifferentialIkSettings {
	float positionGain = 1.0f;
	float damping = 1.0e-4f;
	float targetIntegrationDt = 1.0f;
	float maxJointVelocity = 0.0f;
	bool gravityCompensation = false;
	Vec3 gravity = Vec3(0.0f, 0.0f, GRAVITY_ACCELERATION);
};

inline Eigen::VectorXf updateDifferentialIkDriveTargets(Articulation& articulation,
	const std::vector<DifferentialIkPointTarget>& targets,
	const DifferentialIkSettings& settings = {}) {
	const int dofCount = articulation.dofCount();
	Eigen::VectorXf jointVelocities = Eigen::VectorXf::Zero(dofCount);
	if (targets.empty() || dofCount == 0) {
		return jointVelocities;
	}

	articulation.updateKinematics();
	if (settings.gravityCompensation) {
		const Eigen::VectorXf gravityForces =
			computeGravityCompensationForces(articulation, settings.gravity);
		for (Link& link : articulation.links) {
			Joint& joint = link.joint;
			for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
				const int globalDof = joint.dofOffset + localDof;
				joint.setAppliedForce(localDof, joint.tau[localDof] + gravityForces(globalDof));
			}
		}
	}
	Eigen::MatrixXf jacobian = Eigen::MatrixXf::Zero(3 * targets.size(), dofCount);
	Eigen::VectorXf error = Eigen::VectorXf::Zero(3 * targets.size());
	std::vector<bool> controlledDofs(dofCount, false);

	for (int targetIndex = 0; targetIndex < static_cast<int>(targets.size()); ++targetIndex) {
		const DifferentialIkPointTarget& target = targets[targetIndex];
		assert(target.linkId >= 0 && target.linkId < articulation.linkCount());
		const Vec3 pointWorld =
			transformPoint(articulation.links[target.linkId].poseWorld, target.pointInLink);
		error.segment<3>(3 * targetIndex) = target.targetPositionWorld - pointWorld;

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
				const Vec3 axisWorld =
					rotate(link.poseWorld.q, spatialMotionAngular(joint.motionSubspace(localDof)));
				jacobian.block<3, 1>(3 * targetIndex, globalDof) =
					cross(axisWorld, pointWorld - jointPositionWorld);
				controlledDofs[globalDof] = true;
			}
		}
	}

	const Eigen::MatrixXf system = jacobian * jacobian.transpose()
		+ settings.damping * Eigen::MatrixXf::Identity(error.size(), error.size());
	jointVelocities = jacobian.transpose() * system.ldlt().solve(settings.positionGain * error);

	if (settings.maxJointVelocity > 0.0f) {
		const float maximumVelocity = jointVelocities.cwiseAbs().maxCoeff();
		if (maximumVelocity > settings.maxJointVelocity) {
			jointVelocities *= settings.maxJointVelocity / maximumVelocity;
		}
	}

	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		Joint& joint = articulation.links[linkId].joint;
		if (joint.type == JointType::Revolute) {
			const int globalDof = joint.dofOffset;
			if (!controlledDofs[globalDof]) {
				continue;
			}
			const float unclampedTargetPosition =
				joint.q[0] + jointVelocities(globalDof) * settings.targetIntegrationDt;
			float targetPosition = unclampedTargetPosition;
			float targetVelocity = jointVelocities(globalDof);
			if (joint.limitsEnabled[0]) {
				targetPosition =
					std::clamp(targetPosition, joint.limitLower[0], joint.limitUpper[0]);
				if (targetPosition != unclampedTargetPosition) {
					targetVelocity = 0.0f;
				}
			}
			joint.targetQ[0] = targetPosition;
			joint.targetQd[0] = targetVelocity;
			continue;
		}

		bool controlsJoint = false;
		JointVector targetVelocity = JointVector::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			if (controlledDofs[globalDof]) {
				targetVelocity(localDof) = jointVelocities(globalDof);
				controlsJoint = true;
			}
		}
		if (!controlsJoint) {
			continue;
		}

		const Quat targetOrientation = (joint.qQuat
			* articulation.sphericalQuatFromComponents(
				linkId, targetVelocity * settings.targetIntegrationDt))
										   .normalized();
		JointVector targetPosition =
			articulation.sphericalRotationVectorComponents(linkId, targetOrientation);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			if (joint.limitsEnabled[localDof]) {
				const float unclampedTargetPosition = targetPosition(localDof);
				targetPosition(localDof) = std::clamp(unclampedTargetPosition,
					joint.limitLower[localDof],
					joint.limitUpper[localDof]);
				if (targetPosition(localDof) != unclampedTargetPosition) {
					targetVelocity(localDof) = 0.0f;
				}
			}
			joint.targetQ[localDof] = targetPosition(localDof);
			joint.targetQd[localDof] = targetVelocity(localDof);
		}
	}

	return jointVelocities;
}
