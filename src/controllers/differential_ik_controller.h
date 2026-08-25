#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cassert>
#include <vector>

#include "aba.h"

static constexpr float DIK_POSITION_GAIN = 1.0f;
static constexpr float DIK_DAMPING = 1.0e-4f;  // units: m^2/rad^2
static constexpr float DIK_TARGET_INTEGRATION_DT = 1.0f;
static constexpr float DIK_MAX_JOINT_VELOCITY = 0.0f;
static constexpr bool DIK_GRAVITY_COMPENSATION_ENABLED = true;

struct DifferentialIkPointTarget {
	int linkId = -1;
	Vec3 pointInLink = Vec3::Zero();		  // units: m
	Vec3 targetPositionWorld = Vec3::Zero();  // units: m
};

struct DifferentialIkSettings {
	float positionGain = DIK_POSITION_GAIN;					// units: 1/s
	float damping = DIK_DAMPING;							// units: m^2/rad^2
	float targetIntegrationDt = DIK_TARGET_INTEGRATION_DT;	// units: s
	float maxJointVelocity = DIK_MAX_JOINT_VELOCITY;		// units: rad/s
	bool gravityCompensation = DIK_GRAVITY_COMPENSATION_ENABLED;
	Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);  // units: m/s^2
};

inline Eigen::VectorXf updateDifferentialIkDriveTargets(Articulation& articulation,
	const std::vector<DifferentialIkPointTarget>& targets,
	const DifferentialIkSettings& settings = {}) {
	const int dofCount = articulation.dofCount();
	if (targets.empty() || dofCount == 0) {
		return Eigen::VectorXf::Zero(dofCount);
	}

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
	Eigen::VectorXf jointVelocities =
		jacobian.transpose() * system.ldlt().solve(settings.positionGain * error);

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
			float targetPosition =
				joint.q[0] + jointVelocities(globalDof) * settings.targetIntegrationDt;
			if (joint.limitsEnabled[0]) {
				targetPosition =
					std::clamp(targetPosition, joint.limitLower[0], joint.limitUpper[0]);
			}
			joint.targetQ[0] = targetPosition;
			joint.targetQd[0] = 0.0f;
			continue;
		}

		// Collect velocities only for spherical DOFs that affect a requested target.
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
				targetPosition(localDof) = std::clamp(targetPosition(localDof),
					joint.limitLower[localDof],
					joint.limitUpper[localDof]);
			}
			joint.targetQ[localDof] = targetPosition(localDof);
			joint.targetQd[localDof] = 0.0f;
		}
	}

	return jointVelocities;
}
