#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "joint_constraint.h"

inline JointVector sphericalDrivePositionError(const Articulation& articulation, int linkId) {
	const Joint& joint = articulation.links[linkId].joint;
	Vec3 targetRotationVector = Vec3::Zero();
	for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
		if (!joint.dofLocked[localDof]) {
			validateSphericalPosition(joint.targetQ[localDof]);
			targetRotationVector +=
				spatialMotionAngular(joint.motionSubspace(localDof)) * joint.targetQ[localDof];
		}
	}
	const Quat targetOrientation = quatFromRotationVector(targetRotationVector);
	const Vec3 orientationError =
		rotationVectorFromQuat(joint.qQuat.conjugate() * targetOrientation);

	JointVector error = JointVector::Zero();
	for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
		error(localDof) =
			spatialMotionAngular(joint.motionSubspace(localDof)).dot(orientationError);
	}
	return error;
}

inline JointVector jointDrivePositionError(const Articulation& articulation, int linkId) {
	const Joint& joint = articulation.links[linkId].joint;
	if (joint.type == JointType::Spherical) {
		return sphericalDrivePositionError(articulation, linkId);
	}
	JointVector error = JointVector::Zero();
	error(0) = joint.targetQ[0] - joint.q[0];
	return error;
}

// NanoSim implements PhysX force drives. PhysX acceleration drives are out of scope.
struct ImplicitDriveCoefficients {
	float targetVelocityWithBias = 0.0f;
	float velocityMultiplier = 0.0f;
	float impulseMultiplier = 0.0f;
};

struct ImplicitDriveRow {
	int linkId = -1;
	int localDof = 0;
	Vec3 axisInChild = Vec3::Zero();
	float accumulatedImpulse = 0.0f;
	float maxImpulse = std::numeric_limits<float>::infinity();
	ImplicitDriveCoefficients coefficients;
	Eigen::VectorXf jointDeltaVelocityPerImpulse;
};

struct ImplicitDriveState {
	std::vector<ImplicitDriveRow> rows;
};

inline ImplicitDriveCoefficients computeImplicitDriveCoefficients(float stiffness,
	float damping,
	float dt,
	float response,
	float positionError,
	float targetVelocity) {
	ImplicitDriveCoefficients coefficients;
	const float a = dt * (dt * stiffness + damping);
	const float b = dt * damping * targetVelocity;
	const float x = response > 0.0f ? 1.0f / (1.0f + a * response) : 0.0f;
	coefficients.targetVelocityWithBias = x * b + stiffness * x * dt * positionError;
	coefficients.velocityMultiplier = -x * a;
	coefficients.impulseMultiplier = 1.0f - x;
	return coefficients;
}

inline ImplicitDriveState prepareImplicitDrive(Articulation& articulation,
	float dt,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch) {
	ImplicitDriveState state;
	if (dt <= 0.0f) {
		return state;
	}

	JointAxisImpulseResponse response;
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		const JointVector positionError = jointDrivePositionError(articulation, linkId);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			if (!joint.motorEnabled[localDof]) {
				continue;
			}
			const Vec3 axisInChild =
				normalizedOrZero(spatialMotionAngular(joint.motionSubspace(localDof)));
			computeJointAxisImpulseResponse(
				articulation, linkId, localDof, scratch, responseScratch, response);
			if (axisInChild.squaredNorm() == 0.0f
				|| response.response <= MIN_JOINT_CONSTRAINT_RESPONSE) {
				continue;
			}

			ImplicitDriveRow row;
			row.linkId = linkId;
			row.localDof = localDof;
			row.axisInChild = axisInChild;
			row.maxImpulse = std::isfinite(joint.driveMaxForce[localDof])
				? std::max(0.0f, joint.driveMaxForce[localDof]) * dt
				: std::numeric_limits<float>::infinity();
			row.coefficients = computeImplicitDriveCoefficients(joint.kp[localDof],
				joint.kd[localDof],
				dt,
				response.response,
				positionError(localDof),
				joint.targetQd[localDof]);
			row.jointDeltaVelocityPerImpulse = response.jointDeltaVelocityPerImpulse;
			state.rows.push_back(row);
		}
	}
	return state;
}

inline void solveImplicitDriveIteration(Articulation& articulation, ImplicitDriveState& state) {
	for (ImplicitDriveRow& row : state.rows) {
		const float velocity = jointAxisRelativeVelocity(articulation, row.linkId, row.axisInChild);
		const float impulse = row.accumulatedImpulse * row.coefficients.impulseMultiplier
			+ velocity * row.coefficients.velocityMultiplier
			+ row.coefficients.targetVelocityWithBias;
		const float clampedImpulse = std::clamp(impulse, -row.maxImpulse, row.maxImpulse);
		const float deltaImpulse = clampedImpulse - row.accumulatedImpulse;
		row.accumulatedImpulse = clampedImpulse;

		applyJointConstraintImpulse(articulation, row.jointDeltaVelocityPerImpulse, deltaImpulse);
	}
}
