#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "joint_constraint.h"

enum class DriveMode { Explicit, Implicit };

inline JointVector sphericalDrivePositionError(const Articulation& articulation, int linkId) {
	const Joint& joint = articulation.links[linkId].joint;
	Vec3 targetRotationVector = Vec3::Zero();
	for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
		if (!joint.dofLocked[localDof]) {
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

inline Eigen::VectorXf buildAppliedForces(Articulation& articulation) {
	Eigen::VectorXf appliedForces = Eigen::VectorXf::Zero(articulation.dofCount());
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		Joint& joint = articulation.links[linkId].joint;
		const JointVector positionError = jointDrivePositionError(articulation, linkId);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const float velocity = joint.qd[localDof];

			float driveForce = 0.0f;
			if (!joint.dofLocked[localDof] && joint.motorEnabled[localDof]) {
				const float requestedDriveForce = joint.kp[localDof] * positionError(localDof)
				    + joint.kd[localDof] * (joint.targetQd[localDof] - velocity);
				const float maxDriveForce = std::max(0.0f, joint.driveMaxForce[localDof]);
				driveForce = std::isfinite(maxDriveForce)
				    ? std::clamp(requestedDriveForce, -maxDriveForce, maxDriveForce)
				    : requestedDriveForce;
			}

			joint.setAppliedForce(localDof, driveForce);
			appliedForces(joint.dofOffset + localDof) = joint.tau[localDof];
		}
	}
	return appliedForces;
}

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
	ImplicitDriveCoefficients positionCoefficients;
	ImplicitDriveCoefficients velocityCoefficients;
	Eigen::VectorXf jointDeltaVelocityPerImpulse;
};

struct ImplicitDriveState {
	Eigen::VectorXf velocityBeforeDrive;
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

inline ImplicitDriveState prepareImplicitDrive(
    Articulation& articulation, float dt, const ABAScratch& scratch) {
	ImplicitDriveState state;
	state.velocityBeforeDrive = Eigen::VectorXf::Zero(articulation.dofCount());
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			state.velocityBeforeDrive(joint.dofOffset + localDof) = joint.qd[localDof];
		}
	}
	if (dt <= 0.0f) {
		return state;
	}

	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		const JointVector positionError = jointDrivePositionError(articulation, linkId);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof] || !joint.motorEnabled[localDof]) {
				continue;
			}
			const Vec3 axisInChild =
			    normalizedOrZero(spatialMotionAngular(joint.motionSubspace(localDof)));
			const JointAxisImpulseResponse response =
			    computeJointAxisImpulseResponse(articulation, linkId, localDof, scratch);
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
			row.positionCoefficients = computeImplicitDriveCoefficients(joint.kp[localDof],
			    joint.kd[localDof],
			    dt,
			    response.response,
			    positionError(localDof),
			    joint.targetQd[localDof]);
			row.velocityCoefficients = computeImplicitDriveCoefficients(joint.kp[localDof],
			    joint.kd[localDof],
			    dt,
			    response.response,
			    0.0f,
			    joint.targetQd[localDof]);
			row.jointDeltaVelocityPerImpulse = response.jointDeltaVelocityPerImpulse;
			state.rows.push_back(row);
		}
	}
	return state;
}

inline ImplicitDriveState prepareImplicitDrive(Articulation& articulation, float dt) {
	const ABAScratch scratch = prepareABAScratch(articulation);
	return prepareImplicitDrive(articulation, dt, scratch);
}

inline void solveImplicitDriveIteration(
    Articulation& articulation, ImplicitDriveState& state, bool positionCorrection) {
	for (ImplicitDriveRow& row : state.rows) {
		const ImplicitDriveCoefficients& coefficients =
		    positionCorrection ? row.positionCoefficients : row.velocityCoefficients;
		const float velocity = jointAxisRelativeVelocity(articulation, row.linkId, row.axisInChild);
		const float impulse = row.accumulatedImpulse * coefficients.impulseMultiplier
		    + velocity * coefficients.velocityMultiplier + coefficients.targetVelocityWithBias;
		const float clampedImpulse = std::clamp(impulse, -row.maxImpulse, row.maxImpulse);
		const float deltaImpulse = clampedImpulse - row.accumulatedImpulse;
		row.accumulatedImpulse = clampedImpulse;

		applyJointConstraintImpulse(articulation, row.jointDeltaVelocityPerImpulse, deltaImpulse);
	}
}

inline void finishImplicitDrive(
    Articulation& articulation, const ImplicitDriveState& state, float dt) {
	if (dt <= 0.0f || state.velocityBeforeDrive.size() != articulation.dofCount()) {
		return;
	}
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			joint.setAcceleration(localDof,
			    joint.qdd[localDof]
			        + (joint.qd[localDof] - state.velocityBeforeDrive(globalDof)) / dt);
		}
	}
	articulation.updateKinematics();
}

inline void solveImplicitDriveVelocities(Articulation& articulation, float dt, int iterations = 4) {
	if (dt <= 0.0f) {
		return;
	}
	ImplicitDriveState state = prepareImplicitDrive(articulation, dt);
	for (int iteration = 0; iteration < iterations; ++iteration) {
		solveImplicitDriveIteration(articulation, state, true);
	}
	finishImplicitDrive(articulation, state, dt);
}
