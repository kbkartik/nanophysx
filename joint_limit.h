#pragma once

#include <algorithm>
#include <vector>

#include "joint_constraint.h"

struct JointLimitRow {
	int linkId = -1;
	int localDof = 0;
	Vec3 axisInChild = Vec3::Zero();
	float errorLow = 0.0f;
	float errorHigh = 0.0f;
	float lowImpulse = 0.0f;
	float highImpulse = 0.0f;
	float response = 0.0f;
	float reciprocalResponse = 0.0f;
	Eigen::VectorXf jointDeltaVelocityPerImpulse;
};

struct JointLimitState {
	std::vector<JointLimitRow> rows;
};

inline JointVector jointPositionComponents(const Articulation& articulation, int linkId) {
	const Joint& joint = articulation.links[linkId].joint;
	JointVector position = JointVector::Zero();
	if (joint.type == JointType::Spherical) {
		return articulation.sphericalRotationVectorComponents(linkId, joint.qQuat);
	}
	position(0) = joint.q[0];
	return position;
}

inline JointLimitState prepareJointLimits(const Articulation& articulation,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch) {
	JointLimitState state;
	JointAxisImpulseResponse axisResponse;
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		const JointVector position = jointPositionComponents(articulation, linkId);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof] || !joint.limitsEnabled[localDof]
				|| joint.limitLower[localDof] > joint.limitUpper[localDof]) {
				continue;
			}

			const Vec3 axisInChild =
				normalizedOrZero(spatialMotionAngular(joint.motionSubspace(localDof)));
			computeJointAxisImpulseResponse(
				articulation, linkId, localDof, scratch, responseScratch, axisResponse);
			if (axisInChild.squaredNorm() == 0.0f
				|| axisResponse.response <= MIN_JOINT_CONSTRAINT_RESPONSE) {
				continue;
			}

			JointLimitRow row;
			row.linkId = linkId;
			row.localDof = localDof;
			row.axisInChild = axisInChild;
			row.errorLow = position(localDof) - joint.limitLower[localDof];
			row.errorHigh = joint.limitUpper[localDof] - position(localDof);
			row.response = axisResponse.response;
			row.reciprocalResponse =
				1.0f / (axisResponse.response + jointConstraintCfm(articulation, linkId));
			row.jointDeltaVelocityPerImpulse = axisResponse.jointDeltaVelocityPerImpulse;
			state.rows.push_back(row);
		}
	}
	return state;
}

// PhysX-style projected solve for the lower and upper unilateral bounds.
inline float solveJointLimitRow(Articulation& articulation,
	JointLimitRow& row,
	float dt,
	bool velocityIteration,
	float erp = JOINT_LIMIT_ERP) {
	if (dt <= 0.0f) {
		return 0.0f;
	}

	float jointVelocity = jointAxisRelativeVelocity(articulation, row.linkId, row.axisInChild);
	const float futurePositionDelta = jointVelocity * dt;
	const float currentErrorLow = row.errorLow;
	const float nextErrorLow = row.errorLow + futurePositionDelta;
	const float currentErrorHigh = row.errorHigh;
	const float nextErrorHigh = row.errorHigh - futurePositionDelta;

	float deltaImpulse = 0.0f;
	bool limited = false;
	if (currentErrorLow < 0.0f || nextErrorLow < 0.0f) {
		float targetVelocity = jointVelocity;
		limited = true;
		if (currentErrorLow < 0.0f) {
			if (!velocityIteration) {
				targetVelocity = -currentErrorLow * erp / dt;
			}
		} else {
			targetVelocity = -currentErrorLow / dt;
		}

		const float candidate =
			row.lowImpulse + (targetVelocity - jointVelocity) * row.reciprocalResponse;
		const float newImpulse = std::max(candidate, 0.0f);
		deltaImpulse = newImpulse - row.lowImpulse;
		row.lowImpulse = newImpulse;
	} else if (currentErrorHigh < 0.0f || nextErrorHigh < 0.0f) {
		float targetVelocity = jointVelocity;
		limited = true;
		if (currentErrorHigh < 0.0f) {
			if (!velocityIteration) {
				targetVelocity = currentErrorHigh * erp / dt;
			}
		} else {
			targetVelocity = currentErrorHigh / dt;
		}

		const float candidate =
			row.highImpulse + (targetVelocity - jointVelocity) * row.reciprocalResponse;
		const float newImpulse = std::min(candidate, 0.0f);
		deltaImpulse = newImpulse - row.highImpulse;
		row.highImpulse = newImpulse;
	}

	if (!limited) {
		const float impulseForZeroVelocity = -jointVelocity * row.reciprocalResponse;
		if (jointVelocity > 0.0f) {
			deltaImpulse = std::max(impulseForZeroVelocity, -row.lowImpulse);
			row.lowImpulse += deltaImpulse;
		} else {
			deltaImpulse = std::min(impulseForZeroVelocity, -row.highImpulse);
			row.highImpulse += deltaImpulse;
		}
	}

	applyJointConstraintImpulse(articulation, row.jointDeltaVelocityPerImpulse, deltaImpulse);
	return deltaImpulse;
}

inline void solveJointLimitIteration(Articulation& articulation,
	JointLimitState& state,
	float dt,
	bool velocityIteration,
	float erp = JOINT_LIMIT_ERP) {
	for (JointLimitRow& row : state.rows) {
		solveJointLimitRow(articulation, row, dt, velocityIteration, erp);
	}
}
