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
	int rowCount = 0;
};

inline void prepareJointLimits(const Articulation& articulation,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch,
	JointLimitState& state) {
	state.rowCount = 0;
	// Keep row objects alive so their response vectors retain storage.
	state.rows.resize(articulation.dofCount());
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof] || !joint.limitsEnabled[localDof]
				|| joint.limitLower[localDof] > joint.limitUpper[localDof]) {
				continue;
			}

			const Vec3 axisInChild =
				normalizedOrZero(spatialMotionAngular(joint.motionSubspace(localDof)));
			JointLimitRow& row = state.rows[state.rowCount];
			const float response = computeJointAxisImpulseResponse(articulation,
				linkId,
				localDof,
				scratch,
				responseScratch,
				row.jointDeltaVelocityPerImpulse);
			if (axisInChild.squaredNorm() == 0.0f || response <= MIN_JOINT_CONSTRAINT_RESPONSE) {
				continue;
			}

			row.lowImpulse = 0.0f;
			row.highImpulse = 0.0f;
			row.linkId = linkId;
			row.localDof = localDof;
			row.axisInChild = axisInChild;
			row.errorLow = joint.q[localDof] - joint.limitLower[localDof];
			row.errorHigh = joint.limitUpper[localDof] - joint.q[localDof];
			row.response = response;
			row.reciprocalResponse = 1.0f / (response + jointConstraintCfm(articulation, linkId));
			++state.rowCount;
		}
	}
}

// PhysX-style projected solve for the lower and upper unilateral bounds.
inline float solveJointLimitRow(
	Articulation& articulation, JointLimitRow& row, float dt, bool velocityIteration, float erp) {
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
	float erp) {
	for (int rowIndex = 0; rowIndex < state.rowCount; ++rowIndex) {
		JointLimitRow& row = state.rows[rowIndex];
		solveJointLimitRow(articulation, row, dt, velocityIteration, erp);
	}
}
