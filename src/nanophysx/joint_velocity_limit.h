#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "joint_constraint.h"

struct JointVelocityLimitRow {
	int linkId = -1;
	Vec3 axisInChild = Vec3::Zero();
	float maximumVelocity = 0.0f;
	float reciprocalResponse = 0.0f;
	Eigen::VectorXf jointDeltaVelocityPerImpulse;
};

struct JointVelocityLimitState {
	std::vector<JointVelocityLimitRow> rows;
	int rowCount = 0;
};

// Match PhysX articulation setup: if any active DOF starts above its velocity
// limit, scale every active joint velocity by one common ratio. This happens
// once before ABA; the solver rows below handle velocities generated afterward.
inline float preScaleJointVelocitiesToLimits(Articulation& articulation) {
	float ratio = 1.0f;
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const float maximumVelocity = joint.maxJointVelocity[localDof];
			const float velocityMagnitude = std::abs(joint.qd[localDof]);
			assert(maximumVelocity >= 0.0f);
			if (joint.dofLocked[localDof] || !std::isfinite(maximumVelocity)
				|| maximumVelocity < 0.0f || velocityMagnitude == 0.0f) {
				continue;
			}
			ratio = std::min(ratio, maximumVelocity / velocityMagnitude);
		}
	}

	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			joint.setVelocity(localDof, joint.qd[localDof] * ratio);
		}
	}
	articulation.updateVelocities();
	return ratio;
}

inline void prepareJointVelocityLimits(const Articulation& articulation,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch,
	JointVelocityLimitState& state) {
	state.rowCount = 0;
	// Keep row objects alive so their response vectors retain storage.
	state.rows.resize(articulation.dofCount());
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const float maximumVelocity = joint.maxJointVelocity[localDof];
			assert(maximumVelocity >= 0.0f);
			if (joint.dofLocked[localDof] || !std::isfinite(maximumVelocity)
				|| maximumVelocity < 0.0f) {
				continue;
			}

			const Vec3 axisInChild =
				normalizedOrZero(spatialMotionAngular(joint.motionSubspace(localDof)));
			JointVelocityLimitRow& row = state.rows[state.rowCount];
			const float response = computeJointAxisImpulseResponse(articulation,
				linkId,
				localDof,
				scratch,
				responseScratch,
				row.jointDeltaVelocityPerImpulse);
			if (axisInChild.squaredNorm() == 0.0f || response <= MIN_JOINT_CONSTRAINT_RESPONSE) {
				continue;
			}

			row.linkId = linkId;
			row.axisInChild = axisInChild;
			row.maximumVelocity = maximumVelocity;
			row.reciprocalResponse = 1.0f / (response + jointConstraintCfm(articulation, linkId));
			++state.rowCount;
		}
	}
}

inline void solveJointVelocityLimitIteration(
	Articulation& articulation, JointVelocityLimitState& state) {
	for (int rowIndex = 0; rowIndex < state.rowCount; ++rowIndex) {
		JointVelocityLimitRow& row = state.rows[rowIndex];
		const float velocity = jointAxisRelativeVelocity(articulation, row.linkId, row.axisInChild);
		const float limitedVelocity =
			std::clamp(velocity, -row.maximumVelocity, row.maximumVelocity);
		const float impulse = (limitedVelocity - velocity) * row.reciprocalResponse;
		applyJointConstraintImpulse(articulation, row.jointDeltaVelocityPerImpulse, impulse);
	}
}
