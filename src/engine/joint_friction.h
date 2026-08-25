#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "joint_constraint.h"

struct JointFrictionRow {
	int linkId = -1;
	Vec3 axisInChild = Vec3::Zero();
	float staticFrictionImpulse = 0.0f;
	float dynamicFrictionImpulse = 0.0f;
	float viscousFrictionImpulseCoefficient = 0.0f;
	float accumulatedImpulse = 0.0f;
	float reciprocalResponse = 0.0f;
	Eigen::VectorXf jointDeltaVelocityPerImpulse;
};

struct JointFrictionState {
	std::vector<JointFrictionRow> rows;
};

inline float computeJointFrictionImpulse(float candidateImpulse,
	float staticFrictionImpulse,
	float dynamicFrictionImpulse,
	float viscousFrictionImpulseCoefficient,
	float jointVelocity) {
	if (std::abs(candidateImpulse) <= staticFrictionImpulse) {
		return candidateImpulse;
	}
	const float slidingImpulse =
		dynamicFrictionImpulse + viscousFrictionImpulseCoefficient * std::abs(jointVelocity);
	return std::clamp(candidateImpulse, -slidingImpulse, slidingImpulse);
}

inline JointFrictionState prepareJointFriction(const Articulation& articulation,
	float dt,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch) {
	JointFrictionState state;
	if (dt <= 0.0f) {
		return state;
	}

	JointAxisImpulseResponse axisResponse;
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const float staticEffort = joint.staticFrictionEffort[localDof];
			const float dynamicEffort = joint.dynamicFrictionEffort[localDof];
			const float viscousCoefficient = joint.viscousFrictionCoefficient[localDof];
			assert(std::isfinite(staticEffort) && staticEffort >= dynamicEffort);
			assert(std::isfinite(dynamicEffort) && dynamicEffort >= 0.0f);
			assert(std::isfinite(viscousCoefficient) && viscousCoefficient >= 0.0f);
			if (joint.dofLocked[localDof] || (staticEffort == 0.0f && viscousCoefficient == 0.0f)) {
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

			JointFrictionRow row;
			row.linkId = linkId;
			row.axisInChild = axisInChild;
			row.staticFrictionImpulse = staticEffort * dt;
			row.dynamicFrictionImpulse = dynamicEffort * dt;
			row.viscousFrictionImpulseCoefficient = viscousCoefficient * dt;
			row.reciprocalResponse =
				1.0f / (axisResponse.response + jointConstraintCfm(articulation, linkId));
			row.jointDeltaVelocityPerImpulse = axisResponse.jointDeltaVelocityPerImpulse;
			state.rows.push_back(row);
		}
	}
	return state;
}

inline void solveJointFrictionIteration(Articulation& articulation, JointFrictionState& state) {
	for (JointFrictionRow& row : state.rows) {
		const float velocity = jointAxisRelativeVelocity(articulation, row.linkId, row.axisInChild);
		const float candidateImpulse = row.accumulatedImpulse - velocity * row.reciprocalResponse;
		const float impulse = computeJointFrictionImpulse(candidateImpulse,
			row.staticFrictionImpulse,
			row.dynamicFrictionImpulse,
			row.viscousFrictionImpulseCoefficient,
			velocity);
		const float deltaImpulse = impulse - row.accumulatedImpulse;
		row.accumulatedImpulse = impulse;
		applyJointConstraintImpulse(articulation, row.jointDeltaVelocityPerImpulse, deltaImpulse);
	}
}
