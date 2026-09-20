#pragma once

#include <algorithm>

#include "dynamics.h"
#include "types.h"

namespace nanophysx {

// Prepare joint drives, friction, position limits and velocity limits.
// Contact preparation lives in contact.h. Solver schedules apply impulses.

// Prepare the method-specific drive coefficients using the shared joint response.
inline void prepareJointDrive(
	JointConstraint& row, const Joint& joint, int linkId, float response, const Simulation& sim) {
	const float dt = sim.settings.physicsDt;
	const float driveDt = sim.settings.solverType == SolverType::TGS ? sim.scratch.solver.substepDt : dt;
	const float positionError = sim.data.targetQ(linkId) - sim.data.q(linkId);
	const float targetVelocity = sim.data.targetQd(linkId);
	const float a = driveDt * (driveDt * joint.kp + joint.kd);
	const float b = driveDt * joint.kd * targetVelocity;
	const float x = 1.0f / (1.0f + a * response);
	row.driveImpulse = 0.0f;
	row.driveMaxImpulse = joint.driveMaxForce * dt;
	row.driveVelocityMultiplier = -x * a;
	if (sim.settings.solverType == SolverType::TGS) {
		const float initialBias = positionError - (dt - driveDt) * targetVelocity;
		row.driveImpulseMultiplier = 1.0f;
		row.driveBiasCoefficient = joint.kp * x * driveDt;
		row.driveTargetVelocityWithBias = x * b + row.driveBiasCoefficient * initialBias;
		row.driveTargetPositionBias = row.driveBiasCoefficient * targetVelocity;
	} else {
		row.driveTargetVelocityWithBias = x * b + joint.kp * x * dt * positionError;
		row.driveImpulseMultiplier = 1.0f - x;
		row.driveBiasCoefficient = 0.0f;
		row.driveTargetPositionBias = 0.0f;
	}
}

// Prepare one response per needed joint at the starting pose. The four kinds of
// constraint share that response but keep their coefficients and impulses separate.
inline void prepareJointConstraints(Simulation& sim) {
	const Dynamics& scratch = sim.scratch.dynamics;
	Constraints& constraints = sim.scratch.constraints;
	updateArticulationLinkCfm(sim);
	// Keep indexed rows alive so their response vectors retain storage between steps.
	constraints.joints.resize(jointCount(sim.model));
	for (int linkId = 0; linkId < jointCount(sim.model); ++linkId) {
		const Joint& joint = sim.model.joints[linkId];
		JointConstraint& row = constraints.joints[linkId];
		row.active = false;

		if (joint.dofLocked) {
			continue;
		}

		const float response = computeJointAxisImpulseResponse(sim, linkId);
		if (response <= sim.settings.minJointConstraintResponse) {
			continue;
		}
		// Joint response regularization.
		float cfm = scratch.linkCfm[linkId];
		const int parent = joint.parentBody;
		if (parent >= 0) {
			cfm = std::max(cfm, scratch.linkCfm[parent]);
		}
		row.reciprocalRegularizedResponse = 1.0f / (response + cfm);

		prepareJointDrive(row, joint, linkId, response, sim);
		row.frictionImpulse = 0.0f;
		row.staticFrictionImpulse = joint.staticFrictionEffort * sim.settings.physicsDt;
		row.dynamicFrictionImpulse = joint.dynamicFrictionEffort * sim.settings.physicsDt;
		row.viscousFrictionImpulseCoefficient = joint.viscousFrictionCoefficient * sim.settings.physicsDt;
		row.limitImpulseLow = 0.0f;
		row.limitImpulseHigh = 0.0f;
		row.limitErrorLow = sim.data.q(linkId) - joint.limitLower;
		row.limitErrorHigh = joint.limitUpper - sim.data.q(linkId);
		row.active = true;
	}
}

}  // namespace nanophysx
