#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

#include "contact_manifold.h"
#include "joint_constraint.h"
#include "joint_drive.h"
#include "joint_friction.h"
#include "joint_limit.h"
#include "joint_velocity_limit.h"
#include "simulation_settings.h"

/*
Temporal Gauss-Seidel prepares constraint responses once, then advances temporary
poses after every position iteration. Constraint geometry is corrected from the
accumulated temporal motion while impulses continue to act through the response
matrices prepared at the beginning of the step.
*/

struct TGSDriveCoefficients {
	float targetVelocityWithInitialBias = 0.0f;
	float biasCoefficient = 0.0f;
	float velocityMultiplier = 0.0f;
	float impulseMultiplier = 1.0f;
	float targetPositionBias = 0.0f;
};

struct TGSDriveRow {
	int linkId = -1;
	int localDof = 0;
	Vec3 axisInChild = Vec3::Zero();
	float accumulatedImpulse = 0.0f;
	float maxImpulse = std::numeric_limits<float>::infinity();
	TGSDriveCoefficients coefficients;
	Eigen::VectorXf jointDeltaVelocityPerImpulse;
};

struct TGSDriveState {
	std::vector<TGSDriveRow> rows;
};

struct TGSContactTemporalRow {
	// Body-local witness positions; W is the local frame of a static body.
	Vec3 localPointA = Vec3::Zero();
	Vec3 localPointB = Vec3::Zero();
	float initialGeometricError = 0.0f;
	float initialError = 0.0f;
	float targetVelocity = 0.0f;
	float biasScale = 0.0f;
};

struct TGSFrictionTemporalRow {
	// Body-local anchor positions; W is the local frame of a static body.
	Vec3 localPointA = Vec3::Zero();
	Vec3 localPointB = Vec3::Zero();
};

struct TGSSolveState {
	TGSDriveState jointDrives;
	JointFrictionState jointFriction;
	JointLimitState jointLimits;
	JointVelocityLimitState jointVelocityLimits;
	std::vector<TGSContactTemporalRow> contactRows;
	std::vector<FrictionAnchorSolverRow> frictionRows;
	std::vector<TGSFrictionTemporalRow> frictionTemporalRows;
	Articulation temporalArticulation;
	RigidBody temporalRigidBody;
	Eigen::VectorXf jointPositionDelta;
	Eigen::VectorXf velocityBeforeConstraints;
	float stepDt = 0.0f;
	float elapsedTime = 0.0f;
	float biasCoefficient = 0.0f;
	float contactScale = 0.0f;
};

enum class TGSContactSolveGroup {
	Dynamic,
	Static,
};

inline TGSContactSolveGroup tgsContactSolveGroup(const ContactPoint& contact) {
	return contact.bodyA.type == ContactBodyType::Static
			|| contact.bodyB.type == ContactBodyType::Static
		? TGSContactSolveGroup::Static
		: TGSContactSolveGroup::Dynamic;
}

inline bool sameTGSContactPatch(const ContactPoint& a, const ContactPoint& b) {
	return a.cacheManifoldIndex >= 0 && a.cacheFrictionPatchIndex >= 0
		&& a.cacheManifoldIndex == b.cacheManifoldIndex
		&& a.cacheFrictionPatchIndex == b.cacheFrictionPatchIndex;
}

inline Eigen::VectorXf tgsJointVelocities(const Articulation& articulation) {
	Eigen::VectorXf velocities = Eigen::VectorXf::Zero(articulation.dofCount());
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			velocities(joint.dofOffset + localDof) = joint.qd[localDof];
		}
	}
	return velocities;
}

inline Vec3 tgsBodyWorldPoint(const ContactBody& body,
	const Vec3& pointLocal,
	const Articulation& articulation,
	const Articulation& temporalArticulation,
	const RigidBody& rigidBody,
	const RigidBody& temporalRigidBody) {
	switch (body.type) {
		case ContactBodyType::Static:
			return pointLocal;

		case ContactBodyType::RigidBody:
			if (body.rigid == &rigidBody) {
				return temporalRigidBody.position
					+ rotate(temporalRigidBody.orientation, pointLocal);
			}
			return bodyWorldPoint(body, pointLocal);

		case ContactBodyType::ArticulationLink:
			if (body.articulation == &articulation) {
				return transformPoint(
					temporalArticulation.links[body.linkId].poseWorld, pointLocal);
			}
			return bodyWorldPoint(body, pointLocal);
	}

	return pointLocal;
}

inline TGSDriveCoefficients computeTGSDriveCoefficients(float stiffness,
	float damping,
	float stepDt,
	float totalDt,
	float response,
	float positionError,
	float targetVelocity) {
	TGSDriveCoefficients coefficients;
	const float a = stepDt * (stepDt * stiffness + damping);
	const float b = stepDt * damping * targetVelocity;
	const float x = response > 0.0f ? 1.0f / (1.0f + a * response) : 0.0f;
	const float initialBias = positionError - (totalDt - stepDt) * targetVelocity;
	coefficients.biasCoefficient = stiffness * x * stepDt;
	coefficients.targetVelocityWithInitialBias = x * b + coefficients.biasCoefficient * initialBias;
	coefficients.velocityMultiplier = -x * a;
	coefficients.targetPositionBias = coefficients.biasCoefficient * targetVelocity;
	return coefficients;
}

inline TGSDriveState prepareTGSDrives(Articulation& articulation,
	float stepDt,
	float totalDt,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch) {
	TGSDriveState state;
	if (stepDt <= 0.0f || totalDt <= 0.0f) {
		return state;
	}

	JointAxisImpulseResponse response;
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		const JointVector positionError = jointDrivePositionError(articulation, linkId);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof] || !joint.motorEnabled[localDof]) {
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

			TGSDriveRow row;
			row.linkId = linkId;
			row.localDof = localDof;
			row.axisInChild = axisInChild;
			row.maxImpulse = std::isfinite(joint.driveMaxForce[localDof])
				? std::max(0.0f, joint.driveMaxForce[localDof]) * totalDt
				: std::numeric_limits<float>::infinity();
			row.coefficients = computeTGSDriveCoefficients(joint.kp[localDof],
				joint.kd[localDof],
				stepDt,
				totalDt,
				response.response,
				positionError(localDof),
				joint.targetQd[localDof]);
			row.jointDeltaVelocityPerImpulse = response.jointDeltaVelocityPerImpulse;
			state.rows.push_back(row);
		}
	}
	return state;
}

inline void solveTGSDriveIteration(Articulation& articulation,
	TGSDriveState& state,
	const Eigen::VectorXf& jointPositionDelta,
	float elapsedTime) {
	for (TGSDriveRow& row : state.rows) {
		const float velocity = jointAxisRelativeVelocity(articulation, row.linkId, row.axisInChild);
		const float positionDelta =
			jointPositionDelta(articulation.links[row.linkId].joint.dofOffset + row.localDof);
		const float impulse = row.accumulatedImpulse * row.coefficients.impulseMultiplier
			+ velocity * row.coefficients.velocityMultiplier
			+ row.coefficients.targetVelocityWithInitialBias
			- positionDelta * row.coefficients.biasCoefficient
			+ elapsedTime * row.coefficients.targetPositionBias;
		const float clampedImpulse = std::clamp(impulse, -row.maxImpulse, row.maxImpulse);
		const float deltaImpulse = clampedImpulse - row.accumulatedImpulse;
		row.accumulatedImpulse = clampedImpulse;
		applyJointConstraintImpulse(articulation, row.jointDeltaVelocityPerImpulse, deltaImpulse);
	}
}

inline void solveTGSJointLimitRow(Articulation& articulation,
	JointLimitRow& row,
	float jointPositionDelta,
	float stepDt,
	bool velocityIteration,
	float erp) {
	if (stepDt <= 0.0f) {
		return;
	}

	const float jointVelocity =
		jointAxisRelativeVelocity(articulation, row.linkId, row.axisInChild);
	const float futurePositionDelta = jointPositionDelta + jointVelocity * stepDt;
	const float currentErrorLow = row.errorLow + jointPositionDelta;
	const float nextErrorLow = row.errorLow + futurePositionDelta;
	const float currentErrorHigh = row.errorHigh - jointPositionDelta;
	const float nextErrorHigh = row.errorHigh - futurePositionDelta;

	float deltaImpulse = 0.0f;
	bool limited = false;
	if (currentErrorLow < 0.0f || nextErrorLow < 0.0f) {
		float targetVelocity = jointVelocity;
		limited = true;
		if (currentErrorLow < 0.0f) {
			if (!velocityIteration) {
				targetVelocity = -currentErrorLow * erp / stepDt;
			}
		} else {
			targetVelocity = -currentErrorLow / stepDt;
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
				targetVelocity = currentErrorHigh * erp / stepDt;
			}
		} else {
			targetVelocity = currentErrorHigh / stepDt;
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
}

inline void solveTGSJointLimitIteration(Articulation& articulation,
	JointLimitState& state,
	const Eigen::VectorXf& jointPositionDelta,
	float stepDt,
	bool velocityIteration,
	float erp) {
	for (JointLimitRow& row : state.rows) {
		const Joint& joint = articulation.links[row.linkId].joint;
		solveTGSJointLimitRow(articulation,
			row,
			jointPositionDelta(joint.dofOffset + row.localDof),
			stepDt,
			velocityIteration,
			erp);
	}
}

inline TGSContactTemporalRow prepareTGSContactPoint(ContactPoint& contact,
	float stepDt,
	float totalDt,
	float contactScale,
	const TGSSolverSettings& settings,
	ArticulationScratch& scratch) {
	TGSContactTemporalRow row;
	const Vec3 velocityA = bodyPointVelocityWorld(contact.bodyA, contact.pointAWorld);
	const Vec3 velocityB = bodyPointVelocityWorld(contact.bodyB, contact.pointBWorld);
	contact.normalWorld = normalizedOrZero(contact.normalWorld);
	buildWorldTangents(
		contact.normalWorld, velocityA - velocityB, contact.tangent0World, contact.tangent1World);

	// PhysX-parity approximation: summing the two responses is exact only for
	// independent systems. For two links of one articulation, the +j/-j relative
	// response is K_AA - K_AB - K_BA + K_BB and requires a coupled self-response.
	contact.effectiveInvMassMatrixWorld =
		computeBodyEffectiveMass(contact.bodyA, contact.pointAWorld, scratch)
		+ computeBodyEffectiveMass(contact.bodyB, contact.pointBWorld, scratch);
	contact.cfm = std::max(bodyCfm(contact.bodyA), bodyCfm(contact.bodyB));
	contact.effectiveInvMassNormal = contactConstraintResponseAlong(contact, contact.normalWorld);

	row.localPointA = bodyLocalPoint(contact.bodyA, contact.pointAWorld);
	row.localPointB = bodyLocalPoint(contact.bodyB, contact.pointBWorld);
	row.initialGeometricError =
		dot(contact.pointAWorld - contact.pointBWorld, contact.normalWorld) - contact.restDistance;
	const float separationError = contact.separation - contact.restDistance;
	const float relativeNormalVelocity = dot(velocityA - velocityB, contact.normalWorld);
	const bool reachesRestDistance =
		separationError <= 0.0f || separationError + totalDt * relativeNormalVelocity < 0.0f;
	const bool bounceActive = contact.restitution > 0.0f && reachesRestDistance
		&& relativeNormalVelocity < -settings.restitutionVelocityThreshold;
	row.targetVelocity = bounceActive ? -contact.restitution * relativeNormalVelocity : 0.0f;
	const float bounceTime =
		bounceActive ? totalDt + separationError / relativeNormalVelocity : 0.0f;
	row.initialError = separationError + row.targetVelocity * bounceTime;
	row.biasScale = separationError > 0.0f ? 1.0f / stepDt : contactScale / stepDt;
	contact.restitutionTargetVelocity = row.targetVelocity;
	contact.normalTargetVelocity = row.targetVelocity;
	return row;
}

inline float solveTGSNormalRow(ContactPoint& contact,
	const TGSContactTemporalRow& row,
	const Articulation& articulation,
	const Articulation& temporalArticulation,
	const RigidBody& rigidBody,
	const RigidBody& temporalRigidBody,
	float elapsedTime,
	bool velocityIteration,
	float maximumDepenetrationVelocity) {
	const Vec3 pointA = tgsBodyWorldPoint(contact.bodyA,
		row.localPointA,
		articulation,
		temporalArticulation,
		rigidBody,
		temporalRigidBody);
	const Vec3 pointB = tgsBodyWorldPoint(contact.bodyB,
		row.localPointB,
		articulation,
		temporalArticulation,
		rigidBody,
		temporalRigidBody);
	const float geometricError = dot(pointA - pointB, contact.normalWorld) - contact.restDistance;
	float error = row.initialError + geometricError - row.initialGeometricError
		- row.targetVelocity * elapsedTime;
	if (velocityIteration) {
		error = std::max(error, 0.0f);
	}
	const float biasVelocity =
		std::min(std::max(0.0f, maximumDepenetrationVelocity), -row.biasScale * error);
	const float currentVelocity = relativeNormalVelocity(contact);
	float deltaImpulse = 0.0f;
	if (contact.effectiveInvMassNormal > MIN_EFFECTIVE_INVERSE_MASS) {
		deltaImpulse =
			(row.targetVelocity + biasVelocity - currentVelocity) / contact.effectiveInvMassNormal;
	}
	const float oldImpulse = contact.normalLambda;
	contact.normalLambda =
		std::clamp(oldImpulse + deltaImpulse, 0.0f, std::max(0.0f, contact.maxNormalImpulse));
	return contact.normalLambda - oldImpulse;
}

inline void solveTGSFrictionRow(FrictionAnchorSolverRow& row,
	const TGSFrictionTemporalRow& temporalRow,
	const Articulation& articulation,
	const Articulation& temporalArticulation,
	const RigidBody& rigidBody,
	const RigidBody& temporalRigidBody,
	float stepDt,
	float contactScale,
	float frictionAnchorBiasFactor,
	ArticulationScratch& scratch) {
	const Vec3 pointA = tgsBodyWorldPoint(row.contact.bodyA,
		temporalRow.localPointA,
		articulation,
		temporalArticulation,
		rigidBody,
		temporalRigidBody);
	const Vec3 pointB = tgsBodyWorldPoint(row.contact.bodyB,
		temporalRow.localPointB,
		articulation,
		temporalArticulation,
		rigidBody,
		temporalRigidBody);
	const Vec3 anchorError = pointA - pointB;
	const float biasScale = frictionAnchorBiasFactor * contactScale / stepDt;
	const Vec3 relativeVelocity = relativeContactVelocityWorld(row.contact);
	const float response0 = contactConstraintResponseAlong(row.contact, row.contact.tangent0World);
	const float response1 = contactConstraintResponseAlong(row.contact, row.contact.tangent1World);
	const float oldImpulse0 = row.contact.frictionLambda0;
	const float oldImpulse1 = row.contact.frictionLambda1;
	float candidate0 = oldImpulse0;
	float candidate1 = oldImpulse1;
	if (response0 > MIN_EFFECTIVE_INVERSE_MASS) {
		const float bias0 = dot(anchorError, row.contact.tangent0World) * biasScale;
		candidate0 -=
			contactScale * (dot(relativeVelocity, row.contact.tangent0World) + bias0) / response0;
	}
	if (response1 > MIN_EFFECTIVE_INVERSE_MASS) {
		const float bias1 = dot(anchorError, row.contact.tangent1World) * biasScale;
		candidate1 -=
			contactScale * (dot(relativeVelocity, row.contact.tangent1World) + bias1) / response1;
	}

	const float candidateMagnitude = std::sqrt(candidate0 * candidate0 + candidate1 * candidate1);
	const float staticLimit = std::max(0.0f, row.contact.muStatic * row.contact.normalLambda);
	const float dynamicLimit = std::max(0.0f, row.contact.muDynamic * row.contact.normalLambda);
	if (candidateMagnitude > staticLimit) {
		row.staticFrictionBroken = true;
		const float ratio = candidateMagnitude > 0.0f
			? std::min(dynamicLimit, candidateMagnitude) / candidateMagnitude
			: 0.0f;
		candidate0 *= ratio;
		candidate1 *= ratio;
	}
	row.contact.frictionLambda0 = candidate0;
	row.contact.frictionLambda1 = candidate1;
	const Vec3 impulse = row.contact.tangent0World * (candidate0 - oldImpulse0)
		+ row.contact.tangent1World * (candidate1 - oldImpulse1);
	applyContactImpulse(row.contact, impulse, scratch);
}

inline void solveTGSContactGroup(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	TGSSolveState& state,
	TGSContactSolveGroup group,
	Articulation& articulation,
	RigidBody& rigidBody,
	bool velocityIteration,
	const TGSSolverSettings& settings,
	ArticulationScratch& scratch) {
	int patchStart = 0;
	while (patchStart < static_cast<int>(contacts.size())) {
		int patchEnd = patchStart + 1;
		while (patchEnd < static_cast<int>(contacts.size())
			&& sameTGSContactPatch(contacts[patchStart], contacts[patchEnd])) {
			++patchEnd;
		}

		const ContactPoint& firstContact = contacts[patchStart];
		if (tgsContactSolveGroup(firstContact) == group) {
			for (int contactIndex = patchStart; contactIndex < patchEnd; ++contactIndex) {
				ContactPoint& contact = contacts[contactIndex];
				const float deltaImpulse = solveTGSNormalRow(contact,
					state.contactRows[contactIndex],
					articulation,
					state.temporalArticulation,
					rigidBody,
					state.temporalRigidBody,
					state.elapsedTime,
					velocityIteration,
					settings.maximumDepenetrationVelocity);
				applyContactImpulse(contact, contact.normalWorld * deltaImpulse, scratch);
			}

			for (int frictionIndex = 0; frictionIndex < static_cast<int>(state.frictionRows.size());
				++frictionIndex) {
				FrictionAnchorSolverRow& row = state.frictionRows[frictionIndex];
				if (row.manifoldIndex == firstContact.cacheManifoldIndex
					&& row.patchIndex == firstContact.cacheFrictionPatchIndex) {
					manifolds.refreshFrictionAnchorNormalLambda(row, contacts);
					solveTGSFrictionRow(row,
						state.frictionTemporalRows[frictionIndex],
						articulation,
						state.temporalArticulation,
						rigidBody,
						state.temporalRigidBody,
						state.stepDt,
						state.contactScale,
						manifolds.settings.frictionAnchorBiasFactor,
						scratch);
				}
			}
		}
		patchStart = patchEnd;
	}
}

inline TGSSolveState prepareTGSSolve(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	RigidBody& rigidBody,
	float totalDt,
	const TGSSolverSettings& settings,
	ArticulationScratch& scratch) {
	TGSSolveState state;
	state.stepDt = totalDt / static_cast<float>(settings.positionIterations);
	state.biasCoefficient =
		2.0f * std::sqrt(1.0f / static_cast<float>(settings.positionIterations));
	state.contactScale = std::min(0.8f, state.biasCoefficient);
	state.temporalArticulation = articulation;
	state.temporalRigidBody = rigidBody;
	state.jointPositionDelta = Eigen::VectorXf::Zero(articulation.dofCount());
	state.velocityBeforeConstraints = tgsJointVelocities(articulation);

	updateArticulationLinkCfm(articulation, scratch.aba, scratch.impulseResponse);
	state.jointDrives =
		prepareTGSDrives(articulation, state.stepDt, totalDt, scratch.aba, scratch.impulseResponse);
	state.jointFriction =
		prepareJointFriction(articulation, totalDt, scratch.aba, scratch.impulseResponse);
	state.jointLimits = prepareJointLimits(articulation, scratch.aba, scratch.impulseResponse);
	state.jointVelocityLimits =
		prepareJointVelocityLimits(articulation, scratch.aba, scratch.impulseResponse);

	manifolds.updateContacts(contacts);
	state.contactRows.reserve(contacts.size());
	for (ContactPoint& contact : contacts) {
		state.contactRows.push_back(prepareTGSContactPoint(
			contact, state.stepDt, totalDt, state.contactScale, settings, scratch));
	}
	manifolds.applyNormalWarmStart(contacts, scratch);
	state.frictionRows = manifolds.createFrictionAnchorSolverRows(contacts,
		state.stepDt,
		settings.restitutionVelocityThreshold,
		settings.maximumDepenetrationVelocity,
		scratch);
	state.frictionTemporalRows.reserve(state.frictionRows.size());
	for (const FrictionAnchorSolverRow& row : state.frictionRows) {
		TGSFrictionTemporalRow temporalRow;
		temporalRow.localPointA = bodyLocalPoint(row.contact.bodyA, row.contact.pointAWorld);
		temporalRow.localPointB = bodyLocalPoint(row.contact.bodyB, row.contact.pointBWorld);
		state.frictionTemporalRows.push_back(temporalRow);
	}
	manifolds.applyFrictionAnchorWarmStart(state.frictionRows, scratch);
	return state;
}

inline void solveTGSIteration(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	RigidBody& rigidBody,
	TGSSolveState& state,
	bool velocityIteration,
	const TGSSolverSettings& settings,
	ArticulationScratch& scratch) {
	if (!velocityIteration) {
		solveTGSDriveIteration(
			articulation, state.jointDrives, state.jointPositionDelta, state.elapsedTime);
	}
	solveJointFrictionIteration(articulation, state.jointFriction);
	solveTGSJointLimitIteration(articulation,
		state.jointLimits,
		state.jointPositionDelta,
		state.stepDt,
		velocityIteration,
		state.biasCoefficient);
	solveTGSContactGroup(manifolds,
		contacts,
		state,
		TGSContactSolveGroup::Dynamic,
		articulation,
		rigidBody,
		velocityIteration,
		settings,
		scratch);
	solveTGSContactGroup(manifolds,
		contacts,
		state,
		TGSContactSolveGroup::Static,
		articulation,
		rigidBody,
		velocityIteration,
		settings,
		scratch);
	solveJointVelocityLimitIteration(articulation, state.jointVelocityLimits);
}

inline void advanceTGSTemporalState(
	TGSSolveState& state, const Articulation& articulation, const RigidBody& rigidBody) {
	const Eigen::VectorXf velocities = tgsJointVelocities(articulation);
	state.temporalArticulation.integrateJointPositions(state.stepDt, velocities);
	state.temporalArticulation.updateKinematics();
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Joint& joint = articulation.links[linkId].joint;
		const Joint& temporalJoint = state.temporalArticulation.links[linkId].joint;
		if (joint.type == JointType::Revolute) {
			state.jointPositionDelta(joint.dofOffset) = temporalJoint.q[0] - joint.q[0];
			continue;
		}
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const Vec3 axisInChild =
				normalizedOrZero(spatialMotionAngular(joint.motionSubspace(localDof)));
			// Accumulate relative spatial motion on the frozen joint axis. This equals
			// generalized motion here and does not wrap at the quaternion log branch.
			state.jointPositionDelta(joint.dofOffset + localDof) +=
				state.stepDt * jointAxisRelativeVelocity(articulation, linkId, axisInChild);
		}
	}
	state.temporalRigidBody.integratePose(
		state.stepDt, rigidBody.linearVelocity, rigidBody.angularVelocity);
	state.elapsedTime += state.stepDt;
}

inline void finishTGSSolve(ContactManifoldCache& manifolds,
	const std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	RigidBody& rigidBody,
	const TGSSolveState& state,
	float totalDt) {
	manifolds.finishFrame(contacts, state.frictionRows);
	if (totalDt > 0.0f && state.velocityBeforeConstraints.size() == articulation.dofCount()) {
		for (Link& link : articulation.links) {
			Joint& joint = link.joint;
			for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
				const int globalDof = joint.dofOffset + localDof;
				joint.setAcceleration(localDof,
					joint.qdd[localDof]
						+ (joint.qd[localDof] - state.velocityBeforeConstraints(globalDof))
							/ totalDt);
			}
		}
	}

	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		Joint& joint = articulation.links[linkId].joint;
		const Joint& temporalJoint = state.temporalArticulation.links[linkId].joint;
		if (joint.type == JointType::Revolute) {
			joint.q[0] = temporalJoint.q[0];
		} else {
			joint.setOrientation(temporalJoint.qQuat);
		}
	}
	articulation.updateKinematics();
	rigidBody.position = state.temporalRigidBody.position;
	rigidBody.orientation = state.temporalRigidBody.orientation;
	rigidBody.updateDerivedQuantities();
}

inline void solveTGSConstraints(ContactManifoldCache& manifolds,
	std::vector<ContactPoint>& contacts,
	Articulation& articulation,
	RigidBody& rigidBody,
	float totalDt,
	ArticulationScratch& scratch,
	const TGSSolverSettings& settings = {}) {
	assert(settings.positionIterations >= 1);
	assert(settings.velocityIterations >= 1);
	TGSSolveState state =
		prepareTGSSolve(manifolds, contacts, articulation, rigidBody, totalDt, settings, scratch);
	for (int iteration = 0; iteration < settings.positionIterations; ++iteration) {
		solveTGSIteration(
			manifolds, contacts, articulation, rigidBody, state, false, settings, scratch);
		advanceTGSTemporalState(state, articulation, rigidBody);
	}
	for (int iteration = 0; iteration < settings.velocityIterations; ++iteration) {
		solveTGSIteration(
			manifolds, contacts, articulation, rigidBody, state, true, settings, scratch);
	}
	finishTGSSolve(manifolds, contacts, articulation, rigidBody, state, totalDt);
}
