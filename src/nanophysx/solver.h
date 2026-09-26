#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "collision.h"
#include "constraints.h"
#include "contact.h"
#include "dynamics.h"
#include "manifold.h"
#include "setup.h"
#include "state.h"
#include "types.h"

namespace nanophysx {

// PGS and TGS iterations, warm starting and complete simulation steps.

// Advance rigid body and joint velocities and poses over a timestep.

inline void integrateRigidBodyVelocities(Simulation& sim) {
	Data& data = sim.data;
	data.rigidLinearMomentumWorld += data.rigidForceWorld * sim.settings.physicsDt;
	data.rigidAngularMomentumWorld += data.rigidTorqueWorld * sim.settings.physicsDt;
	const float damping = std::exp(-sim.model.rigidBodyMomentumDampingRate * sim.settings.physicsDt);
	data.rigidLinearMomentumWorld *= damping;
	data.rigidAngularMomentumWorld *= damping;
	updateRigidBodyVelocities(sim);
}

// Shared pose integration for PGS current poses and TGS predicted poses.
inline void integrateRigidBodyPose(
	Transform3& pose, float dt, const Vec3& linearVelocity, const Vec3& angularVelocity) {
	pose.p += linearVelocity * dt;
	// World angular velocity gives qdot = 0.5 * omega * q.
	const Quat omegaQuat(0.f, angularVelocity.x(), angularVelocity.y(), angularVelocity.z());
	const Quat qdot = omegaQuat * pose.q;
	pose.q.w() += 0.5f * dt * qdot.w();
	pose.q.x() += 0.5f * dt * qdot.x();
	pose.q.y() += 0.5f * dt * qdot.y();
	pose.q.z() += 0.5f * dt * qdot.z();
	pose.q = unitQuaternion(pose.q);
}

inline void integrateJointVelocities(Simulation& sim) {
	for (int i = 0; i < jointCount(sim.model); ++i) {
		setJointVelocity(sim, i, sim.data.qd(i) + sim.data.qdd(i) * sim.settings.physicsDt);
	}
}

inline void integrateJointPositions(
	const Model& model, Eigen::VectorXf& q, const Eigen::VectorXf& velocities, float dt) {
	for (int i = 0; i < jointCount(model); ++i) {
		if (!model.joints[i].dofLocked) {
			q(i) += velocities(i) * dt;
		}
	}
}

// Include the velocity change caused by constraints in reported acceleration.
inline void addConstraintAccelerations(Simulation& sim, const Eigen::VectorXf& velocityBeforeConstraints) {
	for (int i = 0; i < jointCount(sim.model); ++i) {
		setJointAcceleration(
			sim, i, sim.data.qdd(i) + (sim.data.qd(i) - velocityBeforeConstraints(i)) / sim.settings.physicsDt);
	}
}

inline void applyContactImpulse(Simulation& sim,
	int bodyA,
	int bodyB,
	const Vec3& pointA,
	const Vec3& pointB,
	const Vec3& impulse,
	const std::array<Eigen::MatrixXf, 2>& jointResponse) {
	if (impulse.x() == 0.0f && impulse.y() == 0.0f && impulse.z() == 0.0f) {
		return;
	}
	// Use each side's point J in K mode; basis mode selects its link Jk.
	applyBodyImpulse(sim, bodyA, pointA, impulse, jointResponse[0]);
	applyBodyImpulse(sim, bodyB, pointB, -impulse, jointResponse[1]);
}

// Normal warm starting precedes friction preparation and its warm start.
inline void applyNormalWarmStart(Simulation& sim) {
	for (ContactConstraint& group : sim.scratch.constraints.contacts) {
		for (int i = 0; i < static_cast<int>(group.contactIndices.size()); ++i) {
			const Contact& contact = sim.collision.contacts[group.contactIndices[i]];
			float& impulse = group.normalImpulse[i];
			impulse = std::clamp(impulse, 0.0f, contact.maxNormalImpulse);
			if (impulse > 0.0f) {
				// Warm-start the normal impulse through point J or link Jk.
				applyContactImpulse(sim,
					contact.bodyA,
					contact.bodyB,
					contact.pointAWorld,
					contact.pointBWorld,
					contact.normalWorld * impulse,
					group.normalJointResponse[i]);
			}
		}
	}
}

inline void applyFrictionAnchorWarmStart(Simulation& sim) {
	for (const ContactConstraint& group : sim.scratch.constraints.contacts) {
		const CachedFrictionPatch& patch = contactConstraintPatch(sim, group);
		const auto bodies = contactConstraintBodies(sim, group);
		for (int a = 0; a < patch.anchorCount; ++a) {
			const Vec3 impulse = frictionImpulseWorld(group, a);
			if (impulse.squaredNorm() > 0.0f) {
				// Warm-start the anchor impulse through point J or link Jk.
				applyContactImpulse(sim,
					bodies[0],
					bodies[1],
					group.frictionPointAWorld[a],
					group.frictionPointBWorld[a],
					impulse,
					group.frictionJointResponse[a]);
			}
		}
	}
}

// Solve PGS drives or TGS drives corrected by the accumulated temporal motion.

inline void solveJointDriveIteration(Simulation& sim) {
	for (int linkId = 0; linkId < jointCount(sim.model); ++linkId) {
		JointConstraint& row = sim.scratch.constraints.joints[linkId];
		if (!row.active) {
			continue;
		}
		const float velocity = jointAxisRelativeVelocity(sim, linkId);
		float impulse = row.driveImpulse * row.driveImpulseMultiplier + velocity * row.driveVelocityMultiplier
			+ row.driveTargetVelocityWithBias;
		if (sim.settings.solverType == SolverType::TGS) {
			const SolverData& state = sim.scratch.solver;
			// Preserve TGS order: subtract motion bias, add target motion, then clamp and apply once.
			impulse = impulse - state.jointPositionDelta(linkId) * row.driveBiasCoefficient
				+ state.elapsedTime * row.driveTargetPositionBias;
		}
		const float clampedImpulse = std::clamp(impulse, -row.driveMaxImpulse, row.driveMaxImpulse);
		const float deltaImpulse = clampedImpulse - row.driveImpulse;
		row.driveImpulse = clampedImpulse;

		applyJointConstraintImpulse(sim, linkId, deltaImpulse);
	}
}

// Solve joint friction.

inline float computeJointFrictionImpulse(const JointConstraint& row, float jointVelocity) {
	const float candidateImpulse = row.frictionImpulse - jointVelocity * row.reciprocalRegularizedResponse;
	if (std::abs(candidateImpulse) <= row.staticFrictionImpulse) {
		return candidateImpulse;
	}
	const float slidingImpulse =
		row.dynamicFrictionImpulse + row.viscousFrictionImpulseCoefficient * std::abs(jointVelocity);
	return std::clamp(candidateImpulse, -slidingImpulse, slidingImpulse);
}

inline void solveJointFrictionIteration(Simulation& sim) {
	for (int linkId = 0; linkId < jointCount(sim.model); ++linkId) {
		JointConstraint& row = sim.scratch.constraints.joints[linkId];
		if (!row.active) {
			continue;
		}
		const float velocity = jointAxisRelativeVelocity(sim, linkId);
		const float impulse = computeJointFrictionImpulse(row, velocity);
		const float deltaImpulse = impulse - row.frictionImpulse;
		row.frictionImpulse = impulse;
		applyJointConstraintImpulse(sim, linkId, deltaImpulse);
	}
}

// Shared PGS/TGS position limits. PGS uses zero accumulated position change.

// PhysX-style projected solve for the lower and upper unilateral bounds.
inline void solveJointLimitRow(Simulation& sim, int linkId, bool velocityIteration) {
	JointConstraint& row = sim.scratch.constraints.joints[linkId];
	const bool tgsActive = sim.settings.solverType == SolverType::TGS;
	const float jointPositionDelta = tgsActive ? sim.scratch.solver.jointPositionDelta(linkId) : 0.0f;
	const float dt = tgsActive ? sim.scratch.solver.substepDt : sim.settings.physicsDt;
	const float erp = tgsActive ? sim.scratch.solver.tgsBiasCoefficient : sim.settings.pgsJointLimitErp;
	const float jointVelocity = jointAxisRelativeVelocity(sim, linkId);
	const float futurePositionDelta = jointPositionDelta + jointVelocity * dt;
	const float currentErrorLow = row.limitErrorLow + jointPositionDelta;
	const float nextErrorLow = row.limitErrorLow + futurePositionDelta;
	const float currentErrorHigh = row.limitErrorHigh - jointPositionDelta;
	const float nextErrorHigh = row.limitErrorHigh - futurePositionDelta;

	float deltaImpulse = 0.0f;
	if (currentErrorLow < 0.0f || nextErrorLow < 0.0f) {
		float targetVelocity = jointVelocity;
		if (currentErrorLow < 0.0f) {
			if (!velocityIteration) {
				targetVelocity = -currentErrorLow * erp / dt;
			}
		} else {
			targetVelocity = -currentErrorLow / dt;
		}

		const float candidate =
			row.limitImpulseLow + (targetVelocity - jointVelocity) * row.reciprocalRegularizedResponse;
		const float newImpulse = std::max(candidate, 0.0f);
		deltaImpulse = newImpulse - row.limitImpulseLow;
		row.limitImpulseLow = newImpulse;
	} else if (currentErrorHigh < 0.0f || nextErrorHigh < 0.0f) {
		float targetVelocity = jointVelocity;
		if (currentErrorHigh < 0.0f) {
			if (!velocityIteration) {
				targetVelocity = currentErrorHigh * erp / dt;
			}
		} else {
			targetVelocity = currentErrorHigh / dt;
		}

		const float candidate =
			row.limitImpulseHigh + (targetVelocity - jointVelocity) * row.reciprocalRegularizedResponse;
		const float newImpulse = std::min(candidate, 0.0f);
		deltaImpulse = newImpulse - row.limitImpulseHigh;
		row.limitImpulseHigh = newImpulse;
	} else {
		const float impulseForZeroVelocity = -jointVelocity * row.reciprocalRegularizedResponse;
		if (jointVelocity > 0.0f) {
			deltaImpulse = std::max(impulseForZeroVelocity, -row.limitImpulseLow);
			row.limitImpulseLow += deltaImpulse;
		} else {
			deltaImpulse = std::min(impulseForZeroVelocity, -row.limitImpulseHigh);
			row.limitImpulseHigh += deltaImpulse;
		}
	}

	applyJointConstraintImpulse(sim, linkId, deltaImpulse);
}

inline void solveJointLimitIteration(Simulation& sim, bool velocityIteration) {
	for (int linkId = 0; linkId < jointCount(sim.model); ++linkId) {
		if (!sim.scratch.constraints.joints[linkId].active) {
			continue;
		}
		solveJointLimitRow(sim, linkId, velocityIteration);
	}
}

// Enforce velocity limits.

// Match PhysX articulation setup: if any active DOF starts above its velocity
// limit, scale every active joint velocity by one common ratio. This happens
// once before ABA; the solver rows below handle velocities generated afterward.
inline void preScaleJointVelocitiesToLimits(Simulation& sim) {
	float ratio = 1.0f;
	for (int i = 0; i < jointCount(sim.model); ++i) {
		const Joint& joint = sim.model.joints[i];
		const float maximumVelocity = joint.maxJointVelocity;
		const float velocityMagnitude = std::abs(sim.data.qd(i));
		if (joint.dofLocked || velocityMagnitude == 0.0f) {
			continue;
		}
		ratio = std::min(ratio, maximumVelocity / velocityMagnitude);
	}
	for (int i = 0; i < jointCount(sim.model); ++i) {
		setJointVelocity(sim, i, sim.data.qd(i) * ratio);
	}
}

inline void solveJointVelocityLimitIteration(Simulation& sim) {
	for (int linkId = 0; linkId < jointCount(sim.model); ++linkId) {
		const JointConstraint& row = sim.scratch.constraints.joints[linkId];
		if (!row.active) {
			continue;
		}
		const float velocity = jointAxisRelativeVelocity(sim, linkId);
		const Joint& joint = sim.model.joints[linkId];
		const float maximumVelocity = joint.maxJointVelocity;
		const float limitedVelocity = std::clamp(velocity, -maximumVelocity, maximumVelocity);
		const float impulse = (limitedVelocity - velocity) * row.reciprocalRegularizedResponse;
		applyJointConstraintImpulse(sim, linkId, impulse);
	}
}

// TGS iterations, temporary poses and solve schedule.

/*
Temporal Gauss-Seidel prepares constraint responses once, then advances temporary
poses after every position iteration. Constraint geometry is corrected from the
accumulated temporal motion while impulses continue to act through the response
matrices prepared at the beginning of the step.
*/

inline Vec3 tgsBodyWorldPoint(int body, const Vec3& pointLocal, const SolverData& state) {
	return body < 0 ? pointLocal : transformPoint(state.temporalBodyPoseWorld[body], pointLocal);
}

// Solve a normal row using the target prepared for PGS or corrected by TGS motion.
inline void solveContactNormal(Simulation& sim, ContactConstraint& group, int i, bool velocityIteration) {
	const Contact& contact = sim.collision.contacts[group.contactIndices[i]];
	float target = group.normalTargetVelocity[i];
	if (sim.settings.solverType == SolverType::TGS) {
		const SolverData& state = sim.scratch.solver;
		const Vec3 pointA = tgsBodyWorldPoint(contact.bodyA, group.normalLocalA[i], state);
		const Vec3 pointB = tgsBodyWorldPoint(contact.bodyB, group.normalLocalB[i], state);
		const float geometricError = dot(pointA - pointB, contact.normalWorld) - contact.restDistance;
		float error = group.normalInitialError[i] + geometricError - group.normalInitialGeometricError[i]
			- target * state.elapsedTime;
		if (velocityIteration)
			error = std::max(error, 0.0f);
		const float biasVelocity =
			std::min(sim.settings.tgsMaximumDepenetrationVelocity, -group.normalBiasScale[i] * error);
		target += biasVelocity;
	}
	float delta = 0.0f;
	if (group.normalResponse[i] > sim.settings.minEffectiveInverseMass) {
		const float velocity = dot(
			relativeContactVelocityWorld(sim, contact.bodyA, contact.bodyB, contact.pointAWorld, contact.pointBWorld),
			contact.normalWorld);
		delta = (target - velocity) / (group.normalResponse[i] + group.cfm);
	}
	const float oldImpulse = group.normalImpulse[i];
	group.normalImpulse[i] = std::clamp(oldImpulse + delta, 0.0f, contact.maxNormalImpulse);
	// Apply the normal impulse delta through point J or link Jk.
	applyContactImpulse(sim,
		contact.bodyA,
		contact.bodyB,
		contact.pointAWorld,
		contact.pointBWorld,
		contact.normalWorld * (group.normalImpulse[i] - oldImpulse),
		group.normalJointResponse[i]);
}

// PGS applies one tangent impulse before reading velocity for the next tangent.

inline void solvePGSFrictionAnchor(
	Simulation& sim, ContactConstraint& group, int a, float support, float staticLimit, float dynamicLimit) {
	const auto bodies = contactConstraintBodies(sim, group);
	const Vec3& pointA = group.frictionPointAWorld[a];
	const Vec3& pointB = group.frictionPointBWorld[a];
	group.frictionBroken[a] = false;
	for (int t = 0; t < 2; ++t) {
		const Vec3& tangent = t == 0 ? group.frictionTangent0World[a] : group.frictionTangent1World[a];
		const float response = t == 0 ? group.frictionResponse0[a] : group.frictionResponse1[a];
		const float bias = t == 0 ? group.frictionBias0[a] : group.frictionBias1[a];
		float& impulse = t == 0 ? group.frictionImpulse0[a] : group.frictionImpulse1[a];
		const float oldImpulse = impulse;
		if (support <= 0.0f) {
			impulse = 0.0f;
		} else {
			const Vec3 velocity = relativeContactVelocityWorld(sim, bodies[0], bodies[1], pointA, pointB);
			float delta = 0.0f;
			if (response > sim.settings.minEffectiveInverseMass) {
				delta = -sim.settings.pgsContactBaumgarte * (dot(velocity, tangent) + bias) / (response + group.cfm);
			}
			const float proposed = oldImpulse + delta;
			group.frictionBroken[a] = group.frictionBroken[a] || std::abs(proposed) > staticLimit;
			impulse = clampFrictionImpulse(proposed, staticLimit, dynamicLimit);
		}
		// Apply this tangent impulse delta through the anchor's point J or link Jk.
		applyContactImpulse(sim,
			bodies[0],
			bodies[1],
			pointA,
			pointB,
			tangent * (impulse - oldImpulse),
			group.frictionJointResponse[a]);
	}
}

// TGS corrects anchor drift and limits the combined tangent impulse magnitude.
inline void solveTGSFrictionAnchor(
	Simulation& sim, ContactConstraint& group, int a, float staticLimit, float dynamicLimit) {
	group.frictionBroken[a] = false;
	const auto bodies = contactConstraintBodies(sim, group);
	const SolverData& state = sim.scratch.solver;
	const float contactScale = state.tgsContactScale;
	const Vec3 pointA = tgsBodyWorldPoint(bodies[0], group.frictionLocalA[a], state);
	const Vec3 pointB = tgsBodyWorldPoint(bodies[1], group.frictionLocalB[a], state);
	const Vec3 anchorError = pointA - pointB;
	const float biasScale = sim.settings.frictionAnchorBiasFactor / state.substepDt;
	const Vec3 relativeVelocity = relativeContactVelocityWorld(
		sim, bodies[0], bodies[1], group.frictionPointAWorld[a], group.frictionPointBWorld[a]);
	const float response0 = group.frictionResponse0[a];
	const float response1 = group.frictionResponse1[a];
	const float oldImpulse0 = group.frictionImpulse0[a];
	const float oldImpulse1 = group.frictionImpulse1[a];
	float candidate0 = oldImpulse0;
	float candidate1 = oldImpulse1;
	if (response0 > sim.settings.minEffectiveInverseMass) {
		const float bias0 = dot(anchorError, group.frictionTangent0World[a]) * biasScale;
		candidate0 -=
			contactScale * (dot(relativeVelocity, group.frictionTangent0World[a]) + bias0) / (response0 + group.cfm);
	}
	if (response1 > sim.settings.minEffectiveInverseMass) {
		const float bias1 = dot(anchorError, group.frictionTangent1World[a]) * biasScale;
		candidate1 -=
			contactScale * (dot(relativeVelocity, group.frictionTangent1World[a]) + bias1) / (response1 + group.cfm);
	}
	const float candidateMagnitude = std::sqrt(candidate0 * candidate0 + candidate1 * candidate1);
	if (candidateMagnitude > staticLimit) {
		group.frictionBroken[a] = true;
		const float ratio = dynamicLimit / candidateMagnitude;
		candidate0 *= ratio;
		candidate1 *= ratio;
	}
	group.frictionImpulse0[a] = candidate0;
	group.frictionImpulse1[a] = candidate1;
	const Vec3 impulse = group.frictionTangent0World[a] * (candidate0 - oldImpulse0)
		+ group.frictionTangent1World[a] * (candidate1 - oldImpulse1);
	// Apply the combined tangent impulse delta through the anchor's point J or link Jk.
	applyContactImpulse(sim,
		bodies[0],
		bodies[1],
		group.frictionPointAWorld[a],
		group.frictionPointBWorld[a],
		impulse,
		group.frictionJointResponse[a]);
}

// Twist opposes relative spin without positional bias or a linear impulse.
inline void solveTorsionalFriction(Simulation& sim, ContactConstraint& group, float staticLimit, float dynamicLimit) {
	if (group.torsionalFrictionScale == 0.0f || group.torsionalResponse <= sim.settings.minEffectiveInverseMass)
		return;
	const auto bodies = contactConstraintBodies(sim, group);
	const float velocity = dot(
		group.torsionalAxisWorld, bodyAngularVelocityWorld(sim, bodies[0]) - bodyAngularVelocityWorld(sim, bodies[1]));
	const float proposed =
		group.torsionalImpulse - sim.scratch.solver.tgsContactScale * velocity / (group.torsionalResponse + group.cfm);
	staticLimit *= group.torsionalFrictionScale;
	dynamicLimit *= group.torsionalFrictionScale;
	group.frictionBroken[0] = group.frictionBroken[0] || std::abs(proposed) > staticLimit;
	const float impulse = clampFrictionImpulse(proposed, staticLimit, dynamicLimit);
	const float delta = impulse - group.torsionalImpulse;
	group.torsionalImpulse = impulse;
	for (int i = 0; i < jointCount(sim.model); ++i)
		setJointVelocity(sim, i, sim.data.qd(i) + group.torsionalJointResponse(i) * delta);
	for (int side = 0; side < 2; ++side) {
		if (bodies[side] == jointCount(sim.model)) {
			sim.data.rigidAngularMomentumWorld += group.torsionalAxisWorld * (side == 0 ? delta : -delta);
			updateRigidBodyVelocities(sim);
		} else if (bodies[side] >= 0) {
			sim.scratch.dynamics.linkForceImpulse[bodies[side]].tail<3>() -=
				rotate(sim.derived_data.linkPoseWorld[bodies[side]].q.conjugate(),
					group.torsionalAxisWorld * (side == 0 ? delta : -delta));
		}
	}
}

// Both solvers visit the prepared patch list. Sum normal support once per patch.
inline void solveContactGroups(Simulation& sim, ContactSolveGroup solveGroup, bool velocityIteration) {
	for (ContactConstraint& group : sim.scratch.constraints.contacts) {
		if (group.contactIndices.empty())
			continue;
		const auto bodies = contactConstraintBodies(sim, group);
		const ContactSolveGroup groupType =
			bodies[0] < 0 || bodies[1] < 0 ? ContactSolveGroup::Static : ContactSolveGroup::Dynamic;
		if (groupType != solveGroup)
			continue;
		for (int i = 0; i < static_cast<int>(group.contactIndices.size()); ++i) {
			solveContactNormal(sim, group, i, velocityIteration);
		}
		const CachedFrictionPatch& patch = contactConstraintPatch(sim, group);
		const float support = frictionAnchorNormalLimit(group, patch);
		const float staticLimit = patch.muStatic * support;
		const float dynamicLimit = patch.muDynamic * support;
		for (int a = 0; a < patch.anchorCount; ++a) {
			if (sim.settings.solverType == SolverType::TGS) {
				solveTGSFrictionAnchor(sim, group, a, staticLimit, dynamicLimit);
			} else {
				solvePGSFrictionAnchor(sim, group, a, support, staticLimit, dynamicLimit);
			}
		}
		solveTorsionalFriction(sim, group, staticLimit, dynamicLimit);
	}
}

inline void prepareContactSolve(Simulation& sim) {
	updateContacts(sim);
	buildContactConstraints(sim);
	prepareNormalConstraints(sim);
	applyNormalWarmStart(sim);
	prepareFrictionConstraints(sim);
	applyFrictionAnchorWarmStart(sim);
}

inline void solveConstraintIteration(Simulation& sim, bool velocityIteration) {
	if (sim.settings.solverType == SolverType::PGS || !velocityIteration) {
		solveJointDriveIteration(sim);
	}
	solveJointFrictionIteration(sim);
	solveJointLimitIteration(sim, velocityIteration);
	solveContactGroups(sim, ContactSolveGroup::Dynamic, velocityIteration);
	solveContactGroups(sim, ContactSolveGroup::Static, velocityIteration);
	solveJointVelocityLimitIteration(sim);
}

inline void advanceTGSTemporalState(SolverData& state, const Simulation& sim) {
	integrateJointPositions(sim.model, state.temporalQ, sim.data.qd, state.substepDt);
	for (int i = 0; i < jointCount(sim.model); ++i) {
		const Joint& joint = sim.model.joints[i];
		const Transform3& parent =
			joint.parentBody >= 0 ? state.temporalBodyPoseWorld[joint.parentBody] : sim.model.basePoseWorld;
		Quat rotation;
		Vec3 offset;
		jointPose(joint, state.temporalQ(i), parent, state.temporalBodyPoseWorld[i], rotation, offset);
		state.jointPositionDelta(i) = state.temporalQ(i) - sim.data.q(i);
	}
	integrateRigidBodyPose(state.temporalBodyPoseWorld.back(),
		state.substepDt,
		sim.derived_data.rigidLinearVelocityWorld,
		sim.derived_data.rigidAngularVelocityWorld);
	state.elapsedTime += state.substepDt;
}

inline void solveTGSConstraints(Simulation& sim) {
	const auto& settings = sim.settings;
	SolverData& state = sim.scratch.solver;
	state.elapsedTime = 0.0f;
	state.substepDt = sim.settings.physicsDt / static_cast<float>(settings.tgsPositionIterations);
	state.tgsBiasCoefficient =
		settings.tgsBiasCoefficientScale * std::sqrt(1.0f / static_cast<float>(settings.tgsPositionIterations));
	state.tgsContactScale = std::min(settings.tgsMaximumContactScale, state.tgsBiasCoefficient);
	state.temporalQ = sim.data.q;
	state.temporalBodyPoseWorld = sim.derived_data.linkPoseWorld;
	state.temporalBodyPoseWorld.push_back(sim.data.rigidPoseWorld);
	state.jointPositionDelta = Eigen::VectorXf::Zero(jointCount(sim.model));
	state.velocityBeforeConstraints = sim.data.qd;
	prepareJointConstraints(sim);
	prepareContactSolve(sim);
	for (int iteration = 0; iteration < settings.tgsPositionIterations; ++iteration) {
		solveConstraintIteration(sim, false);
		advanceTGSTemporalState(state, sim);
	}
	for (int iteration = 0; iteration < settings.tgsVelocityIterations; ++iteration) {
		solveConstraintIteration(sim, true);
	}
	finishContactFrame(sim);
	updateLinkIncomingJointForces(sim);
	addConstraintAccelerations(sim, state.velocityBeforeConstraints);
	sim.data.q = state.temporalQ;
	updateArticulationKinematics(sim);
	sim.data.rigidPoseWorld = state.temporalBodyPoseWorld.back();
	updateRigidBodyPose(sim);
}

inline void beginVelocityPhase(Constraints& constraints) {
	for (ContactConstraint& group : constraints.contacts) {
		for (int i = 0; i < static_cast<int>(group.contactIndices.size()); ++i) {
			group.normalTargetVelocity[i] = group.restitutionTargetVelocity[i] > 0.0f
				? group.restitutionTargetVelocity[i]
				: std::min(group.normalBias[i], 0.0f);
		}
		group.frictionBias0.fill(0.0f);
		group.frictionBias1.fill(0.0f);
	}
}

// PGS saves position phase velocities before solving velocity constraints.
inline void solvePGSConstraints(Simulation& sim) {
	const auto& settings = sim.settings;
	ScratchData& scratch = sim.scratch;
	SolverData& state = scratch.solver;
	state.velocityBeforeConstraints = sim.data.qd;
	prepareJointConstraints(sim);
	prepareContactSolve(sim);
	for (int iteration = 0; iteration < settings.pgsPositionIterations; ++iteration) {
		solveConstraintIteration(sim, false);
	}
	state.postPositionPhaseJointVelocities = sim.data.qd;
	state.postPositionPhaseLinearVelocity = sim.derived_data.rigidLinearVelocityWorld;
	state.postPositionPhaseAngularVelocity = sim.derived_data.rigidAngularVelocityWorld;
	beginVelocityPhase(scratch.constraints);
	for (int iteration = 0; iteration < settings.pgsVelocityIterations; ++iteration) {
		solveConstraintIteration(sim, true);
	}
	finishContactFrame(sim);
	updateLinkIncomingJointForces(sim);
	addConstraintAccelerations(sim, state.velocityBeforeConstraints);
}

inline bool finiteArticulationState(const Simulation& sim) {
	for (int i = 0; i < jointCount(sim.model); ++i) {
		const Transform3& pose = sim.derived_data.linkPoseWorld[i];
		if (!pose.p.allFinite() || !pose.q.coeffs().allFinite() || !sim.derived_data.linkTwistLocal[i].allFinite()) {
			return false;
		}
	}
	const Data& data = sim.data;
	return data.q.allFinite() && data.qd.allFinite() && data.qdd.allFinite();
}

inline bool finiteRigidBodyState(const Simulation& sim) {
	const Data& data = sim.data;
	const DerivedData& derived_data = sim.derived_data;
	return data.rigidPoseWorld.p.allFinite() && data.rigidPoseWorld.q.coeffs().allFinite()
		&& data.rigidLinearMomentumWorld.allFinite() && data.rigidAngularMomentumWorld.allFinite()
		&& derived_data.rigidLinearVelocityWorld.allFinite() && derived_data.rigidAngularVelocityWorld.allFinite()
		&& derived_data.rigidInverseInertiaWorld.allFinite();
}

inline bool finiteContactState(const std::vector<Contact>& contacts) {
	for (const Contact& contact : contacts) {
		if (!contact.pointBWorld.allFinite() || !std::isfinite(contact.normalImpulse)) {
			return false;
		}
	}
	return true;
}

// Shared forces, dynamics, collision generation, solve dispatch and cleanup.
inline StepStatus stepSimulation(Simulation& sim) {
	const ScratchData& scratch = sim.scratch;
	preScaleJointVelocitiesToLimits(sim);
	// Keep this normalization because its rounding affects rotating bodies.
	updateRigidBodyPose(sim);
	sim.data.rigidForceWorld += sim.model.bodies.back().mass * sim.model.gravity;

	// Read pending joint forces directly. Dynamics uses separate calculation buffers.
	prepareABAScratch(sim);
	if (sim.settings.contactResponseMode == ContactResponseMode::ImpulseResponseBasis) {
		// Build Bk and Jk for every articulation link before constraint preparation.
		computeImpulseResponseBasis(sim);
	}
	forwardDynamicsABA(sim);
	integrateJointVelocities(sim);
	integrateRigidBodyVelocities(sim);
	updateArticulationVelocities(sim);

	generateContacts(sim);
	if (sim.settings.solverType == SolverType::TGS) {
		solveTGSConstraints(sim);
	} else {
		solvePGSConstraints(sim);

		// PGS advances positions with its saved position phase velocities.
		integrateJointPositions(
			sim.model, sim.data.q, scratch.solver.postPositionPhaseJointVelocities, sim.settings.physicsDt);
		integrateRigidBodyPose(sim.data.rigidPoseWorld,
			sim.settings.physicsDt,
			scratch.solver.postPositionPhaseLinearVelocity,
			scratch.solver.postPositionPhaseAngularVelocity);
		updateRigidBodyWorldInverseInertia(sim);
		updateRigidBodyVelocities(sim);
		updateArticulationKinematics(sim);
	}
	clearRigidBodyForces(sim.data);
	sim.data.tau.setZero();
	return finiteArticulationState(sim) && finiteRigidBodyState(sim) && finiteContactState(sim.data.contacts)
		? StepStatus::Ok
		: StepStatus::NonFiniteState;
}

inline StepStatus Simulation::step() {
	return stepSimulation(*this);
}

}  // namespace nanophysx
