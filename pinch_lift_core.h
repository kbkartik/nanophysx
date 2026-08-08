#pragma once

#include <cmath>
#include <vector>

#include "cube_model.h"
#include "hand_model.h"
#include "solver.h"

enum class PinchLiftFailureReason {
	None = 0,
	NonFiniteState = 1,
};

struct PinchLiftStepResult {
	float indexNormalImpulse = 0.0f;
	Vec3 indexContactPointCubeLocal = Vec3::Zero();
	float thumbNormalImpulse = 0.0f;
	Vec3 thumbContactPointCubeLocal = Vec3::Zero();
	bool simultaneousContact = false;
	Eigen::VectorXf driveImpulses;
	Eigen::VectorXf meanSquaredNormalizedDriveEffort;
	int physicsSubsteps = 0;
	PinchLiftFailureReason failureReason = PinchLiftFailureReason::None;
};

inline PinchLiftStepResult emptyPinchLiftStepResult(int dofCount) {
	PinchLiftStepResult result;
	result.driveImpulses = Eigen::VectorXf::Zero(dofCount);
	result.meanSquaredNormalizedDriveEffort = Eigen::VectorXf::Zero(dofCount);
	return result;
}

inline bool finitePinchLiftHandState(const Articulation& hand) {
	if (!hand.basePoseWorld.p.allFinite() || !hand.basePoseWorld.q.coeffs().allFinite()) {
		return false;
	}
	for (const Link& link : hand.links) {
		const Joint& joint = link.joint;
		if (!link.poseWorld.p.allFinite() || !link.poseWorld.q.coeffs().allFinite()
			|| !link.twistLocal.allFinite() || !joint.qQuat.coeffs().allFinite()) {
			return false;
		}
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (!std::isfinite(joint.q[localDof]) || !std::isfinite(joint.qd[localDof])
				|| !std::isfinite(joint.qdd[localDof]) || !std::isfinite(joint.tau[localDof])
				|| !std::isfinite(joint.targetQ[localDof])
				|| !std::isfinite(joint.targetQd[localDof])) {
				return false;
			}
		}
	}
	return true;
}

inline bool finitePinchLiftCubeState(const RigidBody& cube) {
	return cube.position.allFinite() && cube.orientation.coeffs().allFinite()
		&& cube.linearMomentum.allFinite() && cube.angularMomentum.allFinite()
		&& std::isfinite(cube.inverseMass) && cube.inverseInertiaBody.allFinite()
		&& cube.linearVelocity.allFinite() && cube.angularVelocity.allFinite()
		&& cube.I_inv.allFinite() && cube.forceAccum.allFinite() && cube.torqueAccum.allFinite();
}

inline bool finitePinchLiftContactTelemetry(const std::vector<ContactPoint>& contacts) {
	for (const ContactPoint& contact : contacts) {
		if (!contact.pointBWorld.allFinite() || !std::isfinite(contact.normalLambda)) {
			return false;
		}
	}
	return true;
}

// Owns the writable state for one pinch and lift simulation.
struct NanoPinchLiftCore {
	SimulationSettings settings;
	Articulation hand = makeRightHand();
	RigidBody cube = makeCubeModel();
	ContactManifoldCache manifolds;
	std::vector<ContactPoint> contacts;
	PinchLiftStepResult stepResult;

	NanoPinchLiftCore() {
		manifolds.settings = settings.contactManifold;
		reset();
	}

	void reset() {
		contacts.clear();
		manifolds.clear();
		resetRightHandState(hand);
		resetCubeState(cube);
		stepResult = emptyPinchLiftStepResult(activeDofCount(hand));
	}

	const PinchLiftStepResult& controlStep(const Eigen::Ref<const Eigen::VectorXf>& targetPositions,
		const Eigen::Ref<const Eigen::VectorXf>& targetVelocities) {
		setActiveDriveTargets(hand, targetPositions, targetVelocities);
		stepResult = emptyPinchLiftStepResult(activeDofCount(hand));
		Vec3 indexWeightedPointSum = Vec3::Zero();
		Vec3 thumbWeightedPointSum = Vec3::Zero();
		const std::vector<ActiveDofProperties> dofProperties = activeDofProperties(hand);
		int completedSubsteps = 0;
		for (int substep = 0; substep < settings.environmentDecimation; ++substep) {
			const Vec3 cubePositionAtContact = cube.position;
			const Quat cubeOrientationAtContact = cube.orientation;
			const Eigen::VectorXf driveImpulses =
				stepArticulationBoxGroundPGS(manifolds, hand, cube, contacts, settings);
			++stepResult.physicsSubsteps;
			if (!finitePinchLiftHandState(hand) || !finitePinchLiftCubeState(cube)
				|| !finitePinchLiftContactTelemetry(contacts) || !driveImpulses.allFinite()) {
				stepResult.failureReason = PinchLiftFailureReason::NonFiniteState;
				break;
			}

			stepResult.driveImpulses += driveImpulses;
			for (int dof = 0; dof < driveImpulses.size(); ++dof) {
				const float maximumImpulse =
					dofProperties[dof].maximumDriveEffort * settings.physicsDt;
				const float normalizedEffort = driveImpulses(dof) / maximumImpulse;
				stepResult.meanSquaredNormalizedDriveEffort(dof) +=
					normalizedEffort * normalizedEffort;
			}

			float indexSubstepImpulse = 0.0f;
			float thumbSubstepImpulse = 0.0f;
			for (const ContactPoint& contact : contacts) {
				if (contact.normalLambda <= 0.0f
					|| contact.bodyA.type != ContactBodyType::ArticulationLink
					|| contact.bodyA.articulation != &hand
					|| contact.bodyB.type != ContactBodyType::RigidBody
					|| contact.bodyB.rigid != &cube) {
					continue;
				}
				const Vec3 cubeLocalPoint = quatToMat3(cubeOrientationAtContact.conjugate())
					* (contact.pointBWorld - cubePositionAtContact);
				if (contact.bodyA.linkId >= HAND_INDEX_BRANCH_FIRST_LINK
					&& contact.bodyA.linkId <= HAND_INDEX_BRANCH_LAST_LINK) {
					indexSubstepImpulse += contact.normalLambda;
					indexWeightedPointSum += contact.normalLambda * cubeLocalPoint;
				} else if (contact.bodyA.linkId >= HAND_THUMB_BRANCH_FIRST_LINK
					&& contact.bodyA.linkId <= HAND_THUMB_BRANCH_LAST_LINK) {
					thumbSubstepImpulse += contact.normalLambda;
					thumbWeightedPointSum += contact.normalLambda * cubeLocalPoint;
				}
			}
			stepResult.indexNormalImpulse += indexSubstepImpulse;
			stepResult.thumbNormalImpulse += thumbSubstepImpulse;
			stepResult.simultaneousContact = stepResult.simultaneousContact
				|| (indexSubstepImpulse > 0.0f && thumbSubstepImpulse > 0.0f);
			++completedSubsteps;
		}

		if (stepResult.indexNormalImpulse > 0.0f) {
			stepResult.indexContactPointCubeLocal =
				indexWeightedPointSum / stepResult.indexNormalImpulse;
		}
		if (stepResult.thumbNormalImpulse > 0.0f) {
			stepResult.thumbContactPointCubeLocal =
				thumbWeightedPointSum / stepResult.thumbNormalImpulse;
		}
		if (completedSubsteps > 0) {
			stepResult.meanSquaredNormalizedDriveEffort /= static_cast<float>(completedSubsteps);
		}
		if (!stepResult.driveImpulses.allFinite()
			|| !stepResult.meanSquaredNormalizedDriveEffort.allFinite()
			|| !stepResult.indexContactPointCubeLocal.allFinite()
			|| !stepResult.thumbContactPointCubeLocal.allFinite()
			|| !std::isfinite(stepResult.indexNormalImpulse)
			|| !std::isfinite(stepResult.thumbNormalImpulse)) {
			stepResult.failureReason = PinchLiftFailureReason::NonFiniteState;
		}
		return stepResult;
	}

	const PinchLiftStepResult& readStepResult() const {
		return stepResult;
	}
};
