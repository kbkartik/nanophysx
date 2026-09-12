#pragma once

#include <utility>

#include "collision.h"
#include "dynamics.h"

namespace nanophysx {

// Build bodies and joints, then initialize model properties and simulation state.

// Calculate inertia from the supplied mass and shape dimensions.
inline void updateBodyInertia(Body& body) {
	body.inertiaBody.setZero();
	if (body.isVirtual) {
		return;
	}
	if (body.coreType == CollisionShapeType::Box) {
		body.inertiaBody(0, 0) = body.mass
			* (body.halfExtents.y() * body.halfExtents.y() + body.halfExtents.z() * body.halfExtents.z()) / 3.0f;
		body.inertiaBody(1, 1) = body.mass
			* (body.halfExtents.x() * body.halfExtents.x() + body.halfExtents.z() * body.halfExtents.z()) / 3.0f;
		body.inertiaBody(2, 2) = body.mass
			* (body.halfExtents.x() * body.halfExtents.x() + body.halfExtents.y() * body.halfExtents.y()) / 3.0f;
		return;
	}
	constexpr float pi = 3.14159265358979323846f;
	const float radiusSquared = body.margin * body.margin;
	const float cylinderVolume = 2.0f * pi * radiusSquared * body.halfLength;
	const float capsVolume = 4.0f * pi * radiusSquared * body.margin / 3.0f;
	const float density = body.mass / (cylinderVolume + capsVolume);
	const float cylinderMass = density * cylinderVolume;
	const float capsMass = density * capsVolume;

	const float transverseInertia = cylinderMass * (0.25f * radiusSquared + body.halfLength * body.halfLength / 3.0f)
		+ capsMass * (0.4f * radiusSquared + 0.75f * body.halfLength * body.margin + body.halfLength * body.halfLength);
	body.inertiaBody(0, 0) = transverseInertia;
	body.inertiaBody(1, 1) = transverseInertia;
	body.inertiaBody(2, 2) = 0.5f * cylinderMass * radiusSquared + 0.4f * capsMass * radiusSquared;
}

inline void initializeJoint(Joint& joint, const SolverSettings& settings) {
	joint.axis = normalizedOrZero(joint.axis, settings.minNormalizedVectorSquaredNorm);
	assert(joint.axis.squaredNorm() > 0.0f);
	joint.restRotationParentToChild = unitQuaternion(joint.restRotationParentToChild);
}

// Prepare fixed link inertia and joint motion subspaces.
inline void updateArticulationProperties(Simulation& sim) {
	const Model& model = sim.model;
	DerivedData& derived_data = sim.derived_data;
	const int count = jointCount(model);
	derived_data.serialChain = true;
	derived_data.motionSubspace.resize(count);
	derived_data.constraintAxisInChild.resize(count);
	derived_data.linkInertia.resize(count);
	for (int i = 0; i < count; ++i) {
		const Joint& joint = model.joints[i];
		derived_data.motionSubspace[i] = makeSpatialMotion(joint.axis, cross(joint.axis, joint.jointToChildCom));
		derived_data.constraintAxisInChild[i] = normalizedOrZero(
			spatialMotionAngular(derived_data.motionSubspace[i]), sim.settings.minNormalizedVectorSquaredNorm);
		SpatialMat& inertia = derived_data.linkInertia[i];
		inertia.setZero();
		inertia.block<3, 3>(0, 3) = model.bodies[i].mass * Mat3::Identity();
		inertia.block<3, 3>(3, 0) = model.bodies[i].inertiaBody;
		if (i > 0 && joint.parentBody != i - 1) {
			derived_data.serialChain = false;
		}
	}
}

// Build the fixed collision pairs once. Pair order is part of the solve order.
inline void generateCandidatePairs(Model& model) {
	model.candidatePairs.clear();
	// Articulation links against the free body.
	const int freeBody = jointCount(model);
	for (int link = 0; link < freeBody; ++link) {
		if (!model.bodies[link].isVirtual) {
			model.candidatePairs.push_back({link, freeBody});
		}
	}

	// Free body and articulation links against the ground.
	model.candidatePairs.push_back({freeBody, -1});
	for (int link = 0; link < freeBody; ++link) {
		if (!model.bodies[link].isVirtual) {
			model.candidatePairs.push_back({link, -1});
		}
	}

	// Configured self-collision pairs use the same shape collision routines.
	for (const auto& pair : model.selfCollisionLinkPairs) {
		model.candidatePairs.push_back(pair);
	}
}

// Reset work while keeping collision settings and allocated storage.
inline void clearCollisionWork(Collision& collision) {
	collision.simplexCount = 0;
	collision.witnessValid = false;
	collision.featureCount = {};
	collision.candidates.clear();
	collision.contacts.clear();
	collision.reducedContacts.clear();
	collision.grouped.clear();
	collision.pairContactIndices.clear();
	collision.selectedContactIndices.clear();
	for (auto& indices : collision.manifoldContactIndices) {
		indices.clear();
	}
	for (auto& indices : collision.patchContactIndices) {
		indices.clear();
	}
	collision.epaSeedPoint.clear();
	collision.epaSeedPointAWorld.clear();
	collision.epaSeedPointBWorld.clear();
	collision.epaPoint.clear();
	collision.epaPointAWorld.clear();
	collision.epaPointBWorld.clear();
	collision.epaFaceVertex.clear();
	collision.epaFaceNormal.clear();
	collision.epaFaceDistance.clear();
	collision.epaHorizon.clear();
	collision.projectedA.clear();
	collision.projectedB.clear();
	collision.polygon.clear();
	collision.clippingBuffer.clear();
}

// Construct one simulation from its complete model and prepare derived values once.
inline Simulation::Simulation(Model modelValue, const SolverSettings& solverSettings, Collision collisionValue)
	: model(std::move(modelValue)), settings(solverSettings), collision(std::move(collisionValue)) {
	model.basePoseWorld.q = unitQuaternion(model.basePoseWorld.q);
	for (Body& body : model.bodies) {
		updateBodyInertia(body);
	}
	for (Joint& joint : model.joints) {
		initializeJoint(joint, settings);
	}
	updateArticulationProperties(*this);
	updateRigidBodyProperties(*this);
	generateCandidatePairs(model);
}

inline StepStatus Simulation::reset(InitialState initialState) {
	Data next;
	next.q = std::move(initialState.q);
	next.qd = std::move(initialState.qd);
	next.targetQ = std::move(initialState.targetQ);
	next.targetQd = std::move(initialState.targetQd);
	next.rigidPoseWorld = initialState.rigidPoseWorld;
	next.rigidPoseWorld.q = unitQuaternion(next.rigidPoseWorld.q);
	setRigidBodyMomentaFromVelocities(
		next, model.bodies.back(), initialState.rigidLinearVelocityWorld, initialState.rigidAngularVelocityWorld);
	if (!next.rigidLinearMomentumWorld.allFinite() || !next.rigidAngularMomentumWorld.allFinite()) {
		return StepStatus::NonFiniteState;
	}
	data = std::move(next);
	clearTransientState();
	updateArticulationKinematics(*this);
	updateRigidBodyPose(*this);
	return StepStatus::Ok;
}

inline void Simulation::clearTransientState() {
	data.manifolds.clear();
	data.contacts.clear();
	clearCollisionWork(collision);
	clearRigidBodyForces(data);
	data.qdd.setZero(jointCount(model));
	data.tau.setZero(jointCount(model));
	scratch = ScratchData{};
}

}  // namespace nanophysx
