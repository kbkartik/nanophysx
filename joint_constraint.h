#pragma once

#include "aba.h"

// Shared scalar response for constraints acting about one articulation joint axis.
struct JointAxisImpulseResponse {
	float response = 0.0f;
	Eigen::VectorXf jointDeltaVelocityPerImpulse;
};

inline float jointConstraintCfm(const Articulation& articulation, int linkId) {
	const Link& child = articulation.links[linkId];
	float cfm = child.cfm;
	if (child.joint.parentLink >= 0) {
		cfm = std::max(cfm, articulation.links[child.joint.parentLink].cfm);
	}
	return cfm;
}

inline float jointAxisRelativeVelocity(
	const Articulation& articulation, int linkId, const Vec3& axisInChild) {
	const Link& child = articulation.links[linkId];
	const Joint& joint = child.joint;
	SpatialVec parentTwistInChild = SpatialVec::Zero();
	if (joint.parentLink >= 0) {
		const SpatialMat parentToChildMotion = getSpatialTransformationMat(
			joint.rotationParentToChild, joint.parentComToChildComInChild);
		parentTwistInChild = parentToChildMotion * articulation.links[joint.parentLink].twistLocal;
	}
	return axisInChild.dot(
		spatialMotionAngular(child.twistLocal) - spatialMotionAngular(parentTwistInChild));
}

inline JointAxisImpulseResponse computeJointAxisImpulseResponse(
	const Articulation& articulation, int linkId, int localDof, const ABAScratch& scratch) {
	JointAxisImpulseResponse result;
	result.jointDeltaVelocityPerImpulse = Eigen::VectorXf::Zero(articulation.dofCount());

	const Link& child = articulation.links[linkId];
	const Vec3 axisInChild =
		normalizedOrZero(spatialMotionAngular(child.joint.motionSubspace(localDof)));
	if (axisInChild.squaredNorm() == 0.0f) {
		return result;
	}

	const SpatialVec childImpulse = makeSpatialForce(Vec3::Zero(), axisInChild);
	result.jointDeltaVelocityPerImpulse +=
		articulationImpulseResponseLocal(articulation, linkId, childImpulse, scratch)
			.jointDeltaVelocity;

	if (child.joint.parentLink >= 0) {
		const Vec3 axisInParent =
			rotate(child.joint.rotationParentToChild.conjugate(), axisInChild);
		const SpatialVec parentImpulse = makeSpatialForce(Vec3::Zero(), -axisInParent);
		result.jointDeltaVelocityPerImpulse += articulationImpulseResponseLocal(
			articulation, child.joint.parentLink, parentImpulse, scratch)
												   .jointDeltaVelocity;
	}

	const std::vector<SpatialVec> deltaTwists =
		linkTwistsFromJointVelocityVector(articulation, result.jointDeltaVelocityPerImpulse);
	SpatialVec parentDeltaTwistInChild = SpatialVec::Zero();
	if (child.joint.parentLink >= 0) {
		const SpatialMat parentToChildMotion = getSpatialTransformationMat(
			child.joint.rotationParentToChild, child.joint.parentComToChildComInChild);
		parentDeltaTwistInChild = parentToChildMotion * deltaTwists[child.joint.parentLink];
	}
	result.response = axisInChild.dot(
		spatialMotionAngular(deltaTwists[linkId]) - spatialMotionAngular(parentDeltaTwistInChild));
	if (result.response < 0.0f) {
		result.response = -result.response;
		result.jointDeltaVelocityPerImpulse = -result.jointDeltaVelocityPerImpulse;
	}
	return result;
}

inline void applyJointConstraintImpulse(Articulation& articulation,
	const Eigen::VectorXf& jointDeltaVelocityPerImpulse,
	float deltaImpulse) {
	if (deltaImpulse == 0.0f) {
		return;
	}
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			joint.setVelocity(localDof,
				joint.qd[localDof] + jointDeltaVelocityPerImpulse(globalDof) * deltaImpulse);
		}
	}
	articulation.updateKinematics();
}
