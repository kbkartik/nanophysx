#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "articulation.h"

/*
Articulated-body forward dynamics and impulse response.

The serial and tree pseudocode use the same traversal here. A serial chain is
the special case where parent h is link i - 1; a tree reads h from
joint.parentLink. Link indices are numbered so parents appear before children.

Pseudocode symbol map:
- childLink: i, or k for the impulse link
- joint.parentLink: h
- parentToChildMotion: _i X_h
- childToParentForce: _h X_i
- motionSubspace(localDof): s_i, or one column of S_i
*/

using JointMatrix = Eigen::Matrix<float, MaxJointDofs, MaxJointDofs>;
using JointSpatialVectors = std::array<SpatialVec, MaxJointDofs>;

// Shared ABA setup.
struct LinkABAScratch {
	SpatialMat articulatedInertia = SpatialMat::Zero();	  // pseudocode: Ihat_i_A
	SpatialMat parentToChildMotion = SpatialMat::Zero();  // pseudocode: _i X_h
	JointSpatialVectors projectedInertia = {
		SpatialVec::Zero(), SpatialVec::Zero(), SpatialVec::Zero()};  // Ihat_i_A * s_i
	JointMatrix jointInertia = JointMatrix::Zero();			// D_i = S_i^T Ihat_i_A S_i + armature
	JointMatrix inverseJointInertia = JointMatrix::Zero();	// inv(D_i)
	SpatialMat jointProjection = SpatialMat::Identity();	// 1 - Ihat_i_A S_i D_i^-1 S_i^T
};

// Reusable data prepared from the current articulation state.
// Prepare it before each dynamics or solver step.
struct ABAScratch {
	std::vector<LinkABAScratch> links;
};

struct ImpulseResponseResult {
	SpatialVec linkDeltaVelocity = SpatialVec::Zero();
	std::vector<SpatialVec> linkDeltaVelocities;
	Eigen::VectorXf jointDeltaVelocity;
};

// Reusable buffers for articulation impulse responses.
struct ImpulseResponseScratch {
	std::vector<SpatialVec> articulatedImpulse;
	std::vector<int> childLinks;
	ImpulseResponseResult result;
	std::vector<SpatialVec> linkTwists;
};

// Reusable ABA and impulse response data for one articulation.
struct ArticulationScratch {
	ABAScratch aba;
	ImpulseResponseScratch impulseResponse;
};

enum class ImpulseVelocityRecovery {
	PathToImpulseLink,
	WholeTree,
};

// Six local basis-impulse responses provide a linear response for any impulse.
struct LinkImpulseResponseBasis {
	std::array<SpatialVec, 6> linkResponses = {SpatialVec::Zero(),
		SpatialVec::Zero(),
		SpatialVec::Zero(),
		SpatialVec::Zero(),
		SpatialVec::Zero(),
		SpatialVec::Zero()};

	// Reconstruct this link's local delta velocity by linear combination of the basis responses.
	SpatialVec response(const SpatialVec& impulse) const {
		SpatialVec deltaVelocity = SpatialVec::Zero();
		for (int axis = 0; axis < 6; ++axis) {
			deltaVelocity += linkResponses[axis] * impulse(axis);
		}
		return deltaVelocity;
	}
};

// Compute one joint's Ihat_i_A S_i, D_i, inverse, and reduction.
inline void prepareJointABATerms(
	const Articulation& articulation, int linkId, LinkABAScratch& linkScratch) {
	const Joint& joint = articulation.links[linkId].joint;
	JointSpatialVectors fullProjectedInertia = {
		SpatialVec::Zero(), SpatialVec::Zero(), SpatialVec::Zero()};
	JointMatrix solverJointInertia = JointMatrix::Zero();

	// Build Ihat_i_A * s_i while excluding locked DOFs from the solver data.
	for (int row = 0; row < joint.dofCount(); ++row) {
		fullProjectedInertia[row] = linkScratch.articulatedInertia * joint.motionSubspace(row);
		if (joint.dofLocked[row]) {
			solverJointInertia(row, row) = 1.0f;
			continue;
		}
		linkScratch.projectedInertia[row] = fullProjectedInertia[row];
	}

	// Build D_i = S_i^T Ihat_i_A S_i + armature and its lock-aware solver copy.
	for (int row = 0; row < joint.dofCount(); ++row) {
		for (int column = 0; column < joint.dofCount(); ++column) {
			linkScratch.jointInertia(row, column) = spatialDotProduct(
				spatialTranspose(joint.motionSubspace(row)), fullProjectedInertia[column]);
			if (row == column) {
				assert(std::isfinite(joint.armature[row]) && joint.armature[row] >= 0.0f);
				linkScratch.jointInertia(row, column) += joint.armature[row];
			}
			if (!joint.dofLocked[row] && !joint.dofLocked[column]) {
				solverJointInertia(row, column) = linkScratch.jointInertia(row, column);
			}
		}
	}

	// Invert the active joint-space inertia block.
	if (joint.dofCount() == 1) {
		linkScratch.inverseJointInertia(0, 0) =
			1.0f / std::max(MIN_JOINT_INERTIA, solverJointInertia(0, 0));
	} else {
		const int dofs = joint.dofCount();
		linkScratch.inverseJointInertia.topLeftCorner(dofs, dofs) =
			solverJointInertia.topLeftCorner(dofs, dofs).inverse();
	}

	// Form the reduction from propagateImpulse and treeFwdDynamics.
	linkScratch.jointProjection = SpatialMat::Identity();
	for (int row = 0; row < joint.dofCount(); ++row) {
		for (int column = 0; column < joint.dofCount(); ++column) {
			linkScratch.jointProjection -= linkScratch.projectedInertia[row]
				* linkScratch.inverseJointInertia(row, column)
				* spatialTranspose(joint.motionSubspace(column));
		}
	}
}

// Compute the temporary per-link data shared by forward dynamics and impulse response.
inline void prepareABAScratch(Articulation& articulation, ABAScratch& scratch) {
	articulation.updateKinematics();

	scratch.links.resize(articulation.linkCount());
	// initSerialLinks/initTreeLinks: initialize Ihat_i_A and _i X_h.
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Link& link = articulation.links[linkId];
		LinkABAScratch& linkScratch = scratch.links[linkId];
		linkScratch = LinkABAScratch{};
		linkScratch.articulatedInertia = link.spatialInertia();
		linkScratch.parentToChildMotion = getSpatialTransformationMat(
			link.joint.rotationParentToChild, link.joint.parentComToChildComInChild);
	}

	// treeFwdDynamics backward IA pass. Serial switches to h = i - 1; tree uses parentLink.
	for (int jointId = articulation.jointCount() - 1; jointId >= 0; --jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		LinkABAScratch& linkScratch = scratch.links[childLink];
		prepareJointABATerms(articulation, childLink, linkScratch);

		if (joint.parentLink < 0) {
			continue;
		}
		const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
			joint.rotationParentToChild, joint.parentComToChildComInChild);
		// childToParentForce is _h X_i in the pseudocode.
		// reducedInertia is the bracketed Ihat_i_A term in treeFwdDynamics.
		const SpatialMat reducedInertia =
			linkScratch.jointProjection * linkScratch.articulatedInertia;
		scratch.links[joint.parentLink].articulatedInertia +=
			childToParentForce * reducedInertia * linkScratch.parentToChildMotion;
	}
}

inline ABAScratch prepareABAScratch(Articulation& articulation) {
	ABAScratch scratch;
	prepareABAScratch(articulation, scratch);
	return scratch;
}

// Multiply only the active top-left DOF block of a fixed-size joint matrix.
inline JointVector multiplyJointMatrix(
	const JointMatrix& matrix, const JointVector& vector, int dofCount) {
	JointVector result = JointVector::Zero();
	for (int row = 0; row < dofCount; ++row) {
		for (int column = 0; column < dofCount; ++column) {
			result(row) += matrix(row, column) * vector(column);
		}
	}
	return result;
}

// Compute Ihat_i_A * S_i * inv(D_i) * v.
inline SpatialVec jointSpaceVectorToProjectedForce(
	const LinkABAScratch& linkScratch, const JointVector& jointVector, int dofCount) {
	const JointVector coefficients =
		multiplyJointMatrix(linkScratch.inverseJointInertia, jointVector, dofCount);
	SpatialVec force = SpatialVec::Zero();
	for (int localDof = 0; localDof < dofCount; ++localDof) {
		force += linkScratch.projectedInertia[localDof] * coefficients(localDof);
	}
	return force;
}

// Forward dynamics.
struct ForwardDynamicsLinkData {
	SpatialVec biasForce = SpatialVec::Zero();	   // pseudocode: Zhat_i_A
	SpatialVec coriolis = SpatialVec::Zero();	   // pseudocode: chat_i
	JointVector jointForce = JointVector::Zero();  // active numerator for qdd_i
};

inline void initializeForwardDynamicsData(Articulation& articulation,
	const Eigen::VectorXf& appliedForces,
	const Vec3& gravity,
	const ABAScratch& scratch,
	std::vector<ForwardDynamicsLinkData>& data) {
	data.assign(articulation.linkCount(), ForwardDynamicsLinkData{});
	// initSerialLinks/initTreeLinks: initialize chat_i and Zhat_i_A.
	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		Link& child = articulation.links[childLink];
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			joint.setAppliedForce(localDof, appliedForces(globalDof));
			joint.setAcceleration(localDof, 0.0f);
		}

		// Serial uses parent i - 1; tree uses parent h = joint.parentLink.
		SpatialVec parentVelocityInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentVelocityInChild = scratch.links[childLink].parentToChildMotion
				* articulation.links[joint.parentLink].twistLocal;
		}
		data[childLink].coriolis = spatialCoriolisAtComFrame(parentVelocityInChild,
			articulation.jointVelocityLocal(childLink),
			joint.parentComToChildComInChild);
		const Vec3 gravityInLink = rotate(child.poseWorld.q.conjugate(), gravity);
		data[childLink].biasForce = spatialZeroAccelerationForceAtComFrame(
			child.properties.mass, gravityInLink, child.twistLocal, child.properties.inertiaBody);
	}
}

inline void propagateForwardDynamicsBias(const Articulation& articulation,
	const ABAScratch& scratch,
	std::vector<ForwardDynamicsLinkData>& data) {
	// treeFwdDynamics backward Zhat_i_A pass, shared with serial by h = i - 1.
	for (int jointId = articulation.jointCount() - 1; jointId >= 0; --jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		const LinkABAScratch& linkScratch = scratch.links[childLink];
		// forceWithCoriolis is Zhat_i_A + Ihat_i_A * chat_i.
		const SpatialVec forceWithCoriolis =
			data[childLink].biasForce + linkScratch.articulatedInertia * data[childLink].coriolis;

		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			data[childLink].jointForce(localDof) = joint.tau[localDof]
				- spatialDotProduct(
					spatialTranspose(joint.motionSubspace(localDof)), forceWithCoriolis);
		}

		if (joint.parentLink < 0) {
			continue;
		}
		// propagatedForce is the bracketed Zhat_i_A update term.
		const SpatialVec propagatedForce = forceWithCoriolis
			+ jointSpaceVectorToProjectedForce(
				linkScratch, data[childLink].jointForce, joint.dofCount());
		const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
			joint.rotationParentToChild, joint.parentComToChildComInChild);
		data[joint.parentLink].biasForce += childToParentForce * propagatedForce;
	}
}

inline void recoverForwardDynamicsAccelerations(Articulation& articulation,
	const ABAScratch& scratch,
	const std::vector<ForwardDynamicsLinkData>& data,
	Eigen::VectorXf& accelerations,
	std::vector<SpatialVec>& linkAccelerations) {
	accelerations.resize(articulation.dofCount());
	accelerations.setZero();
	linkAccelerations.assign(articulation.linkCount(), SpatialVec::Zero());
	// treeFwdDynamics forward pass: compute qdd_i and ahat_i.
	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		const LinkABAScratch& linkScratch = scratch.links[childLink];
		// parentAccelerationInChild is _i X_h * ahat_h.
		SpatialVec parentAccelerationInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentAccelerationInChild =
				linkScratch.parentToChildMotion * linkAccelerations[joint.parentLink];
		}

		const SpatialVec inertiaAcceleration =
			linkScratch.articulatedInertia * parentAccelerationInChild;
		JointVector rhs = data[childLink].jointForce;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (!joint.dofLocked[localDof]) {
				rhs(localDof) -= spatialDotProduct(
					spatialTranspose(joint.motionSubspace(localDof)), inertiaAcceleration);
			}
		}
		// jointAcceleration is qdd_i.
		const JointVector jointAcceleration =
			multiplyJointMatrix(linkScratch.inverseJointInertia, rhs, joint.dofCount());

		SpatialVec jointSpatialAcceleration = SpatialVec::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			accelerations(globalDof) = jointAcceleration(localDof);
			joint.setAcceleration(localDof, jointAcceleration(localDof));
			jointSpatialAcceleration +=
				joint.motionSubspace(localDof) * jointAcceleration(localDof);
		}
		linkAccelerations[childLink] =
			parentAccelerationInChild + data[childLink].coriolis + jointSpatialAcceleration;
	}
}

// Solve qdd = M(q)^-1 (tau - bias) without forming the global mass matrix M.
inline void forwardDynamicsABA(Articulation& articulation,
	const Eigen::VectorXf& appliedForces,
	const Vec3& gravity,
	const ABAScratch& scratch,
	std::vector<ForwardDynamicsLinkData>& data,
	Eigen::VectorXf& accelerations,
	std::vector<SpatialVec>& linkAccelerations) {
	if (appliedForces.size() != articulation.dofCount()) {
		throw std::invalid_argument("forwardDynamicsABA force size must match articulation DOFs");
	}

	initializeForwardDynamicsData(articulation, appliedForces, gravity, scratch, data);
	propagateForwardDynamicsBias(articulation, scratch, data);
	recoverForwardDynamicsAccelerations(
		articulation, scratch, data, accelerations, linkAccelerations);
}

inline Eigen::VectorXf forwardDynamicsABA(Articulation& articulation,
	const Eigen::VectorXf& appliedForces,
	const Vec3& gravity = Vec3(0.0f, 0.0f, GRAVITY_ACCELERATION)) {
	const ABAScratch scratch = prepareABAScratch(articulation);
	std::vector<ForwardDynamicsLinkData> data;
	Eigen::VectorXf accelerations;
	std::vector<SpatialVec> linkAccelerations;
	forwardDynamicsABA(
		articulation, appliedForces, gravity, scratch, data, accelerations, linkAccelerations);
	return accelerations;
}

inline std::vector<int> activeDofIndices(const Articulation& articulation) {
	std::vector<int> indices;
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (!joint.dofLocked[localDof]) {
				indices.push_back(joint.dofOffset + localDof);
			}
		}
	}
	return indices;
}

inline Eigen::VectorXf computeJointSpaceBiasForces(
	const Articulation& articulation, const Vec3& gravity, const ABAScratch& scratch) {
	Eigen::VectorXf bias = Eigen::VectorXf::Zero(articulation.dofCount());
	std::vector<SpatialVec> accelerations(articulation.linkCount(), SpatialVec::Zero());
	std::vector<SpatialVec> forces(articulation.linkCount(), SpatialVec::Zero());

	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		const Link& child = articulation.links[childLink];
		SpatialVec parentAccelerationInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentAccelerationInChild =
				scratch.links[childLink].parentToChildMotion * accelerations[joint.parentLink];
		}
		SpatialVec parentVelocityInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentVelocityInChild = scratch.links[childLink].parentToChildMotion
				* articulation.links[joint.parentLink].twistLocal;
		}
		const SpatialVec coriolis = spatialCoriolisAtComFrame(parentVelocityInChild,
			articulation.jointVelocityLocal(childLink),
			joint.parentComToChildComInChild);
		accelerations[childLink] = parentAccelerationInChild + coriolis;
		const Vec3 gravityInLink = rotate(child.poseWorld.q.conjugate(), gravity);
		forces[childLink] = child.spatialInertia() * accelerations[childLink]
			+ spatialZeroAccelerationForceAtComFrame(child.properties.mass,
				gravityInLink,
				child.twistLocal,
				child.properties.inertiaBody);
	}

	for (int jointId = articulation.jointCount() - 1; jointId >= 0; --jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (!joint.dofLocked[localDof]) {
				bias(joint.dofOffset + localDof) = spatialDotProduct(
					spatialTranspose(joint.motionSubspace(localDof)), forces[childLink]);
			}
		}
		if (joint.parentLink >= 0) {
			const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
				joint.rotationParentToChild, joint.parentComToChildComInChild);
			forces[joint.parentLink] += childToParentForce * forces[childLink];
		}
	}
	return bias;
}

// used in differential IK
inline Eigen::VectorXf computeGravityCompensationForces(const Articulation& articulation,
	const Vec3& gravity = Vec3(0.0f, 0.0f, GRAVITY_ACCELERATION)) {
	Eigen::VectorXf forces = Eigen::VectorXf::Zero(articulation.dofCount());
	std::vector<SpatialVec> linkForces(articulation.linkCount(), SpatialVec::Zero());

	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const Link& child = articulation.links[joint.childLink];
		const Vec3 gravityInLink = rotate(child.poseWorld.q.conjugate(), gravity);
		linkForces[joint.childLink] = spatialZeroAccelerationForceAtComFrame(
			child.properties.mass, gravityInLink, SpatialVec::Zero(), child.properties.inertiaBody);
	}

	for (int jointId = articulation.jointCount() - 1; jointId >= 0; --jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (!joint.dofLocked[localDof]) {
				forces(joint.dofOffset + localDof) = spatialDotProduct(
					spatialTranspose(joint.motionSubspace(localDof)), linkForces[childLink]);
			}
		}
		if (joint.parentLink >= 0) {
			const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
				joint.rotationParentToChild, joint.parentComToChildComInChild);
			linkForces[joint.parentLink] += childToParentForce * linkForces[childLink];
		}
	}

	return forces;
}

// Impulse propagation and response.
inline void propagateImpulseInward(const Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch,
	std::vector<SpatialVec>& articulatedImpulse) {
	articulatedImpulse.assign(articulation.linkCount(), SpatialVec::Zero());
	// propagateImpulse/impulseResponse: Yhat_k_A = -p_coll.
	articulatedImpulse[linkId] = -impulseInLink;
	for (int current = linkId; articulation.links[current].joint.parentLink >= 0;
		current = articulation.links[current].joint.parentLink) {
		const Joint& joint = articulation.links[current].joint;
		// projectedImpulse is the bracketed Yhat_i_A reduction term.
		const SpatialVec projectedImpulse =
			scratch.links[current].jointProjection * articulatedImpulse[current];
		const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
			joint.rotationParentToChild, joint.parentComToChildComInChild);
		articulatedImpulse[joint.parentLink] = childToParentForce * projectedImpulse;
	}
}

inline SpatialVec recoverImpulseVelocityAtJoint(const Articulation& articulation,
	int childLink,
	const SpatialVec& parentDeltaVelocityInChild,
	const std::vector<SpatialVec>& articulatedImpulse,
	const ABAScratch& scratch,
	Eigen::VectorXf& jointDeltaVelocities) {
	const Joint& joint = articulation.links[childLink].joint;
	const LinkABAScratch& linkScratch = scratch.links[childLink];
	// projectedImpulse is Ihat_i_A * _i X_h * Delta vhat_h + Yhat_i_A.
	const SpatialVec projectedImpulse =
		linkScratch.articulatedInertia * parentDeltaVelocityInChild + articulatedImpulse[childLink];
	JointVector numerator = JointVector::Zero();
	for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
		if (!joint.dofLocked[localDof]) {
			numerator(localDof) = -spatialDotProduct(
				spatialTranspose(joint.motionSubspace(localDof)), projectedImpulse);
		}
	}
	// jointDeltaVelocity is Delta qdot_i.
	const JointVector jointDeltaVelocity =
		multiplyJointMatrix(linkScratch.inverseJointInertia, numerator, joint.dofCount());

	SpatialVec jointSpatialDeltaVelocity = SpatialVec::Zero();
	for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
		jointDeltaVelocities(joint.dofOffset + localDof) = jointDeltaVelocity(localDof);
		jointSpatialDeltaVelocity += joint.motionSubspace(localDof) * jointDeltaVelocity(localDof);
	}
	return parentDeltaVelocityInChild + jointSpatialDeltaVelocity;
}

inline void impulseVelocityRecoveryOrder(const Articulation& articulation,
	int linkId,
	ImpulseVelocityRecovery recovery,
	std::vector<int>& childLinks) {
	childLinks.clear();
	if (recovery == ImpulseVelocityRecovery::WholeTree) {
		// propagateImpulse: visit every child link i in increasing tree order.
		childLinks.reserve(articulation.jointCount());
		for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
			childLinks.push_back(articulation.links[jointId].joint.childLink);
		}
		return;
	}

	// impulseResponse: visit only the child links on the base-to-k path.
	for (int current = linkId; current >= 0;
		current = articulation.links[current].joint.parentLink) {
		childLinks.push_back(current);
		if (articulation.links[current].joint.parentLink < 0) {
			break;
		}
	}
	std::reverse(childLinks.begin(), childLinks.end());
}

inline void validateImpulsePropagation(
	const Articulation& articulation, int linkId, const ABAScratch& scratch) {
	if (linkId < 0 || linkId >= articulation.linkCount()) {
		throw std::out_of_range("impulse linkId out of range");
	}
	if (static_cast<int>(scratch.links.size()) != articulation.linkCount()) {
		throw std::invalid_argument("impulse scratch link count must match links");
	}
}

inline void recoverImpulseVelocitiesLocal(const Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch,
	ImpulseVelocityRecovery recovery,
	ImpulseResponseScratch& responseScratch) {
	validateImpulsePropagation(articulation, linkId, scratch);
	propagateImpulseInward(
		articulation, linkId, impulseInLink, scratch, responseScratch.articulatedImpulse);
	impulseVelocityRecoveryOrder(articulation, linkId, recovery, responseScratch.childLinks);

	ImpulseResponseResult& result = responseScratch.result;
	result.linkDeltaVelocities.assign(articulation.linkCount(), SpatialVec::Zero());
	result.jointDeltaVelocity.resize(articulation.dofCount());
	result.jointDeltaVelocity.setZero();
	for (int childLink : responseScratch.childLinks) {
		const Joint& joint = articulation.links[childLink].joint;
		// parentDeltaVelocityInChild is _i X_h * Delta vhat_h.
		SpatialVec parentDeltaVelocityInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentDeltaVelocityInChild = scratch.links[childLink].parentToChildMotion
				* result.linkDeltaVelocities[joint.parentLink];
		}
		result.linkDeltaVelocities[childLink] = recoverImpulseVelocityAtJoint(articulation,
			childLink,
			parentDeltaVelocityInChild,
			responseScratch.articulatedImpulse,
			scratch,
			result.jointDeltaVelocity);
	}
	result.linkDeltaVelocity = result.linkDeltaVelocities[linkId];
}

inline ImpulseResponseResult recoverImpulseVelocitiesLocal(const Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch,
	ImpulseVelocityRecovery recovery) {
	ImpulseResponseScratch responseScratch;
	recoverImpulseVelocitiesLocal(
		articulation, linkId, impulseInLink, scratch, recovery, responseScratch);
	return std::move(responseScratch.result);
}

// Recover velocity changes only along the base-to-collision path.
inline ImpulseResponseResult impulseResponseLocal(const Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch) {
	return recoverImpulseVelocitiesLocal(
		articulation, linkId, impulseInLink, scratch, ImpulseVelocityRecovery::PathToImpulseLink);
}

// Recover velocity changes throughout the tree.
inline ImpulseResponseResult propagateImpulseLocal(const Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch) {
	return recoverImpulseVelocitiesLocal(
		articulation, linkId, impulseInLink, scratch, ImpulseVelocityRecovery::WholeTree);
}

inline void articulationImpulseResponseLocal(const Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch) {
	// Serial chains use impulseResponse path recovery; trees use propagateImpulse.
	const ImpulseVelocityRecovery recovery = articulation.isSerialChain()
		? ImpulseVelocityRecovery::PathToImpulseLink
		: ImpulseVelocityRecovery::WholeTree;
	recoverImpulseVelocitiesLocal(
		articulation, linkId, impulseInLink, scratch, recovery, responseScratch);
}

inline ImpulseResponseResult articulationImpulseResponseLocal(const Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch) {
	// Switch between pseudocode algorithms by recovery order.
	return articulation.isSerialChain()
		? impulseResponseLocal(articulation, linkId, impulseInLink, scratch)
		: propagateImpulseLocal(articulation, linkId, impulseInLink, scratch);
}

// Scale each link's CFM by its largest linear response to a world-space unit impulse.
inline void updateArticulationLinkCfm(Articulation& articulation,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch) {
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		Link& link = articulation.links[linkId];
		const Quat worldToLink = link.poseWorld.q.conjugate();
		float maximumLinearResponse = 0.0f;
		for (int axis = 0; axis < 3; ++axis) {
			Vec3 impulseWorld = Vec3::Zero();
			impulseWorld(axis) = 1.0f;
			const SpatialVec impulseInLink =
				makeSpatialForce(rotate(worldToLink, impulseWorld), Vec3::Zero());
			articulationImpulseResponseLocal(
				articulation, linkId, impulseInLink, scratch, responseScratch);
			const SpatialVec responseInLink = responseScratch.result.linkDeltaVelocity;
			const Vec3 linearResponseWorld =
				rotate(link.poseWorld.q, spatialMotionLinear(responseInLink));
			maximumLinearResponse = std::max(maximumLinearResponse, linearResponseWorld(axis));
		}
		link.cfm = ARTICULATION_CFM_SCALE * maximumLinearResponse;
	}
}

// Apply an impulse using ABA data that the caller has already prepared.
inline void applyImpulseToJointVelocities(Articulation& articulation,
	int linkId,
	const SpatialVec& impulseInLink,
	const ABAScratch& scratch,
	ImpulseResponseScratch& responseScratch) {
	articulationImpulseResponseLocal(articulation, linkId, impulseInLink, scratch, responseScratch);
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const float deltaVelocity =
				responseScratch.result.jointDeltaVelocity(joint.dofOffset + localDof);
			joint.setVelocity(localDof, joint.qd[localDof] + deltaVelocity);
		}
	}
	articulation.updateKinematics();
}

// Build K, which maps a point impulse to the resulting point velocity change.
inline Mat3 computeArticulationPointEffectiveInverseMass(Articulation& articulation,
	int linkId,
	const Mat3& pointToLinkRotation,
	const Vec3& pointToLinkOriginInLink,
	ArticulationScratch& scratch) {
	const SpatialMat pointToLink =
		getSpatialTransformationMat(pointToLinkRotation, pointToLinkOriginInLink);
	const SpatialMat linkToPoint =
		getInverseSpatialTransformationMat(pointToLinkRotation, pointToLinkOriginInLink);

	// Probe the point frame with unit impulses; each response becomes one column of K.
	Mat3 responseMatrix = Mat3::Zero();
	for (int column = 0; column < 3; ++column) {
		Vec3 pointImpulse = Vec3::Zero();
		pointImpulse(column) = 1.0f;
		const SpatialVec impulseInLink = pointToLink * makeSpatialForce(pointImpulse, Vec3::Zero());
		articulationImpulseResponseLocal(
			articulation, linkId, impulseInLink, scratch.aba, scratch.impulseResponse);
		responseMatrix.col(column) =
			spatialMotionLinear(linkToPoint * scratch.impulseResponse.result.linkDeltaVelocity);
	}
	return responseMatrix;
}

// Cached impulse response helpers.
// Compute and cache each link's local delta velocity for the six unit spatial test impulses.
inline void computeImpulseResponseBasis(
	Articulation& articulation, std::vector<LinkImpulseResponseBasis>& responses) {
	const ABAScratch scratch = prepareABAScratch(articulation);
	responses.assign(articulation.linkCount(), LinkImpulseResponseBasis{});
	// Cache the six local spatial basis responses for each link.
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		for (int axis = 0; axis < 6; ++axis) {
			SpatialVec impulse = SpatialVec::Zero();
			impulse(axis) = 1.0f;
			responses[linkId].linkResponses[axis] =
				articulationImpulseResponseLocal(articulation, linkId, impulse, scratch)
					.linkDeltaVelocity;
		}
	}
}

// Compute a link's local delta velocity from its cached basis-impulse responses.
inline SpatialVec cachedImpulseResponseLocal(int linkId,
	const SpatialVec& impulseInLink,
	const std::vector<LinkImpulseResponseBasis>& responses) {
	if (linkId < 0 || linkId >= static_cast<int>(responses.size())) {
		throw std::out_of_range("cachedImpulseResponseLocal linkId out of range");
	}
	return responses[linkId].response(impulseInLink);
}

// Compute the scalar normal inverse-mass response n^T K n at a world-space point.
inline float computeCachedNormalResponse(const Articulation& articulation,
	int linkId,
	const Vec3& pointWorld,
	const Vec3& normalWorld,
	const std::vector<LinkImpulseResponseBasis>& responses) {
	const Vec3 normal = normalizedOrZero(normalWorld);
	if (normal.squaredNorm() == 0.0f) {
		return 0.0f;
	}
	const Transform3& linkPose = articulation.links[linkId].poseWorld;
	const Mat3 worldToLinkRotation = quatToMat3(linkPose.q.conjugate());
	const Vec3 worldOriginToLinkOriginInLink = worldToLinkRotation * (linkPose.p - pointWorld);
	const SpatialMat worldToLink =
		getSpatialTransformationMat(worldToLinkRotation, worldOriginToLinkOriginInLink);
	const SpatialVec impulseInLink = worldToLink * makeSpatialForce(normal, Vec3::Zero());
	const SpatialVec deltaVelocity = cachedImpulseResponseLocal(linkId, impulseInLink, responses);
	return (spatialTranspose(impulseInLink) * deltaVelocity)(0, 0);
}

// Velocity-vector helper.
// Compute each link's local twist from qdot_i using compSerialLinkVelocities
// and compTreeLinkVelocities in one tree traversal. Serial uses h = i - 1;
// tree uses h = joint.parentLink. twists[i] stores omega_i and v_i.
inline void linkTwistsFromJointVelocityVector(const Articulation& articulation,
	const Eigen::VectorXf& jointVelocities,
	std::vector<SpatialVec>& twists) {
	twists.assign(articulation.linkCount(), SpatialVec::Zero());
	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		// parentTwistInChild is _i X_h applied to omega_h and v_h.
		SpatialVec parentTwistInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			const SpatialMat parentToChildMotion = getSpatialTransformationMat(
				joint.rotationParentToChild, joint.parentComToChildComInChild);
			parentTwistInChild = parentToChildMotion * twists[joint.parentLink];
		}
		// jointTwist is qdot_i * s_i.
		SpatialVec jointTwist = SpatialVec::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			jointTwist +=
				joint.motionSubspace(localDof) * jointVelocities(joint.dofOffset + localDof);
		}
		twists[childLink] = parentTwistInChild + jointTwist;
	}
}
