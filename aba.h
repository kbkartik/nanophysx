#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

#include "articulation.h"

/*
Articulated-body forward dynamics and impulse response.

Notation follows the usual ABA derivation while descriptive names keep the
implementation readable:
- IA: articulated inertia
- Xup: parent-to-child motion transform
- U = IA * S
- D = S^T * U
*/

using JointMatrix = Eigen::Matrix<float, MaxJointDofs, MaxJointDofs>;
using JointSpatialVectors = std::array<SpatialVec, MaxJointDofs>;

struct LinkABAScratch {
	SpatialMat articulatedInertia = SpatialMat::Zero();   // IA
	SpatialMat parentToChildMotion = SpatialMat::Zero();  // Xup
	JointSpatialVectors projectedInertia = {
	    SpatialVec::Zero(), SpatialVec::Zero(), SpatialVec::Zero()};  // U = IA * S
	JointMatrix jointInertia = JointMatrix::Zero();                   // D = S^T * U
	JointMatrix inverseJointInertia = JointMatrix::Zero();            // D^-1
	SpatialMat jointProjection = SpatialMat::Identity();              // I - U D^-1 S^T
};

// Temporary intermediate values computed from the current joint poses and inertias.
// Forward dynamics and impulse response reuse them to avoid repeating the same work.
struct ABAScratch {
	std::vector<LinkABAScratch> links;
};

struct ImpulseResponseResult {
	SpatialVec linkDeltaVelocity = SpatialVec::Zero();
	std::vector<SpatialVec> linkDeltaVelocities;
	Eigen::VectorXf jointDeltaVelocity;
};

// Six local basis-impulse responses provide a linear response for any impulse.
struct TestImpulseResponse {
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

// Compute one joint's U, D, D^-1, and elimination projection from its current IA.
inline void prepareJointABAScratch(
    const Articulation& articulation, int linkId, LinkABAScratch& linkScratch) {
	const Joint& joint = articulation.links[linkId].joint;
	JointSpatialVectors fullProjectedInertia = {
	    SpatialVec::Zero(), SpatialVec::Zero(), SpatialVec::Zero()};
	JointMatrix solverJointInertia = JointMatrix::Zero();

	// Compute U = IA * S while excluding locked DOFs from the solver data.
	for (int row = 0; row < joint.dofCount(); ++row) {
		fullProjectedInertia[row] = linkScratch.articulatedInertia * joint.motionSubspace(row);
		if (joint.dofLocked[row]) {
			solverJointInertia(row, row) = 1.0f;
			continue;
		}
		linkScratch.projectedInertia[row] = fullProjectedInertia[row];
	}

	// Build the physical D = S^T * U and its lock-aware solver copy.
	for (int row = 0; row < joint.dofCount(); ++row) {
		for (int column = 0; column < joint.dofCount(); ++column) {
			linkScratch.jointInertia(row, column) = spatialDotProduct(
			    spatialTranspose(joint.motionSubspace(row)), fullProjectedInertia[column]);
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

	// Form the joint-elimination projection I - U D^-1 S^T.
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
inline ABAScratch prepareABAScratch(Articulation& articulation) {
	articulation.updateKinematics();

	ABAScratch scratch;
	scratch.links.resize(articulation.linkCount());
	// Initialize each link with its isolated IA and parent-to-child Xup.
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		const Link& link = articulation.links[linkId];
		LinkABAScratch& linkScratch = scratch.links[linkId];
		linkScratch.articulatedInertia = link.spatialInertia();
		linkScratch.parentToChildMotion = getSpatialTransformationMat(
		    link.joint.rotationParentToChild, link.joint.parentComToChildComInChild);
	}

	// Backward setup pass: remove each joint's free motion and pass its remaining IA upward.
	for (int jointId = articulation.jointCount() - 1; jointId >= 0; --jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		LinkABAScratch& linkScratch = scratch.links[childLink];
		prepareJointABAScratch(articulation, childLink, linkScratch);

		if (joint.parentLink < 0) {
			continue;
		}
		const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
		    joint.rotationParentToChild, joint.parentComToChildComInChild);
		const SpatialMat reducedInertia =
		    linkScratch.jointProjection * linkScratch.articulatedInertia;
		scratch.links[joint.parentLink].articulatedInertia +=
		    childToParentForce * reducedInertia * linkScratch.parentToChildMotion;
	}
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

// Compute the spatial force U D^-1 v produced by a joint-space vector v.
inline SpatialVec projectedJointForce(
    const LinkABAScratch& linkScratch, const JointVector& jointVector, int dofCount) {
	const JointVector coefficients =
	    multiplyJointMatrix(linkScratch.inverseJointInertia, jointVector, dofCount);
	SpatialVec force = SpatialVec::Zero();
	for (int localDof = 0; localDof < dofCount; ++localDof) {
		force += linkScratch.projectedInertia[localDof] * coefficients(localDof);
	}
	return force;
}

// Solve qdd = M(q)^-1 (tau - bias) without forming the global mass matrix M.
inline Eigen::VectorXf forwardDynamicsABA(Articulation& articulation,
    const Eigen::VectorXf& appliedForces,
    const Vec3& gravity,
    const ABAScratch& scratch) {
	if (appliedForces.size() != articulation.dofCount()) {
		throw std::invalid_argument("forwardDynamicsABA force size must match articulation DOFs");
	}

	struct LinkBiasData {
		SpatialVec biasForce = SpatialVec::Zero();     // pA
		SpatialVec coriolis = SpatialVec::Zero();      // c
		JointVector jointForce = JointVector::Zero();  // u
	};

	std::vector<LinkBiasData> bias(articulation.linkCount());
	// Initialize the velocity-dependent c and zero-acceleration force pA terms.
	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		Link& child = articulation.links[childLink];
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			joint.setAppliedForce(localDof, appliedForces(globalDof));
			joint.setAcceleration(localDof, 0.0f);
		}

		SpatialVec parentVelocityInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentVelocityInChild = scratch.links[childLink].parentToChildMotion
			    * articulation.links[joint.parentLink].twistLocal;
		}
		bias[childLink].coriolis = spatialCoriolisAtComFrame(parentVelocityInChild,
		    articulation.jointVelocityLocal(childLink),
		    joint.parentComToChildComInChild);
		const Vec3 gravityInLink = rotate(child.poseWorld.q.conjugate(), gravity);
		bias[childLink].biasForce = spatialZeroAccelerationForceAtComFrame(
		    child.properties.mass, gravityInLink, child.twistLocal, child.properties.inertiaBody);
	}

	// Backward bias pass: compute u and propagate each reduced force into the parent.
	for (int jointId = articulation.jointCount() - 1; jointId >= 0; --jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		const LinkABAScratch& linkScratch = scratch.links[childLink];
		const SpatialVec forceWithCoriolis =
		    bias[childLink].biasForce + linkScratch.articulatedInertia * bias[childLink].coriolis;

		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			bias[childLink].jointForce(localDof) = joint.tau[localDof]
			    - spatialDotProduct(
			        spatialTranspose(joint.motionSubspace(localDof)), forceWithCoriolis);
		}

		if (joint.parentLink < 0) {
			continue;
		}
		const SpatialVec propagatedForce = forceWithCoriolis
		    + projectedJointForce(linkScratch, bias[childLink].jointForce, joint.dofCount());
		const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
		    joint.rotationParentToChild, joint.parentComToChildComInChild);
		bias[joint.parentLink].biasForce += childToParentForce * propagatedForce;
	}

	Eigen::VectorXf accelerations = Eigen::VectorXf::Zero(articulation.dofCount());
	std::vector<SpatialVec> linkAccelerations(articulation.linkCount(), SpatialVec::Zero());
	// Forward acceleration pass: recover qdd and each link's spatial acceleration.
	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		const LinkABAScratch& linkScratch = scratch.links[childLink];
		SpatialVec parentAccelerationInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentAccelerationInChild =
			    linkScratch.parentToChildMotion * linkAccelerations[joint.parentLink];
		}

		const SpatialVec inertiaAcceleration =
		    linkScratch.articulatedInertia * parentAccelerationInChild;
		JointVector rhs = bias[childLink].jointForce;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (!joint.dofLocked[localDof]) {
				rhs(localDof) -= spatialDotProduct(
				    spatialTranspose(joint.motionSubspace(localDof)), inertiaAcceleration);
			}
		}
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
		    parentAccelerationInChild + bias[childLink].coriolis + jointSpatialAcceleration;
	}
	return accelerations;
}

// Compute generalized accelerations after first preparing the shared ABA data.
inline Eigen::VectorXf forwardDynamicsABA(Articulation& articulation,
    const Eigen::VectorXf& appliedForces,
    const Vec3& gravity = Vec3(0.0f, 0.0f, GRAVITY_ACCELERATION)) {
	const ABAScratch scratch = prepareABAScratch(articulation);
	return forwardDynamicsABA(articulation, appliedForces, gravity, scratch);
}

// Load vector-form revolute state, then compute the corresponding generalized accelerations.
inline Eigen::VectorXf forwardDynamicsABA(Articulation& articulation,
    const Eigen::VectorXf& positions,
    const Eigen::VectorXf& velocities,
    const Eigen::VectorXf& appliedForces,
    const Vec3& gravity = Vec3(0.0f, 0.0f, GRAVITY_ACCELERATION)) {
	// Spherical position is stored as qQuat, so only revolute positions come from this vector.
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			const int globalDof = joint.dofOffset + localDof;
			if (joint.type == JointType::Revolute) {
				joint.q[localDof] = positions(globalDof);
			}
			joint.setVelocity(localDof, velocities(globalDof));
		}
	}
	return forwardDynamicsABA(articulation, appliedForces, gravity);
}

inline std::vector<SpatialVec> propagateImpulseInward(const Articulation& articulation,
    int linkId,
    const SpatialVec& impulseInLink,
    const ABAScratch& scratch) {
	std::vector<SpatialVec> articulatedImpulse(articulation.linkCount(), SpatialVec::Zero());
	articulatedImpulse[linkId] = -impulseInLink;
	for (int current = linkId; articulation.links[current].joint.parentLink >= 0;
	    current = articulation.links[current].joint.parentLink) {
		const Joint& joint = articulation.links[current].joint;
		const SpatialVec projectedImpulse =
		    scratch.links[current].jointProjection * articulatedImpulse[current];
		const SpatialMat childToParentForce = getInverseSpatialTransformationMat(
		    joint.rotationParentToChild, joint.parentComToChildComInChild);
		articulatedImpulse[joint.parentLink] = childToParentForce * projectedImpulse;
	}
	return articulatedImpulse;
}

inline SpatialVec recoverImpulseVelocityAtJoint(const Articulation& articulation,
    int childLink,
    const SpatialVec& parentDeltaVelocityInChild,
    const std::vector<SpatialVec>& articulatedImpulse,
    const ABAScratch& scratch,
    Eigen::VectorXf& jointDeltaVelocities) {
	const Joint& joint = articulation.links[childLink].joint;
	const LinkABAScratch& linkScratch = scratch.links[childLink];
	const SpatialVec projectedImpulse =
	    linkScratch.articulatedInertia * parentDeltaVelocityInChild + articulatedImpulse[childLink];
	JointVector numerator = JointVector::Zero();
	for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
		if (!joint.dofLocked[localDof]) {
			numerator(localDof) = -spatialDotProduct(
			    spatialTranspose(joint.motionSubspace(localDof)), projectedImpulse);
		}
	}
	const JointVector jointDeltaVelocity =
	    multiplyJointMatrix(linkScratch.inverseJointInertia, numerator, joint.dofCount());

	SpatialVec jointSpatialDeltaVelocity = SpatialVec::Zero();
	for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
		jointDeltaVelocities(joint.dofOffset + localDof) = jointDeltaVelocity(localDof);
		jointSpatialDeltaVelocity += joint.motionSubspace(localDof) * jointDeltaVelocity(localDof);
	}
	return parentDeltaVelocityInChild + jointSpatialDeltaVelocity;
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

// Recover velocity changes only along the base-to-collision path.
inline ImpulseResponseResult impulseResponseLocal(const Articulation& articulation,
    int linkId,
    const SpatialVec& impulseInLink,
    const ABAScratch& scratch) {
	validateImpulsePropagation(articulation, linkId, scratch);
	const std::vector<SpatialVec> articulatedImpulse =
	    propagateImpulseInward(articulation, linkId, impulseInLink, scratch);

	std::vector<int> path;
	for (int current = linkId; current >= 0;
	    current = articulation.links[current].joint.parentLink) {
		path.push_back(current);
		if (articulation.links[current].joint.parentLink < 0) {
			break;
		}
	}
	std::reverse(path.begin(), path.end());

	ImpulseResponseResult result;
	result.linkDeltaVelocities.assign(articulation.linkCount(), SpatialVec::Zero());
	result.jointDeltaVelocity = Eigen::VectorXf::Zero(articulation.dofCount());
	for (int childLink : path) {
		const Joint& joint = articulation.links[childLink].joint;
		SpatialVec parentDeltaVelocityInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentDeltaVelocityInChild = scratch.links[childLink].parentToChildMotion
			    * result.linkDeltaVelocities[joint.parentLink];
		}
		result.linkDeltaVelocities[childLink] = recoverImpulseVelocityAtJoint(articulation,
		    childLink,
		    parentDeltaVelocityInChild,
		    articulatedImpulse,
		    scratch,
		    result.jointDeltaVelocity);
	}
	result.linkDeltaVelocity = result.linkDeltaVelocities[linkId];
	return result;
}

// Recover velocity changes throughout the tree.
inline ImpulseResponseResult propagateImpulseLocal(const Articulation& articulation,
    int linkId,
    const SpatialVec& impulseInLink,
    const ABAScratch& scratch) {
	validateImpulsePropagation(articulation, linkId, scratch);
	const std::vector<SpatialVec> articulatedImpulse =
	    propagateImpulseInward(articulation, linkId, impulseInLink, scratch);

	ImpulseResponseResult result;
	result.linkDeltaVelocities.assign(articulation.linkCount(), SpatialVec::Zero());
	result.jointDeltaVelocity = Eigen::VectorXf::Zero(articulation.dofCount());
	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		SpatialVec parentDeltaVelocityInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			parentDeltaVelocityInChild = scratch.links[childLink].parentToChildMotion
			    * result.linkDeltaVelocities[joint.parentLink];
		}
		result.linkDeltaVelocities[childLink] = recoverImpulseVelocityAtJoint(articulation,
		    childLink,
		    parentDeltaVelocityInChild,
		    articulatedImpulse,
		    scratch,
		    result.jointDeltaVelocity);
	}
	result.linkDeltaVelocity = result.linkDeltaVelocities[linkId];
	return result;
}

inline ImpulseResponseResult articulationImpulseResponseLocal(const Articulation& articulation,
    int linkId,
    const SpatialVec& impulseInLink,
    const ABAScratch& scratch) {
	return articulation.isSerialChain()
	    ? impulseResponseLocal(articulation, linkId, impulseInLink, scratch)
	    : propagateImpulseLocal(articulation, linkId, impulseInLink, scratch);
}

// Apply an impulse using ABA data that the caller has already prepared.
inline void applyImpulseToJointVelocities(Articulation& articulation,
    int linkId,
    const SpatialVec& impulseInLink,
    const ABAScratch& scratch) {
	const ImpulseResponseResult response =
	    articulationImpulseResponseLocal(articulation, linkId, impulseInLink, scratch);
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			joint.setVelocity(localDof,
			    joint.qd[localDof] + response.jointDeltaVelocity(joint.dofOffset + localDof));
		}
	}
	articulation.updateKinematics();
}

// Prepare the shared ABA data, then apply the impulse to the joint velocities.
inline void applyImpulseToJointVelocities(
    Articulation& articulation, int linkId, const SpatialVec& impulseInLink) {
	const ABAScratch scratch = prepareABAScratch(articulation);
	applyImpulseToJointVelocities(articulation, linkId, impulseInLink, scratch);
}

// Build K, which maps a point impulse to the resulting point velocity change.
inline Mat3 computeArticulationPointEffectiveInverseMass(Articulation& articulation,
    int linkId,
    const Mat3& pointToLinkRotation,
    const Vec3& pointToLinkOriginInLink) {
	const ABAScratch scratch = prepareABAScratch(articulation);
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
		const ImpulseResponseResult response =
		    articulationImpulseResponseLocal(articulation, linkId, impulseInLink, scratch);
		responseMatrix.col(column) = spatialMotionLinear(linkToPoint * response.linkDeltaVelocity);
	}
	return responseMatrix;
}

// Compute and cache each link's local delta velocity for the six unit spatial impulses.
inline void computeTestImpulseResponses(
    Articulation& articulation, std::vector<TestImpulseResponse>& responses) {
	const ABAScratch scratch = prepareABAScratch(articulation);
	responses.assign(articulation.linkCount(), TestImpulseResponse{});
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
    const std::vector<TestImpulseResponse>& responses) {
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
    const std::vector<TestImpulseResponse>& responses) {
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

// Compute each link's local twist from qd using v = Xup * v_parent + S * qd.
inline std::vector<SpatialVec> linkTwistsFromJointVelocityVector(
    const Articulation& articulation, const Eigen::VectorXf& jointVelocities) {
	std::vector<SpatialVec> twists(articulation.linkCount(), SpatialVec::Zero());
	// Forward kinematic pass: accumulate parent and joint twists in each child frame.
	for (int jointId = 0; jointId < articulation.jointCount(); ++jointId) {
		const Joint& joint = articulation.links[jointId].joint;
		const int childLink = joint.childLink;
		SpatialVec parentTwistInChild = SpatialVec::Zero();
		if (joint.parentLink >= 0) {
			const SpatialMat parentToChildMotion = getSpatialTransformationMat(
			    joint.rotationParentToChild, joint.parentComToChildComInChild);
			parentTwistInChild = parentToChildMotion * twists[joint.parentLink];
		}
		SpatialVec jointTwist = SpatialVec::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			jointTwist +=
			    joint.motionSubspace(localDof) * jointVelocities(joint.dofOffset + localDof);
		}
		twists[childLink] = parentTwistInChild + jointTwist;
	}
	return twists;
}
