#pragma once

#include <stdexcept>

#include "reduced_articulation.h"

/*
ABAWorld computes reduced-coordinate forward dynamics with the articulated-body
algorithm. It reuses ReducedArticulation for link/joint state and computes qdd
without forming a dense mass matrix.

Notation:
- spatialTransParentToChild maps parent-frame motion into child-frame motion.
- parent < 0 means the link is attached directly to the fixed world/base.
*/

struct ABAWorld : ReducedArticulation {
	struct SerialLinkScratch {
		SpatialMat articulatedInertia = SpatialMat::Zero();
		SpatialVec zeroAccForce = SpatialVec::Zero();
		SpatialVec coriolis = SpatialVec::Zero();
		SpatialMat spatialTransParentToChild = SpatialMat::Zero();

		float d = 0.0f;
		float u = 0.0f;
	};
	struct ImpulseResponseScratch {
		SpatialMat articulatedInertia = SpatialMat::Zero();
		SpatialMat innerProjectedJointInertiaOperator = SpatialMat::Zero();
		SpatialMat spatialTransParentToChild = SpatialMat::Zero();
		float d = 0.0f;
	};

	struct ImpulseResponseResult {
		SpatialVec deltaVLink = SpatialVec::Zero();
		Eigen::VectorXf deltaQd;
	};

	struct TestImpulseResponse {
		SpatialVec linkDeltaVTestImpulseResponses[6] = {SpatialVec::Zero(),
		    SpatialVec::Zero(),
		    SpatialVec::Zero(),
		    SpatialVec::Zero(),
		    SpatialVec::Zero(),
		    SpatialVec::Zero()};

		SpatialVec getLinkDeltaVImpulseResponse(const SpatialVec& forceImpulseInLink) const {
			SpatialVec deltaV = SpatialVec::Zero();
			for (int i = 0; i < 6; ++i) {
				deltaV += linkDeltaVTestImpulseResponses[i] * forceImpulseInLink(i);
			}
			return deltaV;
		}
	};

	// Initialize each link with the isolated-body quantities used by ABA before
	// the downward articulated-body sweep merges child effects into parents:
	// isolated articulated inertia, zero-acceleration force, local Coriolis
	// term, and the cached parent-to-child spatial transform.
	void initSerialLinks(std::vector<SerialLinkScratch>& scratch) const {
		for (int i = 0; i < linkCount(); ++i) {
			const int parent = links[i].parent;
			scratch[i].spatialTransParentToChild = getSpatialTransformationMat(
			    links[i].rotParentComToChildCom, links[i].parentComToChildComInChild);
			SpatialVec parentTwistInChild = SpatialVec::Zero();
			if (parent >= 0) {
				parentTwistInChild = scratch[i].spatialTransParentToChild * linkTwistLocal[parent];
			}
			const SpatialVec jointVelocity = joints[i].qd * links[i].jointMotionSubspace;

			scratch[i].articulatedInertia = links[i].isolatedSpatialInertia;
			const Vec3 gravityInLink = rotate(linkPoseWorld[i].q.conjugate(), gravity);
			scratch[i].zeroAccForce = spatialZeroAccelerationForceAtComFrame(
			    links[i].mass, gravityInLink, linkTwistLocal[i], links[i].inertiaBody);
			scratch[i].coriolis = spatialCoriolisAtComFrame(
			    parentTwistInChild, jointVelocity, links[i].parentComToChildComInChild);
		}
	}

	void prepareImpulseResponseScratch(std::vector<ImpulseResponseScratch>& scratch) {
		updateRelativeLinkTransformationCaches();

		// Start from isolated link inertias before the upward merge.
		scratch.assign(linkCount(), ImpulseResponseScratch{});
		for (int i = 0; i < linkCount(); ++i) {
			scratch[i].spatialTransParentToChild = getSpatialTransformationMat(
			    links[i].rotParentComToChildCom, links[i].parentComToChildComInChild);
			scratch[i].articulatedInertia = links[i].isolatedSpatialInertia;
		}

		// We recompute articulated inertias for all links to compute contact impulse
		// response without recomputing ABA bias forces.
		for (int i = linkCount() - 1; i >= 1; --i) {
			const ReducedLink& link = links[i];
			const int parent = link.parent;
			if (parent < 0)
				continue;

			const SpatialMat spatialTransChildToParent = getInverseSpatialTransformationMat(
			    link.rotParentComToChildCom, link.parentComToChildComInChild);

			const SpatialVec Is = scratch[i].articulatedInertia * link.jointMotionSubspace;
			const float jointSpaceInertia =
			    spatialDotProduct(spatialTranspose(link.jointMotionSubspace), Is);
			scratch[i].d = std::max(1e-6f, jointSpaceInertia);
			scratch[i].innerProjectedJointInertiaOperator = SpatialMat::Identity()
			    - (Is * spatialTranspose(link.jointMotionSubspace) / scratch[i].d);
			const SpatialMat reducedArticulatedInertiaInParentFrame = spatialTransChildToParent
			    * scratch[i].innerProjectedJointInertiaOperator * scratch[i].articulatedInertia
			    * scratch[i].spatialTransParentToChild;
			scratch[parent].articulatedInertia += reducedArticulatedInertiaInParentFrame;
		}
		if (linkCount() > 0) {
			const SpatialVec Is = scratch[0].articulatedInertia * links[0].jointMotionSubspace;
			const float rootJointSpaceInertia =
			    spatialDotProduct(spatialTranspose(links[0].jointMotionSubspace), Is);
			scratch[0].d = std::max(1e-6f, rootJointSpaceInertia);
			scratch[0].innerProjectedJointInertiaOperator = SpatialMat::Identity()
			    - (Is * spatialTranspose(links[0].jointMotionSubspace) / scratch[0].d);
		}
	}

	ImpulseResponseResult impulseResponseLocal(int linkId,
	    const SpatialVec& forceImpulseInLink,
	    const std::vector<ImpulseResponseScratch>& scratch) const {
		if (linkId < 0 || linkId >= linkCount()) {
			throw std::out_of_range("impulseResponseLocal linkId out of range");
		}
		if (static_cast<int>(scratch.size()) != linkCount()) {
			throw std::invalid_argument("impulseResponseLocal scratch size must match link count");
		}

		std::vector<SpatialVec> articulatedImpulse(linkCount(), SpatialVec::Zero());
		articulatedImpulse[linkId] = -forceImpulseInLink;

		// Propagate the applied impulse up to the root through the same reduced
		// articulated inertia used by ABA forward dynamics.
		for (int i = linkId; links[i].parent >= 0; i = links[i].parent) {
			const ReducedLink& link = links[i];
			const int parent = link.parent;
			const SpatialVec inertiaProjectedImpulseInChild =
			    scratch[i].innerProjectedJointInertiaOperator * articulatedImpulse[i];
			const SpatialMat spatialTransChildToParent = getInverseSpatialTransformationMat(
			    link.rotParentComToChildCom, link.parentComToChildComInChild);
			articulatedImpulse[parent] = spatialTransChildToParent * inertiaProjectedImpulseInChild;
		}

		std::vector<int> path;
		for (int i = linkId; i >= 0; i = links[i].parent) {
			path.push_back(i);
			if (links[i].parent < 0)
				break;
		}
		std::reverse(path.begin(), path.end());

		ImpulseResponseResult result;
		result.deltaQd = Eigen::VectorXf::Zero(dofCount());
		SpatialVec deltaVParent = SpatialVec::Zero();
		SpatialVec deltaVCurrent = SpatialVec::Zero();
		// Walk root-to-link to recover the joint velocity changes caused by that
		// impulse; only joints on this ancestor path can respond.
		for (int i : path) {
			SpatialVec parentDeltaVInChild = SpatialVec::Zero();
			if (links[i].parent >= 0) {
				parentDeltaVInChild = scratch[i].spatialTransParentToChild * deltaVParent;
			}
			const SpatialVec projectedImpulse =
			    scratch[i].articulatedInertia * parentDeltaVInChild + articulatedImpulse[i];
			const float numer = spatialDotProduct(
			    -spatialTranspose(links[i].jointMotionSubspace), projectedImpulse);
			const float deltaQd = numer / scratch[i].d;
			result.deltaQd(i) = deltaQd;

			deltaVCurrent = parentDeltaVInChild + links[i].jointMotionSubspace * deltaQd;
			deltaVParent = deltaVCurrent;
		}

		result.deltaVLink = deltaVCurrent;
		return result;
	}

	void computeTestImpulseResponses(std::vector<TestImpulseResponse>& responses) {
		std::vector<ImpulseResponseScratch> scratch;
		prepareImpulseResponseScratch(scratch);

		responses.assign(linkCount(), TestImpulseResponse{});
		for (int linkId = 0; linkId < linkCount(); ++linkId) {
			for (int axis = 0; axis < 6; ++axis) {
				SpatialVec testImpulse = SpatialVec::Zero();
				testImpulse(axis) = 1.0f;
				responses[linkId].linkDeltaVTestImpulseResponses[axis] =
				    impulseResponseLocal(linkId, testImpulse, scratch).deltaVLink;
			}
		}
	}

	SpatialVec cachedImpulseResponseLocal(int linkId,
	    const SpatialVec& forceImpulseInLink,
	    const std::vector<TestImpulseResponse>& responses) const {
		if (linkId < 0 || linkId >= linkCount()) {
			throw std::out_of_range("cachedImpulseResponseLocal linkId out of range");
		}
		if (static_cast<int>(responses.size()) != linkCount()) {
			throw std::invalid_argument(
			    "cachedImpulseResponseLocal response count must match link count");
		}
		return responses[linkId].getLinkDeltaVImpulseResponse(forceImpulseInLink);
	}

	float computePhysxStyleNormalEffectiveMassFromCache(int linkId,
	    const Vec3& pointWorld,
	    const Vec3& normalWorld,
	    const std::vector<TestImpulseResponse>& responses) const {
		if (linkId < 0 || linkId >= linkCount()) {
			throw std::out_of_range(
			    "computePhysxStyleNormalEffectiveMassFromCache linkId out of range");
		}
		if (static_cast<int>(responses.size()) != linkCount()) {
			throw std::invalid_argument(
			    "computePhysxStyleNormalEffectiveMassFromCache response count must match link "
			    "count");
		}

		const Vec3 normal = normalizedOrZero(normalWorld);
		if (normal.squaredNorm() == 0.0f) {
			return 0.0f;
		}

		const Transform3& linkPose = linkPoseWorld[linkId];
		const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
		const Vec3 worldOriginToLinkOriginInLink = worldToLinkR * (linkPose.p - pointWorld);

		const SpatialVec impulseInWorld = makeSpatialForce(normal, Vec3::Zero());
		const SpatialMat spatialTransWorldToLink =
		    getSpatialTransformationMat(worldToLinkR, worldOriginToLinkOriginInLink);
		const SpatialVec impulseInLink = spatialTransWorldToLink * impulseInWorld;
		const SpatialVec deltaVLink = cachedImpulseResponseLocal(linkId, impulseInLink, responses);

		return (spatialTranspose(impulseInLink) * deltaVLink)(0, 0);
	}

	// Compute the 3x3 effective inverse mass matrix for a point on one link.
	// The input transform defines the impulse/velocity frame for K. For example,
	// passing worldToLinkR returns a matrix that maps world-space point impulses
	// to world-space point velocity changes.
	Mat3 compMultibodyKi(
	    int linkId, const Mat3& contactToLinkR, const Vec3& contactToLinkOriginInLink) {
		if (linkId < 0 || linkId >= linkCount()) {
			throw std::out_of_range("compMultibodyKi linkId out of range");
		}

		std::vector<ImpulseResponseScratch> scratch;
		prepareImpulseResponseScratch(scratch);

		Mat3 K = Mat3::Zero();
		const SpatialMat spatialTransContactToLink =
		    getSpatialTransformationMat(contactToLinkR, contactToLinkOriginInLink);
		const SpatialMat spatialTransLinkToContact =
		    getInverseSpatialTransformationMat(contactToLinkR, contactToLinkOriginInLink);
		// Probe the supplied impulse frame with unit impulses to build K, where
		// each column is the resulting point velocity change in that frame.
		for (int column = 0; column < 3; ++column) {
			Vec3 fContact = Vec3::Zero();
			fContact(column) = 1.0f;
			const SpatialVec forceImpulseInContact = makeSpatial(fContact, Vec3::Zero());
			const SpatialVec forceImpulseInLink = spatialTransContactToLink * forceImpulseInContact;
			const ImpulseResponseResult response =
			    impulseResponseLocal(linkId, forceImpulseInLink, scratch);
			const SpatialVec deltaVContact = spatialTransLinkToContact * response.deltaVLink;
			K.col(column) = spatialMotionLinear(deltaVContact);
		}

		return K;
	}

	void applyImpulseToJointVelocities(int linkId, const SpatialVec& forceImpulseInLink) {
		std::vector<ImpulseResponseScratch> scratch;
		prepareImpulseResponseScratch(scratch);
		const ImpulseResponseResult response =
		    impulseResponseLocal(linkId, forceImpulseInLink, scratch);

		for (int i = 0; i < dofCount(); ++i) {
			joints[i].qd += response.deltaQd(i);
		}
		computeLinkVelocities();
	}

	Eigen::VectorXf serialFwdDynamics(
	    const Eigen::VectorXf& q, const Eigen::VectorXf& qd, const Eigen::VectorXf& tau) {
		// Unconstrained ABA
		Eigen::VectorXf qdd = Eigen::VectorXf::Zero(dofCount());

		for (int i = 0; i < dofCount(); ++i) {
			joints[i].q = q(i);
			joints[i].qd = qd(i);
			joints[i].tau = tau(i);
			joints[i].qdd = 0.0f;
		}

		std::vector<SerialLinkScratch> scratch(linkCount());

		// forwardKinematics();
		computeLinkVelocities();
		initSerialLinks(scratch);

		// Backward pass: fold each child link's articulated inertia and
		// zero-acceleration force contribution into its parent.
		for (int i = linkCount() - 1; i >= 1; --i) {
			const ReducedLink& link = links[i];
			const int parent = link.parent;
			const SpatialMat spatialTransChildToParent = getInverseSpatialTransformationMat(
			    link.rotParentComToChildCom, link.parentComToChildComInChild);

			// Updating articulated inertias. Traverse leaves-to-root, replacing each child by its
			// reduced articulated inertia as seen by the parent joint.
			const SpatialVec Is = scratch[i].articulatedInertia * link.jointMotionSubspace;
			// Rank-1 joint elimination term: (I S) S^T I.
			const SpatialMat jointProjectedInertia =
			    Is * spatialTranspose(link.jointMotionSubspace) * scratch[i].articulatedInertia;
			const float jointSpaceInertia =
			    spatialDotProduct(spatialTranspose(link.jointMotionSubspace), Is);
			scratch[i].d = std::max(1e-6f, jointSpaceInertia);
			const SpatialMat reducedArticulatedInertia =
			    scratch[i].articulatedInertia - (jointProjectedInertia / scratch[i].d);
			const SpatialMat reducedArticulatedInertiaInParentFrame = spatialTransChildToParent
			    * reducedArticulatedInertia * scratch[i].spatialTransParentToChild;
			scratch[parent].articulatedInertia += reducedArticulatedInertiaInParentFrame;

			// Updating bias forces
			const SpatialVec zeroAccForcePlusIc =
			    scratch[i].zeroAccForce + scratch[i].articulatedInertia * scratch[i].coriolis;
			scratch[i].u = tau(i)
			    - spatialDotProduct(
			        spatialTranspose(links[i].jointMotionSubspace), zeroAccForcePlusIc);
			const SpatialVec propagatedZeroAccForce =
			    zeroAccForcePlusIc + ((Is * scratch[i].u) / scratch[i].d);
			scratch[parent].zeroAccForce += spatialTransChildToParent * propagatedZeroAccForce;
		}

		if (linkCount() > 0) {
			const SpatialVec Is = scratch[0].articulatedInertia * links[0].jointMotionSubspace;
			const SpatialVec zeroAccForcePlusIc =
			    scratch[0].zeroAccForce + scratch[0].articulatedInertia * scratch[0].coriolis;
			const float rootJointSpaceInertia =
			    spatialDotProduct(spatialTranspose(links[0].jointMotionSubspace), Is);
			scratch[0].d = std::max(1e-6f, rootJointSpaceInertia);
			scratch[0].u = tau(0)
			    - spatialDotProduct(
			        spatialTranspose(links[0].jointMotionSubspace), zeroAccForcePlusIc);
		}

		std::vector<SpatialVec> ahat(linkCount(), SpatialVec::Zero());
		// Forward pass: recover joint accelerations and link accelerations
		// from the reduced articulated quantities.
		for (int i = 0; i < linkCount(); ++i) {
			const ReducedLink& link = links[i];
			const int parent = link.parent;
			SpatialVec parentAccelInChild = SpatialVec::Zero();
			if (parent >= 0) {
				parentAccelInChild = scratch[i].spatialTransParentToChild * ahat[parent];
			}
			const float jointAccelNumerator = scratch[i].u
			    - spatialDotProduct(spatialTranspose(link.jointMotionSubspace),
			        scratch[i].articulatedInertia * parentAccelInChild);
			const float qdd_i = jointAccelNumerator / scratch[i].d;
			qdd(i) = qdd_i;
			ahat[i] =
			    parentAccelInChild + scratch[i].coriolis + links[i].jointMotionSubspace * qdd_i;
		}

		return qdd;
	}

	// Thin wrapper around the local-frame serial ABA forward-dynamics pass.
	// Inputs: q, qd, tau
	// Output: qdd directly, without explicitly forming M(q)
	Eigen::VectorXf forwardDynamicsABA(
	    const Eigen::VectorXf& q, const Eigen::VectorXf& qd, const Eigen::VectorXf& tau) {
		return serialFwdDynamics(q, qd, tau);
	}

	// Forward dynamics via ABA, then standard joint-space integration.
	void step(float dt) {
		const int n = dofCount();
		if (n == 0)
			return;

		Eigen::VectorXf q(n), qd(n);
		for (int i = 0; i < n; ++i) {
			q(i) = joints[i].q;
			qd(i) = joints[i].qd;
		}

		const Eigen::VectorXf tau = buildAppliedTau();
		const Eigen::VectorXf qdd = forwardDynamicsABA(q, qd, tau);
		integrateJointVelocities(qdd, dt);
		integrateJointPositions(dt);
		forwardKinematics();
		computeLinkVelocities();
	}
};
