#pragma once

#include "reduced_articulation.h"

// -----------------------------------------------------------------------------
// Minimal ABA forward dynamics on top of the shared reduced-coordinate
// articulation model.
//
// This computes qdd directly using articulated-body recursion instead of
// building M(q) explicitly.
//
// Notation reminder:
// - spatialTransParentToChild maps parent-frame motion vectors into child-frame
//   motion vectors.
// - parent < 0 means the link is attached directly to the fixed world/base.
// -----------------------------------------------------------------------------

struct ABAWorld : ReducedArticulation {
  struct SerialLinkScratch {
    SpatialMat articulatedInertia = SpatialMat::Zero();
    SpatialVec zeroAccForce = SpatialVec::Zero();
    SpatialVec coriolis = SpatialVec::Zero();
    SpatialMat spatialTransParentToChild = SpatialMat::Zero();

    SpatialVec Is = SpatialVec::Zero();
    float d = 0.0f;
    SpatialVec zeroAccForcePlusIc = SpatialVec::Zero();
    float u = 0.0f;
  };

  // Initialize each link with the isolated-body quantities used by ABA before
  // the downward articulated-body sweep merges child effects into parents:
  // isolated articulated inertia, zero-acceleration force, local Coriolis
  // term, and the cached parent-to-child spatial transform.
  void initSerialLinks(std::vector<SerialLinkScratch> &scratch) const {
    for (int i = 0; i < linkCount(); ++i) {
      const int parent = links[i].parent;
      const SpatialVec parentTwistInChild =
          (parent >= 0)
              ? spatialTransformVec(links[i].rotParentComToChildCom,
                                    links[i].parentComToChildComInChild,
                                    linkTwistLocal[parent])
              : SpatialVec::Zero();
      const SpatialVec jointVelocity =
          joints[i].qd * links[i].jointMotionSubspace;

      scratch[i].spatialTransParentToChild =
          getSpatialTransformationMat(links[i].rotParentComToChildCom,
                                      links[i].parentComToChildComInChild);
      scratch[i].articulatedInertia = links[i].isolatedSpatialInertia;
      const Vec3 gravityInLink =
          rotate(linkPoseWorld[i].q.conjugate(), gravity);
      scratch[i].zeroAccForce = spatialZeroAccelerationForceAtComFrame(
          links[i].mass, gravityInLink, linkTwistLocal[i], links[i].inertiaBody);
      scratch[i].coriolis = spatialCoriolisAtComFrame(
          parentTwistInChild, jointVelocity,
          links[i].parentComToChildComInChild);
    }
  }

  Eigen::VectorXf serialFwdDynamics(const Eigen::VectorXf &q, const Eigen::VectorXf &qd, const Eigen::VectorXf &tau)
  {
    Eigen::VectorXf qdd = Eigen::VectorXf::Zero(dofCount());

    for (int i = 0; i < dofCount(); ++i) {
      joints[i].q = q(i);
      joints[i].qd = qd(i);
      joints[i].tau = tau(i);
      joints[i].qdd = 0.0f;
    }
    
    std::vector<SerialLinkScratch> scratch(linkCount());

    //forwardKinematics();
    computeLinkVelocities();
    initSerialLinks(scratch);

    // Backward pass: fold each child link's articulated inertia and
    // zero-acceleration force contribution into its parent.
    for (int i = linkCount() - 1; i >= 1; --i){

      const ReducedLink &link = links[i];
      const int parent = link.parent;
      SpatialMat jointProjectedInertia = SpatialMat::Zero();
      SpatialMat reducedArticulatedInertia = SpatialMat::Zero();
      SpatialMat reducedInertiaInParentFrame = SpatialMat::Zero();
      SpatialVec propagatedZeroAccForce = SpatialVec::Zero();
      const SpatialMat spatialTransChildToParent =
          getInverseSpatialTransformationMat(link.rotParentComToChildCom,
                                             link.parentComToChildComInChild);
      
      // Updating articulated inertias
      scratch[i].Is =
          scratch[i].articulatedInertia * links[i].jointMotionSubspace;
      // Rank-1 joint elimination term: (I S) S^T I.
      jointProjectedInertia =
          scratch[i].Is * spatialTranspose(links[i].jointMotionSubspace) *
          scratch[i].articulatedInertia;
      const float jointSpaceInertia =
          spatialDotProduct(spatialTranspose(links[i].jointMotionSubspace), scratch[i].Is);
      scratch[i].d = std::max(1e-6f, jointSpaceInertia);
      reducedArticulatedInertia =
          scratch[i].articulatedInertia -
          (jointProjectedInertia / scratch[i].d);
      reducedInertiaInParentFrame = spatialTransChildToParent *
                                    reducedArticulatedInertia *
                                    scratch[i].spatialTransParentToChild;
      scratch[parent].articulatedInertia += reducedInertiaInParentFrame;

      // Updating bias forces
      scratch[i].zeroAccForcePlusIc =
          scratch[i].zeroAccForce +
          scratch[i].articulatedInertia * scratch[i].coriolis;
      scratch[i].u =
          tau(i) - spatialDotProduct(spatialTranspose(links[i].jointMotionSubspace),
                                     scratch[i].zeroAccForcePlusIc);
      propagatedZeroAccForce =
          scratch[i].zeroAccForcePlusIc +
          ((scratch[i].Is * scratch[i].u) / scratch[i].d);
      scratch[parent].zeroAccForce += spatialTransChildToParent * propagatedZeroAccForce;

    }

    if (linkCount() > 0) {
      scratch[0].Is = scratch[0].articulatedInertia * links[0].jointMotionSubspace;
      scratch[0].zeroAccForcePlusIc =
          scratch[0].zeroAccForce +
          scratch[0].articulatedInertia * scratch[0].coriolis;
      const float rootJointSpaceInertia =
          spatialDotProduct(spatialTranspose(links[0].jointMotionSubspace), scratch[0].Is);
      scratch[0].d = std::max(1e-6f, rootJointSpaceInertia);
      scratch[0].u =
          tau(0) - spatialDotProduct(spatialTranspose(links[0].jointMotionSubspace),
                                     scratch[0].zeroAccForcePlusIc);
    }

    std::vector<SpatialVec> ahat(linkCount(), SpatialVec::Zero());
    // Forward pass: recover joint accelerations and link accelerations
    // from the reduced articulated quantities.
    for (int i = 0; i < linkCount(); ++i) {
      const ReducedLink &link = links[i];
      const int parent = link.parent;
      SpatialVec parentAccelInChild = SpatialVec::Zero();
      if (parent >= 0) {
        parentAccelInChild = scratch[i].spatialTransParentToChild * ahat[parent];
      }
      const float jointAccelNumerator =
          scratch[i].u - spatialDotProduct(
                             spatialTranspose(link.jointMotionSubspace),
                             scratch[i].articulatedInertia * parentAccelInChild);
      const float qdd_i = jointAccelNumerator / scratch[i].d;
      qdd(i) = qdd_i;
      ahat[i] = parentAccelInChild + scratch[i].coriolis +
                links[i].jointMotionSubspace * qdd_i;
    }

    return qdd;
  }

  // Thin wrapper around the local-frame serial ABA forward-dynamics pass.
  // Inputs: q, qd, tau
  // Output: qdd directly, without explicitly forming M(q)
  Eigen::VectorXf forwardDynamicsABA(const Eigen::VectorXf &q,
                                     const Eigen::VectorXf &qd,
                                     const Eigen::VectorXf &tau) {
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
    integrateJoints(qdd, dt);
    forwardKinematics();
    computeLinkVelocities();
  }
};
