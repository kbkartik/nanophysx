#pragma once

#include "reduced_articulation.h"

// -----------------------------------------------------------------------------
// Minimal ABA forward dynamics on top of the shared reduced-coordinate
// articulation model.
//
// This computes qdd directly using articulated-body recursion instead of
// building M(q) explicitly.
// -----------------------------------------------------------------------------

inline SpatialMat motionTransformParentToChild(const Vec3 &r_parent_to_child) {
  SpatialMat X = SpatialMat::Zero();
  X.block<3, 3>(0, 0) = Mat3::Identity();
  X.block<3, 3>(3, 0) = -skew(r_parent_to_child);
  X.block<3, 3>(3, 3) = Mat3::Identity();
  return X;
}

inline SpatialMat forceTransformChildToParent(const Vec3 &r_parent_to_child) {
  SpatialMat Xf = SpatialMat::Zero();
  Xf.block<3, 3>(0, 0) = Mat3::Identity();
  Xf.block<3, 3>(0, 3) = skew(r_parent_to_child);
  Xf.block<3, 3>(3, 3) = Mat3::Identity();
  return Xf;
}

inline SpatialMat shiftInertiaToParent(const SpatialMat &I_child,
                                       const Vec3 &r_parent_to_child) {
  const SpatialMat X = motionTransformParentToChild(r_parent_to_child);
  const SpatialMat Xf = forceTransformChildToParent(r_parent_to_child);
  return Xf * I_child * X;
}

struct ABAWorld : ReducedArticulation {
  // Initialize each link with the isolated-body quantities used by ABA before
  // the downward articulated-body sweep merges child effects into parents.
  void initSerialLinks(std::vector<SpatialVec> &zhat_A,
                       std::vector<SpatialVec> &chat_A,) const {
    for (int i = 1; i <= links.size(); ++i) {
      const SpatialVec parentTwistInChild = spatialMotionParentToChild(
        links[i].cachedRotParentToThis, 
        links[i].cachedRVector,
        linkTwistLocal[i-1]
      );

      zhat_A[i] = spatialZeroAccelerationForceAtComFrame(links[i].mass, gravity, linkTwistLocal[i], links[i].inertiaBody);
      chat_A[i] = spatialCoriolisAtComFrame(parentTwistInChild, links[i].jointMotionSubspace, links[i].cachedRVector);
    }
  }

  Eigen::VectorXf serialFwdDynamics(const Eigen::VectorXf &q, const Eigen::VectorXf &qd, const Eigen::VectorXf &tau)
  {
    for (int i = 0; i < jointCount(); ++i) {
      joints[i].q = q(i);
      joints[i].qd = qd(i);
      joints[i].tau = tau(i);
      joints[i].qdd = 0.0f;
    }
    
    std::vector<SpatialVec> zhat_A(links.size(), SpatialVec::Zero());
    std::vector<SpatialVec> chat_A(links.size(), SpatialVec::Zero());
    std::vector<SpatialVec> newIhat_A(links.size(), SpatialVec::Zero());

    computeLinkVelocities();
    initSerialLinks(zhat_A, chat_A);

    const SpatialVec Is;

    for (int i = links.size()-1; i >= 1; --i){

      // We will refer to i-1 as the parent and i as the child, since we are doing a backward pass from leaf to root.

      const ReducedLink &link = links[i];
      const int parent = link.parent;

      // for left link, Ihat_A_i = isolated spatial inertia
      if (i == links.size()-1) {
        newIhat_A[i] = link.isolatedSpatialInertia;
      }
      isolated_Ihat_A_parent = links[parent].isolatedSpatialInertia;
      
      Is = newIhat_A[i] * links[i].jointMotionSubspace;
      numerator = Is * spatialTranspose(Is) * newIhat_A[i];
      denominator = std::max(1e-6f, spatialTranspose(links[i].jointMotionSubspace) * Is);
      // bracket_term = Ihat_A_i - numerator / denominator;
      bracket_term = newIhat_A[i] - (numerator / denominator);
      i_X_i_minus_1 = getSpatialTransformationMat(links[i].cachedRotParentToThis, links[i].cachedRVector);
      i_X_i_minus_1_inv = getInverseSpatialTransformationMat(links[i].cachedRotParentToThis, links[i].cachedRVector);
      right_term = bracket_term, i_X_i_minus_1;
      final_term = i_X_i_minus_1_inv * right_term;
      newIhat_A[i-1] = isolated_Ihat_A_parent + final_term;

      // TODO: Compute zhat_A[i-1]
      common_zhat_Ihat_chat_term = zhat_A[i] + newIhat_A[i] * chat_A[i];
      common_inner_bracket_term = tau[i].dot(links[i].jointAxisTop) - spatialTranspose(links[i].jointMotionSubspace) * common_zhat_Ihat_chat_term;
      numerator = Is * common_inner_bracket_term;
      bracket_term = common_zhat_Ihat_chat_term + numerator / denominator;
      zhat_A[i-1] += i_X_i_minus_1_inv * bracket_term;
    }

    std::vector<SpatialVec> ahat(links.size(), SpatialVec::Zero());
    for (int i = 1; i < links.size(); ++i) {
      const ReducedLink &link = links[i];
      const int parent = link.parent;

      i_X_i_minus_1 = getSpatialTransformationMat(links[i].cachedRotParentToThis, links[i].cachedRVector);
      ahat_pre = i_X_i_minus_1 * ahat[parent];

      numerator = common_inner_bracket_term[i] - spatialTranspose(links[i].jointMotionSubspace) * Ihat_A[i] * ahat_pre;
      denominator = std::max(1e-6f, spatialTranspose(links[i].jointMotionSubspace) * Is);
      qdd_i = numerator / denominator;
      ahat[i] = ahat_pre + chat_A[i] + links[i].jointMotionSubspace * qdd_i;
    }
  }

  // Articulated-Body Algorithm in a world-coordinate spatial form.
  // Inputs: q, qd, tau
  // Output: qdd directly, without explicitly forming M(q)
  Eigen::VectorXf forwardDynamicsABA(const Eigen::VectorXf &q,
                                     const Eigen::VectorXf &qd,
                                     const Eigen::VectorXf &tau) {
    
    // TODO: Integrate serialFwdDynamics into this function later.
  }

  // Forward dynamics via ABA, then standard joint-space integration.
  void step(float dt) {
    const int n = jointCount();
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
