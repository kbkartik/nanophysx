#pragma once

#include "math3d.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

// -----------------------------------------------------------------------------
// Shared reduced-coordinate articulation model and spatial math utilities.
// Both solver variants build on the same joint/link representation:
//   - rnea.h : inverse-dynamics based dense M(q) solve
//   - aba.h  : articulated-body forward dynamics
// -----------------------------------------------------------------------------

struct Transform3 {
  Vec3 p = Vec3::Zero();
  Quat q = Quat::Identity();
};

inline Transform3 identityTransform3() { return {}; }

inline Vec3 transformPoint(const Transform3 &t, const Vec3 &x) {
  return t.p + rotate(t.q, x);
}

inline Vec3 transformVector(const Transform3 &t, const Vec3 &v) {
  return rotate(t.q, v);
}

inline Transform3 compose(const Transform3 &a, const Transform3 &b) {
  Transform3 out;
  out.q = (a.q * b.q).normalized();
  out.p = transformPoint(a, b.p);
  return out;
}

inline Transform3 inverseOf(const Transform3 &t) {
  Transform3 out;
  out.q = t.q.conjugate().normalized();
  out.p = rotate(out.q, -t.p);
  return out;
}

inline Mat3 skew(const Vec3 &v) {
  Mat3 s = Mat3::Zero();
  s(0, 1) = -v.z();
  s(0, 2) = v.y();
  s(1, 0) = v.z();
  s(1, 2) = -v.x();
  s(2, 0) = -v.y();
  s(2, 1) = v.x();
  return s;
}

using SpatialVec = Eigen::Matrix<float, 6, 1>;
using SpatialMat = Eigen::Matrix<float, 6, 6>;
using RowSpatialVec = Eigen::Matrix<float, 1, 6>;

inline SpatialVec makeSpatial(const Vec3 &w, const Vec3 &v) {
  SpatialVec s;
  s << w.x(), w.y(), w.z(), v.x(), v.y(), v.z();
  return s;
}

inline Vec3 spatialAngular(const SpatialVec &s) { return Vec3(s(0), s(1), s(2)); }
inline Vec3 spatialLinear(const SpatialVec &s) { return Vec3(s(3), s(4), s(5)); }

// Transforms spatial vector from a parent frame to child frame
inline SpatialVec spatialMotionParentToChild(const Quat &rotParentToChild,
                                             const Vec3 &parentToChildInChild,
                                             const SpatialVec &vParent) {
  const Vec3 wChild = rotate(rotParentToChild, spatialAngular(vParent));
  const Vec3 vChild =
      rotate(rotParentToChild, spatialLinear(vParent)) - cross(parentToChildInChild, wChild);
  return makeSpatial(wChild, vChild);
}

inline SpatialVec spatialZeroAccelerationForceAtComFrame(float mass,
                                                         const Vec3 &gravity,
                                                         const SpatialVec &v,
                                                         const Mat3 &I_body) {
  const Vec3 gravityForce = -mass * gravity;
  const Vec3 gyroscopicTorque =
      cross(spatialAngular(v), I_body * spatialAngular(v));
  return makeSpatial(gyroscopicTorque, gravityForce);
}
//TODO: Directly update this?
inline SpatialMat spatialInertiaAtComFrame(float mass, const Mat3 &I_body) {
  SpatialMat I = SpatialMat::Zero();
  I.block<3, 3>(0, 0) = I_body;
  I.block<3, 3>(3, 3) = mass * Mat3::Identity();
  return I;
}

inline SpatialVec spatialCoriolisAtComFrame(const SpatialVec &v_parent,
                                            const SpatialVec &joint_velocity,
                                            const Vec3 &r_parent_to_child) {
  const Vec3 w_parent = spatialAngular(v_parent);
  const Vec3 ang_coriolis = cross(w_parent, spatialAngular(joint_velocity));
  const Vec3 lin_coriolis =
      cross(w_parent, cross(w_parent, r_parent_to_child)) +
      2.0f * cross(w_parent, spatialLinear(joint_velocity)) +
      cross(spatialAngular(joint_velocity), spatialLinear(joint_velocity));
  return makeSpatial(ang_coriolis, lin_coriolis);
}

inline int spatialDotProduct(const SpatialVec &a,
                             const SpatialVec &b)
{
  return spatialLinear(a).dot(spatialAngular(b)) + spatialAngular(a).dot(spatialLinear(b));
}

inline RowSpatialVec spatialTranspose(const SpatialVec &s) {
  RowSpatialVec out;
  out << s(3), s(4), s(5), s(0), s(1), s(2);
  return out;
}

inline SpatialVec spatialTransformVec(const Quat &q, const Vec3 &p, const SpatialVec &s) {
  const Vec3 w = rotate(q, spatialAngular(s));
  const Vec3 v = rotate(q, spatialLinear(s)) - cross(p, w);
  return makeSpatial(w, v);
}

inline SpatialMat getSpatialTransformationMat(const Quat &q, const Vec3 &p) {
  const Mat3 R = quatToMat3(q);
  const Mat3 px = skew(p);
  SpatialMat X = SpatialMat::Zero();
  X.block<3, 3>(0, 0) = R;
  X.block<3, 3>(3, 0) = -px * R;
  X.block<3, 3>(3, 3) = R;
  return X;
}

inline SpatialMat getInverseSpatialTransformationMat(const Quat &q,
                                                     const Vec3 &p) {
  const Mat3 R = quatToMat3(q);
  const Mat3 Rt = R.transpose();
  const Mat3 px = skew(p);
  SpatialMat Xinv = SpatialMat::Zero();
  Xinv.block<3, 3>(0, 0) = Rt;
  Xinv.block<3, 3>(3, 0) = Rt * px;
  Xinv.block<3, 3>(3, 3) = Rt;
  return Xinv;
}

struct ReducedLink {
  float mass = 1.0f;
  // Inertia about the COM/body frame, resolved in the link's principal axes.
  Mat3 inertiaBody = Mat3::Identity();
  Vec3 halfExtents = Vec3(0.1f, 0.1f, 0.3f);
  SpatialMat isolatedSpatialInertia =
      spatialInertiaAtComFrame(1.0f, Mat3::Identity());

  int parent = -1;

  // Rotates parent-frame vectors into this link frame when q=0.
  Quat zeroRotParentToThis = Quat::Identity();
  // Vector from the joint to this link COM, expressed in this link frame.
  Vec3 dVector = Vec3::Zero();
  // Vector from the parent COM to the joint, expressed in the parent frame.
  Vec3 eVector = Vec3::Zero();

  // Revolute motion subspace resolved in this link frame.
  Vec3 axisTop = Vec3(1.0f, 0.0f, 0.0f);
  Vec3 axisBottom = Vec3::Zero();
  SpatialVec jointMotionSubspace = makeSpatial(Vec3(1.0f, 0.0f, 0.0f),
                                               Vec3::Zero());

  // Current parent->this rotation and parent COM->child COM offset, both
  // expressed in this link frame.
  Quat cachedRotParentToThis = Quat::Identity();
  Vec3 cachedRVector = Vec3::Zero();

  void configureRevolute(const Vec3 &jointAxis, const Vec3 &parentComToJoint,
                         const Vec3 &jointToChildCom,
                         const Quat &rotParentToThis = Quat::Identity()) {
    zeroRotParentToThis = rotParentToThis;
    dVector = jointToChildCom;
    eVector = parentComToJoint;
    axisTop = normalizedOrZero(jointAxis);
    axisBottom = cross(axisTop, dVector);
    jointMotionSubspace = makeSpatial(axisTop, axisBottom);
  }

  // TODO: Directly update this?
  void updateSpatialInertia() {
    isolatedSpatialInertia = spatialInertiaAtComFrame(mass, inertiaBody);
  }

  void updateCacheRevolute(float q) {
    cachedRotParentToThis =
        (Quat(Eigen::AngleAxisf(-q, axisTop)) * zeroRotParentToThis).normalized();
    cachedRVector = dVector + rotate(cachedRotParentToThis, eVector);
  }
};

struct ReducedRevoluteJoint {
  float q = 0.0f;
  float qd = 0.0f;
  float qdd = 0.0f;
  float tau = 0.0f;

  float targetQ = 0.0f;
  float kp = 18.0f;
  float kd = 3.5f;
  float limitLower = -1.0f;
  float limitUpper = 1.0f;
  float limitKe = 60.0f;
  float limitKd = 4.0f;
  bool limitsEnabled = true;
  bool motorEnabled = true;

  float tauCmd = 0.0f;
  float tauLimit = 0.0f;
};

struct ReducedArticulation {
  Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);

  std::vector<ReducedLink> links;
  std::vector<ReducedRevoluteJoint> joints;
  // World pose of each link's COM/body frame.
  std::vector<Transform3> linkPoseWorld;
  // Twist of each link's COM/body frame resolved in the link's local frame.
  std::vector<SpatialVec> linkTwistLocal;

  int addLink(const ReducedLink &link) {
    links.push_back(link);
    links.back().updateSpatialInertia();
    linkPoseWorld.push_back(identityTransform3());
    linkTwistLocal.push_back(SpatialVec::Zero());
    // TODO: Do we need static cast?
    return static_cast<int>(links.size()) - 1;
  }

  int addRevoluteJoint(const ReducedRevoluteJoint &joint) {
    joints.push_back(joint);
    return static_cast<int>(joints.size()) - 1;
  }

  void setJointTarget(int jointId, float targetQ) { joints[jointId].targetQ = targetQ; }

  int jointCount() const { return static_cast<int>(joints.size()); }
  int dofCount() const { return jointCount(); }

  //TODO: Directly update revolute caches
  void updateLinkCaches() {
    const int n = std::min(static_cast<int>(links.size()), jointCount());
    for (int i = 0; i < n; ++i) {
      links[i].updateCacheRevolute(joints[i].q);
    }
  }

  void forwardKinematics() {
    updateLinkCaches();

    const int num_links = std::min(static_cast<int>(links.size()), jointCount());
    for (int i = 0; i < num_links; ++i) {
      const ReducedLink &link = links[i];
      const int parent = link.parent;
      const Transform3 &T_wp =
          (parent >= 0) ? linkPoseWorld[parent] : identityTransform3();

      Transform3 T_wc = identityTransform3();
      T_wc.q = (T_wp.q * link.cachedRotParentToThis.conjugate()).normalized();
      T_wc.p = T_wp.p + rotate(T_wc.q, link.cachedRVector);
      linkPoseWorld[i] = T_wc;
    }
  }

  void computeLinkVelocities() {
    updateLinkCaches();

    const int num_links = static_cast<int>(links.size());

    for (int i = 0; i < num_links; ++i) {
      linkTwistLocal[i+1] = spatialTransform(
          link.cachedRotParentToThis, link.cachedRVector, linkTwistLocal[i]);

      // add relative joint velocity (in this case, revolute joint)
      linkTwistLocal[i+1] += joints[i].qd * link.jointMotionSubspace;
    }
  }

  // Build the generalized forces applied this step. For now this is just
  // motor PD + simple limit torques.
  Eigen::VectorXf buildAppliedTau() {
    const int n = jointCount();
    Eigen::VectorXf tau(n);
    for (int i = 0; i < n; ++i) {
      auto &j = joints[i];
      j.tauCmd = 0.0f;
      if (j.motorEnabled) {
        j.tauCmd = j.kp * (j.targetQ - j.q) - j.kd * j.qd;
      }

      j.tauLimit = 0.0f;
      if (j.limitsEnabled) {
        if (j.q < j.limitLower) {
          j.tauLimit += j.limitKe * (j.limitLower - j.q) - j.limitKd * j.qd;
        } else if (j.q > j.limitUpper) {
          j.tauLimit += j.limitKe * (j.limitUpper - j.q) - j.limitKd * j.qd;
        }
      }

      j.tau = j.tauCmd + j.tauLimit;
      tau(i) = j.tau;
    }
    return tau;
  }

  // Semi-implicit Euler in joint space. FK runs after this to recover link
  // poses and twists in world space.
  void integrateJoints(const Eigen::VectorXf &qdd, float dt) {
    const int n = jointCount();
    for (int i = 0; i < n; ++i) {
      auto &j = joints[i];
      j.qdd = qdd(i);
      j.qd += j.qdd * dt;
      j.q += j.qd * dt;

      if (j.limitsEnabled) {
        if (j.q < j.limitLower) {
          j.q = j.limitLower;
          if (j.qd < 0.0f)
            j.qd = 0.0f;
        } else if (j.q > j.limitUpper) {
          j.q = j.limitUpper;
          if (j.qd > 0.0f)
            j.qd = 0.0f;
        }
      }
    }
  }
};
