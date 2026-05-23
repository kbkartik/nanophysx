#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

#include "spatial_math.h"

// -----------------------------------------------------------------------------
// Shared reduced-coordinate articulation model.
// Both solver variants build on the same joint/link representation:
//   - rnea.h : inverse-dynamics based dense M(q) solve
//   - aba.h  : articulated-body forward dynamics
// -----------------------------------------------------------------------------

inline SpatialVec spatialZeroAccelerationForceAtComFrame(float mass,
														 const Vec3& gravity,
														 const SpatialVec& v,
														 const Mat3& I_body) {
	const Vec3 gravityForce = -mass * gravity;
	const Vec3 gyroscopicTorque = cross(spatialMotionAngular(v), I_body * spatialMotionAngular(v));
	return makeSpatial(gravityForce, gyroscopicTorque);
}

inline SpatialMat spatialInertiaAtComFrame(float mass, const Mat3& I_body) {
	SpatialMat I = SpatialMat::Zero();
	I.block<3, 3>(0, 3) = mass * Mat3::Identity();
	I.block<3, 3>(3, 0) = I_body;
	return I;
}

inline SpatialVec spatialCoriolisAtComFrame(const SpatialVec& v_parent,
											const SpatialVec& joint_velocity,
											const Vec3& r_parent_to_child) {
	const Vec3 w_parent = spatialMotionAngular(v_parent);
	const Vec3 ang_coriolis = cross(w_parent, spatialMotionAngular(joint_velocity));
	const Vec3 lin_coriolis =
		cross(w_parent, cross(w_parent, r_parent_to_child)) +
		2.0f * cross(w_parent, spatialMotionLinear(joint_velocity)) +
		cross(spatialMotionAngular(joint_velocity), spatialMotionLinear(joint_velocity));
	return makeSpatial(ang_coriolis, lin_coriolis);
}

struct ReducedLink {
	float mass = 1.0f;
	// Inertia about the COM/body frame, resolved in the link's principal axes.
	Mat3 inertiaBody = Mat3::Identity();
	Vec3 halfExtents = Vec3(0.1f, 0.1f, 0.3f);
	SpatialMat isolatedSpatialInertia =
		spatialInertiaAtComFrame(1.0f, Mat3::Identity());

	int parent = -1;

	// Zero-angle parent-COM-frame to child-COM-frame rotation.
	Quat zeroRotParentComToChildCom = Quat::Identity();
	// Joint -> child COM vector, expressed in the child COM frame.
	Vec3 dVector = Vec3::Zero();
	// Parent COM -> joint vector, expressed in the parent COM frame.
	Vec3 eVector = Vec3::Zero();

	// Revolute motion subspace resolved in this link frame.
	Vec3 axisTop = Vec3(1.0f, 0.0f, 0.0f);
	Vec3 axisBottom = Vec3::Zero();
	SpatialVec jointMotionSubspace = makeSpatial(Vec3(1.0f, 0.0f, 0.0f),
												 Vec3::Zero());

	// Current relative transform from the parent COM frame to this link COM
	// frame:
	// - rotParentComToChildCom rotates parent-COM-frame vectors into child-COM-frame vectors.
	// - parentComToChildComInChild is the parent COM -> child COM vector,
	//   expressed in the child COM frame.
	Quat rotParentComToChildCom = Quat::Identity();
	Vec3 parentComToChildComInChild = Vec3::Zero();

	void configureRevolute(const Vec3& jointAxis, const Vec3& parentComToJoint,
						   const Vec3& jointToChildCom,
						   const Quat& zeroRotParentComToChildCom = Quat::Identity()) {
		this->zeroRotParentComToChildCom = zeroRotParentComToChildCom;
		dVector = jointToChildCom;
		eVector = parentComToJoint;
		axisTop = normalizedOrZero(jointAxis);
		axisBottom = cross(axisTop, dVector);
		jointMotionSubspace = makeSpatial(axisTop, axisBottom);
	}

	void updateRelativeLinkTransformation(float q) {
		// First update the parent-COM -> child-COM rotation for the current joint
		// angle, then build the parent COM -> child COM offset in the child frame.
		rotParentComToChildCom =
			(Quat(Eigen::AngleAxisf(-q, axisTop)) * zeroRotParentComToChildCom).normalized();
		parentComToChildComInChild =
			dVector + rotate(rotParentComToChildCom, eVector);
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
	Transform3 basePoseWorld = identityTransform3();

	std::vector<ReducedLink> links;
	std::vector<ReducedRevoluteJoint> joints;
	// World pose of each link's COM/body frame.
	std::vector<Transform3> linkPoseWorld;
	// Twist of each link's COM/body frame resolved in the link's local frame.
	std::vector<SpatialVec> linkTwistLocal;

	void addLink(const ReducedLink& link) {
		links.push_back(link);
		links.back().isolatedSpatialInertia =
			spatialInertiaAtComFrame(links.back().mass, links.back().inertiaBody);
		linkPoseWorld.push_back(identityTransform3());
		linkTwistLocal.push_back(SpatialVec::Zero());
	}

	void addRevoluteJoint(const ReducedRevoluteJoint& joint) {
		joints.push_back(joint);
	}

	void setJointTarget(int jointId, float targetQ) { joints[jointId].targetQ = targetQ; }

	int linkCount() const { return static_cast<int>(links.size()); }
	int jointCount() const { return static_cast<int>(joints.size()); }
	int dofCount() const { return linkCount(); }

	void updateRelativeLinkTransformationCaches() {
		const int n = linkCount();
		for (int i = 0; i < n; ++i) {
			links[i].updateRelativeLinkTransformation(joints[i].q);
		}
	}

	void forwardKinematics() {
		updateRelativeLinkTransformationCaches();

		const int num_links = linkCount();
		for (int i = 0; i < num_links; ++i) {
			const ReducedLink& link = links[i];
			const int parent = link.parent;
			// parent < 0 means this link is attached directly to the fixed world/base.
			const Transform3& T_wp =
				(parent >= 0) ? linkPoseWorld[parent] : basePoseWorld;

			Transform3 T_wc = identityTransform3();
			// T_wp.q is q_wp and rotParentComToChildCom is q_cp, so
			// q_wc = q_wp * q_pc = q_wp * conjugate(q_cp).
			T_wc.q = (T_wp.q * link.rotParentComToChildCom.conjugate()).normalized();
			// The parent COM -> child COM offset is resolved in the child frame,
			// so rotate it with q_wc before adding it in world.
			T_wc.p = T_wp.p + rotate(T_wc.q, link.parentComToChildComInChild);
			linkPoseWorld[i] = T_wc;
		}
	}

	void computeLinkVelocities() {
		updateRelativeLinkTransformationCaches();

		const int num_links = linkCount();

		for (int i = 0; i < num_links; ++i) {
			const ReducedLink& link = links[i];
			const int parent = link.parent;
			const SpatialMat spatialTransParentToChild =
				getSpatialTransformationMat(links[i].rotParentComToChildCom,
											links[i].parentComToChildComInChild);
			// parent < 0 means this link inherits zero twist from the fixed world/base.
			SpatialVec parentTwistInChild = SpatialVec::Zero();
			if (parent >= 0) {
				parentTwistInChild = spatialTransParentToChild * linkTwistLocal[parent];
			}

			linkTwistLocal[i] =
				parentTwistInChild + joints[i].qd * link.jointMotionSubspace;
		}
	}

	Transform3 jointRelativeTransform(int jointId) {
		updateRelativeLinkTransformationCaches();

		const ReducedLink& link = links[jointId];
		Transform3 rel = identityTransform3();
		rel.q = link.rotParentComToChildCom.conjugate().normalized();
		rel.p = link.eVector + rotate(rel.q, link.dVector);
		return rel;
	}

	Vec3 jointRelativeTranslation(int jointId) {
		return jointRelativeTransform(jointId).p;
	}

	Quat jointRelativeRotation(int jointId) {
		return jointRelativeTransform(jointId).q;
	}

	float jointClosureError(int jointId) {
		forwardKinematics();

		const int parent = links[jointId].parent;
		const Transform3& parentPose =
			(parent >= 0) ? linkPoseWorld[parent] : basePoseWorld;
		const Transform3 expectedChildPose =
			compose(parentPose, jointRelativeTransform(jointId));
		const Transform3& actualChildPose = linkPoseWorld[jointId];

		const float positionError =
			(expectedChildPose.p - actualChildPose.p).norm();
		const float rotationAlignment =
			std::abs(expectedChildPose.q.dot(actualChildPose.q));
		const float rotationError = std::abs(1.0f - rotationAlignment);
		return positionError + rotationError;
	}

	// Build the generalized forces applied this step. For now this is just
	// motor PD + simple limit torques.
	Eigen::VectorXf buildAppliedTau() {
		const int n = dofCount();
		Eigen::VectorXf tau(n);
		for (int i = 0; i < n; ++i) {
			auto& j = joints[i];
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

	// Semi-implicit Euler velocity phase in joint space.
	void integrateJointVelocities(const Eigen::VectorXf& qdd, float dt) {
		const int n = dofCount();
		for (int i = 0; i < n; ++i) {
			auto& j = joints[i];
			j.qdd = qdd(i);
			j.qd += j.qdd * dt;
		}
	}

	// Semi-implicit Euler position phase in joint space. FK runs after this to
	// recover world poses and local-frame link twists.
	void integrateJointPositions(float dt) {
		const int n = dofCount();
		for (int i = 0; i < n; ++i) {
			auto& j = joints[i];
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

	// Semi-implicit Euler in joint space.
	void integrateJoints(const Eigen::VectorXf& qdd, float dt) {
		integrateJointVelocities(qdd, dt);
		integrateJointPositions(dt);
	}
};
