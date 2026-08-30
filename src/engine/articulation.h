#pragma once

#include <Eigen/Dense>
#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "rigidbody.h"

/*
Reduced-coordinate articulation data and kinematics.

Each link owns the joint that connects it to its parent. A root link's joint
connects it to the fixed base. Multiple root links form branches from that
shared base. Dynamics algorithms such as ABA operate on this state but live in
their own headers.

Frame symbols in this file are W = world, P = parent, C = child, and L = link.
A physical link frame is its center-of-mass and collision frame. A virtual link
is only a coordinate frame, so "Com" in shared joint field names means that
virtual frame's origin. See spatial_math.h for the T_AB and q_AB convention.
*/

constexpr int MaxJointDofs = 3;
using JointVector = Eigen::Matrix<float, MaxJointDofs, 1>;

enum class JointType { Revolute, Spherical };

constexpr float SPHERICAL_POSITION_LIMIT = 3.14159265358979323846f;

inline void validateSphericalPosition(float position) {
	if (!std::isfinite(position) || position < -SPHERICAL_POSITION_LIMIT
		|| position > SPHERICAL_POSITION_LIMIT) {
		throw std::invalid_argument(
			"spherical joint positions, targets, and limits must be within [-pi, pi]");
	}
}

inline SpatialVec spatialZeroAccelerationForceAtComFrame(
	float mass, const Vec3& gravity, const SpatialVec& velocity, const Mat3& inertiaBody) {
	// initSerialLinks/initTreeLinks: isolated Zhat_i_A.
	const Vec3 gravityForce = -mass * gravity;
	const Vec3 angularVelocity = spatialMotionAngular(velocity);
	const Vec3 gyroscopicTorque = cross(angularVelocity, inertiaBody * angularVelocity);
	return makeSpatialForce(gravityForce, gyroscopicTorque);
}

inline SpatialMat spatialInertiaAtComFrame(const BodyProperties& body) {
	// initSerialLinks/initTreeLinks: isolated Ihat_i_A.
	SpatialMat inertia = SpatialMat::Zero();
	inertia.block<3, 3>(0, 3) = body.mass * Mat3::Identity();
	inertia.block<3, 3>(3, 0) = body.inertiaBody;
	return inertia;
}

inline SpatialVec spatialCoriolisAtComFrame(const SpatialVec& parentVelocity,
	const SpatialVec& jointVelocity,
	const Vec3& parentComToChildComInChild) {
	// initSerialLinks/initTreeLinks: chat_i. Serial uses parent i - 1; tree uses h.
	const Vec3 parentAngularVelocity = spatialMotionAngular(parentVelocity);
	const Vec3 angularCoriolis = cross(parentAngularVelocity, spatialMotionAngular(jointVelocity));
	const Vec3 linearCoriolis =
		cross(parentAngularVelocity, cross(parentAngularVelocity, parentComToChildComInChild))
		+ 2.0f * cross(parentAngularVelocity, spatialMotionLinear(jointVelocity))
		+ cross(spatialMotionAngular(jointVelocity), spatialMotionLinear(jointVelocity));
	return makeSpatialMotion(angularCoriolis, linearCoriolis);
}

struct Joint {
	JointType type = JointType::Revolute;
	int dofOffset = 0;
	int parentLink = -1;
	int childLink = -1;

	// Joint geometry. "COM" means frame origin when a participant is virtual.
	Vec3 parentComToJoint = Vec3::Zero();				// e_P: P origin -> joint, in P; units: m.
	Vec3 jointToChildCom = Vec3::Zero();				// d_C: joint -> C origin, in C; units: m.
	Quat restRotationParentToChild = Quat::Identity();	// q_CP at q = 0: P -> C.
	// Revolute axis resolved in C. Positive q and qd follow the right-hand rule about +axis.
	Vec3 axis = Vec3(1.0f, 0.0f, 0.0f);

	// Generalized state units: q rad, qd rad/s, qdd rad/s^2, tau N*m.
	// Revolute joints use q[0]. For a spherical joint, let C0 be C at rest:
	// qQuat is q_C0C, the pose of current C relative to C0. Its rotation-vector
	// components and qd axes are resolved in C.
	Quat qQuat = Quat::Identity();
	std::array<float, MaxJointDofs> q = {0.0f, 0.0f, 0.0f};
	std::array<float, MaxJointDofs> qd = {0.0f, 0.0f, 0.0f};
	std::array<float, MaxJointDofs> qdd = {0.0f, 0.0f, 0.0f};
	std::array<float, MaxJointDofs> tau = {0.0f, 0.0f, 0.0f};
	// Reflected joint inertia, units: kg*m^2 for rotational DOFs.
	std::array<float, MaxJointDofs> armature = {};

	// Drive/limit units: targetQ and limits rad, targetQd rad/s,
	// kp N*m/rad, kd N*m*s/rad, driveMaxForce N*m, and maxJointVelocity rad/s.
	// Spherical targetQ is a local rotation vector.
	std::array<float, MaxJointDofs> targetQ = {0.0f, 0.0f, 0.0f};
	std::array<float, MaxJointDofs> targetQd = {0.0f, 0.0f, 0.0f};
	std::array<float, MaxJointDofs> kp = {};
	std::array<float, MaxJointDofs> kd = {};
	std::array<float, MaxJointDofs> driveMaxForce = {};
	// Joint friction units: static/dynamic effort N*m, viscous N*m*s/rad.
	std::array<float, MaxJointDofs> staticFrictionEffort = {};
	std::array<float, MaxJointDofs> dynamicFrictionEffort = {};
	std::array<float, MaxJointDofs> viscousFrictionCoefficient = {};
	// Negative and NaN values are invalid. Positive infinity disables the limit.
	std::array<float, MaxJointDofs> maxJointVelocity = {100.0f, 100.0f, 100.0f};
	std::array<float, MaxJointDofs> limitLower = {};
	std::array<float, MaxJointDofs> limitUpper = {};
	std::array<bool, MaxJointDofs> limitsEnabled = {false, false, false};
	std::array<bool, MaxJointDofs> motorEnabled = {false, false, false};
	std::array<bool, MaxJointDofs> dofLocked = {false, false, false};

	// Current parent-to-child coordinate transform q_CP, refreshed by updateKinematics():
	// v_C = rotationParentToChild * v_P. It changes a vector's resolved frame from
	// P to C; its conjugate q_PC is the child pose orientation relative to P.
	Quat rotationParentToChild = Quat::Identity();
	// r_PC^C: P origin -> C origin, resolved in C; units: m.
	Vec3 parentComToChildComInChild = Vec3::Zero();

	int dofCount() const {
		return type == JointType::Revolute ? 1 : 3;
	}

	SpatialVec motionSubspace(int localDof) const {
		assert(localDof >= 0 && localDof < dofCount());
		Vec3 angularAxis = axis;
		if (type == JointType::Spherical) {
			angularAxis = Vec3::Zero();
			angularAxis(localDof) = 1.0f;
		}
		const Vec3 linearAxis = cross(angularAxis, jointToChildCom);
		return makeSpatialMotion(angularAxis, linearAxis);
	}

	void setOrientation(const Quat& orientation) {
		qQuat = orientation.normalized();
	}

	void setVelocity(int localDof, float value) {
		qd[localDof] = dofLocked[localDof] ? 0.0f : value;
	}

	void setAcceleration(int localDof, float value) {
		qdd[localDof] = dofLocked[localDof] ? 0.0f : value;
	}

	void setAppliedForce(int localDof, float value) {
		tau[localDof] = dofLocked[localDof] ? 0.0f : value;
	}

	void setLimitLower(int localDof, float value) {
		assert(localDof >= 0 && localDof < dofCount());
		if (type == JointType::Spherical) {
			validateSphericalPosition(value);
		}
		limitLower[localDof] = value;
	}

	void setLimitUpper(int localDof, float value) {
		assert(localDof >= 0 && localDof < dofCount());
		if (type == JointType::Spherical) {
			validateSphericalPosition(value);
		}
		limitUpper[localDof] = value;
	}

	void validatePositionLimits() const {
		if (type != JointType::Spherical) {
			return;
		}
		for (int localDof = 0; localDof < dofCount(); ++localDof) {
			validateSphericalPosition(limitLower[localDof]);
			validateSphericalPosition(limitUpper[localDof]);
		}
	}

	void setDofLocked(int localDof, bool locked) {
		dofLocked[localDof] = locked;
		if (locked) {
			qd[localDof] = 0.0f;
			qdd[localDof] = 0.0f;
			tau[localDof] = 0.0f;
		}
	}

	void updateRelativeTransform() {
		if (type == JointType::Revolute) {
			// q_CP(q) = Rot_C(-q, axis) * q_CP(0). Its conjugate gives the
			// right-handed positive child pose rotation q_PC used below.
			rotationParentToChild =
				(Quat(Eigen::AngleAxisf(-q[0], axis)) * restRotationParentToChild).normalized();
		} else {
			// q_CP = q_CC0 * q_C0P = conjugate(q_C0C) * q_C0P.
			rotationParentToChild =
				(qQuat.conjugate().normalized() * restRotationParentToChild).normalized();
		}
		parentComToChildComInChild =
			jointToChildCom + rotate(rotationParentToChild, parentComToJoint);
	}

	Transform3 relativeTransform() const {
		// Return T_PC, the child pose relative to the parent.
		Transform3 transform = identityTransform3();
		transform.q = rotationParentToChild.conjugate().normalized();
		transform.p = parentComToJoint + rotate(transform.q, jointToChildCom);
		return transform;
	}
};

inline Joint makeRevoluteJoint(const Vec3& axis,
	const Vec3& parentComToJoint,
	const Vec3& jointToChildCom,
	const Quat& restRotationParentToChild = Quat::Identity()) {
	Joint joint;
	joint.type = JointType::Revolute;
	joint.axis = normalizedOrZero(axis);
	assert(joint.axis.squaredNorm() > 0.0f);
	joint.parentComToJoint = parentComToJoint;
	joint.jointToChildCom = jointToChildCom;
	joint.restRotationParentToChild = restRotationParentToChild.normalized();
	return joint;
}

inline Joint makeSphericalJoint(const Vec3& parentComToJoint,
	const Vec3& jointToChildCom,
	const Quat& restRotationParentToChild = Quat::Identity(),
	const Quat& orientation = Quat::Identity()) {
	Joint joint;
	joint.type = JointType::Spherical;
	joint.parentComToJoint = parentComToJoint;
	joint.jointToChildCom = jointToChildCom;
	joint.restRotationParentToChild = restRotationParentToChild.normalized();
	joint.qQuat = orientation.normalized();
	return joint;
}

struct Link {
	BodyProperties properties;
	Joint joint;
	// A virtual link is a coordinate frame without mass or collision geometry.
	bool isVirtual = false;
	Transform3 poseWorld = identityTransform3();  // T_WL: link pose in world.
	// [omega_L; v_L] at the link origin, with both components resolved in L.
	SpatialVec twistLocal = SpatialVec::Zero();
	float cfm = 0.0f;  // Scaled constraint response for the current solver step.

	SpatialMat spatialInertia() const {
		return spatialInertiaAtComFrame(properties);
	}
};

struct Articulation {
	// T_WBase. The fixed base is the parent frame of every root link.
	Transform3 basePoseWorld = identityTransform3();
	std::vector<Link> links;
	std::vector<std::array<int, 2>> selfCollisionLinkPairs;
	// Scales the constraint regularization computed for every physical link.
	float cfmScale = 0.025f;
	int totalDofs = 0;
	bool serialChain = true;

   private:
	int appendLink(Link link, Joint joint, int parentLink) {
		const int childLink = linkCount();
		assert(parentLink >= -1 && parentLink < childLink);
		assert(link.isVirtual ? link.properties.mass == 0.0f : link.properties.mass > 0.0f);
		joint.parentLink = parentLink;
		joint.childLink = childLink;
		joint.dofOffset = totalDofs;
		totalDofs += joint.dofCount();
		link.joint = joint;
		links.push_back(link);
		return childLink;
	}

   public:
	int addLink(Link link, Joint joint, int parentLink) {
		const int childLink = linkCount();
		joint.validatePositionLimits();
		if (childLink > 0 && parentLink != childLink - 1) {
			serialChain = false;
		}
		const int addedLink = appendLink(link, joint, parentLink);
		// Link poses are queryable immediately after construction, matching the
		// eager refresh performed by the public base-pose and joint-state setters.
		updateKinematics();
		return addedLink;
	}

	int linkCount() const {
		return static_cast<int>(links.size());
	}

	int jointCount() const {
		return linkCount();
	}

	int dofCount() const {
		return totalDofs;
	}

	bool isSerialChain() const {
		return serialChain;
	}

	SpatialVec jointVelocityLocal(int linkId) const {
		const Joint& joint = links[linkId].joint;
		SpatialVec velocity = SpatialVec::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			velocity += joint.qd[localDof] * joint.motionSubspace(localDof);
		}
		return velocity;
	}

	void updateKinematics() {
		// compSerialLinkVelocities and compTreeLinkVelocities share this pass.
		// Serial uses h = i - 1; tree uses h = joint.parentLink.
		for (int jointId = 0; jointId < jointCount(); ++jointId) {
			Joint& joint = links[jointId].joint;
			assert(joint.childLink == jointId);
			Link& child = links[joint.childLink];
			joint.updateRelativeTransform();

			const Transform3& parentPose =
				joint.parentLink >= 0 ? links[joint.parentLink].poseWorld : basePoseWorld;
			// q_WC = q_WP * q_PC, where q_PC = conjugate(q_CP).
			child.poseWorld.q =
				(parentPose.q * joint.rotationParentToChild.conjugate()).normalized();
			child.poseWorld.p =
				parentPose.p + rotate(child.poseWorld.q, joint.parentComToChildComInChild);

			// parentToChildMotion is X_CP: parent twist in P -> child twist in C,
			// shifted from P's origin to C's origin.
			const SpatialMat parentToChildMotion = getSpatialTransformationMat(
				joint.rotationParentToChild, joint.parentComToChildComInChild);
			SpatialVec parentVelocityInChild = SpatialVec::Zero();
			if (joint.parentLink >= 0) {
				parentVelocityInChild = parentToChildMotion * links[joint.parentLink].twistLocal;
			}
			// child.twistLocal stores [omega_C; v_C] at C's origin, in C.
			child.twistLocal = parentVelocityInChild + jointVelocityLocal(joint.childLink);
		}
	}

	JointVector sphericalRotationVectorComponents(int linkId, const Quat& orientation) const {
		const Joint& joint = links[linkId].joint;
		JointVector components = JointVector::Zero();
		const Vec3 rotationVector = rotationVectorFromQuat(orientation);
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			components(localDof) =
				spatialMotionAngular(joint.motionSubspace(localDof)).dot(rotationVector);
		}
		return components;
	}

	Quat sphericalQuatFromComponents(int linkId, const JointVector& components) const {
		const Joint& joint = links[linkId].joint;
		Vec3 rotationVector = Vec3::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			rotationVector +=
				spatialMotionAngular(joint.motionSubspace(localDof)) * components(localDof);
		}
		return quatFromRotationVector(rotationVector);
	}

	void integrateJointVelocities(const Eigen::VectorXf& accelerations, float dt) {
		for (Link& link : links) {
			Joint& joint = link.joint;
			for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
				const float acceleration = accelerations(joint.dofOffset + localDof);
				joint.setAcceleration(localDof, acceleration);
				joint.setVelocity(localDof, joint.qd[localDof] + joint.qdd[localDof] * dt);
			}
		}
	}

	void integrateJointPositions(
		float dt, const Eigen::VectorXf& postPositionPhaseJointVelocities) {
		for (int linkId = 0; linkId < linkCount(); ++linkId) {
			Joint& joint = links[linkId].joint;
			if (joint.type == JointType::Revolute) {
				if (!joint.dofLocked[0]) {
					joint.q[0] += postPositionPhaseJointVelocities(joint.dofOffset) * dt;
				}
				continue;
			}

			const Vec3 angularVelocity(
				joint.dofLocked[0] ? 0.0f : postPositionPhaseJointVelocities(joint.dofOffset),
				joint.dofLocked[1] ? 0.0f : postPositionPhaseJointVelocities(joint.dofOffset + 1),
				joint.dofLocked[2] ? 0.0f : postPositionPhaseJointVelocities(joint.dofOffset + 2));
			// angularVelocity is in C, so right multiplication applies a body-local increment.
			const Quat deltaRotation = quatFromRotationVector(angularVelocity * dt);
			joint.setOrientation((joint.qQuat * deltaRotation).normalized());
		}
	}
};

struct ActiveJointState {
	Eigen::VectorXf positions;
	Eigen::VectorXf velocities;
};

struct ActiveJointPositionLimits {
	Eigen::VectorXf lower;
	Eigen::VectorXf upper;
};

inline int activeDofCount(const Articulation& articulation) {
	int count = 0;
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			count += joint.dofLocked[localDof] ? 0 : 1;
		}
	}
	return count;
}

inline ActiveJointState activeJointState(const Articulation& articulation) {
	const int count = activeDofCount(articulation);
	ActiveJointState state;
	state.positions.resize(count);
	state.velocities.resize(count);

	int activeDof = 0;
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		const JointVector components = joint.type == JointType::Spherical
			? articulation.sphericalRotationVectorComponents(joint.childLink, joint.qQuat)
			: JointVector::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			state.positions(activeDof) =
				joint.type == JointType::Spherical ? components(localDof) : joint.q[localDof];
			state.velocities(activeDof) = joint.qd[localDof];
			++activeDof;
		}
	}
	return state;
}

inline ActiveJointPositionLimits activeJointPositionLimits(const Articulation& articulation) {
	const int count = activeDofCount(articulation);
	ActiveJointPositionLimits limits;
	limits.lower.resize(count);
	limits.upper.resize(count);
	int activeDof = 0;
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		joint.validatePositionLimits();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			limits.lower(activeDof) = joint.limitLower[localDof];
			limits.upper(activeDof) = joint.limitUpper[localDof];
			++activeDof;
		}
	}
	return limits;
}

inline void validateActiveSphericalPositions(
	const Articulation& articulation, const Eigen::Ref<const Eigen::VectorXf>& positions) {
	int activeDof = 0;
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			if (joint.type == JointType::Spherical) {
				validateSphericalPosition(positions(activeDof));
			}
			++activeDof;
		}
	}
}

inline void setActiveJointState(Articulation& articulation,
	const Eigen::Ref<const Eigen::VectorXf>& positions,
	const Eigen::Ref<const Eigen::VectorXf>& velocities) {
	assert(positions.size() == activeDofCount(articulation));
	assert(velocities.size() == activeDofCount(articulation));
	assert(positions.allFinite());
	assert(velocities.allFinite());
	validateActiveSphericalPositions(articulation, positions);
	int activeDof = 0;
	for (int linkId = 0; linkId < articulation.linkCount(); ++linkId) {
		Joint& joint = articulation.links[linkId].joint;
		JointVector components = joint.type == JointType::Spherical
			? articulation.sphericalRotationVectorComponents(linkId, joint.qQuat)
			: JointVector::Zero();
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			if (joint.type == JointType::Spherical) {
				components(localDof) = positions(activeDof);
			} else {
				joint.q[localDof] = positions(activeDof);
			}
			joint.setVelocity(localDof, velocities(activeDof));
			++activeDof;
		}
		if (joint.type == JointType::Spherical) {
			joint.setOrientation(articulation.sphericalQuatFromComponents(linkId, components));
		}
	}
	articulation.updateKinematics();
}

inline void setJointPositionTargets(
	Articulation& articulation, const Eigen::Ref<const Eigen::VectorXf>& positions) {
	assert(positions.size() == activeDofCount(articulation));
	assert(positions.allFinite());
	validateActiveSphericalPositions(articulation, positions);
	int activeDof = 0;
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			joint.targetQ[localDof] = positions(activeDof);
			++activeDof;
		}
	}
}

inline Transform3 linkPose(const Articulation& articulation, int linkId) {
	assert(linkId >= 0 && linkId < articulation.linkCount());
	return articulation.links[linkId].poseWorld;
}

inline Vec3 linkPointWorld(const Articulation& articulation, int linkId, const Vec3& pointLocal) {
	assert(pointLocal.allFinite());
	const Transform3 pose = linkPose(articulation, linkId);
	return pose.p + rotate(pose.q, pointLocal);
}
