#pragma once

#include <Eigen/Dense>
#include <array>
#include <cassert>
#include <cmath>
#include <vector>

#include "rigidbody.h"

/*
Reduced-coordinate articulation data and kinematics.

Each link owns the joint that connects it to its parent. A root link's joint
connects it to the fixed base. Multiple root links form branches from that
shared base. Dynamics algorithms such as ABA operate on this state but live in
their own headers.
*/

constexpr int MaxJointDofs = 3;
using JointVector = Eigen::Matrix<float, MaxJointDofs, 1>;

enum class JointType { Revolute, Spherical };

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

	// Joint-frame geometry, units: m. These are the conventional e and d vectors.
	Vec3 parentComToJoint = Vec3::Zero();  // e: parent COM -> joint, in parent frame.
	Vec3 jointToChildCom = Vec3::Zero();   // d: joint -> child COM, in child frame.
	Quat restRotationParentToChild = Quat::Identity();
	Vec3 axis = Vec3(1.0f, 0.0f, 0.0f);

	// Generalized state units: q rad, qd rad/s, qdd rad/s^2, tau N*m.
	// Revolute joints use q[0]; spherical joints use qQuat.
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
	std::array<float, MaxJointDofs> maxJointVelocity = {
		DEFAULT_MAX_JOINT_VELOCITY, DEFAULT_MAX_JOINT_VELOCITY, DEFAULT_MAX_JOINT_VELOCITY};
	std::array<float, MaxJointDofs> limitLower = {};
	std::array<float, MaxJointDofs> limitUpper = {};
	std::array<bool, MaxJointDofs> limitsEnabled = {false, false, false};
	std::array<bool, MaxJointDofs> motorEnabled = {false, false, false};
	std::array<bool, MaxJointDofs> dofLocked = {false, false, false};

	// Current parent-to-child spatial transform data, refreshed by updateKinematics().
	Quat rotationParentToChild = Quat::Identity();
	Vec3 parentComToChildComInChild = Vec3::Zero();	 // units: m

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
			rotationParentToChild =
				(Quat(Eigen::AngleAxisf(-q[0], axis)) * restRotationParentToChild).normalized();
		} else {
			rotationParentToChild =
				(qQuat.conjugate().normalized() * restRotationParentToChild).normalized();
		}
		parentComToChildComInChild =
			jointToChildCom + rotate(rotationParentToChild, parentComToJoint);
	}

	Transform3 relativeTransform() const {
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
	// Coordinate frame without mass or collision geometry.
	bool isVirtual = false;
	Transform3 poseWorld = identityTransform3();
	SpatialVec twistLocal = SpatialVec::Zero();
	float cfm = 0.0f;  // Scaled constraint response for the current solver step.

	SpatialMat spatialInertia() const {
		return spatialInertiaAtComFrame(properties);
	}
};

struct TreeLink {
	Link link;
	Joint joint;
	std::vector<TreeLink> children;
	int index = -1;
};

struct ArticulationTree {
	std::vector<TreeLink> children;
};

inline int numberLinks(TreeLink& tree, int index) {
	// number_tree_links: idx is index. This code starts at 0 for vector indices.
	tree.index = index++;
	for (TreeLink& child : tree.children) {
		index = numberLinks(child, index);
	}
	return index;
}

inline int numberLinks(ArticulationTree& tree, int index) {
	for (TreeLink& child : tree.children) {
		index = numberLinks(child, index);
	}
	return index;
}

inline bool isSerialTree(const TreeLink& tree) {
	return tree.children.empty() || (tree.children.size() == 1 && isSerialTree(tree.children[0]));
}

inline bool isSerialTree(const ArticulationTree& tree) {
	return tree.children.empty() || (tree.children.size() == 1 && isSerialTree(tree.children[0]));
}

struct Articulation {
	Transform3 basePoseWorld = identityTransform3();
	std::vector<Link> links;
	std::vector<std::array<int, 2>> selfCollisionLinkPairs;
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

	void addNumberedTree(const TreeLink& tree, int parentLink) {
		assert(tree.index == linkCount());
		const int childLink = appendLink(tree.link, tree.joint, parentLink);
		for (const TreeLink& child : tree.children) {
			addNumberedTree(child, childLink);
		}
	}

   public:
	void addTree(ArticulationTree tree) {
		assert(links.empty());
		assert(totalDofs == 0);
		serialChain = isSerialTree(tree);
		const int numberedLinks = numberLinks(tree, 0);
		links.reserve(numberedLinks);
		for (const TreeLink& child : tree.children) {
			addNumberedTree(child, -1);
		}
		assert(linkCount() == numberedLinks);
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
			child.poseWorld.q =
				(parentPose.q * joint.rotationParentToChild.conjugate()).normalized();
			child.poseWorld.p =
				parentPose.p + rotate(child.poseWorld.q, joint.parentComToChildComInChild);

			// parentToChildMotion is _i X_h, built from R and r.
			const SpatialMat parentToChildMotion = getSpatialTransformationMat(
				joint.rotationParentToChild, joint.parentComToChildComInChild);
			SpatialVec parentVelocityInChild = SpatialVec::Zero();
			if (joint.parentLink >= 0) {
				parentVelocityInChild = parentToChildMotion * links[joint.parentLink].twistLocal;
			}
			// child.twistLocal stores omega_i and v_i.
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

	void enforceSphericalLockedAxes(int linkId, Quat& orientation) {
		Joint& joint = links[linkId].joint;
		JointVector components = sphericalRotationVectorComponents(linkId, orientation);
		bool changed = false;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				components(localDof) = 0.0f;
				joint.qd[localDof] = 0.0f;
				changed = true;
			}
		}
		if (changed) {
			orientation = sphericalQuatFromComponents(linkId, components);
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
			const Quat deltaRotation = quatFromRotationVector(angularVelocity * dt);
			Quat nextOrientation = (joint.qQuat * deltaRotation).normalized();
			enforceSphericalLockedAxes(linkId, nextOrientation);
			joint.setOrientation(nextOrientation);
		}
	}
};

struct ActiveDofProperties {
	int globalDof = -1;
	float positionLower = 0.0f;
	float positionUpper = 0.0f;
	float maximumVelocity = 0.0f;
	float driveStiffness = 0.0f;
	float driveDamping = 0.0f;
	float maximumDriveEffort = 0.0f;
	bool positionLimitEnabled = false;
	bool motorEnabled = false;
};

struct ActiveJointState {
	Eigen::VectorXf positions;
	Eigen::VectorXf velocities;
	Eigen::VectorXf accelerations;
	Eigen::VectorXf driveTargetPositions;
	Eigen::VectorXf driveTargetVelocities;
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
	state.accelerations.resize(count);
	state.driveTargetPositions.resize(count);
	state.driveTargetVelocities.resize(count);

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
			state.accelerations(activeDof) = joint.qdd[localDof];
			state.driveTargetPositions(activeDof) = joint.targetQ[localDof];
			state.driveTargetVelocities(activeDof) = joint.targetQd[localDof];
			++activeDof;
		}
	}
	return state;
}

inline std::vector<ActiveDofProperties> activeDofProperties(const Articulation& articulation) {
	std::vector<ActiveDofProperties> properties;
	properties.reserve(activeDofCount(articulation));
	for (const Link& link : articulation.links) {
		const Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			ActiveDofProperties dof;
			dof.globalDof = joint.dofOffset + localDof;
			dof.positionLower = joint.limitLower[localDof];
			dof.positionUpper = joint.limitUpper[localDof];
			dof.maximumVelocity = joint.maxJointVelocity[localDof];
			dof.driveStiffness = joint.kp[localDof];
			dof.driveDamping = joint.kd[localDof];
			dof.maximumDriveEffort = joint.driveMaxForce[localDof];
			dof.positionLimitEnabled = joint.limitsEnabled[localDof];
			dof.motorEnabled = joint.motorEnabled[localDof];
			properties.push_back(dof);
		}
	}
	return properties;
}

// State writes do not refresh link poses. Call updateKinematics after a reset write.
inline void setActiveJointState(Articulation& articulation,
	const Eigen::Ref<const Eigen::VectorXf>& positions,
	const Eigen::Ref<const Eigen::VectorXf>& velocities) {
	assert(positions.size() == activeDofCount(articulation));
	assert(velocities.size() == activeDofCount(articulation));
	assert(positions.allFinite());
	assert(velocities.allFinite());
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
}

inline void setActiveDriveTargets(Articulation& articulation,
	const Eigen::Ref<const Eigen::VectorXf>& positions,
	const Eigen::Ref<const Eigen::VectorXf>& velocities) {
	assert(positions.size() == activeDofCount(articulation));
	assert(velocities.size() == activeDofCount(articulation));
	assert(positions.allFinite());
	assert(velocities.allFinite());
	int activeDof = 0;
	for (Link& link : articulation.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			if (joint.dofLocked[localDof]) {
				continue;
			}
			joint.targetQ[localDof] = positions(activeDof);
			joint.targetQd[localDof] = velocities(activeDof);
			++activeDof;
		}
	}
}
