#pragma once

#include <algorithm>
#include <vector>

#include "spatial_math.h"
#include "state.h"
#include "types.h"

namespace nanophysx {

// Motion, forward dynamics and impulse response.

// An impulse changes momenta immediately. The lever arm is a world vector from the COM.
inline void applyRigidBodyImpulse(Simulation& sim, const Vec3& impulse, const Vec3& leverArm) {
	sim.data.rigidLinearMomentumWorld += impulse;
	sim.data.rigidAngularMomentumWorld += cross(leverArm, impulse);
	updateRigidBodyVelocities(sim);
}

// Joint and articulation kinematics.

/*
Reduced-coordinate articulation data and kinematics.

Model stores each link and the joint that connects it to its parent. A root link's joint
connects it to the fixed base. Multiple root links form branches from that
shared base. Dynamics algorithms such as ABA use this state below.

Frame symbols in this file are W = world, P = parent, C = child, and L = link.
A physical link frame is its center-of-mass and collision frame. A virtual link
is only a coordinate frame, so "Com" in shared joint field names means that
virtual frame's origin. See types.h for the T_AB and q_AB convention.
*/
inline SpatialVec spatialZeroAccelerationForceAtComFrame(
	float mass, const Vec3& gravity, const SpatialVec& velocity, const Mat3& inertiaBody) {
	// initSerialLinks/initTreeLinks: isolated Zhat_i_A.
	const Vec3 gravityForce = -mass * gravity;
	const Vec3 angularVelocity = spatialMotionAngular(velocity);
	const Vec3 gyroscopicTorque = cross(angularVelocity, inertiaBody * angularVelocity);
	return makeSpatialForce(gravityForce, gyroscopicTorque);
}

inline SpatialVec spatialCoriolisAtComFrame(
	const SpatialVec& parentVelocity, const SpatialVec& jointVelocity, const Vec3& parentComToChildComInChild) {
	// initSerialLinks/initTreeLinks: chat_i. Serial uses parent i - 1; tree uses h.
	const Vec3 parentAngularVelocity = spatialMotionAngular(parentVelocity);
	const Vec3 angularCoriolis = cross(parentAngularVelocity, spatialMotionAngular(jointVelocity));
	const Vec3 linearCoriolis = cross(parentAngularVelocity, cross(parentAngularVelocity, parentComToChildComInChild))
		+ 2.0f * cross(parentAngularVelocity, spatialMotionLinear(jointVelocity))
		+ cross(spatialMotionAngular(jointVelocity), spatialMotionLinear(jointVelocity));
	return makeSpatialMotion(angularCoriolis, linearCoriolis);
}

inline int jointCount(const Model& model) {
	return static_cast<int>(model.joints.size());
}

// Calculate one child pose. The same operation serves current and predicted positions.
inline void jointPose(const Joint& joint,
	float q,
	const Transform3& parentPose,
	Transform3& pose,
	Quat& rotationParentToChild,
	Vec3& parentComToChildComInChild) {
	rotationParentToChild = unitQuaternion(Quat(Eigen::AngleAxisf(-q, joint.axis)) * joint.restRotationParentToChild);
	parentComToChildComInChild = joint.jointToChildCom + rotate(rotationParentToChild, joint.parentComToJoint);
	pose.q = unitQuaternion(parentPose.q * rotationParentToChild.conjugate());
	pose.p = parentPose.p + rotate(pose.q, parentComToChildComInChild);
}

// Propagate each ancestor joint's velocity contribution to the current link.
inline void updateArticulationVelocityJacobians(Simulation& sim) {
	const Model& model = sim.model;
	DerivedData& derived_data = sim.derived_data;
	const int count = jointCount(model);
	derived_data.linkVelocityJacobianLocal.resize(count);
	for (int i = 0; i < count; ++i) {
		Eigen::MatrixXf& jacobian = derived_data.linkVelocityJacobianLocal[i];
		jacobian.setZero(6, count);
		jacobian.col(i) = derived_data.motionSubspace[i];
		const int parent = model.joints[i].parentBody;
		for (int ancestor = parent; ancestor >= 0; ancestor = model.joints[ancestor].parentBody) {
			jacobian.col(ancestor) =
				derived_data.parentToChildMotion[i] * derived_data.linkVelocityJacobianLocal[parent].col(ancestor);
		}
	}
}

inline void updateArticulationPoses(Simulation& sim) {
	const Model& model = sim.model;
	DerivedData& derived_data = sim.derived_data;
	const int count = jointCount(model);
	derived_data.linkPoseWorld.resize(count);
	derived_data.rotationParentToChild.resize(count);
	derived_data.parentComToChildComInChild.resize(count);
	derived_data.parentToChildMotion.resize(count);
	derived_data.childToParentForce.resize(count);
	for (int i = 0; i < count; ++i) {
		const Joint& joint = model.joints[i];
		const Transform3& parent =
			joint.parentBody >= 0 ? derived_data.linkPoseWorld[joint.parentBody] : model.basePoseWorld;
		jointPose(joint,
			sim.data.q(i),
			parent,
			derived_data.linkPoseWorld[i],
			derived_data.rotationParentToChild[i],
			derived_data.parentComToChildComInChild[i]);
		const Mat3 rotation = quatToMat3(derived_data.rotationParentToChild[i]);
		derived_data.parentToChildMotion[i] =
			getSpatialTransformationMat(rotation, derived_data.parentComToChildComInChild[i]);
		derived_data.childToParentForce[i] =
			getInverseSpatialTransformationMat(rotation, derived_data.parentComToChildComInChild[i]);
	}
	updateArticulationVelocityJacobians(sim);
}

inline void linkTwistsFromJointVelocities(
	const Simulation& sim, const Eigen::VectorXf& velocities, std::vector<SpatialVec>& twists) {
	// Input: joint velocities or velocity changes, with current link transforms.
	// Output: angular and linear link velocities or changes in each link's frame.
	// Each output is the transformed parent motion plus this joint's contribution.
	const Model& model = sim.model;
	const DerivedData& derived_data = sim.derived_data;
	twists.resize(jointCount(model));
	for (int i = 0; i < jointCount(model); ++i) {
		const int parent = model.joints[i].parentBody;
		SpatialVec parentVelocityInChild = SpatialVec::Zero();
		if (parent >= 0) {
			parentVelocityInChild = derived_data.parentToChildMotion[i] * twists[parent];
		}
		twists[i] = parentVelocityInChild + velocities(i) * derived_data.motionSubspace[i];
	}
}

inline void updateArticulationVelocities(Simulation& sim) {
	// Input: actual joint velocities qd. Output: cached link velocities linkTwistLocal.
	linkTwistsFromJointVelocities(sim, sim.data.qd, sim.derived_data.linkTwistLocal);
}

inline void updateArticulationKinematics(Simulation& sim) {
	updateArticulationPoses(sim);
	updateArticulationVelocities(sim);
}

inline int activeDofCount(const Simulation& sim) {
	int count = 0;
	for (const Joint& joint : sim.model.joints) {
		count += joint.dofLocked ? 0 : 1;
	}
	return count;
}

// Prepare scalar joint factors once at the starting pose.
inline void prepareABAScratch(Simulation& sim) {
	// Poses were refreshed by the last position edit. Velocity limits may have changed qd.
	updateArticulationVelocities(sim);
	const Model& model = sim.model;
	const DerivedData& derived_data = sim.derived_data;
	Dynamics& scratch = sim.scratch.dynamics;
	const int count = jointCount(model);
	scratch.articulatedInertia = derived_data.linkInertia;
	scratch.projectedInertia.assign(count, SpatialVec::Zero());
	scratch.inverseJointInertia.resize(count);
	scratch.jointProjection.resize(count);
	for (int i = count - 1; i >= 0; --i) {
		const Joint& joint = model.joints[i];
		const SpatialVec& axis = derived_data.motionSubspace[i];
		const SpatialVec projected = scratch.articulatedInertia[i] * axis;
		float jointInertia = spatialDotProduct(spatialTranspose(axis), projected);
		jointInertia += joint.armature;
		if (!joint.dofLocked) {
			scratch.projectedInertia[i] = projected;
		}
		const float solverInertia = joint.dofLocked ? 1.0f : jointInertia;
		scratch.inverseJointInertia[i] = 1.0f / std::max(sim.settings.minJointInertia, solverInertia);
		scratch.jointProjection[i] = SpatialMat::Identity()
			- scratch.projectedInertia[i] * scratch.inverseJointInertia[i] * spatialTranspose(axis);
		if (joint.parentBody >= 0) {
			const SpatialMat reducedInertia = scratch.jointProjection[i] * scratch.articulatedInertia[i];
			scratch.articulatedInertia[joint.parentBody] +=
				derived_data.childToParentForce[i] * reducedInertia * derived_data.parentToChildMotion[i];
		}
	}
}

// Solve joint acceleration from the current forces without forming a whole-hand mass matrix.
inline void forwardDynamicsABA(Simulation& sim) {
	const Model& model = sim.model;
	Data& data = sim.data;
	const DerivedData& derived_data = sim.derived_data;
	Dynamics& scratch = sim.scratch.dynamics;
	const int count = jointCount(model);
	scratch.biasForce.resize(count);
	scratch.coriolis.resize(count);
	scratch.jointForce.setZero(count);
	scratch.linkAcceleration.resize(count);
	scratch.linkForceImpulse.resize(count);
	for (int i = 0; i < count; ++i) {
		const Joint& joint = model.joints[i];
		const Body& body = model.bodies[i];
		if (joint.dofLocked) {
			data.tau(i) = 0.0f;
		}
		SpatialVec parentVelocity = SpatialVec::Zero();
		if (joint.parentBody >= 0) {
			parentVelocity = derived_data.parentToChildMotion[i] * derived_data.linkTwistLocal[joint.parentBody];
		}
		scratch.coriolis[i] = spatialCoriolisAtComFrame(
			parentVelocity, data.qd(i) * derived_data.motionSubspace[i], derived_data.parentComToChildComInChild[i]);
		const Vec3 gravityInLink = rotate(derived_data.linkPoseWorld[i].q.conjugate(), model.gravity);
		scratch.biasForce[i] = spatialZeroAccelerationForceAtComFrame(
			body.mass, gravityInLink, derived_data.linkTwistLocal[i], body.inertiaBody);
		scratch.linkForceImpulse[i] = scratch.biasForce[i];
	}
	for (int i = count - 1; i >= 0; --i) {
		const Joint& joint = model.joints[i];
		const SpatialVec force = scratch.biasForce[i] + scratch.articulatedInertia[i] * scratch.coriolis[i];
		if (!joint.dofLocked) {
			scratch.jointForce(i) =
				data.tau(i) - spatialDotProduct(spatialTranspose(derived_data.motionSubspace[i]), force);
		}
		if (joint.parentBody >= 0) {
			const float coefficient = scratch.inverseJointInertia[i] * scratch.jointForce(i);
			const SpatialVec propagatedForce = force + scratch.projectedInertia[i] * coefficient;
			scratch.biasForce[joint.parentBody] += derived_data.childToParentForce[i] * propagatedForce;
		}
	}
	for (int i = 0; i < count; ++i) {
		const Joint& joint = model.joints[i];
		SpatialVec parentAcceleration = SpatialVec::Zero();
		if (joint.parentBody >= 0) {
			parentAcceleration = derived_data.parentToChildMotion[i] * scratch.linkAcceleration[joint.parentBody];
		}
		float rhs = scratch.jointForce(i);
		if (!joint.dofLocked) {
			// Spatial transpose swaps force and torque blocks to pair with angular and linear motion.
			rhs -= spatialDotProduct(spatialTranspose(scratch.projectedInertia[i]), parentAcceleration);
		}
		const float acceleration = scratch.inverseJointInertia[i] * rhs;
		setJointAcceleration(sim, i, acceleration);
		const SpatialVec jointAcceleration = derived_data.motionSubspace[i] * acceleration;
		scratch.linkAcceleration[i] = parentAcceleration + scratch.coriolis[i] + jointAcceleration;
		scratch.linkForceImpulse[i] =
			(derived_data.linkInertia[i] * scratch.linkAcceleration[i] + scratch.linkForceImpulse[i])
			* sim.settings.physicsDt;
	}
}

// Newton-Euler balance, including solver velocity changes and external contact impulses.
inline void updateLinkIncomingJointForces(Simulation& sim) {
	Dynamics& scratch = sim.scratch.dynamics;
	const DerivedData& derived = sim.derived_data;
	linkTwistsFromJointVelocities(
		sim, sim.data.qd - sim.scratch.solver.velocityBeforeConstraints, scratch.impulseLinkTwists);
	for (int i = 0; i < jointCount(sim.model); ++i)
		scratch.linkForceImpulse[i] += derived.linkInertia[i] * scratch.impulseLinkTwists[i];
	for (int i = jointCount(sim.model) - 1; i >= 0; --i) {
		const int parent = sim.model.joints[i].parentBody;
		if (parent >= 0)
			scratch.linkForceImpulse[parent] += derived.childToParentForce[i] * scratch.linkForceImpulse[i];
		const SpatialVec force = scratch.linkForceImpulse[i] / sim.settings.physicsDt;
		sim.data.linkIncomingJointForceWorld[i] = makeSpatialForce(
			rotate(derived.linkPoseWorld[i].q, force.head<3>()), rotate(derived.linkPoseWorld[i].q, force.tail<3>()));
	}
}

// Gravity compensation for controllers. Poses and transforms must be current.
inline Eigen::VectorXf computeGravityCompensationForces(const Simulation& sim, const Vec3& gravity) {
	const Model& model = sim.model;
	const DerivedData& derived_data = sim.derived_data;
	Eigen::VectorXf forces = Eigen::VectorXf::Zero(jointCount(model));
	std::vector<SpatialVec> linkForces(jointCount(model));
	for (int i = 0; i < jointCount(model); ++i) {
		const Body& body = model.bodies[i];
		const Vec3 gravityInLink = rotate(derived_data.linkPoseWorld[i].q.conjugate(), gravity);
		linkForces[i] =
			spatialZeroAccelerationForceAtComFrame(body.mass, gravityInLink, SpatialVec::Zero(), body.inertiaBody);
	}
	for (int i = jointCount(model) - 1; i >= 0; --i) {
		const Joint& joint = model.joints[i];
		if (!joint.dofLocked) {
			forces(i) = spatialDotProduct(spatialTranspose(derived_data.motionSubspace[i]), linkForces[i]);
		}
		if (joint.parentBody >= 0) {
			linkForces[joint.parentBody] += derived_data.childToParentForce[i] * linkForces[i];
		}
	}
	return forces;
}

// Reuse the link and joint response arrays for each impulse.
inline void articulationImpulseResponseLocal(Simulation& sim, int linkId, const SpatialVec& impulseInLink) {
	const Model& model = sim.model;
	const DerivedData& derived_data = sim.derived_data;
	Dynamics& scratch = sim.scratch.dynamics;
	const int count = jointCount(model);
	scratch.impulseArticulated.assign(count, SpatialVec::Zero());
	scratch.impulseArticulated[linkId] = -impulseInLink;
	// Serial chains step through adjacent links; trees follow the parent map.
	for (int i = linkId; i >= 0;) {
		const int parent = derived_data.serialChain ? i - 1 : model.joints[i].parentBody;
		if (parent < 0) {
			break;
		}
		const float jointImpulse =
			spatialDotProduct(spatialTranspose(derived_data.motionSubspace[i]), scratch.impulseArticulated[i]);
		const SpatialVec projectedImpulse = scratch.impulseArticulated[i]
			- scratch.projectedInertia[i] * (scratch.inverseJointInertia[i] * jointImpulse);
		scratch.impulseArticulated[parent] = derived_data.childToParentForce[i] * projectedImpulse;
		i = parent;
	}
	scratch.impulseLinkDeltaVelocities.assign(count, SpatialVec::Zero());
	scratch.impulseJointDeltaVelocity.setZero(count);
	// Serial recovery stops at the queried link; downstream J rows stay zero. Trees recover all joints.
	const int recoveryCount = derived_data.serialChain ? linkId + 1 : count;
	for (int i = 0; i < recoveryCount; ++i) {
		const Joint& joint = model.joints[i];
		const int parent = derived_data.serialChain ? i - 1 : joint.parentBody;
		SpatialVec parentDeltaVelocity = SpatialVec::Zero();
		if (parent >= 0) {
			parentDeltaVelocity = derived_data.parentToChildMotion[i] * scratch.impulseLinkDeltaVelocities[parent];
		}
		float numerator = 0.0f;
		if (!joint.dofLocked) {
			numerator =
				-spatialDotProduct(spatialTranspose(derived_data.motionSubspace[i]), scratch.impulseArticulated[i])
				- spatialDotProduct(spatialTranspose(scratch.projectedInertia[i]), parentDeltaVelocity);
		}
		const float deltaVelocity = scratch.inverseJointInertia[i] * numerator;
		scratch.impulseJointDeltaVelocity(i) = deltaVelocity;
		const SpatialVec jointDeltaVelocity = derived_data.motionSubspace[i] * deltaVelocity;
		scratch.impulseLinkDeltaVelocities[i] = parentDeltaVelocity + jointDeltaVelocity;
	}
}

inline SpatialVec cachedImpulseResponseLocal(const Simulation& sim, int linkId, const SpatialVec& impulseInLink) {
	const std::vector<SpatialMat>& responses = sim.scratch.dynamics.impulseResponseBasis;
	// Multiply Bk by the local spatial impulse, preserving column accumulation order.
	SpatialVec response = SpatialVec::Zero();
	for (int axis = 0; axis < 6; ++axis) {
		response += responses[linkId].col(axis) * impulseInLink(axis);
	}
	return response;
}

inline void updateArticulationLinkCfm(Simulation& sim) {
	Dynamics& scratch = sim.scratch.dynamics;
	scratch.linkCfm.resize(jointCount(sim.model));
	for (int i = 0; i < jointCount(sim.model); ++i) {
		const Transform3& pose = sim.derived_data.linkPoseWorld[i];
		const Quat worldToLink = pose.q.conjugate();
		float maximumLinearResponse = 0.0f;
		for (int axis = 0; axis < 3; ++axis) {
			Vec3 impulseWorld = Vec3::Zero();
			impulseWorld(axis) = 1.0f;
			const SpatialVec impulseInLink = makeSpatialForce(rotate(worldToLink, impulseWorld), Vec3::Zero());
			SpatialVec deltaVelocity;
			if (sim.settings.contactResponseMode == ContactResponseMode::KMatrix) {
				articulationImpulseResponseLocal(sim, i, impulseInLink);
				deltaVelocity = scratch.impulseLinkDeltaVelocities[i];
			} else {
				// Use Bk to get the link velocity response for CFM.
				deltaVelocity = cachedImpulseResponseLocal(sim, i, impulseInLink);
			}
			const Vec3 response = rotate(pose.q, spatialMotionLinear(deltaVelocity));
			maximumLinearResponse = std::max(maximumLinearResponse, response(axis));
		}
		scratch.linkCfm[i] = sim.settings.cfmScale * maximumLinearResponse;
	}
}

// Apply point J (Nx3) or link Jk (Nx6) to obtain joint velocity changes.
inline void applyImpulseToJointVelocities(Simulation& sim, const Eigen::MatrixXf& response, const SpatialVec& impulse) {
	for (int i = 0; i < jointCount(sim.model); ++i) {
		float deltaVelocity = 0.0f;
		for (int axis = 0; axis < response.cols(); ++axis) {
			deltaVelocity += response(i, axis) * impulse(axis);
		}
		setJointVelocity(sim, i, sim.data.qd(i) + deltaVelocity);
	}
}

inline void computeImpulseResponseBasis(Simulation& sim) {
	Dynamics& scratch = sim.scratch.dynamics;
	scratch.impulseResponseBasis.resize(jointCount(sim.model));
	scratch.impulseJointResponseBasis.resize(jointCount(sim.model));
	for (int i = 0; i < jointCount(sim.model); ++i) {
		scratch.impulseJointResponseBasis[i].resize(jointCount(sim.model), 6);
		for (int axis = 0; axis < 6; ++axis) {
			SpatialVec impulse = SpatialVec::Zero();
			impulse(axis) = 1.0f;
			// One recovery supplies matching columns of Bk (6x6) and Jk (Nx6).
			articulationImpulseResponseLocal(sim, i, impulse);
			scratch.impulseResponseBasis[i].col(axis) = scratch.impulseLinkDeltaVelocities[i];
			scratch.impulseJointResponseBasis[i].col(axis) = scratch.impulseJointDeltaVelocity;
		}
	}
}

inline float computeCachedNormalResponse(
	const Simulation& sim, int linkId, const Vec3& pointWorld, const Vec3& normalWorld) {
	const Vec3 normal = normalizedOrZero(normalWorld, sim.settings.minNormalizedVectorSquaredNorm);
	if (normal.squaredNorm() == 0.0f) {
		return 0.0f;
	}
	const Transform3& pose = sim.derived_data.linkPoseWorld[linkId];
	const Mat3 worldToLinkRotation = quatToMat3(pose.q.conjugate());
	const Vec3 worldOriginToLinkOriginInLink = worldToLinkRotation * (pose.p - pointWorld);
	const SpatialMat worldToLink = getSpatialTransformationMat(worldToLinkRotation, worldOriginToLinkOriginInLink);
	const SpatialVec impulseInLink = worldToLink * makeSpatialForce(normal, Vec3::Zero());
	// Query Bk for a normal or tangent response without forming K.
	const SpatialVec deltaVelocity = cachedImpulseResponseLocal(sim, linkId, impulseInLink);
	return (spatialTranspose(impulseInLink) * deltaVelocity)(0, 0);
}

// Body indices refer to Model; -1 is the fixed ground.
inline const Transform3& bodyPose(const Simulation& sim, int body) {
	return body == jointCount(sim.model) ? sim.data.rigidPoseWorld : sim.derived_data.linkPoseWorld[body];
}

// Point velocities, responses and impulses.

// Compute point-level effective inverse mass matrices.
inline Mat3 computeRigidBodyEffectiveMass(const Simulation& sim, const Vec3& pointWorld) {
	Mat3 K;

	// K (3x3) maps world point impulses to point velocity changes.
	const Vec3 r = pointWorld - sim.data.rigidPoseWorld.p;

	// Build each K column from one world-axis unit impulse.
	for (int col = 0; col < 3; ++col) {
		Vec3 impulseWorld = Vec3::Zero();
		impulseWorld(col) = 1.0f;

		const Vec3 deltaLinearWorld = sim.derived_data.rigidInverseMass * impulseWorld;
		const Vec3 deltaAngularWorld = sim.derived_data.rigidInverseInertiaWorld * cross(r, impulseWorld);
		const Vec3 deltaPointWorld = deltaLinearWorld + cross(deltaAngularWorld, r);

		K.col(col) = deltaPointWorld;
	}

	return K;
}

inline float effectiveInvMassAlong(const Mat3& effectiveInvMassMatrix, const Vec3& direction) {
	// Project K along a normal or tangent to get the scalar response.
	return dot(direction, effectiveInvMassMatrix * direction);
}

inline Mat3 computeArticulationLinkEffectiveMass(
	Simulation& sim, int linkId, const Vec3& pointWorld, Eigen::MatrixXf& jointResponse) {
	const Transform3& linkPose = sim.derived_data.linkPoseWorld[linkId];
	const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
	const Vec3 worldOriginToLinkOriginInLink = worldToLinkR * (linkPose.p - pointWorld);

	// Build K (3x3) and point J (Nx3) together from three world point impulses.
	const SpatialMat pointToLink = getSpatialTransformationMat(worldToLinkR, worldOriginToLinkOriginInLink);
	const SpatialMat linkToPoint = getInverseSpatialTransformationMat(worldToLinkR, worldOriginToLinkOriginInLink);
	Mat3 responseMatrix;
	jointResponse.resize(jointCount(sim.model), 3);
	for (int column = 0; column < 3; ++column) {
		Vec3 pointImpulse = Vec3::Zero();
		pointImpulse(column) = 1.0f;
		const SpatialVec impulseInLink = pointToLink * makeSpatialForce(pointImpulse, Vec3::Zero());
		articulationImpulseResponseLocal(sim, linkId, impulseInLink);
		const SpatialVec& deltaVelocity = sim.scratch.dynamics.impulseLinkDeltaVelocities[linkId];
		responseMatrix.col(column) = spatialMotionLinear(linkToPoint * deltaVelocity);
		jointResponse.col(column) = sim.scratch.dynamics.impulseJointDeltaVelocity;
	}
	return responseMatrix;
}

inline Mat3 computeBodyEffectiveMass(
	Simulation& sim, int body, const Vec3& pointWorld, Eigen::MatrixXf& jointResponse) {
	// Return the body's K and also store point J for an articulation link.
	if (body < 0)
		return Mat3::Zero();
	if (body == jointCount(sim.model))
		return computeRigidBodyEffectiveMass(sim, pointWorld);
	return computeArticulationLinkEffectiveMass(sim, body, pointWorld, jointResponse);
}

// Query a direction using Bk for articulation links or inverse mass and inertia for the free body.
inline float bodyImpulseResponseAlong(const Simulation& sim, int body, const Vec3& pointWorld, const Vec3& direction) {
	if (body < 0)
		return 0.0f;
	if (body == jointCount(sim.model)) {
		const Vec3 r = pointWorld - sim.data.rigidPoseWorld.p;
		const Vec3 deltaLinearWorld = sim.derived_data.rigidInverseMass * direction;
		const Vec3 deltaAngularWorld = sim.derived_data.rigidInverseInertiaWorld * cross(r, direction);
		return dot(direction, deltaLinearWorld + cross(deltaAngularWorld, r));
	}
	return computeCachedNormalResponse(sim, body, pointWorld, direction);
}

// Measure world-space velocity at the contact point for each body type.
inline Vec3 rigidBodyPointVelocityWorld(const Simulation& sim, const Vec3& pointWorld) {
	const Vec3 r = pointWorld - sim.data.rigidPoseWorld.p;
	return sim.derived_data.rigidLinearVelocityWorld + cross(sim.derived_data.rigidAngularVelocityWorld, r);
}

// Reuse the pose-dependent Jacobian with the latest joint velocities.
inline SpatialVec articulationLinkVelocityLocal(const Simulation& sim, int linkId) {
	const Eigen::MatrixXf& jacobian = sim.derived_data.linkVelocityJacobianLocal[linkId];
	SpatialVec velocity = SpatialVec::Zero();
	for (int ancestor = linkId; ancestor >= 0; ancestor = sim.model.joints[ancestor].parentBody) {
		velocity += jacobian.col(ancestor) * sim.data.qd(ancestor);
	}
	return velocity;
}

inline Vec3 articulationLinkPointVelocityWorld(const Simulation& sim, int linkId, const Vec3& pointWorld) {
	const Transform3& linkPose = sim.derived_data.linkPoseWorld[linkId];
	const SpatialVec twistLocal = articulationLinkVelocityLocal(sim, linkId);

	const Vec3 angularWorld = rotate(linkPose.q, spatialMotionAngular(twistLocal));
	const Vec3 linearWorld = rotate(linkPose.q, spatialMotionLinear(twistLocal));
	const Vec3 r = pointWorld - linkPose.p;
	return linearWorld + cross(angularWorld, r);
}

inline Vec3 bodyAngularVelocityWorld(const Simulation& sim, int body) {
	if (body < 0)
		return Vec3::Zero();
	if (body == jointCount(sim.model))
		return sim.derived_data.rigidAngularVelocityWorld;
	return rotate(
		sim.derived_data.linkPoseWorld[body].q, spatialMotionAngular(articulationLinkVelocityLocal(sim, body)));
}

inline Vec3 bodyPointVelocityWorld(const Simulation& sim, int body, const Vec3& pointWorld) {
	if (body < 0)
		return Vec3::Zero();
	if (body == jointCount(sim.model))
		return rigidBodyPointVelocityWorld(sim, pointWorld);
	return articulationLinkPointVelocityWorld(sim, body, pointWorld);
}

inline Vec3 relativeContactVelocityWorld(
	const Simulation& sim, int bodyA, int bodyB, const Vec3& pointAWorld, const Vec3& pointBWorld) {
	const Vec3 velocityA = bodyPointVelocityWorld(sim, bodyA, pointAWorld);
	const Vec3 velocityB = bodyPointVelocityWorld(sim, bodyB, pointBWorld);
	return velocityA - velocityB;
}

// Apply contact impulse deltas to the addressed simulation object.
inline void applyBodyImpulse(Simulation& sim,
	int body,
	const Vec3& pointWorld,
	const Vec3& impulseWorld,
	const Eigen::MatrixXf& pointJointResponse) {
	if (body < 0)
		return;
	if (body == jointCount(sim.model)) {
		const Vec3 r = pointWorld - sim.data.rigidPoseWorld.p;
		applyRigidBodyImpulse(sim, impulseWorld, r);
		return;
	}
	const Transform3& pose = sim.derived_data.linkPoseWorld[body];
	const Mat3 worldToLinkR = quatToMat3(pose.q.conjugate());
	const Vec3 worldOriginToLinkOriginInLink = worldToLinkR * (pose.p - pointWorld);
	const SpatialVec impulseInWorld = makeSpatialForce(impulseWorld, Vec3::Zero());
	const SpatialMat spatialTransWorldToLink = getSpatialTransformationMat(worldToLinkR, worldOriginToLinkOriginInLink);
	const SpatialVec impulseInLink = spatialTransWorldToLink * impulseInWorld;
	sim.scratch.dynamics.linkForceImpulse[body] -= impulseInLink;
	if (sim.settings.contactResponseMode == ContactResponseMode::KMatrix) {
		// Point J already includes the lever arm and acts on the world impulse.
		applyImpulseToJointVelocities(sim, pointJointResponse, impulseInWorld);
		return;
	}
	// Link Jk acts on the six-component local spatial impulse.
	applyImpulseToJointVelocities(sim, sim.scratch.dynamics.impulseJointResponseBasis[body], impulseInLink);
}

// Joint velocities and impulse response.

inline float jointAxisRelativeVelocity(const Simulation& sim, int linkId) {
	return sim.derived_data.constraintAxisInChild[linkId].dot(sim.model.joints[linkId].axis * sim.data.qd(linkId));
}

inline float computeJointAxisImpulseResponse(Simulation& sim, int linkId) {
	// Input: joint index and prepared dynamics. Output: relative angular response per unit impulse.
	// Also stores the joint velocity changes per unit impulse for the constraint solver.
	Dynamics& scratch = sim.scratch.dynamics;
	Eigen::VectorXf& jointDeltaVelocityPerImpulse = sim.scratch.constraints.joints[linkId].deltaVelocityPerImpulse;
	const Joint& joint = sim.model.joints[linkId];
	const Vec3& axisInChild = sim.derived_data.constraintAxisInChild[linkId];
	jointDeltaVelocityPerImpulse.setZero(jointCount(sim.model));
	if (axisInChild.squaredNorm() == 0.0f) {
		return 0.0f;
	}
	// Reuse angular columns of Jk in basis mode; K mode queries the joint impulse directly.
	if (sim.settings.contactResponseMode == ContactResponseMode::ImpulseResponseBasis) {
		jointDeltaVelocityPerImpulse = scratch.impulseJointResponseBasis[linkId].rightCols(3) * axisInChild;
	} else {
		const SpatialVec childImpulse = makeSpatialForce(Vec3::Zero(), axisInChild);
		articulationImpulseResponseLocal(sim, linkId, childImpulse);
		jointDeltaVelocityPerImpulse += scratch.impulseJointDeltaVelocity;
	}
	if (joint.parentBody >= 0) {
		const Vec3 axisInParent = rotate(sim.derived_data.rotationParentToChild[linkId].conjugate(), axisInChild);
		if (sim.settings.contactResponseMode == ContactResponseMode::ImpulseResponseBasis) {
			// Add the opposite parent angular impulse through the parent's Jk.
			jointDeltaVelocityPerImpulse +=
				scratch.impulseJointResponseBasis[joint.parentBody].rightCols(3) * (-axisInParent);
		} else {
			const SpatialVec parentImpulse = makeSpatialForce(Vec3::Zero(), -axisInParent);
			articulationImpulseResponseLocal(sim, joint.parentBody, parentImpulse);
			jointDeltaVelocityPerImpulse += scratch.impulseJointDeltaVelocity;
		}
	}
	// Input: joint velocity changes per unit impulse. Output: temporary link velocity changes.
	// Actual joint and link velocities remain unchanged.
	linkTwistsFromJointVelocities(sim, jointDeltaVelocityPerImpulse, scratch.impulseLinkTwists);
	SpatialVec parentDeltaTwistInChild = SpatialVec::Zero();
	if (joint.parentBody >= 0) {
		parentDeltaTwistInChild =
			sim.derived_data.parentToChildMotion[linkId] * scratch.impulseLinkTwists[joint.parentBody];
	}
	float response = axisInChild.dot(
		spatialMotionAngular(scratch.impulseLinkTwists[linkId]) - spatialMotionAngular(parentDeltaTwistInChild));
	if (response < 0.0f) {
		response = -response;
		jointDeltaVelocityPerImpulse = -jointDeltaVelocityPerImpulse;
	}
	return response;
}

// Keep joint velocities current for subsequent constraint rows.
inline void applyJointConstraintImpulse(Simulation& sim, int linkId, float deltaImpulse) {
	if (deltaImpulse == 0.0f) {
		return;
	}
	const Eigen::VectorXf& jointDeltaVelocityPerImpulse =
		sim.scratch.constraints.joints[linkId].deltaVelocityPerImpulse;
	for (int i = 0; i < jointCount(sim.model); ++i) {
		setJointVelocity(sim, i, sim.data.qd(i) + jointDeltaVelocityPerImpulse(i) * deltaImpulse);
	}
}

}  // namespace nanophysx
