#pragma once

#include <algorithm>
#include <array>

#include "articulation.h"

// Geometry and mass. Units: dimensions m, mass kg.
static constexpr float INDEX_PROXIMAL_LENGTH = 0.045f;
static constexpr float INDEX_MIDDLE_LENGTH = 0.025f;
static constexpr float INDEX_DISTAL_LENGTH = 0.025f;
static constexpr float THUMB_METACARPAL_LENGTH = 0.045f;
static constexpr float THUMB_PROXIMAL_LENGTH = 0.04f;
static constexpr float THUMB_DISTAL_LENGTH = 0.03f;
static constexpr float HAND_INDEX_BASE_X = -0.02f;
static constexpr float HAND_THUMB_BASE_X = 0.02f;
static constexpr float HAND_INDEX_LENGTH =
	INDEX_PROXIMAL_LENGTH + INDEX_MIDDLE_LENGTH + INDEX_DISTAL_LENGTH;
static constexpr float HAND_THUMB_LENGTH =
	THUMB_METACARPAL_LENGTH + THUMB_PROXIMAL_LENGTH + THUMB_DISTAL_LENGTH;
// Align the neutral index and thumb tips.
static constexpr float HAND_INDEX_BASE_Z_OFFSET = HAND_INDEX_LENGTH - HAND_THUMB_LENGTH;
static constexpr float HAND_THUMB_BASE_Z_OFFSET = 0.0f;
static constexpr float HAND_BASE_Z_OFFSET = 0.002f;
static constexpr float HAND_BASE_HEIGHT = HAND_THUMB_LENGTH + HAND_BASE_Z_OFFSET;

static constexpr float INDEX_PROXIMAL_MASS = 0.18f;
static constexpr float INDEX_MIDDLE_MASS = 0.15f;
static constexpr float INDEX_DISTAL_MASS = 0.12f;
static constexpr float THUMB_METACARPAL_MASS = 0.22f;
static constexpr float THUMB_PROXIMAL_MASS = 0.19f;
static constexpr float THUMB_DISTAL_MASS = 0.19f;

static constexpr float INDEX_PROXIMAL_HALF_WIDTH = 0.0045f;
static constexpr float INDEX_PROXIMAL_HALF_DEPTH = 0.005f;
static constexpr float INDEX_MIDDLE_HALF_WIDTH = 0.004f;
static constexpr float INDEX_MIDDLE_HALF_DEPTH = 0.0045f;
static constexpr float INDEX_DISTAL_HALF_WIDTH = 0.0035f;
static constexpr float INDEX_DISTAL_HALF_DEPTH = 0.004f;
static constexpr float THUMB_METACARPAL_HALF_WIDTH = 0.0055f;
static constexpr float THUMB_METACARPAL_HALF_DEPTH = 0.006f;
static constexpr float THUMB_PROXIMAL_HALF_WIDTH = 0.005f;
static constexpr float THUMB_PROXIMAL_HALF_DEPTH = 0.0055f;
static constexpr float THUMB_DISTAL_HALF_WIDTH = 0.0045f;
static constexpr float THUMB_DISTAL_HALF_DEPTH = 0.005f;

// Canonical optimistic actuation for learning, not a sim-to-real specification.
// The implicit drive is deliberately strong but damped enough that a full-range
// target step stays below the joint-speed ceiling at the production timestep.
// Units: kp N*m/rad, kd N*m*s/rad, drive force N*m, velocity rad/s.
static constexpr float HAND_DRIVE_KP = 30.0f;
static constexpr float HAND_DRIVE_KD = 2.5f;
static constexpr float HAND_MAX_DRIVE_FORCE = 2.0f;
static constexpr float HAND_MAX_JOINT_VELOCITY = 12.0f;

constexpr float handDegreesToRadians(float degrees) {
	return degrees * 0.01745329251994329577f;
}

constexpr float handRadiansToDegrees(float radians) {
	return radians / handDegreesToRadians(1.0f);
}

// Approximate active human ranges in rad, expressed in NanoSim joint coordinates.
// Thumb opposition is simplified to one symmetric teaching range.
static constexpr float INDEX_MCP_ABDUCTION_LOWER = handDegreesToRadians(-10.0f);
static constexpr float INDEX_MCP_ABDUCTION_UPPER = handDegreesToRadians(10.0f);
static constexpr float INDEX_MCP_FLEXION_LOWER = handDegreesToRadians(-10.0f);
static constexpr float INDEX_MCP_FLEXION_UPPER = handDegreesToRadians(12.0f);
static constexpr float INDEX_PIP_FLEXION_LOWER = handDegreesToRadians(0.0f);
static constexpr float INDEX_PIP_FLEXION_UPPER = handDegreesToRadians(14.0f);
static constexpr float INDEX_DIP_FLEXION_LOWER = handDegreesToRadians(0.0f);
static constexpr float INDEX_DIP_FLEXION_UPPER = handDegreesToRadians(15.0f);
static constexpr float THUMB_CMC_OPPOSITION_LOWER = handDegreesToRadians(-9.0f);
static constexpr float THUMB_CMC_OPPOSITION_UPPER = handDegreesToRadians(9.0f);
static constexpr float THUMB_CMC_FLEXION_LOWER = handDegreesToRadians(-18.0f);
static constexpr float THUMB_CMC_FLEXION_UPPER = handDegreesToRadians(10.0f);
static constexpr float THUMB_MCP_FLEXION_LOWER = handDegreesToRadians(-10.0f);
static constexpr float THUMB_MCP_FLEXION_UPPER = handDegreesToRadians(3.0f);
static constexpr float THUMB_IP_FLEXION_LOWER = handDegreesToRadians(-20.0f);
static constexpr float THUMB_IP_FLEXION_UPPER = handDegreesToRadians(25.0f);

constexpr int HandPhysicalLinkCount = 6;
constexpr int HandLinkCount = 8;
constexpr int HandDofSlots = 8;

constexpr int HAND_INDEX_ROOT_X_DOF = 0;
constexpr int HAND_INDEX_ROOT_Y_DOF = 1;
constexpr int HAND_INDEX_MIDDLE_DOF = 2;
constexpr int HAND_INDEX_DISTAL_DOF = 3;
constexpr int HAND_THUMB_ROOT_X_DOF = 4;
constexpr int HAND_THUMB_ROOT_Y_DOF = 5;
constexpr int HAND_THUMB_PROXIMAL_DOF = 6;
constexpr int HAND_THUMB_DISTAL_DOF = 7;

// Canonical active DOF order used by state, action, and metadata arrays.
static constexpr std::array<const char*, HandDofSlots> HAND_DOF_NAMES = {"index_mcp_abduction",
	"index_mcp_flexion",
	"index_pip_flexion",
	"index_dip_flexion",
	"thumb_cmc_opposition",
	"thumb_cmc_flexion",
	"thumb_mcp_flexion",
	"thumb_ip_flexion"};
static constexpr std::array<float, HandDofSlots> HAND_DEFAULT_JOINT_POSITIONS = {
	0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
static constexpr std::array<float, HandDofSlots> HAND_DEFAULT_JOINT_VELOCITIES = {
	0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

constexpr int HAND_INDEX_ROOT_LINK = 1;
constexpr int HAND_INDEX_MIDDLE_LINK = 2;
constexpr int HAND_INDEX_DISTAL_LINK = 3;
constexpr int HAND_THUMB_ROOT_LINK = 5;
constexpr int HAND_THUMB_PROXIMAL_LINK = 6;
constexpr int HAND_THUMB_DISTAL_LINK = 7;
static constexpr std::array<int, 3> HAND_INDEX_PHYSICAL_LINKS = {
	HAND_INDEX_ROOT_LINK, HAND_INDEX_MIDDLE_LINK, HAND_INDEX_DISTAL_LINK};
static constexpr std::array<int, 3> HAND_THUMB_PHYSICAL_LINKS = {
	HAND_THUMB_ROOT_LINK, HAND_THUMB_PROXIMAL_LINK, HAND_THUMB_DISTAL_LINK};
constexpr int HAND_INDEX_BRANCH_FIRST_LINK = 0;
constexpr int HAND_INDEX_BRANCH_LAST_LINK = 3;
constexpr int HAND_THUMB_BRANCH_FIRST_LINK = 4;
constexpr int HAND_THUMB_BRANCH_LAST_LINK = 7;
inline const Vec3 HAND_INDEX_TIP_LOCAL_POINT(0.0f, 0.0f, -0.5f * INDEX_DISTAL_LENGTH);
inline const Vec3 HAND_THUMB_TIP_LOCAL_POINT(0.0f, 0.0f, -0.5f * THUMB_DISTAL_LENGTH);

inline Link makeHandLink(float mass, float length, float halfWidth, float halfDepth) {
	Link link;
	link.properties = makeBoxBodyProperties(mass, Vec3(halfWidth, halfDepth, 0.5f * length));
	// Keep box inertia. Collision and visualization use a capsule.
	link.properties.collisionShapes[0] =
		makeCapsuleCollisionShape(std::max(0.5f * length - halfWidth, 0.0f), halfWidth);
	return link;
}

inline Link makeVirtualHandLink() {
	Link link;
	link.isVirtual = true;
	return link;
}

inline void configureHandDof(Joint& joint, int localDof, float lower, float upper) {
	joint.limitLower[localDof] = lower;
	joint.limitUpper[localDof] = upper;
	joint.kp[localDof] = HAND_DRIVE_KP;
	joint.kd[localDof] = HAND_DRIVE_KD;
	joint.driveMaxForce[localDof] = HAND_MAX_DRIVE_FORCE;
	joint.maxJointVelocity[localDof] = HAND_MAX_JOINT_VELOCITY;
	joint.limitsEnabled[localDof] = true;
	joint.motorEnabled[localDof] = true;
	joint.setDofLocked(localDof, false);
}

inline Joint makeHandRevoluteJoint(const Vec3& axis,
	const Vec3& parentComToJoint,
	const Vec3& jointToChildCom,
	float lower,
	float upper) {
	Joint joint = makeRevoluteJoint(axis, parentComToJoint, jointToChildCom);
	configureHandDof(joint, 0, lower, upper);
	return joint;
}

inline ArticulationTree makeRightHandTree() {
	const Vec3 hingeAxis(0.0f, -1.0f, 0.0f);
	const Vec3 rootAxisX(1.0f, 0.0f, 0.0f);
	const Vec3 indexProximalHalfDown(0.0f, 0.0f, -0.5f * INDEX_PROXIMAL_LENGTH);
	const Vec3 indexMiddleHalfDown(0.0f, 0.0f, -0.5f * INDEX_MIDDLE_LENGTH);
	const Vec3 indexDistalHalfDown(0.0f, 0.0f, -0.5f * INDEX_DISTAL_LENGTH);

	// Index DIP joint.
	TreeLink indexDistal{makeHandLink(INDEX_DISTAL_MASS,
							 INDEX_DISTAL_LENGTH,
							 INDEX_DISTAL_HALF_WIDTH,
							 INDEX_DISTAL_HALF_DEPTH),
		makeHandRevoluteJoint(hingeAxis,
			indexMiddleHalfDown,
			indexDistalHalfDown,
			INDEX_DIP_FLEXION_LOWER,
			INDEX_DIP_FLEXION_UPPER),
		{}};
	// Index PIP joint.
	TreeLink indexMiddle{makeHandLink(INDEX_MIDDLE_MASS,
							 INDEX_MIDDLE_LENGTH,
							 INDEX_MIDDLE_HALF_WIDTH,
							 INDEX_MIDDLE_HALF_DEPTH),
		makeHandRevoluteJoint(hingeAxis,
			indexProximalHalfDown,
			indexMiddleHalfDown,
			INDEX_PIP_FLEXION_LOWER,
			INDEX_PIP_FLEXION_UPPER),
		{indexDistal}};
	// Index MCP flexion joint.
	TreeLink indexRoot{makeHandLink(INDEX_PROXIMAL_MASS,
						   INDEX_PROXIMAL_LENGTH,
						   INDEX_PROXIMAL_HALF_WIDTH,
						   INDEX_PROXIMAL_HALF_DEPTH),
		makeHandRevoluteJoint(hingeAxis,
			Vec3::Zero(),
			indexProximalHalfDown,
			INDEX_MCP_FLEXION_LOWER,
			INDEX_MCP_FLEXION_UPPER),
		{indexMiddle}};
	// Index MCP abduction joint.
	TreeLink indexRootX{makeVirtualHandLink(),
		makeHandRevoluteJoint(rootAxisX,
			Vec3(HAND_INDEX_BASE_X, 0.0f, HAND_INDEX_BASE_Z_OFFSET),
			Vec3::Zero(),
			INDEX_MCP_ABDUCTION_LOWER,
			INDEX_MCP_ABDUCTION_UPPER),
		{indexRoot}};

	const Vec3 thumbMetacarpalHalfDown(0.0f, 0.0f, -0.5f * THUMB_METACARPAL_LENGTH);
	const Vec3 thumbProximalHalfDown(0.0f, 0.0f, -0.5f * THUMB_PROXIMAL_LENGTH);
	const Vec3 thumbDistalHalfDown(0.0f, 0.0f, -0.5f * THUMB_DISTAL_LENGTH);
	// Thumb IP joint.
	TreeLink thumbDistal{makeHandLink(THUMB_DISTAL_MASS,
							 THUMB_DISTAL_LENGTH,
							 THUMB_DISTAL_HALF_WIDTH,
							 THUMB_DISTAL_HALF_DEPTH),
		makeHandRevoluteJoint(hingeAxis,
			thumbProximalHalfDown,
			thumbDistalHalfDown,
			THUMB_IP_FLEXION_LOWER,
			THUMB_IP_FLEXION_UPPER),
		{}};
	// Thumb MCP flexion joint.
	TreeLink thumbProximal{makeHandLink(THUMB_PROXIMAL_MASS,
							   THUMB_PROXIMAL_LENGTH,
							   THUMB_PROXIMAL_HALF_WIDTH,
							   THUMB_PROXIMAL_HALF_DEPTH),
		makeHandRevoluteJoint(hingeAxis,
			thumbMetacarpalHalfDown,
			thumbProximalHalfDown,
			THUMB_MCP_FLEXION_LOWER,
			THUMB_MCP_FLEXION_UPPER),
		{thumbDistal}};
	// Thumb CMC flexion joint.
	TreeLink thumbRoot{makeHandLink(THUMB_METACARPAL_MASS,
						   THUMB_METACARPAL_LENGTH,
						   THUMB_METACARPAL_HALF_WIDTH,
						   THUMB_METACARPAL_HALF_DEPTH),
		makeHandRevoluteJoint(hingeAxis,
			Vec3::Zero(),
			thumbMetacarpalHalfDown,
			THUMB_CMC_FLEXION_LOWER,
			THUMB_CMC_FLEXION_UPPER),
		{thumbProximal}};
	// Thumb CMC opposition joint.
	TreeLink thumbRootX{makeVirtualHandLink(),
		makeHandRevoluteJoint(rootAxisX,
			Vec3(HAND_THUMB_BASE_X, 0.0f, HAND_THUMB_BASE_Z_OFFSET),
			Vec3::Zero(),
			THUMB_CMC_OPPOSITION_LOWER,
			THUMB_CMC_OPPOSITION_UPPER),
		{thumbRoot}};

	ArticulationTree tree;
	tree.children = {indexRootX, thumbRootX};
	return tree;
}

inline void resetRightHandState(Articulation& hand) {
	assert(activeDofCount(hand) == HandDofSlots);
	hand.basePoseWorld = identityTransform3();
	hand.basePoseWorld.p = Vec3(0.0f, 0.0f, HAND_BASE_HEIGHT);

	const Eigen::Map<const Eigen::VectorXf> defaultPositions(
		HAND_DEFAULT_JOINT_POSITIONS.data(), HandDofSlots);
	const Eigen::Map<const Eigen::VectorXf> defaultVelocities(
		HAND_DEFAULT_JOINT_VELOCITIES.data(), HandDofSlots);
	setActiveJointState(hand, defaultPositions, defaultVelocities);
	setActiveDriveTargets(hand, defaultPositions, defaultVelocities);

	for (Link& link : hand.links) {
		Joint& joint = link.joint;
		for (int localDof = 0; localDof < joint.dofCount(); ++localDof) {
			joint.setAcceleration(localDof, 0.0f);
			joint.setAppliedForce(localDof, 0.0f);
		}
	}
	hand.updateKinematics();
}

inline Articulation makeRightHand() {
	Articulation hand;
	hand.addTree(makeRightHandTree());
	for (int indexLink : HAND_INDEX_PHYSICAL_LINKS) {
		for (int thumbLink : HAND_THUMB_PHYSICAL_LINKS) {
			hand.selfCollisionLinkPairs.push_back({indexLink, thumbLink});
		}
	}
	resetRightHandState(hand);
	return hand;
}

inline Eigen::VectorXf handJointPositions(const Articulation& hand) {
	return activeJointState(hand).positions;
}
