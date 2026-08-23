#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <stdexcept>

// Internal units unless stated otherwise:
// distance m, mass kg, time s, angle rad, force N, torque N*m, and impulse N*s.
// Physics and low-level controller substep.
static constexpr float PHYSICS_DT = 0.002f;
static constexpr float GRAVITY_ACCELERATION = -9.81f;
static constexpr float RIGID_BODY_MOMENTUM_DAMPING_RATE = 0.1f;

// Contact material and solver
static constexpr float RESTITUTION = 0.3f;
// PhysX calls this scene setting bounceThresholdVelocity.
static constexpr float RESTITUTION_VELOCITY_THRESHOLD = 2.0f;
static constexpr float BAUMGARTE = 0.4f;
// PhysX stores maximum depenetration velocity per body. NanoSim uses one global value.
static constexpr float MAX_DEPENETRATION_VELOCITY = 3.0f;
// Each body shape contributes this much to the distance where contacts begin.
static constexpr float SHAPE_CONTACT_OFFSET = 0.00025f;
static constexpr float SHAPE_REST_OFFSET = 0.0f;
// The rounded fingertips need this allowance to avoid over-correcting
// the opposing pinch. Smaller tested allowances displaced the grounded cube.
static constexpr float PENETRATION_SLOP = 0.001f;
static constexpr float STATIC_FRICTION = 0.6f;
static constexpr float DYNAMIC_FRICTION = 0.45f;
static constexpr int SOLVER_POSITION_ITERATIONS = 50;
static constexpr int SOLVER_VELOCITY_ITERATIONS = 1;
static constexpr int TGS_POSITION_ITERATIONS = 4;
static constexpr int TGS_VELOCITY_ITERATIONS = 1;
static constexpr float MAX_CONTACT_IMPULSE = 5.0f;
static constexpr float JOINT_LIMIT_ERP = 0.8f;
static constexpr float DEFAULT_MAX_JOINT_VELOCITY = 100.0f;
// NanoSim uses meters, so PhysX's inverse length scale is one.
// Contact CFM changes the pinch trajectory and may require controller retuning.
static constexpr float ARTICULATION_CFM_SCALE = 0.025f;

// Contact manifold persistence
static constexpr float CONTACT_MATCH_DISTANCE = 0.0005f;
static constexpr float CONTACT_BREAKING_THRESHOLD = 0.0005f;
static constexpr float CONTACT_MIN_NORMAL_DOT = 0.95f;
static constexpr float FRICTION_PATCH_MIN_NORMAL_DOT = 0.999f;
static constexpr float CONTACT_WARM_START_FACTOR = 0.0f;
static constexpr float FRICTION_ANCHOR_BIAS_FACTOR = 1.0f;
static constexpr int MAX_POINTS_PER_CONTACT_MANIFOLD = 4;

// Values consumed together by one PGS solve.
struct PGSSolverSettings {
	int positionIterations = SOLVER_POSITION_ITERATIONS;
	int velocityIterations = SOLVER_VELOCITY_ITERATIONS;
	float contactBaumgarte = BAUMGARTE;
	float contactPenetrationSlop = PENETRATION_SLOP;
	float restitutionVelocityThreshold = RESTITUTION_VELOCITY_THRESHOLD;
	float maximumDepenetrationVelocity = MAX_DEPENETRATION_VELOCITY;
	float jointLimitErp = JOINT_LIMIT_ERP;
};

// Values consumed together by one temporal Gauss-Seidel solve.
struct TGSSolverSettings {
	int positionIterations = TGS_POSITION_ITERATIONS;
	int velocityIterations = TGS_VELOCITY_ITERATIONS;
	float restitutionVelocityThreshold = RESTITUTION_VELOCITY_THRESHOLD;
	float maximumDepenetrationVelocity = MAX_DEPENETRATION_VELOCITY;
};

enum class SolverType {
	PGS = 0,
	TGS = 1,
};

// Values controlling contact persistence between physics steps.
struct ContactManifoldSettings {
	float matchDistance = CONTACT_MATCH_DISTANCE;
	float breakingThreshold = CONTACT_BREAKING_THRESHOLD;
	float minNormalDot = CONTACT_MIN_NORMAL_DOT;
	float minFrictionPatchNormalDot = FRICTION_PATCH_MIN_NORMAL_DOT;
	float warmStartFactor = CONTACT_WARM_START_FACTOR;
	float frictionAnchorBiasFactor = FRICTION_ANCHOR_BIAS_FACTOR;
	int maxPointsPerManifold = MAX_POINTS_PER_CONTACT_MANIFOLD;
};

enum class MaterialCombineMode {
	Average = 0,
	Minimum = 1,
	Multiply = 2,
	Maximum = 3,
};

// Surface properties carried by each collision shape or static boundary.
struct ContactMaterial {
	float staticFriction = STATIC_FRICTION;
	float dynamicFriction = DYNAMIC_FRICTION;
	float restitution = RESTITUTION;
	MaterialCombineMode frictionCombineMode = MaterialCombineMode::Average;
	MaterialCombineMode restitutionCombineMode = MaterialCombineMode::Average;
};

inline MaterialCombineMode combineMaterialMode(MaterialCombineMode a, MaterialCombineMode b) {
	return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

inline float combineMaterialValue(float a, float b, MaterialCombineMode mode) {
	switch (mode) {
		case MaterialCombineMode::Average:
			return 0.5f * (a + b);
		case MaterialCombineMode::Minimum:
			return std::min(a, b);
		case MaterialCombineMode::Multiply:
			return a * b;
		case MaterialCombineMode::Maximum:
			return std::max(a, b);
	}
	return 0.0f;
}

inline ContactMaterial combineContactMaterials(const ContactMaterial& a, const ContactMaterial& b) {
	if (a.restitution < 0.0f || b.restitution < 0.0f) {
		throw std::invalid_argument(
			"negative restitution requires compliant contacts, which nanoSim does not support");
	}

	ContactMaterial combined;
	combined.frictionCombineMode =
		combineMaterialMode(a.frictionCombineMode, b.frictionCombineMode);
	combined.restitutionCombineMode =
		combineMaterialMode(a.restitutionCombineMode, b.restitutionCombineMode);
	combined.dynamicFriction = std::max(0.0f,
		combineMaterialValue(a.dynamicFriction, b.dynamicFriction, combined.frictionCombineMode));
	combined.staticFriction = std::max(combined.dynamicFriction,
		combineMaterialValue(a.staticFriction, b.staticFriction, combined.frictionCombineMode));
	combined.restitution =
		combineMaterialValue(a.restitution, b.restitution, combined.restitutionCombineMode);
	return combined;
}

// Complete runtime physics and solver configuration for one simulation.
// Task geometry, actuator properties, rewards, and reset ranges are owned elsewhere.
struct SimulationSettings {
	float physicsDt = PHYSICS_DT;
	Eigen::Vector3f gravity = Eigen::Vector3f(0.0f, 0.0f, GRAVITY_ACCELERATION);
	float rigidBodyMomentumDampingRate = RIGID_BODY_MOMENTUM_DAMPING_RATE;
	SolverType solverType = SolverType::PGS;
	PGSSolverSettings pgs;
	TGSSolverSettings tgs;
	ContactManifoldSettings contactManifold;
	ContactMaterial groundMaterial;
};

// Collision and solver numerical tolerances
static constexpr float CONVEX_COLLISION_DISTANCE_TOLERANCE = 1.0e-6f;
static constexpr float CONVEX_COLLISION_FACE_TOLERANCE = 1.0e-5f;
static constexpr int GJK_MAX_ITERATIONS = 32;
static constexpr int EPA_MAX_ITERATIONS = 64;
static constexpr float MIN_TANGENT_SQUARED_NORM = 1.0e-4f;
static constexpr float MIN_EFFECTIVE_INVERSE_MASS = 1.0e-8f;
static constexpr float MIN_JOINT_INERTIA = 1.0e-6f;
static constexpr float MIN_JOINT_CONSTRAINT_RESPONSE = 1.0e-8f;
static constexpr float MIN_NORMALIZED_VECTOR_SQUARED_NORM = 1.0e-18f;
static constexpr float MIN_MATRIX_DETERMINANT = 1.0e-12f;
static constexpr float MIN_ROTATION_VECTOR_ANGLE = 1.0e-8f;
static constexpr float FRICTION_PATCH_POSITION_EPSILON = 1.0e-5f;

// Differential IK
static constexpr float DIK_POSITION_GAIN = 1.0f;
static constexpr float DIK_DAMPING = 1.0e-4f;  // units: m^2/rad^2
static constexpr float DIK_TARGET_INTEGRATION_DT = 1.0f;
static constexpr float DIK_MAX_JOINT_VELOCITY = 0.0f;
static constexpr bool DIK_GRAVITY_COMPENSATION_ENABLED = true;

// Operational space control
// The controller divides this value by the physics timestep before forming the
// desired twist.  Keep it timestep-scaled so a centimetre-scale position error
// produces a reachable velocity rather than saturating every joint torque.
static constexpr float OSC_POSITION_ERROR_TO_TWIST_GAIN = 0.001f;
static constexpr float OSC_ORIENTATION_ERROR_TO_TWIST_GAIN = 0.001f;
static constexpr float OSC_TARGET_INTEGRATION_DT = PHYSICS_DT;
// Critically damped task-space motion (2 * sqrt(25) = 10) for a deliberate,
// non-impulsive fingertip approach.
static constexpr float OSC_POSITION_GAIN = 25.0f;
static constexpr float OSC_POSITION_DAMPING = 10.0f;
static constexpr float OSC_ORIENTATION_GAIN = 50.0f;
static constexpr float OSC_ORIENTATION_DAMPING = 14.142136f;
static constexpr float OSC_PSEUDOINVERSE_THRESHOLD = 1.0e-4f;
static constexpr bool OSC_NULLSPACE_ENABLED = false;
static constexpr float OSC_NULLSPACE_GAIN = 0.03f;
static constexpr float OSC_NULLSPACE_DAMPING = 0.006f;
// Match the hand's OSC-safe effort limit so the thumb can overcome gravity and
// track alongside the stronger index branch.
static constexpr float OSC_MAX_JOINT_TORQUE = 0.05f;
