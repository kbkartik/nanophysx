#pragma once

enum class HandRootJointMode { Revolute, Spherical };

// Set to Spherical to restore the original hand roots.
static constexpr HandRootJointMode HAND_ROOT_JOINT_MODE = HandRootJointMode::Revolute;

// Time integration and world
static constexpr float PHYSICS_DT = 0.01f;
static constexpr float GRAVITY_ACCELERATION = -9.81f;
static constexpr float RIGID_BODY_MOMENTUM_DAMPING_RATE = 0.1f;

// Contact material and solver
static constexpr float RESTITUTION = 0.3f;
static constexpr float RESTITUTION_VELOCITY_THRESHOLD = 2.0f;
static constexpr float BAUMGARTE = 0.8f;
static constexpr float PENETRATION_SLOP = 0.001f;
static constexpr float STATIC_FRICTION = 0.6f;
static constexpr float DYNAMIC_FRICTION = 0.45f;
static constexpr int SOLVER_POSITION_ITERATIONS = 20;
static constexpr int SOLVER_VELOCITY_ITERATIONS = 1;
static constexpr float MAX_CONTACT_IMPULSE = 500.0f;
static constexpr float JOINT_LIMIT_ERP = 0.8f;

// Contact manifold persistence
static constexpr float CONTACT_MATCH_DISTANCE = 0.05f;
static constexpr float CONTACT_BREAKING_THRESHOLD = 0.03f;
static constexpr float CONTACT_MIN_NORMAL_DOT = 0.95f;
static constexpr float FRICTION_PATCH_MIN_NORMAL_DOT = 0.999f;
static constexpr float CONTACT_WARM_START_FACTOR = 0.85f;
static constexpr float FRICTION_ANCHOR_BIAS_FACTOR = 1.0f;
static constexpr int MAX_POINTS_PER_CONTACT_MANIFOLD = 4;

// Collision and solver numerical tolerances
static constexpr float POINT_INSIDE_OBB_TOLERANCE = 1.0e-4f;
static constexpr float MIN_SAT_AXIS_SQUARED_NORM = 1.0e-12f;
static constexpr float MIN_TANGENT_SQUARED_NORM = 1.0e-4f;
static constexpr float MIN_EFFECTIVE_INVERSE_MASS = 1.0e-8f;
static constexpr float MIN_JOINT_INERTIA = 1.0e-6f;
static constexpr float MIN_JOINT_CONSTRAINT_RESPONSE = 1.0e-8f;
static constexpr float MIN_NORMALIZED_VECTOR_SQUARED_NORM = 1.0e-18f;
static constexpr float MIN_MATRIX_DETERMINANT = 1.0e-12f;
static constexpr float MIN_ROTATION_VECTOR_ANGLE = 1.0e-8f;
static constexpr float FRICTION_PATCH_POSITION_EPSILON = 1.0e-5f;

// Default body and joint properties
static constexpr float DEFAULT_BODY_MASS = 1.0f;
static constexpr float DEFAULT_BODY_HALF_EXTENT = 0.5f;
static constexpr float DEFAULT_JOINT_KP = 18.0f;
static constexpr float DEFAULT_JOINT_KD = 3.5f;
static constexpr float DEFAULT_MAX_DRIVE_FORCE = 40.0f;
static constexpr float DEFAULT_JOINT_LIMIT_LOWER = -1.0f;
static constexpr float DEFAULT_JOINT_LIMIT_UPPER = 1.0f;
