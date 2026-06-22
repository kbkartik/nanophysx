#pragma once

// Time integration and world
static constexpr float PHYSICS_DT = 0.01f;
static constexpr float GRAVITY_ACCELERATION = -9.81f;
static constexpr float RIGID_BODY_MOMENTUM_DAMPING_RATE = 0.1f;

// Contact material and solver
static constexpr float RESTITUTION = 0.3f;
static constexpr float RESTITUTION_VELOCITY_THRESHOLD = 2.0f;
static constexpr float BAUMGARTE = 0.2f;
static constexpr float PENETRATION_SLOP = 0.005f;
static constexpr float STATIC_FRICTION = 0.6f;
static constexpr float DYNAMIC_FRICTION = 0.45f;
static constexpr int SOLVER_POSITION_ITERATIONS = 10;
static constexpr int SOLVER_VELOCITY_ITERATIONS = 5;
static constexpr float MAX_CONTACT_IMPULSE = 10.0f;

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
static constexpr float MIN_DRIVE_RESPONSE = 1.0e-8f;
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
static constexpr float DEFAULT_JOINT_LIMIT_STIFFNESS = 60.0f;
static constexpr float DEFAULT_JOINT_LIMIT_DAMPING = 4.0f;

// Three-link arm fixture
static constexpr float ARM_BASE_HEIGHT = 2.5f;
static constexpr float ARM_LINK_1_MASS = 1.2f;
static constexpr float ARM_LINK_2_MASS = 1.0f;
static constexpr float ARM_LINK_3_MASS = 0.8f;
static constexpr float ARM_LINK_1_HALF_WIDTH = 0.08f;
static constexpr float ARM_LINK_2_HALF_WIDTH = 0.07f;
static constexpr float ARM_LINK_3_HALF_WIDTH = 0.06f;
static constexpr float ARM_LINK_1_HALF_LENGTH = 0.45f;
static constexpr float ARM_LINK_2_HALF_LENGTH = 0.40f;
static constexpr float ARM_LINK_3_HALF_LENGTH = 0.32f;
static constexpr float ARM_JOINT_1_LIMIT = 1.3f;
static constexpr float ARM_JOINT_2_LIMIT = 1.5f;
static constexpr float ARM_JOINT_3_LIMIT = 1.6f;
static constexpr float ARM_JOINT_1_KP = 24.0f;
static constexpr float ARM_JOINT_2_KP = 20.0f;
static constexpr float ARM_JOINT_3_KP = 16.0f;
static constexpr float ARM_JOINT_1_KD = 4.0f;
static constexpr float ARM_JOINT_2_KD = 3.5f;
static constexpr float ARM_JOINT_3_KD = 3.0f;
static constexpr float ARM_JOINT_1_MAX_DRIVE_FORCE = 40.0f;
static constexpr float ARM_JOINT_2_MAX_DRIVE_FORCE = 20.0f;
static constexpr float ARM_JOINT_3_MAX_DRIVE_FORCE = 8.0f;
static constexpr float ARM_CONTACT_INITIAL_JOINT_1_POSITION = -ARM_JOINT_1_LIMIT;
static constexpr float ARM_CONTACT_INITIAL_JOINT_1_TARGET = 0.0f;
static constexpr float ARM_GROUND_BOX_MASS = 2.0f;
static constexpr float ARM_GROUND_BOX_HALF_EXTENT = 0.35f;
static constexpr float ARM_GROUND_BOX_POSITION_Y = -0.5f;

// Index-finger fixture
static constexpr float FINGER_BASE_X = 0.040f;
static constexpr float FINGER_BASE_Z = 0.110f;
static constexpr float FINGER_PROXIMAL_MASS = 0.060f;
static constexpr float FINGER_MIDDLE_MASS = 0.040f;
static constexpr float FINGER_DISTAL_MASS = 0.025f;
static constexpr float FINGER_PROXIMAL_HALF_LENGTH = 0.025f;
static constexpr float FINGER_MIDDLE_HALF_LENGTH = 0.0125f;
static constexpr float FINGER_DISTAL_HALF_LENGTH = 0.0125f;
static constexpr float FINGER_PROXIMAL_HALF_X = 0.010f;
static constexpr float FINGER_PROXIMAL_HALF_Y = 0.012f;
static constexpr float FINGER_MIDDLE_HALF_X = 0.009f;
static constexpr float FINGER_MIDDLE_HALF_Y = 0.010f;
static constexpr float FINGER_DISTAL_HALF_X = 0.008f;
static constexpr float FINGER_DISTAL_HALF_Y = 0.009f;

static constexpr float FINGER_MCP_KP = 0.080f;
static constexpr float FINGER_MCP_KD = 0.012f;
static constexpr float FINGER_MCP_MAX_DRIVE_FORCE = 0.10f;
static constexpr float FINGER_MCP_LIMIT_STIFFNESS = 0.020f;
static constexpr float FINGER_MCP_LIMIT_DAMPING = 0.005f;
static constexpr float FINGER_MCP_FLEXION_LOWER = 0.0f;
static constexpr float FINGER_MCP_FLEXION_UPPER = 1.57f;
static constexpr float FINGER_MCP_ABDUCTION_LOWER = -1.57f;
static constexpr float FINGER_MCP_ABDUCTION_UPPER = 0.0f;
static constexpr float FINGER_MCP_TWIST_LOWER = -0.05f;
static constexpr float FINGER_MCP_TWIST_UPPER = 0.05f;

static constexpr float FINGER_PIP_KP = 0.040f;
static constexpr float FINGER_PIP_KD = 0.006f;
static constexpr float FINGER_PIP_MAX_DRIVE_FORCE = 0.05f;
static constexpr float FINGER_PIP_LIMIT_STIFFNESS = 0.004f;
static constexpr float FINGER_PIP_LIMIT_DAMPING = 0.001f;
static constexpr float FINGER_PIP_LIMIT_LOWER = 0.0f;
static constexpr float FINGER_PIP_LIMIT_UPPER = 1.75f;

static constexpr float FINGER_DIP_KP = 0.020f;
static constexpr float FINGER_DIP_KD = 0.003f;
static constexpr float FINGER_DIP_MAX_DRIVE_FORCE = 0.02f;
static constexpr float FINGER_DIP_LIMIT_STIFFNESS = 0.002f;
static constexpr float FINGER_DIP_LIMIT_DAMPING = 0.0004f;
static constexpr float FINGER_DIP_LIMIT_LOWER = 0.0f;
static constexpr float FINGER_DIP_LIMIT_UPPER = 1.40f;

static constexpr float FINGER_CUBE_MASS = 1.0f;
static constexpr float FINGER_CUBE_HALF_X = 0.02f;
static constexpr float FINGER_CUBE_HALF_Y = 0.02f;
static constexpr float FINGER_CUBE_HALF_Z = 0.04f;
static constexpr float FINGER_CUBE_POSITION_X = 0.080f;

// Demo trajectories and durations
static constexpr float ARM_TARGET_1_AMPLITUDE = 0.15f;
static constexpr float ARM_TARGET_1_FREQUENCY = 0.7f;
static constexpr float ARM_TARGET_2_OFFSET = -0.25f;
static constexpr float ARM_TARGET_2_AMPLITUDE = 0.25f;
static constexpr float ARM_TARGET_2_FREQUENCY = 1.0f;
static constexpr float ARM_TARGET_3_OFFSET = -0.55f;
static constexpr float ARM_TARGET_3_AMPLITUDE = 0.15f;
static constexpr float ARM_TARGET_3_FREQUENCY = 1.3f;
static constexpr float ARM_DEMO_DURATION = 4.0f;
static constexpr float FINGER_PUSH_START_TIME = 1.0f;
static constexpr float FINGER_PUSH_PEAK_TIME = 3.0f;
static constexpr float FINGER_PUSH_END_TIME = 5.0f;
static constexpr float FINGER_MCP_TARGET_ROTATION = 1.0f;
static constexpr float FINGER_PIP_TARGET_ROTATION = 0.50f;
static constexpr float FINGER_DIP_TARGET_ROTATION = 0.25f;
static constexpr float FINGER_DEMO_DURATION = 5.0f;
static constexpr float ABA_DEMO_DURATION = 10.0f;
static constexpr float CUBE_DEMO_DURATION = 5.0f;
static constexpr float CUBE_DEMO_MASS = 1.0f;
static constexpr float CUBE_DEMO_HALF_EXTENT = 0.5f;  // Full side length is 1.0 m.
static constexpr float CUBE_DEMO_INITIAL_Z = 5.0f;    // Center height above the z=0 ground.
static constexpr float CUBE_DEMO_INITIAL_ANGULAR_VELOCITY_X = 0.5f;
static constexpr float CUBE_DEMO_INITIAL_ANGULAR_VELOCITY_Y = 0.2f;
static constexpr float CUBE_DEMO_INITIAL_ANGULAR_VELOCITY_Z = 0.3f;

// Focused physics-test fixtures
static constexpr float TEST_SPHERICAL_LINK_MASS = 1.0f;
static constexpr float TEST_SPHERICAL_LINK_HALF_X = 0.08f;
static constexpr float TEST_SPHERICAL_LINK_HALF_Y = 0.08f;
static constexpr float TEST_SPHERICAL_LINK_HALF_Z = 0.25f;
static constexpr float TEST_SPHERICAL_DRIVE_KP_X = 10.0f;
static constexpr float TEST_SPHERICAL_DRIVE_KP_Y = 20.0f;
static constexpr float TEST_SPHERICAL_DRIVE_KP_Z = 30.0f;
static constexpr float TEST_SPHERICAL_DRIVE_KD_X = 1.0f;
static constexpr float TEST_SPHERICAL_DRIVE_KD_Y = 2.0f;
static constexpr float TEST_SPHERICAL_DRIVE_KD_Z = 3.0f;
static constexpr float TEST_IMPLICIT_REVOLUTE_KP = 10.0f;
static constexpr float TEST_IMPLICIT_REVOLUTE_KD = 1.0f;
static constexpr float TEST_IMPLICIT_SPHERICAL_KP = 8.0f;
static constexpr float TEST_IMPLICIT_SPHERICAL_KD = 0.8f;
static constexpr float TEST_SPHERICAL_LIMIT = 0.10f;
static constexpr float TEST_SPHERICAL_LIMIT_STIFFNESS = 2.0f;
static constexpr float TEST_SPHERICAL_LIMIT_DAMPING = 0.5f;
static constexpr int TEST_SINGLE_SOLVER_ITERATION = 1;
static constexpr int TEST_CONTACT_CAP_POSITION_ITERATIONS = 4;
static constexpr int TEST_NO_VELOCITY_ITERATIONS = 0;
static constexpr float TEST_NO_BAUMGARTE = 0.0f;
static constexpr float TEST_NO_PENETRATION_SLOP = 0.0f;
static constexpr float TEST_NO_FRICTION = 0.0f;
