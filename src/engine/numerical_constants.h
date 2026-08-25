#pragma once

// Fixed numerical tolerances and iteration limits used by the physics algorithms.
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
