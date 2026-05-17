// =============================================================================
// solver.h - Shared contact solver constants
// =============================================================================
// Contact rows are solved through solveFrictionlessContactsPGS in
// frictionless_contact.h. This header remains as the small parameter surface
// used by the examples/world step.
// =============================================================================
#pragma once

static constexpr float RESTITUTION = 0.3f;
static constexpr float BAUMGARTE = 0.2f;
static constexpr float PENETRATION_SLOP = 0.005f;
static constexpr float STATIC_FRICTION = 0.6f;
static constexpr float DYNAMIC_FRICTION = 0.45f;
static constexpr int SOLVER_ITERATIONS = 10;
