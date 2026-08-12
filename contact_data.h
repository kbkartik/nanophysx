#pragma once

#include <vector>

#include "config.h"
#include "spatial_math.h"

struct Articulation;
struct RigidBody;

// Data shared by contact generation, manifold caching, and solver code.

enum class ContactBodyType {
	Static,
	RigidBody,
	ArticulationLink,
};

// Identifies the simulation object that receives a contact impulse.
struct ContactBody {
	ContactBodyType type = ContactBodyType::Static;

	RigidBody* rigid = nullptr;

	Articulation* articulation = nullptr;
	int linkId = -1;
};

// A contact row stores geometry, material data, solver coefficients, and
// accumulated impulses for one normal constraint and two tangent directions.
struct ContactPoint {
	// A positive normal impulse pushes bodyA along +normalWorld and bodyB along
	// -normalWorld.
	ContactBody bodyA;
	ContactBody bodyB;

	Vec3 pointWorld = Vec3::Zero();	  // Body A witness, units: m.
	Vec3 pointBWorld = Vec3::Zero();  // Body B witness, units: m.
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	Vec3 tangent0World = Vec3(1.0f, 0.0f, 0.0f);
	Vec3 tangent1World = Vec3(0.0f, 1.0f, 0.0f);

	float separation = 0.0f;	// Positive gap, negative overlap, units: m.
	float restDistance = 0.0f;	// Combined shape rest offsets, units: m.
	float penetration = 0.0f;	// Overlap relative to restDistance, units: m.

	// PGS stores accumulated impulses so each iteration can clamp the total and
	// apply only the delta. Units: N*s.
	float normalLambda = 0.0f;
	float maxNormalImpulse = MAX_CONTACT_IMPULSE;
	float frictionLambda0 = 0.0f;
	float frictionLambda1 = 0.0f;

	float muStatic = STATIC_FRICTION;
	float muDynamic = DYNAMIC_FRICTION;
	float restitution = RESTITUTION;

	// K maps a contact impulse to relative witness-point velocity change.
	Mat3 effectiveInvMassMatrixWorld = Mat3::Zero();
	float effectiveInvMassNormal = 0.0f;
	float cfm = 0.0f;  // Added to articulation-involving row responses.

	// Bias terms are target velocities: normal bias corrects penetration or
	// limits approach to the rest distance, while friction bias pulls persistent
	// anchors together in the tangent plane.
	// Units: m/s.
	float bias = 0.0f;
	// Restitution is computed once from the pre-solver closing velocity. Position
	// iterations use bounce for fast impacts and normal bias otherwise. Velocity
	// iterations remove positive penetration correction but retain bounce or the
	// permitted closing velocity of a separated contact.
	float restitutionTargetVelocity = 0.0f;
	float normalTargetVelocity = 0.0f;
	float frictionBias0 = 0.0f;
	float frictionBias1 = 0.0f;

	// Cache indices are -1 when this contact has no persistent manifold memory.
	int cacheManifoldIndex = -1;
	int cachePointIndex = -1;
	int cacheFrictionPatchIndex = -1;
	int cacheFrictionAnchorIndex = -1;
};

// Persistent normal-contact memory for one body-pair anchor.
struct CachedContactPoint {
	Vec3 localPointA = Vec3::Zero();  // units: m
	Vec3 localPointB = Vec3::Zero();  // units: m
	Vec3 normalLocalB = Vec3(0.0f, 0.0f, 1.0f);
	Vec3 pointWorld = Vec3::Zero();	 // units: m

	float separation = 0.0f;		  // units: m
	float restDistance = 0.0f;		  // units: m
	float penetration = 0.0f;		  // units: m
	float cachedNormalLambda = 0.0f;  // units: N*s
	int lifetime = 0;
	bool matchedThisFrame = false;
};

// Persistent friction memory for one representative point in a friction patch.
struct CachedFrictionAnchor {
	Vec3 localPointA = Vec3::Zero();  // units: m
	Vec3 localPointB = Vec3::Zero();  // units: m
	Vec3 pointWorld = Vec3::Zero();	  // units: m
	// Store friction memory as a world vector because tangent axes are rebuilt
	// from the current contact normal each frame.
	Vec3 cachedFrictionImpulseWorld = Vec3::Zero();	 // units: N*s
};

// A group of nearby contacts that share friction memory through up to two anchors.
struct CachedFrictionPatch {
	Vec3 normalLocalB = Vec3(0.0f, 0.0f, 1.0f);
	float muStatic = STATIC_FRICTION;
	float muDynamic = DYNAMIC_FRICTION;
	CachedFrictionAnchor anchors[2];
	int anchorCount = 0;
	int contactCount = 0;
	int lifetime = 0;
	bool matchedThisFrame = false;
	bool broken = false;
};

// Persistent cache for one ordered body pair.
struct ContactManifold {
	ContactBody bodyA;
	ContactBody bodyB;
	float muStatic = STATIC_FRICTION;
	float muDynamic = DYNAMIC_FRICTION;
	float restitution = RESTITUTION;
	std::vector<CachedContactPoint> points;
	std::vector<CachedFrictionPatch> frictionPatches;
};

// Temporary solver row for persistent friction anchors.
struct FrictionAnchorSolverRow {
	ContactPoint contact;
	int manifoldIndex = -1;
	int patchIndex = -1;
	int anchorIndex = -1;
	bool staticFrictionBroken = false;
};
