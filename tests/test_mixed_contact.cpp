// =============================================================================
// test_mixed_contact.cpp - lightweight mixed ABA/rigid contact checks
// =============================================================================
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>

#include "mixed_contact_setup.h"

struct MixedRunSummary {
	bool sawAbaBoxContact = false;
	bool sawAbaBoxLambda = false;
	bool sawPersistentCachedPoint = false;
	float maxPenetration = 0.0f;
	float maxAbaBoxLambda = 0.0f;
	float maxHorizontalMomentum = 0.0f;
	int maxCacheManifolds = 0;
	int maxCachePoints = 0;
};

static float horizontalMomentumNorm(const RigidBody& body) {
	return Vec3(body.linearMomentum.x(), body.linearMomentum.y(), 0.0f).norm();
}

static int cachedPointCount(const ContactManifoldCache& cache) {
	int count = 0;
	for (const ContactManifold& manifold : cache.manifolds) {
		count += static_cast<int>(manifold.points.size());
	}
	return count;
}

static bool hasPersistentCachedPoint(const ContactManifoldCache& cache) {
	for (const ContactManifold& manifold : cache.manifolds) {
		for (const CachedContactPoint& point : manifold.points) {
			if (point.lifetime > 1) {
				return true;
			}
		}
	}
	return false;
}

static bool hasPersistentFrictionPatch(const ContactManifoldCache& cache) {
	for (const ContactManifold& manifold : cache.manifolds) {
		for (const CachedFrictionPatch& patch : manifold.frictionPatches) {
			if (patch.lifetime > 1 && patch.anchorCount > 0) {
				return true;
			}
		}
	}
	return false;
}

static int cachedFrictionAnchorCount(const ContactManifoldCache& cache) {
	int count = 0;
	for (const ContactManifold& manifold : cache.manifolds) {
		for (const CachedFrictionPatch& patch : manifold.frictionPatches) {
			count += patch.anchorCount;
		}
	}
	return count;
}

static Mat3 contactLinkKDirect(ABAWorld& articulation, int linkId, const ContactPoint& contact) {
	const Transform3& linkPose = articulation.linkPoseWorld[linkId];
	const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
	const Vec3 worldOriginToLinkOriginInLink = worldToLinkR * (linkPose.p - contact.pointWorld);

	return articulation.compMultibodyKi(linkId, worldToLinkR, worldOriginToLinkOriginInLink);
}

static float nanoNormalEffectiveMassDirect(
    ABAWorld& articulation, int linkId, const ContactPoint& contact) {
	const Vec3 normal = normalizedOrZero(contact.normalWorld);
	if (normal.squaredNorm() == 0.0f) {
		return 0.0f;
	}

	const Mat3 K = contactLinkKDirect(articulation, linkId, contact);
	return dot(normal, K * normal);
}

static float physxStyleNormalEffectiveMassCached(const ABAWorld& articulation,
    int linkId,
    const ContactPoint& contact,
    const std::vector<ABAWorld::TestImpulseResponse>& responses) {
	return articulation.computePhysxStyleNormalEffectiveMassFromCache(
	    linkId, contact.pointWorld, contact.normalWorld, responses);
}

static MixedContactWorld makeSlidingBoxWorld(
    float staticFriction, float dynamicFriction, float horizontalMomentum) {
	MixedContactWorld world;
	world.staticFriction = staticFriction;
	world.dynamicFriction = dynamicFriction;
	world.addBox(makeGroundedContactBox());
	world.boxes[0].linearMomentum = Vec3(horizontalMomentum, 0.0f, 0.0f);
	world.boxes[0].computeAuxiliaries();
	return world;
}

static float runSlidingBox(float staticFriction,
    float dynamicFriction,
    int frames,
    MixedContactWorld* outWorld = nullptr) {
	MixedContactWorld world = makeSlidingBoxWorld(staticFriction, dynamicFriction, 6.0f);
	const float dt = 1.0f / 120.0f;
	for (int i = 0; i < frames; ++i) {
		world.step(dt, 10);
	}

	const float horizontalMomentum = horizontalMomentumNorm(world.boxes[0]);
	if (outWorld) {
		*outWorld = world;
	}
	return horizontalMomentum;
}

static MixedRunSummary runMixedContactScenario(int frames, int solverIterations) {
	MixedContactWorld world = makeMixedContactDemoWorld();
	MixedRunSummary summary;

	const float dt = 1.0f / 120.0f;
	const float initialHorizontalMomentum = horizontalMomentumNorm(world.boxes[0]);

	for (int step = 0; step < frames; ++step) {
		const float t = step * dt;
		world.articulation.setJointTarget(0, 0.15f * std::sin(0.7f * t));
		world.articulation.setJointTarget(1, -0.25f + 0.25f * std::sin(1.0f * t));
		world.articulation.setJointTarget(2, -0.55f + 0.15f * std::sin(1.3f * t));

		world.step(dt, solverIterations);

		summary.sawAbaBoxContact = summary.sawAbaBoxContact || world.lastStats.abaBoxContacts > 0;
		summary.sawAbaBoxLambda =
		    summary.sawAbaBoxLambda || world.lastDiagnostics.abaBoxLambda > 0.0f;
		summary.maxPenetration =
		    std::max(summary.maxPenetration, world.lastDiagnostics.maxPenetration);
		summary.maxAbaBoxLambda =
		    std::max(summary.maxAbaBoxLambda, world.lastDiagnostics.abaBoxLambda);
		summary.maxHorizontalMomentum =
		    std::max(summary.maxHorizontalMomentum, horizontalMomentumNorm(world.boxes[0]));
		assert(world.lastDiagnostics.frictionPatchCount >= 0);
		assert(world.lastDiagnostics.frictionAnchorCount >= 0);
		assert(world.lastDiagnostics.maxFrictionImpulse
		    <= world.lastDiagnostics.totalFrictionImpulse + 1.0e-5f);
		summary.maxCacheManifolds = std::max(summary.maxCacheManifolds,
		    static_cast<int>(world.contactManifoldCache.manifolds.size()));
		summary.maxCachePoints =
		    std::max(summary.maxCachePoints, cachedPointCount(world.contactManifoldCache));
		summary.sawPersistentCachedPoint = summary.sawPersistentCachedPoint
		    || hasPersistentCachedPoint(world.contactManifoldCache);
	}

	summary.maxHorizontalMomentum -= initialHorizontalMomentum;
	return summary;
}

static void assertGroundedBoxProducesContact() {
	MixedContactWorld world;
	world.addBox(makeGroundedContactBox());
	world.boxes[0].position.z() = 0.34f;
	world.boxes[0].computeAuxiliaries();

	std::vector<ContactPoint> contacts = world.generateContacts();
	assert(!contacts.empty());
	assert(world.lastStats.boxGroundContacts > 0);

	world.step(1.0f / 120.0f);
	assert(world.lastStats.boxGroundContacts > 0);
	assert(world.lastDiagnostics.boxGroundLambda > 0.0f);
	assert(world.lastDiagnostics.frictionPatchCount > 0);
	assert(world.lastDiagnostics.frictionAnchorCount > 0);
	assert(world.boxes[0].position.z() > 0.25f);

	printf("grounded box: contacts=%d lambda=%.6f z=%.6f\n",
	    world.lastStats.boxGroundContacts,
	    world.lastDiagnostics.boxGroundLambda,
	    world.boxes[0].position.z());
}

static void assertAbaBoxOverlapProducesImpulse() {
	MixedContactWorld world = makeMixedContactDemoWorld();

	world.articulation.forwardKinematics();
	world.articulation.computeLinkVelocities();

	RigidBody& box = world.boxes[0];
	box.position = world.articulation.linkPoseWorld[2].p;
	box.orientation = world.articulation.linkPoseWorld[2].q;
	box.linearMomentum = Vec3::Zero();
	box.angularMomentum = Vec3::Zero();
	box.computeAuxiliaries();

	std::vector<ContactPoint> contacts = world.generateContacts();
	assert(world.lastStats.abaBoxContacts > 0);

	const float initialMomentum = box.linearMomentum.norm();
	world.step(1.0f / 120.0f);

	assert(world.lastStats.abaBoxContacts > 0);
	assert(world.lastDiagnostics.abaBoxLambda > 0.0f);
	assert(world.lastDiagnostics.frictionPatchCount > 0);
	assert(world.boxes[0].linearMomentum.norm() > initialMomentum);

	printf("aba-box: contacts=%d lambda=%.6f |P|=%.6f\n",
	    world.lastStats.abaBoxContacts,
	    world.lastDiagnostics.abaBoxLambda,
	    world.boxes[0].linearMomentum.norm());
}

static void assertPhysxStyleNormalEffectiveMassMatchesDirectK() {
	MixedContactWorld world = makeMixedContactDemoWorld();

	world.articulation.forwardKinematics();
	world.articulation.computeLinkVelocities();

	RigidBody& box = world.boxes[0];
	box.position = world.articulation.linkPoseWorld[2].p;
	box.orientation = world.articulation.linkPoseWorld[2].q;
	box.linearMomentum = Vec3::Zero();
	box.angularMomentum = Vec3::Zero();
	box.computeAuxiliaries();

	std::vector<ContactPoint> contacts = world.generateContacts();
	assert(world.lastStats.abaBoxContacts > 0);

	std::vector<ABAWorld::TestImpulseResponse> responses;
	world.articulation.computeTestImpulseResponses(responses);

	float maxNormalError = 0.0f;
	int compared = 0;
	for (const ContactPoint& contact : contacts) {
		if (contact.bodyA.type == ContactBodyType::ArticulationLink) {
			const int linkId = contact.bodyA.linkId;
			const float nanoMass =
			    nanoNormalEffectiveMassDirect(world.articulation, linkId, contact);
			const float physxMass =
			    physxStyleNormalEffectiveMassCached(world.articulation, linkId, contact, responses);
			maxNormalError = std::max(maxNormalError, std::abs(nanoMass - physxMass));
			++compared;
		}
		if (contact.bodyB.type == ContactBodyType::ArticulationLink) {
			const int linkId = contact.bodyB.linkId;
			const float nanoMass =
			    nanoNormalEffectiveMassDirect(world.articulation, linkId, contact);
			const float physxMass =
			    physxStyleNormalEffectiveMassCached(world.articulation, linkId, contact, responses);
			maxNormalError = std::max(maxNormalError, std::abs(nanoMass - physxMass));
			++compared;
		}
	}

	assert(compared > 0);
	assert(maxNormalError < 1.0e-4f);

	printf(
	    "physx-style normal effective mass: compared=%d maxErr=%.8f\n", compared, maxNormalError);
}

static void assertMixedShortRunRegression() {
	const MixedRunSummary summary = runMixedContactScenario(120, 10);

	assert(summary.sawAbaBoxContact);
	assert(summary.sawAbaBoxLambda);
	assert(summary.maxHorizontalMomentum > 0.01f);
	assert(summary.maxPenetration < 1.0f);
	assert(summary.maxCacheManifolds > 0);
	assert(summary.maxCachePoints > 0);
	assert(summary.maxCachePoints <= summary.maxCacheManifolds * 4);
	assert(summary.sawPersistentCachedPoint);

	printf("short run: maxPen=%.6f maxAbaLam=%.6f dPh=%.6f cache=%d/%d\n",
	    summary.maxPenetration,
	    summary.maxAbaBoxLambda,
	    summary.maxHorizontalMomentum,
	    summary.maxCacheManifolds,
	    summary.maxCachePoints);
}

static void assertSolverIterationConvergenceSignal() {
	const MixedRunSummary low = runMixedContactScenario(60, 1);
	const MixedRunSummary high = runMixedContactScenario(60, 10);

	assert(high.sawAbaBoxContact);
	assert(high.sawAbaBoxLambda);
	assert(high.maxPenetration <= low.maxPenetration + 0.05f);

	printf("iterations: lowMaxPen=%.6f highMaxPen=%.6f\n", low.maxPenetration, high.maxPenetration);
}

static void assertSlidingBoxSlowsWithFriction() {
	MixedContactWorld world;
	const float finalMomentum = runSlidingBox(STATIC_FRICTION, DYNAMIC_FRICTION, 90, &world);

	assert(finalMomentum < 6.0f);
	assert(world.lastDiagnostics.totalFrictionImpulse > 0.0f);
	assert(world.lastDiagnostics.maxFrictionImpulse > 0.0f);
	assert(cachedFrictionAnchorCount(world.contactManifoldCache) > 0);

	printf("sliding friction: finalPh=%.6f friction=%.6f anchors=%d\n",
	    finalMomentum,
	    world.lastDiagnostics.totalFrictionImpulse,
	    cachedFrictionAnchorCount(world.contactManifoldCache));
}

static void assertZeroFrictionPreservesMoreHorizontalMotion() {
	const float frictionalMomentum = runSlidingBox(STATIC_FRICTION, DYNAMIC_FRICTION, 90);
	MixedContactWorld zeroFrictionWorld;
	const float zeroFrictionMomentum = runSlidingBox(0.0f, 0.0f, 90, &zeroFrictionWorld);

	assert(zeroFrictionMomentum > frictionalMomentum);
	assert(zeroFrictionWorld.lastDiagnostics.totalFrictionImpulse <= 1.0e-5f);
	assert(zeroFrictionWorld.lastDiagnostics.maxFrictionImpulse <= 1.0e-5f);

	printf("zero friction: with=%.6f zero=%.6f\n", frictionalMomentum, zeroFrictionMomentum);
}

static void assertTangentWarmStartPersistsOnAnchors() {
	MixedContactWorld world;
	runSlidingBox(STATIC_FRICTION, DYNAMIC_FRICTION, 30, &world);

	assert(hasPersistentFrictionPatch(world.contactManifoldCache));
	assert(cachedFrictionAnchorCount(world.contactManifoldCache) > 0);
	assert(world.lastDiagnostics.totalFrictionImpulse > 0.0f);

	printf("friction warm-start: patches=%d anchors=%d totalFriction=%.6f\n",
	    world.lastDiagnostics.frictionPatchCount,
	    world.lastDiagnostics.frictionAnchorCount,
	    world.lastDiagnostics.totalFrictionImpulse);
}

static void assertMixedFrictionRunStaysStable() {
	MixedContactWorld world = makeMixedContactDemoWorld();
	const float dt = 1.0f / 120.0f;

	for (int step = 0; step < 90; ++step) {
		const float t = step * dt;
		world.articulation.setJointTarget(0, 0.15f * std::sin(0.7f * t));
		world.articulation.setJointTarget(1, -0.25f + 0.25f * std::sin(1.0f * t));
		world.articulation.setJointTarget(2, -0.55f + 0.15f * std::sin(1.3f * t));
		world.step(dt, 10);
	}

	assert(world.lastDiagnostics.maxPenetration < 1.0f);
	assert(world.lastDiagnostics.totalLambda > 0.0f);
	assert(world.lastDiagnostics.frictionPatchCount >= 0);
	assert(world.lastDiagnostics.frictionAnchorCount >= 0);

	printf("mixed friction stability: maxPen=%.6f lambda=%.6f friction=%.6f\n",
	    world.lastDiagnostics.maxPenetration,
	    world.lastDiagnostics.totalLambda,
	    world.lastDiagnostics.totalFrictionImpulse);
}

int main() {
	assertGroundedBoxProducesContact();
	assertAbaBoxOverlapProducesImpulse();
	assertPhysxStyleNormalEffectiveMassMatchesDirectK();
	assertMixedShortRunRegression();
	assertSolverIterationConvergenceSignal();
	assertSlidingBoxSlowsWithFriction();
	assertZeroFrictionPreservesMoreHorizontalMotion();
	assertTangentWarmStartPersistsOnAnchors();
	assertMixedFrictionRunStaysStable();
	printf("mixed contact checks passed\n");
	return 0;
}
