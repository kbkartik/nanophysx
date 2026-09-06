#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "contact_data.h"
#include "contact_resolution.h"
#include "simulation_settings.h"

/*
Collision detection emits fresh ContactPoint rows every frame. The manifold
cache gives those rows memory by:
1. storing contact anchors in each body's local frame,
2. matching new contacts against cached anchors next frame,
3. refreshing still-valid cached points that collision detection missed,
4. rebuilding friction patches and anchors,
5. warm-starting the selected iterative solver with cached impulses,
6. writing solved impulses back for the next frame,
7. pruning stale points, patches, and manifolds.

Each callable per-frame method appears after the helper functions it uses, so
the code reads as small setup steps followed by the operation they enable.
*/

// Friction impulse conversion

// Convert tangent-axis friction lambdas into one world-space impulse vector.
inline Vec3 frictionImpulseWorld(const ContactPoint& contact) {
	return contact.tangent0World * contact.frictionLambda0
		+ contact.tangent1World * contact.frictionLambda1;
}

// Project a world-space friction impulse onto the contact tangents and clamp it.
inline void setFrictionLambdasFromWorldImpulse(
	ContactPoint& contact, const Vec3& impulseWorld, float staticLimit, float dynamicLimit) {
	contact.frictionLambda0 =
		clampFrictionImpulse(dot(impulseWorld, contact.tangent0World), staticLimit, dynamicLimit);
	contact.frictionLambda1 =
		clampFrictionImpulse(dot(impulseWorld, contact.tangent1World), staticLimit, dynamicLimit);
}

// Anchor space conversion

// Static bodies all map to the same immovable world object; dynamic bodies match
// by pointer/id.
inline bool sameContactBody(const ContactBody& a, const ContactBody& b) {
	if (a.type != b.type) {
		return false;
	}

	switch (a.type) {
		case ContactBodyType::Static:
			return true;

		case ContactBodyType::RigidBody:
			return a.rigid == b.rigid;

		case ContactBodyType::ArticulationLink:
			return a.articulation == b.articulation && a.linkId == b.linkId;
	}

	return false;
}

// Manifolds are ordered by bodyA/bodyB; this does not try the swapped pair.
inline bool sameContactPair(const ContactManifold& manifold, const ContactPoint& contact) {
	return sameContactBody(manifold.bodyA, contact.bodyA)
		&& sameContactBody(manifold.bodyB, contact.bodyB);
}

inline bool sameContactPatch(const ContactPoint& a, const ContactPoint& b) {
	return a.cacheManifoldIndex >= 0 && a.cacheFrictionPatchIndex >= 0
		&& a.cacheManifoldIndex == b.cacheManifoldIndex
		&& a.cacheFrictionPatchIndex == b.cacheFrictionPatchIndex;
}

inline bool contactBodyUsesCapsule(const ContactBody& body) {
	switch (body.type) {
		case ContactBodyType::Static:
			return false;

		case ContactBodyType::RigidBody:
			return body.rigid->properties.collisionShape.coreType == ConvexCoreType::Segment;

		case ContactBodyType::ArticulationLink:
			return body.articulation->links[body.linkId].properties.collisionShape.coreType
				== ConvexCoreType::Segment;
	}

	return false;
}

// Store anchors in body-local space so they survive ordinary body motion.
// A static contact body's local frame is defined to be W.
inline Vec3 bodyLocalPoint(const ContactBody& body, const Vec3& pointWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return pointWorld;

		case ContactBodyType::RigidBody: {
			const Mat3 worldToBodyR = quatToMat3(body.rigid->orientation.conjugate());
			return worldToBodyR * (pointWorld - body.rigid->position);
		}

		case ContactBodyType::ArticulationLink: {
			const Transform3& linkPose = body.articulation->links[body.linkId].poseWorld;
			const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
			return worldToLinkR * (pointWorld - linkPose.p);
		}
	}

	return pointWorld;
}

// Reproject a persistent body-local anchor into W.
inline Vec3 bodyWorldPoint(const ContactBody& body, const Vec3& pointLocal) {
	switch (body.type) {
		case ContactBodyType::Static:
			return pointLocal;

		case ContactBodyType::RigidBody:
			return body.rigid->position + rotate(body.rigid->orientation, pointLocal);

		case ContactBodyType::ArticulationLink: {
			const Transform3& linkPose = body.articulation->links[body.linkId].poseWorld;
			return transformPoint(linkPose, pointLocal);
		}
	}

	return pointLocal;
}

// Transform a W-resolved direction into body-local components without translation.
// A static contact body's local frame is W.
inline Vec3 bodyLocalVector(const ContactBody& body, const Vec3& vectorWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return vectorWorld;

		case ContactBodyType::RigidBody:
			return quatToMat3(body.rigid->orientation.conjugate()) * vectorWorld;

		case ContactBodyType::ArticulationLink: {
			const Transform3& linkPose = body.articulation->links[body.linkId].poseWorld;
			return quatToMat3(linkPose.q.conjugate()) * vectorWorld;
		}
	}

	return vectorWorld;
}

inline Vec3 bodyWorldVector(const ContactBody& body, const Vec3& vectorLocal) {
	// Transform body-local components into W without translation.
	switch (body.type) {
		case ContactBodyType::Static:
			return vectorLocal;

		case ContactBodyType::RigidBody:
			return quatToMat3(body.rigid->orientation) * vectorLocal;

		case ContactBodyType::ArticulationLink: {
			const Transform3& linkPose = body.articulation->links[body.linkId].poseWorld;
			return quatToMat3(linkPose.q) * vectorLocal;
		}
	}

	return vectorLocal;
}

// Cache creation

// Cache the two local anchors that should represent this normal contact next frame.
inline CachedContactPoint makeCachedContactPoint(const ContactPoint& contact) {
	CachedContactPoint cached;
	const Vec3 bodyAPointWorld = contact.pointAWorld;
	const Vec3 bodyBPointWorld = contact.pointBWorld;

	cached.localPointA = bodyLocalPoint(contact.bodyA, bodyAPointWorld);
	cached.localPointB = bodyLocalPoint(contact.bodyB, bodyBPointWorld);
	cached.normalLocalB = normalizedOrZero(bodyLocalVector(contact.bodyB, contact.normalWorld));
	cached.pointWorld = contact.pointAWorld;
	cached.separation = contact.separation;
	cached.restDistance = contact.restDistance;
	cached.penetration = contact.penetration;
	cached.cachedNormalLambda = contact.normalLambda;
	cached.lifetime = 0;
	cached.matchedThisFrame = true;
	return cached;
}

// Friction anchors use the same local anchor pair but store tangent impulse memory.
inline CachedFrictionAnchor makeCachedFrictionAnchor(const ContactPoint& contact) {
	CachedFrictionAnchor anchor;
	anchor.localPointA = bodyLocalPoint(contact.bodyA, contact.pointAWorld);
	anchor.localPointB = bodyLocalPoint(contact.bodyB, contact.pointAWorld);
	anchor.pointWorld = contact.pointAWorld;
	return anchor;
}

// Cache refresh and rejection

// PhysX keeps strong-friction anchors while their normal separation remains correlated.
inline bool refreshCachedFrictionAnchor(const ContactManifold& manifold,
	const CachedFrictionPatch& patch,
	CachedFrictionAnchor& anchor,
	float breakingThreshold) {
	const Vec3 pointAWorld = bodyWorldPoint(manifold.bodyA, anchor.localPointA);
	const Vec3 pointBWorld = bodyWorldPoint(manifold.bodyB, anchor.localPointB);
	const Vec3 normalWorld = normalizedOrZero(bodyWorldVector(manifold.bodyA, patch.normalLocalA));
	if (normalWorld.squaredNorm() == 0.0f) {
		return false;
	}

	const float separation = dot(pointAWorld - pointBWorld, normalWorld);
	if (std::abs(separation) >= breakingThreshold) {
		return false;
	}

	anchor.pointWorld = pointAWorld;
	return true;
}

// Reproject a cached point and reject it when separation or tangential drift is too large.
inline bool refreshCachedContactPoint(
	const ContactManifold& manifold, CachedContactPoint& point, float breakingThreshold) {
	// Reproject cached local anchors into world space and reject points that
	// separated or drifted too far tangentially.
	const Vec3 pointAWorld = bodyWorldPoint(manifold.bodyA, point.localPointA);
	const Vec3 pointBWorld = bodyWorldPoint(manifold.bodyB, point.localPointB);
	const Vec3 normalWorld = normalizedOrZero(bodyWorldVector(manifold.bodyB, point.normalLocalB));
	if (normalWorld.squaredNorm() == 0.0f) {
		return false;
	}

	const float separation = dot(pointAWorld - pointBWorld, normalWorld);
	if (separation > breakingThreshold) {
		return false;
	}

	const Vec3 projectedPointA = pointAWorld - normalWorld * separation;
	const Vec3 tangentialDrift = pointBWorld - projectedPointA;
	if (tangentialDrift.squaredNorm() > breakingThreshold * breakingThreshold) {
		return false;
	}

	point.pointWorld = pointAWorld;
	point.separation = separation;
	point.penetration = std::max(point.restDistance - separation, 0.0f);
	return true;
}

// Collision detection may miss a persistent point, so recovered points become solver rows.
inline ContactPoint makeContactPointFromCached(const ContactManifold& manifold,
	const CachedContactPoint& point,
	int manifoldIndex,
	int pointIndex,
	float warmStartFactor) {
	ContactPoint contact;
	contact.bodyA = manifold.bodyA;
	contact.bodyB = manifold.bodyB;
	contact.maxNormalImpulse = defaultMaxContactImpulse(contact.bodyA, contact.bodyB);
	contact.muStatic = manifold.muStatic;
	contact.muDynamic = manifold.muDynamic;
	contact.restitution = manifold.restitution;
	contact.pointAWorld = point.pointWorld;
	contact.pointBWorld = bodyWorldPoint(manifold.bodyB, point.localPointB);
	contact.normalWorld = normalizedOrZero(bodyWorldVector(manifold.bodyB, point.normalLocalB));
	contact.separation = point.separation;
	contact.restDistance = point.restDistance;
	contact.penetration = point.penetration;
	contact.normalLambda = point.cachedNormalLambda * warmStartFactor;
	contact.cacheManifoldIndex = manifoldIndex;
	contact.cachePointIndex = pointIndex;
	return contact;
}

// Contact matching and manifold update

struct ContactManifoldCache {
	std::vector<ContactManifold> manifolds;
	std::vector<ContactPoint> reducedContacts;
	ContactManifoldSettings settings;
	int frameIndex = 0;

	void clear() {
		manifolds.clear();
		reducedContacts.clear();
		frameIndex = 0;
	}

	// Manifold lookup is by exact ordered body pair.
	int findManifold(const ContactPoint& contact) const {
		for (int i = 0; i < static_cast<int>(manifolds.size()); ++i) {
			if (sameContactPair(manifolds[i], contact)) {
				return i;
			}
		}
		return -1;
	}

	// New body pairs start with no cached points or friction patches.
	int createManifold(const ContactPoint& contact) {
		ContactManifold manifold;
		manifold.bodyA = contact.bodyA;
		manifold.bodyB = contact.bodyB;
		manifold.muStatic = contact.muStatic;
		manifold.muDynamic = contact.muDynamic;
		manifold.restitution = contact.restitution;
		manifolds.push_back(manifold);
		return static_cast<int>(manifolds.size()) - 1;
	}

	// A generated contact can inherit memory from at most one old point.
	int findMatchingPoint(const ContactManifold& manifold, const ContactPoint& contact) const {
		// Match in both bodies' local spaces, which is more stable than comparing
		// raw world points while bodies are moving.
		const Vec3 localPointA = bodyLocalPoint(contact.bodyA, contact.pointAWorld);
		const Vec3 localPointB = bodyLocalPoint(contact.bodyB, contact.pointBWorld);
		const Vec3 normalWorld = normalizedOrZero(contact.normalWorld);

		const float matchDistance2 = settings.matchDistance * settings.matchDistance;
		float bestDistance2 = matchDistance2;
		int bestIndex = -1;

		for (int i = 0; i < static_cast<int>(manifold.points.size()); ++i) {
			const CachedContactPoint& point = manifold.points[i];
			// Points start each frame as unmatched, but earlier generated contacts
			// in this same loop may already have claimed one. Reusing it would let
			// two contact rows inherit the same cached impulse.
			if (point.matchedThisFrame) {
				continue;
			}

			const Vec3 cachedNormalWorld =
				normalizedOrZero(bodyWorldVector(manifold.bodyB, point.normalLocalB));
			if (dot(normalWorld, cachedNormalWorld) < settings.minNormalDot) {
				continue;
			}

			const float distanceA2 = (point.localPointA - localPointA).squaredNorm();
			const float distanceB2 = (point.localPointB - localPointB).squaredNorm();
			const float distance2 = std::max(distanceA2, distanceB2);

			if (distance2 < bestDistance2) {
				bestDistance2 = distance2;
				bestIndex = i;
			}
		}

		return bestIndex;
	}

	int contactPairPointLimit(const ContactBody& bodyA, const ContactBody& bodyB) const {
		const int shapeLimit =
			contactBodyUsesCapsule(bodyA) || contactBodyUsesCapsule(bodyB) ? 2 : 4;
		return std::min(settings.maxPointsPerManifold, shapeLimit);
	}

	// Prefer appending; when full, replace only a shallower unmatched point.
	int choosePointSlotForInsert(const ContactManifold& manifold, float newSeparation) const {
		const int pointLimit = contactPairPointLimit(manifold.bodyA, manifold.bodyB);
		if (static_cast<int>(manifold.points.size()) < pointLimit) {
			return static_cast<int>(manifold.points.size());
		}

		float shallowestSeparation = newSeparation;
		int shallowestUnmatchedIndex = -1;
		for (int i = 0; i < static_cast<int>(manifold.points.size()); ++i) {
			const CachedContactPoint& point = manifold.points[i];
			if (!point.matchedThisFrame && point.separation >= shallowestSeparation) {
				shallowestSeparation = point.separation;
				shallowestUnmatchedIndex = i;
			}
		}

		return shallowestUnmatchedIndex;
	}

	// Give a generated contact persistent memory before contact preparation.
	void updateNewContactFromCache(ContactPoint& contact) {
		int manifoldIndex = findManifold(contact);
		if (manifoldIndex < 0) {
			manifoldIndex = createManifold(contact);
		}

		ContactManifold& manifold = manifolds[manifoldIndex];
		manifold.muStatic = contact.muStatic;
		manifold.muDynamic = contact.muDynamic;
		manifold.restitution = contact.restitution;

		// Try to let the new contact inherit cached impulse memory from the
		// nearest compatible point in this manifold.
		const int matchedPointIndex = findMatchingPoint(manifold, contact);
		if (matchedPointIndex >= 0) {
			CachedContactPoint& point = manifold.points[matchedPointIndex];
			const float cachedNormalLambda = point.cachedNormalLambda;
			const int cachedLifetime = point.lifetime;

			// The generated contact is the current-frame geometry source of truth.
			// Keep only the cached solver memory; if the old point is still a distinct
			// valid contact, it remains unmatched and can be refreshed/appended later.
			point = makeCachedContactPoint(contact);
			point.cachedNormalLambda = cachedNormalLambda;
			point.lifetime = cachedLifetime + 1;

			contact.normalLambda = cachedNormalLambda * settings.warmStartFactor;
			contact.cacheManifoldIndex = manifoldIndex;
			contact.cachePointIndex = matchedPointIndex;
			return;
		}

		const int insertIndex = choosePointSlotForInsert(manifold, contact.separation);
		if (insertIndex < 0) {
			// A full cache removes history, not current-frame friction participation.
			contact.normalLambda = 0.0f;
			contact.cacheManifoldIndex = manifoldIndex;
			contact.cachePointIndex = -1;
			return;
		}

		// This is a brand-new manifold point, so it should not inherit any cached
		// normal impulse.
		CachedContactPoint point = makeCachedContactPoint(contact);
		point.cachedNormalLambda = 0.0f;

		if (insertIndex == static_cast<int>(manifold.points.size())) {
			manifold.points.push_back(point);
		} else {
			manifold.points[insertIndex] = point;
		}

		contact.normalLambda = 0.0f;
		contact.cacheManifoldIndex = manifoldIndex;
		contact.cachePointIndex = insertIndex;
	}

	// Recover still-valid manifold points that narrow phase did not emit.
	void appendStillValidCachedContacts(std::vector<ContactPoint>& contacts) {
		// Add cached points that collision detection did not emit this frame but
		// that are still close enough to help manifold stability.
		for (int manifoldIndex = 0; manifoldIndex < static_cast<int>(manifolds.size());
			++manifoldIndex) {
			ContactManifold& manifold = manifolds[manifoldIndex];
			for (int pointIndex = 0; pointIndex < static_cast<int>(manifold.points.size());
				++pointIndex) {
				CachedContactPoint& point = manifold.points[pointIndex];
				// Generated contacts were processed first. If one already claimed
				// this cached point, it is already represented in the solver input.
				if (point.matchedThisFrame) {
					continue;
				}

				if (!refreshCachedContactPoint(manifold, point, settings.breakingThreshold)) {
					point.cachedNormalLambda = 0.0f;
					continue;
				}

				point.matchedThisFrame = true;
				point.lifetime += 1;
				// The solver only processes ContactPoint rows. Convert this valid cached
				// point back into a row so a missed-but-still-overlapping manifold point
				// still receives a normal solve and warm-started impulse.
				contacts.push_back(makeContactPointFromCached(
					manifold, point, manifoldIndex, pointIndex, settings.warmStartFactor));
			}
		}
	}

	// Friction patch and anchor update

	// Friction patches only share contacts with effectively identical material coefficients.
	bool sameFrictionCoefficients(
		float aStatic, float aDynamic, float bStatic, float bDynamic) const {
		constexpr float frictionEps = FRICTION_PATCH_POSITION_EPSILON;
		return std::abs(aStatic - bStatic) <= frictionEps
			&& std::abs(aDynamic - bDynamic) <= frictionEps;
	}

	// PhysX retains or discards a strong-friction patch as one unit.
	void validateFrictionPatchAnchors(ContactManifold& manifold) const {
		for (CachedFrictionPatch& patch : manifold.frictionPatches) {
			patch.matchedThisFrame = false;
			patch.contactCount = 0;
			bool valid = !patch.broken;
			// Drop tangent memory when the two body-carried normals no longer agree.
			if (valid) {
				const Vec3 normalAWorld =
					normalizedOrZero(bodyWorldVector(manifold.bodyA, patch.normalLocalA));
				const Vec3 normalBWorld =
					normalizedOrZero(bodyWorldVector(manifold.bodyB, patch.normalLocalB));
				valid = normalAWorld.squaredNorm() > 0.0f && normalBWorld.squaredNorm() > 0.0f
					&& dot(normalAWorld, normalBWorld) > settings.minFrictionPatchNormalDot;
			}
			for (int anchorIndex = 0; valid && anchorIndex < patch.anchorCount; ++anchorIndex) {
				valid = refreshCachedFrictionAnchor(
					manifold, patch, patch.anchors[anchorIndex], settings.breakingThreshold);
			}
			if (!valid) {
				patch.anchorCount = 0;
			}
			patch.broken = false;
		}
	}

	// A patch can be reused only if its normal and friction coefficients still match.
	int findFrictionPatch(const ContactManifold& manifold, const ContactPoint& contact) const {
		const Vec3 normalWorld = normalizedOrZero(contact.normalWorld);
		for (int patchIndex = 0; patchIndex < static_cast<int>(manifold.frictionPatches.size());
			++patchIndex) {
			const CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
			const Vec3 patchNormalWorld =
				normalizedOrZero(bodyWorldVector(manifold.bodyA, patch.normalLocalA));
			const bool normalMatches =
				dot(normalWorld, patchNormalWorld) >= settings.minFrictionPatchNormalDot;
			const bool frictionMatches = sameFrictionCoefficients(
				patch.muStatic, patch.muDynamic, contact.muStatic, contact.muDynamic);
			if (normalMatches && frictionMatches) {
				return patchIndex;
			}
		}

		return -1;
	}

	// A contact that matches no existing patch starts a new friction patch.
	int createFrictionPatch(ContactManifold& manifold, const ContactPoint& contact) {
		CachedFrictionPatch patch;
		patch.normalLocalA = normalizedOrZero(bodyLocalVector(manifold.bodyA, contact.normalWorld));
		patch.normalLocalB = normalizedOrZero(bodyLocalVector(manifold.bodyB, contact.normalWorld));
		patch.muStatic = contact.muStatic;
		patch.muDynamic = contact.muDynamic;
		patch.lifetime = 0;
		patch.matchedThisFrame = true;
		manifold.frictionPatches.push_back(patch);
		return static_cast<int>(manifold.frictionPatches.size()) - 1;
	}

	float frictionPatchDiagonalSquared(
		const std::vector<int>& contactIndices, const std::vector<ContactPoint>& contacts) const {
		Vec3 minimum = contacts[contactIndices.front()].pointAWorld;
		Vec3 maximum = minimum;
		for (int contactIndex : contactIndices) {
			minimum = minimum.cwiseMin(contacts[contactIndex].pointAWorld);
			maximum = maximum.cwiseMax(contacts[contactIndex].pointAWorld);
		}
		return (maximum - minimum).squaredNorm();
	}

	// Keep well-spaced persistent anchors; otherwise rebuild the widest pair.
	void updateFrictionPatchAnchors(CachedFrictionPatch& patch,
		const std::vector<int>& contactIndices,
		const std::vector<ContactPoint>& contacts) const {
		patch.contactCount = static_cast<int>(contactIndices.size());
		if (contactIndices.empty()) {
			return;
		}

		if (patch.anchorCount == 2) {
			const float anchorDistance2 =
				(patch.anchors[0].pointWorld - patch.anchors[1].pointWorld).squaredNorm();
			if (4.0f * anchorDistance2 >= frictionPatchDiagonalSquared(contactIndices, contacts)) {
				return;
			}
			patch.anchorCount = 0;
		}

		CachedFrictionAnchor anchors[2];
		int anchorCount = patch.anchorCount;
		for (int anchorIndex = 0; anchorIndex < anchorCount; ++anchorIndex) {
			anchors[anchorIndex] = patch.anchors[anchorIndex];
		}

		constexpr float duplicateDistance2 = 1.0e-8f;
		float anchorDistance2 =
			anchorCount == 2 ? (anchors[0].pointWorld - anchors[1].pointWorld).squaredNorm() : 0.0f;
		for (int contactIndex : contactIndices) {
			CachedFrictionAnchor candidate = makeCachedFrictionAnchor(contacts[contactIndex]);
			if (anchorCount == 0) {
				anchors[anchorCount++] = candidate;
				continue;
			}
			if (anchorCount == 1) {
				anchorDistance2 = (candidate.pointWorld - anchors[0].pointWorld).squaredNorm();
				if (anchorDistance2 > duplicateDistance2) {
					anchors[anchorCount++] = candidate;
				}
				continue;
			}

			const float distance0 = (candidate.pointWorld - anchors[0].pointWorld).squaredNorm();
			const float distance1 = (candidate.pointWorld - anchors[1].pointWorld).squaredNorm();
			if (distance0 > distance1 && distance0 > anchorDistance2) {
				anchors[1] = candidate;
				anchorDistance2 = distance0;
			} else if (distance1 >= distance0 && distance1 > anchorDistance2) {
				anchors[0] = candidate;
				anchorDistance2 = distance1;
			}
		}

		patch.anchorCount = anchorCount;
		for (int anchorIndex = 0; anchorIndex < anchorCount; ++anchorIndex) {
			patch.anchors[anchorIndex] = anchors[anchorIndex];
		}
	}

	// Group normal rows by persistent patch order while preserving point order.
	void prioritizeContactRowsByPatch(std::vector<ContactPoint>& contacts) const {
		std::stable_sort(
			contacts.begin(), contacts.end(), [](const ContactPoint& a, const ContactPoint& b) {
				const bool aHasPatch = a.cacheManifoldIndex >= 0 && a.cacheFrictionPatchIndex >= 0;
				const bool bHasPatch = b.cacheManifoldIndex >= 0 && b.cacheFrictionPatchIndex >= 0;
				if (aHasPatch != bHasPatch) {
					return aHasPatch;
				}
				if (!aHasPatch) {
					return false;
				}
				if (a.cacheManifoldIndex != b.cacheManifoldIndex) {
					return a.cacheManifoldIndex < b.cacheManifoldIndex;
				}
				return a.cacheFrictionPatchIndex < b.cacheFrictionPatchIndex;
			});
	}

	// Assign contacts to compatible patches, then rebuild each patch's representative anchors.
	void updateFrictionPatches(std::vector<ContactPoint>& contacts) {
		for (ContactManifold& manifold : manifolds) {
			validateFrictionPatchAnchors(manifold);
		}

		for (int manifoldIndex = 0; manifoldIndex < static_cast<int>(manifolds.size());
			++manifoldIndex) {
			ContactManifold& manifold = manifolds[manifoldIndex];
			std::vector<std::vector<int>> patchContactIndices(manifold.frictionPatches.size());

			for (int contactIndex = 0; contactIndex < static_cast<int>(contacts.size());
				++contactIndex) {
				ContactPoint& contact = contacts[contactIndex];
				if (contact.cacheManifoldIndex != manifoldIndex) {
					continue;
				}

				int patchIndex = findFrictionPatch(manifold, contact);
				if (patchIndex < 0) {
					patchIndex = createFrictionPatch(manifold, contact);
					patchContactIndices.emplace_back();
				}

				CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
				patch.matchedThisFrame = true;
				++patch.contactCount;
				contact.cacheFrictionPatchIndex = patchIndex;
				patchContactIndices[patchIndex].push_back(contactIndex);
			}

			for (int patchIndex = 0; patchIndex < static_cast<int>(manifold.frictionPatches.size());
				++patchIndex) {
				CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
				if (patch.matchedThisFrame) {
					patch.lifetime += 1;
				}
				updateFrictionPatchAnchors(patch, patchContactIndices[patchIndex], contacts);
			}
		}

		prioritizeContactRowsByPatch(contacts);
	}

	// PhysX keeps the deepest point, the farthest point, then the two side extremes.
	std::vector<int> chooseReducedContactIndices(
		const std::vector<ContactPoint>& contacts, const std::vector<int>& candidateIndices) const {
		const ContactPoint& firstContact = contacts[candidateIndices.front()];
		const int targetCount = contactPairPointLimit(firstContact.bodyA, firstContact.bodyB);
		if (static_cast<int>(candidateIndices.size()) <= targetCount) {
			return candidateIndices;
		}
		if (targetCount <= 0) {
			return {};
		}

		std::vector<int> selected;
		selected.reserve(targetCount);

		int deepestIndex = candidateIndices.front();
		for (int candidateIndex : candidateIndices) {
			if (contacts[candidateIndex].separation < contacts[deepestIndex].separation) {
				deepestIndex = candidateIndex;
			}
		}
		selected.push_back(deepestIndex);
		if (targetCount == 1) {
			return selected;
		}

		auto pointDistance2 = [&](int a, int b) {
			return (contacts[a].pointBWorld - contacts[b].pointBWorld).squaredNorm();
		};
		auto isSelected = [&](int contactIndex) {
			return std::find(selected.begin(), selected.end(), contactIndex) != selected.end();
		};

		int farthestIndex = -1;
		float farthestDistance2 = -1.0f;
		for (int candidateIndex : candidateIndices) {
			if (isSelected(candidateIndex)) {
				continue;
			}
			const float distance2 = pointDistance2(candidateIndex, deepestIndex);
			if (distance2 > farthestDistance2) {
				farthestDistance2 = distance2;
				farthestIndex = candidateIndex;
			}
		}
		selected.push_back(farthestIndex);
		if (targetCount == 2) {
			const float farthestSeparation = contacts[farthestIndex].separation;
			int clusteredIndex = farthestIndex;
			for (int candidateIndex : candidateIndices) {
				if (candidateIndex == deepestIndex || candidateIndex == farthestIndex) {
					continue;
				}
				const float distanceToDeepest2 = pointDistance2(candidateIndex, deepestIndex);
				const float distanceToFarthest2 = pointDistance2(candidateIndex, farthestIndex);
				if (distanceToDeepest2 > distanceToFarthest2
					&& contacts[candidateIndex].separation < farthestSeparation) {
					clusteredIndex = candidateIndex;
				}
			}
			selected[1] = clusteredIndex;
			return selected;
		}

		const Vec3 baseline =
			contacts[farthestIndex].pointBWorld - contacts[deepestIndex].pointBWorld;
		const Vec3 normalWorld = normalizedOrZero(contacts[deepestIndex].normalWorld);
		Vec3 sideAxis = normalizedOrZero(cross(baseline, normalWorld));
		if (sideAxis.squaredNorm() == 0.0f) {
			sideAxis = normalWorld;
		}

		int maximumSideIndex = -1;
		int minimumSideIndex = -1;
		float maximumSide = -std::numeric_limits<float>::infinity();
		float minimumSide = std::numeric_limits<float>::infinity();
		for (int candidateIndex : candidateIndices) {
			if (isSelected(candidateIndex)) {
				continue;
			}
			const Vec3 offset =
				contacts[candidateIndex].pointBWorld - contacts[deepestIndex].pointBWorld;
			const float side = dot(offset, sideAxis);
			if (side > maximumSide) {
				maximumSide = side;
				maximumSideIndex = candidateIndex;
			}
			if (side < minimumSide) {
				minimumSide = side;
				minimumSideIndex = candidateIndex;
			}
		}
		selected.push_back(maximumSideIndex);
		if (targetCount == 3) {
			return selected;
		}

		int fourthIndex = minimumSideIndex;
		if (minimumSide * maximumSide > 0.0f || isSelected(fourthIndex)) {
			float nextMaximumSide = -std::numeric_limits<float>::infinity();
			for (int candidateIndex : candidateIndices) {
				if (isSelected(candidateIndex)) {
					continue;
				}
				const Vec3 offset =
					contacts[candidateIndex].pointBWorld - contacts[deepestIndex].pointBWorld;
				const float side = dot(offset, sideAxis);
				if (side > nextMaximumSide) {
					nextMaximumSide = side;
					fourthIndex = candidateIndex;
				}
			}
		}
		selected.push_back(fourthIndex);
		return selected;
	}

	// Reduce each ordered body pair independently.
	void reduceContactRows(std::vector<ContactPoint>& contacts) {
		reducedContacts.clear();
		reducedContacts.reserve(contacts.size());
		std::vector<bool> grouped(contacts.size(), false);

		for (int firstIndex = 0; firstIndex < static_cast<int>(contacts.size()); ++firstIndex) {
			if (grouped[firstIndex]) {
				continue;
			}

			std::vector<int> candidateIndices;
			for (int contactIndex = firstIndex; contactIndex < static_cast<int>(contacts.size());
				++contactIndex) {
				if (!grouped[contactIndex]
					&& sameContactBody(contacts[firstIndex].bodyA, contacts[contactIndex].bodyA)
					&& sameContactBody(contacts[firstIndex].bodyB, contacts[contactIndex].bodyB)) {
					candidateIndices.push_back(contactIndex);
					grouped[contactIndex] = true;
				}
			}

			const std::vector<int> selectedIndices =
				chooseReducedContactIndices(contacts, candidateIndices);
			for (int selectedIndex : selectedIndices) {
				reducedContacts.push_back(contacts[selectedIndex]);
			}
		}

		contacts.swap(reducedContacts);
	}

	// Contact update entry point

	// Attach persistent normal/friction memory before contact preparation and solving.
	void updateContacts(std::vector<ContactPoint>& contacts) {
		++frameIndex;
		reduceContactRows(contacts);

		// Mark all points unmatched first. Generated contacts will claim matching
		// points, and the rest get refreshed or pruned.
		for (ContactManifold& manifold : manifolds) {
			for (CachedContactPoint& point : manifold.points) {
				point.matchedThisFrame = false;
			}
		}
		const int generatedCount = static_cast<int>(contacts.size());
		for (int i = 0; i < generatedCount; ++i) {
			updateNewContactFromCache(contacts[i]);
		}

		appendStillValidCachedContacts(contacts);
		reduceContactRows(contacts);
		updateFrictionPatches(contacts);
	}

	// Normal warm start entry point

	// Normal impulses warm-start contact rows; tangent impulses warm-start patch anchors later.
	void applyNormalWarmStart(std::vector<ContactPoint>& contacts, ArticulationScratch& scratch) {
		for (ContactPoint& contact : contacts) {
			// Friction is warm-started later from persistent patch anchors, not from
			// these normal contact rows, so start each contact's tangent lambdas clean.
			contact.frictionLambda0 = 0.0f;
			contact.frictionLambda1 = 0.0f;
			contact.normalLambda =
				std::clamp(contact.normalLambda, 0.0f, std::max(0.0f, contact.maxNormalImpulse));
			if (contact.normalLambda > 0.0f) {
				applyContactImpulse(contact, contact.normalWorld * contact.normalLambda, scratch);
			}
		}
	}

	// Friction solve rows

	// Patch friction is limited by the total normal support of contacts in that patch.
	float frictionPatchNormalLambda(
		const std::vector<ContactPoint>& contacts, int manifoldIndex, int patchIndex) const {
		float normalLambda = 0.0f;
		for (const ContactPoint& contact : contacts) {
			if (contact.cacheManifoldIndex == manifoldIndex
				&& contact.cacheFrictionPatchIndex == patchIndex) {
				normalLambda += contact.normalLambda;
			}
		}
		return normalLambda;
	}

	// PhysX-style patch friction splits the patch normal support across two
	// anchors so adding a second anchor does not double the total friction budget.
	float frictionAnchorNormalLimit(
		float patchNormalLambda, const CachedFrictionPatch& patch) const {
		return patch.anchorCount == 2 ? 0.5f * patchNormalLambda : patchNormalLambda;
	}

	// Persistent friction anchors use tangent-plane error as a bias toward sticking.
	Vec3 frictionAnchorTangentialError(const ContactManifold& manifold,
		const CachedFrictionPatch& patch,
		const CachedFrictionAnchor& anchor) const {
		const Vec3 pointAWorld = bodyWorldPoint(manifold.bodyA, anchor.localPointA);
		const Vec3 pointBWorld = bodyWorldPoint(manifold.bodyB, anchor.localPointB);
		const Vec3 normalWorld =
			normalizedOrZero(bodyWorldVector(manifold.bodyA, patch.normalLocalA));
		Vec3 errorWorld = pointAWorld - pointBWorld;
		errorWorld -= normalWorld * dot(errorWorld, normalWorld);
		return errorWorld;
	}

	// Convert each persistent friction anchor into a temporary solver row. The
	// row uses the anchor's cached tangent impulse for warm starting and a share
	// of the patch's accumulated normal impulse as its friction limit. Its tangent
	// bias pulls the two persistent anchor points back together.
	void createFrictionAnchorSolverRows(const std::vector<ContactPoint>& contacts,
		float dt,
		float restitutionVelocityThreshold,
		float maximumDepenetrationVelocity,
		ArticulationScratch& scratch,
		std::vector<FrictionAnchorSolverRow>& frictionAnchorRows) const {
		frictionAnchorRows.clear();

		for (int manifoldIndex = 0; manifoldIndex < static_cast<int>(manifolds.size());
			++manifoldIndex) {
			const ContactManifold& manifold = manifolds[manifoldIndex];
			for (int patchIndex = 0; patchIndex < static_cast<int>(manifold.frictionPatches.size());
				++patchIndex) {
				const CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
				const float patchNormalLambda =
					frictionPatchNormalLambda(contacts, manifoldIndex, patchIndex);
				const float normalLambda = frictionAnchorNormalLimit(patchNormalLambda, patch);
				for (int anchorIndex = 0; anchorIndex < patch.anchorCount; ++anchorIndex) {
					const CachedFrictionAnchor& anchor = patch.anchors[anchorIndex];
					FrictionAnchorSolverRow solveRow;
					solveRow.manifoldIndex = manifoldIndex;
					solveRow.patchIndex = patchIndex;
					solveRow.anchorIndex = anchorIndex;
					solveRow.contact.bodyA = manifold.bodyA;
					solveRow.contact.bodyB = manifold.bodyB;
					solveRow.contact.pointAWorld =
						bodyWorldPoint(manifold.bodyA, anchor.localPointA);
					solveRow.contact.pointBWorld =
						bodyWorldPoint(manifold.bodyB, anchor.localPointB);
					solveRow.contact.normalWorld =
						normalizedOrZero(bodyWorldVector(manifold.bodyA, patch.normalLocalA));
					solveRow.contact.muStatic = patch.muStatic;
					solveRow.contact.muDynamic = patch.muDynamic;
					solveRow.contact.normalLambda = normalLambda;

					prepareContactPoint(solveRow.contact,
						dt,
						scratch,
						0.0f,
						0.0f,
						restitutionVelocityThreshold,
						maximumDepenetrationVelocity);
					solveRow.contact.bias = 0.0f;
					if (dt > 0.0f) {
						const Vec3 tangentialError =
							frictionAnchorTangentialError(manifold, patch, anchor);
						const float invDt = settings.frictionAnchorBiasFactor / dt;
						solveRow.contact.frictionBias0 =
							dot(tangentialError, solveRow.contact.tangent0World) * invDt;
						solveRow.contact.frictionBias1 =
							dot(tangentialError, solveRow.contact.tangent1World) * invDt;
					}

					const Vec3 warmStartImpulseWorld =
						anchor.cachedFrictionImpulseWorld * settings.warmStartFactor;
					const float staticLimit = std::max(0.0f, patch.muStatic * normalLambda);
					const float dynamicLimit = std::max(0.0f, patch.muDynamic * normalLambda);
					setFrictionLambdasFromWorldImpulse(
						solveRow.contact, warmStartImpulseWorld, staticLimit, dynamicLimit);

					frictionAnchorRows.push_back(solveRow);
				}
			}
		}
	}

	// Apply warm-started patch friction before solver iterations begin.
	void applyFrictionAnchorWarmStart(
		std::vector<FrictionAnchorSolverRow>& frictionAnchorRows, ArticulationScratch& scratch) {
		for (FrictionAnchorSolverRow& solveRow : frictionAnchorRows) {
			const Vec3 impulseWorld = frictionImpulseWorld(solveRow.contact);
			if (impulseWorld.squaredNorm() > 0.0f) {
				applyContactImpulse(solveRow.contact, impulseWorld, scratch);
			}
		}
	}

	// Normal lambdas change during solving, so friction limits track the latest support.
	void refreshFrictionAnchorNormalLambda(
		FrictionAnchorSolverRow& solveRow, const std::vector<ContactPoint>& contacts) const {
		if (solveRow.manifoldIndex < 0
			|| solveRow.manifoldIndex >= static_cast<int>(manifolds.size())) {
			solveRow.contact.normalLambda = 0.0f;
			return;
		}

		const ContactManifold& manifold = manifolds[solveRow.manifoldIndex];
		if (solveRow.patchIndex < 0
			|| solveRow.patchIndex >= static_cast<int>(manifold.frictionPatches.size())) {
			solveRow.contact.normalLambda = 0.0f;
			return;
		}

		const CachedFrictionPatch& patch = manifold.frictionPatches[solveRow.patchIndex];
		const float patchNormalLambda =
			frictionPatchNormalLambda(contacts, solveRow.manifoldIndex, solveRow.patchIndex);
		solveRow.contact.normalLambda = frictionAnchorNormalLimit(patchNormalLambda, patch);
	}

	// Write-back after solve

	// Contact rows write solved normal memory back to persistent points.
	void writeBackSolvedContactImpulses(const std::vector<ContactPoint>& contacts) {
		for (const ContactPoint& contact : contacts) {
			if (contact.cacheManifoldIndex < 0 || contact.cachePointIndex < 0) {
				continue;
			}

			if (contact.cacheManifoldIndex >= static_cast<int>(manifolds.size())) {
				continue;
			}

			ContactManifold& manifold = manifolds[contact.cacheManifoldIndex];
			if (contact.cachePointIndex >= static_cast<int>(manifold.points.size())) {
				continue;
			}

			CachedContactPoint& point = manifold.points[contact.cachePointIndex];
			point.cachedNormalLambda = contact.normalLambda;
			point.separation = contact.separation;
			point.restDistance = contact.restDistance;
			point.penetration = contact.penetration;
			point.pointWorld = contact.pointAWorld;
			point.normalLocalB =
				normalizedOrZero(bodyLocalVector(manifold.bodyB, contact.normalWorld));
		}
	}

	// Strong-friction rows overwrite anchor tangent memory after the friction solve.
	void writeBackSolvedFrictionAnchorImpulses(
		const std::vector<FrictionAnchorSolverRow>& frictionAnchorRows) {
		for (ContactManifold& manifold : manifolds) {
			for (CachedFrictionPatch& patch : manifold.frictionPatches) {
				patch.broken = false;
				for (int anchorIndex = 0; anchorIndex < patch.anchorCount; ++anchorIndex) {
					patch.anchors[anchorIndex].cachedFrictionImpulseWorld = Vec3::Zero();
				}
			}
		}

		for (const FrictionAnchorSolverRow& solveRow : frictionAnchorRows) {
			if (solveRow.manifoldIndex < 0
				|| solveRow.manifoldIndex >= static_cast<int>(manifolds.size())) {
				continue;
			}

			ContactManifold& manifold = manifolds[solveRow.manifoldIndex];
			if (solveRow.patchIndex < 0
				|| solveRow.patchIndex >= static_cast<int>(manifold.frictionPatches.size())) {
				continue;
			}

			CachedFrictionPatch& patch = manifold.frictionPatches[solveRow.patchIndex];
			patch.broken = patch.broken || solveRow.staticFrictionBroken;
			if (solveRow.anchorIndex < 0 || solveRow.anchorIndex >= patch.anchorCount) {
				continue;
			}

			patch.anchors[solveRow.anchorIndex].cachedFrictionImpulseWorld =
				frictionImpulseWorld(solveRow.contact);
		}
	}

	// Pruning and frame bookkeeping

	// Anything not matched or refreshed this frame is no longer trusted.
	void pruneStaleManifolds() {
		for (ContactManifold& manifold : manifolds) {
			manifold.frictionPatches.erase(std::remove_if(manifold.frictionPatches.begin(),
											   manifold.frictionPatches.end(),
											   [](const CachedFrictionPatch& patch) {
												   return !patch.matchedThisFrame
													   || patch.contactCount == 0
													   || patch.anchorCount == 0;
											   }),
				manifold.frictionPatches.end());

			manifold.points.erase(
				std::remove_if(manifold.points.begin(),
					manifold.points.end(),
					[](const CachedContactPoint& point) { return !point.matchedThisFrame; }),
				manifold.points.end());
		}

		manifolds.erase(
			std::remove_if(manifolds.begin(),
				manifolds.end(),
				[](const ContactManifold& manifold) { return manifold.points.empty(); }),
			manifolds.end());
	}

	// Finish-frame entry point

	// Save solved impulses for the next frame and discard stale cache entries.
	void finishFrame(const std::vector<ContactPoint>& contacts,
		const std::vector<FrictionAnchorSolverRow>& frictionAnchorRows) {
		writeBackSolvedContactImpulses(contacts);
		writeBackSolvedFrictionAnchorImpulses(frictionAnchorRows);
		pruneStaleManifolds();
	}
};
