#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

#include "contact.h"
#include "types.h"

namespace nanophysx {

// Persistent contact history, matching, reduction and friction anchors.
// Update history and contact membership without changing body velocities.

// Contact matching, persistent history and write back.

/*
Collision detection emits fresh Contact rows every frame. The manifold
cache gives those rows memory by:
1. storing contact anchors in each body's local frame,
2. matching new contacts against cached anchors next frame,
3. refreshing still-valid cached points that collision detection missed,
4. rebuilding friction patches and anchors,
5. providing cached impulses for warm starting in solver.h,
6. writing solved impulses back for the next frame,
7. pruning stale points, patches, and manifolds.

Contact preparation lives in contact.h; warm starting and iterative
solving live in solver.h. Finishing writes impulses back before pruning history.
*/

inline bool contactBodyUsesCapsule(const Simulation& sim, int body) {
	return body >= 0 && sim.model.bodies[body].coreType == CollisionShapeType::Segment;
}

// Cache creation

// Cache the two local anchors that should represent this normal contact next frame.
inline CachedContactPoint makeCachedContactPoint(const Simulation& sim, const Contact& contact) {
	CachedContactPoint cached;
	cached.localPointA = bodyLocalPoint(sim, contact.bodyA, contact.pointAWorld);
	cached.localPointB = bodyLocalPoint(sim, contact.bodyB, contact.pointBWorld);
	cached.normalLocalB = normalizedOrZero(
		bodyLocalVector(sim, contact.bodyB, contact.normalWorld), sim.settings.minNormalizedVectorSquaredNorm);
	cached.pointAWorld = contact.pointAWorld;
	cached.separation = contact.separation;
	cached.restDistance = contact.restDistance;

	cached.normalImpulse = contact.normalImpulse;
	cached.matchedThisFrame = true;
	return cached;
}

// Friction anchors use the same local anchor pair but store tangent impulse memory.
inline void setFrictionAnchor(const Simulation& sim, CachedFrictionPatch& patch, int anchor, const Contact& contact) {
	patch.anchorLocalA[anchor] = bodyLocalPoint(sim, contact.bodyA, contact.pointAWorld);
	patch.anchorLocalB[anchor] = bodyLocalPoint(sim, contact.bodyB, contact.pointAWorld);
	patch.anchorPointAWorld[anchor] = contact.pointAWorld;
	patch.anchorImpulseWorld[anchor] = Vec3::Zero();
}

// Cache refresh and rejection

// PhysX keeps strong-friction anchors while their normal separation remains correlated.
inline bool refreshCachedFrictionAnchor(const Simulation& sim,
	const ContactManifold& manifold,
	CachedFrictionPatch& patch,
	int anchor,
	const Vec3& normalWorld) {
	const Vec3 pointAWorld = bodyWorldPoint(sim, manifold.bodyA, patch.anchorLocalA[anchor]);
	const Vec3 pointBWorld = bodyWorldPoint(sim, manifold.bodyB, patch.anchorLocalB[anchor]);
	const float separation = dot(pointAWorld - pointBWorld, normalWorld);
	if (std::abs(separation) >= sim.collision.breakingThreshold)
		return false;
	patch.anchorPointAWorld[anchor] = pointAWorld;
	return true;
}

// Reproject a cached point and emit its contact when separation and drift remain valid.
inline bool refreshCachedContactPoint(Simulation& sim, int manifoldIndex, int pointIndex, Contact& contact) {
	ContactManifold& manifold = sim.data.manifolds[manifoldIndex];
	CachedContactPoint& point = manifold.points[pointIndex];
	const float breakingThreshold = sim.collision.breakingThreshold;
	contact.pointAWorld = bodyWorldPoint(sim, manifold.bodyA, point.localPointA);
	contact.pointBWorld = bodyWorldPoint(sim, manifold.bodyB, point.localPointB);
	contact.normalWorld = normalizedOrZero(
		bodyWorldVector(sim, manifold.bodyB, point.normalLocalB), sim.settings.minNormalizedVectorSquaredNorm);
	if (contact.normalWorld.squaredNorm() == 0.0f) {
		return false;
	}
	const float separation = dot(contact.pointAWorld - contact.pointBWorld, contact.normalWorld);
	if (separation > breakingThreshold) {
		return false;
	}
	const Vec3 projectedPointA = contact.pointAWorld - contact.normalWorld * separation;
	const Vec3 tangentialDrift = contact.pointBWorld - projectedPointA;
	if (tangentialDrift.squaredNorm() > breakingThreshold * breakingThreshold) {
		return false;
	}

	point.pointAWorld = contact.pointAWorld;
	point.separation = separation;
	point.matchedThisFrame = true;
	contact.bodyA = manifold.bodyA;
	contact.bodyB = manifold.bodyB;
	contact.maxNormalImpulse = defaultMaxContactImpulse(sim, contact.bodyA, contact.bodyB);
	contact.muStatic = manifold.muStatic;
	contact.muDynamic = manifold.muDynamic;
	contact.restitution = manifold.restitution;
	contact.separation = separation;
	contact.restDistance = point.restDistance;
	contact.normalImpulse = point.normalImpulse * sim.settings.warmStartFactor;
	contact.manifoldIndex = manifoldIndex;
	contact.pointIndex = pointIndex;
	return true;
}

// Contact matching and manifold update

// Manifold lookup is by exact ordered body pair.
inline int findManifold(const Simulation& sim, const Contact& contact) {
	for (int i = 0; i < static_cast<int>(sim.data.manifolds.size()); ++i) {
		const ContactManifold& manifold = sim.data.manifolds[i];
		if (manifold.bodyA == contact.bodyA && manifold.bodyB == contact.bodyB) {
			return i;
		}
	}
	return -1;
}

// New body pairs start with no cached points or friction patches.
inline int createManifold(Simulation& sim, const Contact& contact) {
	ContactManifold manifold;
	manifold.bodyA = contact.bodyA;
	manifold.bodyB = contact.bodyB;
	manifold.muStatic = contact.muStatic;
	manifold.muDynamic = contact.muDynamic;
	manifold.restitution = contact.restitution;
	sim.data.manifolds.push_back(manifold);
	return static_cast<int>(sim.data.manifolds.size()) - 1;
}

// A generated contact can inherit memory from at most one old point.
inline int findMatchingPoint(const Simulation& sim, const Contact& contact, const CachedContactPoint& candidate) {
	const ContactManifold& manifold = sim.data.manifolds[contact.manifoldIndex];
	// Match in both bodies' local spaces, which is more stable than comparing
	// raw world points while bodies are moving.
	const Vec3 normalWorld = normalizedOrZero(contact.normalWorld, sim.settings.minNormalizedVectorSquaredNorm);

	const float matchDistance2 = sim.collision.matchDistance * sim.collision.matchDistance;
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

		const Vec3 cachedNormalWorld = normalizedOrZero(
			bodyWorldVector(sim, manifold.bodyB, point.normalLocalB), sim.settings.minNormalizedVectorSquaredNorm);
		if (dot(normalWorld, cachedNormalWorld) < sim.collision.minNormalDot) {
			continue;
		}

		const float distanceA2 = (point.localPointA - candidate.localPointA).squaredNorm();
		const float distanceB2 = (point.localPointB - candidate.localPointB).squaredNorm();
		const float distance2 = std::max(distanceA2, distanceB2);

		if (distance2 < bestDistance2) {
			bestDistance2 = distance2;
			bestIndex = i;
		}
	}

	return bestIndex;
}

inline int contactPairPointLimit(const Simulation& sim, int bodyA, int bodyB) {
	const int shapeLimit = contactBodyUsesCapsule(sim, bodyA) || contactBodyUsesCapsule(sim, bodyB) ? 2 : 4;
	return std::min(sim.collision.maxPointsPerManifold, shapeLimit);
}

// Prefer appending; when full, replace only a shallower unmatched point.
inline int choosePointSlotForInsert(const Simulation& sim, const Contact& contact) {
	const ContactManifold& manifold = sim.data.manifolds[contact.manifoldIndex];
	const int pointLimit = contactPairPointLimit(sim, manifold.bodyA, manifold.bodyB);
	const int pointCount = manifold.points.size();
	if (pointCount < pointLimit) {
		return pointCount;
	}

	float shallowestSeparation = contact.separation;
	int shallowestUnmatchedIndex = -1;
	for (int i = 0; i < pointCount; ++i) {
		const CachedContactPoint& point = manifold.points[i];
		if (!point.matchedThisFrame && point.separation >= shallowestSeparation) {
			shallowestSeparation = point.separation;
			shallowestUnmatchedIndex = i;
		}
	}

	return shallowestUnmatchedIndex;
}

// Give a generated contact persistent memory before contact preparation.
inline void updateNewContactFromCache(Simulation& sim, Contact& contact) {
	int manifoldIndex = findManifold(sim, contact);
	if (manifoldIndex < 0) {
		manifoldIndex = createManifold(sim, contact);
	}
	contact.manifoldIndex = manifoldIndex;

	ContactManifold& manifold = sim.data.manifolds[manifoldIndex];
	manifold.muStatic = contact.muStatic;
	manifold.muDynamic = contact.muDynamic;
	manifold.restitution = contact.restitution;

	// Try to let the new contact inherit cached impulse memory from the
	// nearest compatible point in this manifold.
	CachedContactPoint candidate = makeCachedContactPoint(sim, contact);
	const int matchedPointIndex = findMatchingPoint(sim, contact, candidate);
	if (matchedPointIndex >= 0) {
		CachedContactPoint& point = manifold.points[matchedPointIndex];
		const float cachedNormalImpulse = point.normalImpulse;

		// The generated contact is the current-frame geometry source of truth.
		// Keep only the cached solver memory; if the old point is still a distinct
		// valid contact, it remains unmatched and can be refreshed/appended later.
		point = candidate;
		point.normalImpulse = cachedNormalImpulse;

		contact.normalImpulse = cachedNormalImpulse * sim.settings.warmStartFactor;
		contact.pointIndex = matchedPointIndex;
		return;
	}

	const int insertIndex = choosePointSlotForInsert(sim, contact);
	if (insertIndex < 0) {
		// A full cache removes history, not current-frame friction participation.
		contact.normalImpulse = 0.0f;
		contact.pointIndex = -1;
		return;
	}

	// This is a brand-new manifold point, so it should not inherit any cached
	// normal impulse.
	candidate.normalImpulse = 0.0f;

	if (insertIndex == static_cast<int>(manifold.points.size())) {
		manifold.points.push_back(candidate);
	} else {
		manifold.points[insertIndex] = candidate;
	}

	contact.normalImpulse = 0.0f;
	contact.pointIndex = insertIndex;
}

// Recover still-valid manifold points that narrow phase did not emit.
inline void appendStillValidCachedContacts(Simulation& sim) {
	// Add cached points that collision detection did not emit this frame but
	// that are still close enough to help manifold stability.
	for (int manifoldIndex = 0; manifoldIndex < static_cast<int>(sim.data.manifolds.size()); ++manifoldIndex) {
		ContactManifold& manifold = sim.data.manifolds[manifoldIndex];
		for (int pointIndex = 0; pointIndex < static_cast<int>(manifold.points.size()); ++pointIndex) {
			CachedContactPoint& point = manifold.points[pointIndex];
			// Generated contacts were processed first. If one already claimed
			// this cached point, it is already represented in the solver input.
			if (point.matchedThisFrame) {
				continue;
			}

			Contact contact;
			if (refreshCachedContactPoint(sim, manifoldIndex, pointIndex, contact)) {
				sim.collision.contacts.push_back(contact);
			} else {
				point.normalImpulse = 0.0f;
			}
		}
	}
}

// Friction patches only share contacts with effectively identical material coefficients.
inline bool sameFrictionCoefficients(
	const Collision& collision, const CachedFrictionPatch& patch, const Contact& contact) {
	const float frictionEps = collision.frictionPatchPositionEpsilon;
	return std::abs(patch.muStatic - contact.muStatic) <= frictionEps
		&& std::abs(patch.muDynamic - contact.muDynamic) <= frictionEps;
}

// PhysX retains or discards a strong-friction patch as one unit.
inline void validateFrictionPatchAnchors(const Simulation& sim, ContactManifold& manifold) {
	for (CachedFrictionPatch& patch : manifold.frictionPatches) {
		bool valid = !patch.broken;
		// Drop tangent memory when the two body-carried normals no longer agree.
		if (valid) {
			const Vec3 normalAWorld = normalizedOrZero(
				bodyWorldVector(sim, manifold.bodyA, patch.normalLocalA), sim.settings.minNormalizedVectorSquaredNorm);
			const Vec3 normalBWorld = normalizedOrZero(
				bodyWorldVector(sim, manifold.bodyB, patch.normalLocalB), sim.settings.minNormalizedVectorSquaredNorm);
			valid = normalAWorld.squaredNorm() > 0.0f && normalBWorld.squaredNorm() > 0.0f
				&& dot(normalAWorld, normalBWorld) > sim.collision.minFrictionPatchNormalDot;
			for (int anchorIndex = 0; valid && anchorIndex < patch.anchorCount; ++anchorIndex) {
				valid = refreshCachedFrictionAnchor(sim, manifold, patch, anchorIndex, normalAWorld);
			}
		}

		if (!valid) {
			patch.anchorCount = 0;
		}
		patch.broken = false;
	}
}

// A patch can be reused only if its normal and friction coefficients still match.
inline int findFrictionPatch(const Simulation& sim, const Contact& contact) {
	const ContactManifold& manifold = sim.data.manifolds[contact.manifoldIndex];
	const Vec3 normalWorld = normalizedOrZero(contact.normalWorld, sim.settings.minNormalizedVectorSquaredNorm);
	for (int patchIndex = 0; patchIndex < static_cast<int>(manifold.frictionPatches.size()); ++patchIndex) {
		const CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
		const Vec3 patchNormalWorld = normalizedOrZero(
			bodyWorldVector(sim, manifold.bodyA, patch.normalLocalA), sim.settings.minNormalizedVectorSquaredNorm);
		const bool normalMatches = dot(normalWorld, patchNormalWorld) >= sim.collision.minFrictionPatchNormalDot;
		const bool frictionMatches = sameFrictionCoefficients(sim.collision, patch, contact);
		if (normalMatches && frictionMatches) {
			return patchIndex;
		}
	}

	return -1;
}

// A contact that matches no existing patch starts a new friction patch.
inline int createFrictionPatch(Simulation& sim, const Contact& contact) {
	ContactManifold& manifold = sim.data.manifolds[contact.manifoldIndex];
	CachedFrictionPatch patch;
	patch.normalLocalA = normalizedOrZero(
		bodyLocalVector(sim, manifold.bodyA, contact.normalWorld), sim.settings.minNormalizedVectorSquaredNorm);
	patch.normalLocalB = normalizedOrZero(
		bodyLocalVector(sim, manifold.bodyB, contact.normalWorld), sim.settings.minNormalizedVectorSquaredNorm);
	patch.muStatic = contact.muStatic;
	patch.muDynamic = contact.muDynamic;
	manifold.frictionPatches.push_back(patch);
	return static_cast<int>(manifold.frictionPatches.size()) - 1;
}

// Keep well-spaced persistent anchors; otherwise rebuild the widest pair.
inline void updateFrictionPatchAnchors(Simulation& sim, int manifoldIndex, int patchIndex) {
	CachedFrictionPatch& patch = sim.data.manifolds[manifoldIndex].frictionPatches[patchIndex];
	const auto& contactIndices = sim.collision.patchContactIndices[patchIndex];
	const auto& contacts = sim.collision.contacts;
	patch.contactCount = static_cast<int>(contactIndices.size());
	if (contactIndices.empty())
		return;
	if (patch.anchorCount == 2) {
		const float distance = (patch.anchorPointAWorld[0] - patch.anchorPointAWorld[1]).squaredNorm();
		Vec3 minimum = contacts[contactIndices.front()].pointAWorld;
		Vec3 maximum = minimum;
		for (int contactIndex : contactIndices) {
			minimum = minimum.cwiseMin(contacts[contactIndex].pointAWorld);
			maximum = maximum.cwiseMax(contacts[contactIndex].pointAWorld);
		}
		if (sim.collision.frictionAnchorReuseScale * distance >= (maximum - minimum).squaredNorm())
			return;
		patch.anchorCount = 0;
	}
	int count = patch.anchorCount;
	const float duplicateDistance2 = sim.collision.frictionAnchorDuplicateDistanceSquared;
	float anchorDistance2 = 0.0f;
	for (int contactIndex : contactIndices) {
		const Contact& contact = contacts[contactIndex];
		if (count == 0) {
			setFrictionAnchor(sim, patch, count++, contact);
			continue;
		}
		if (count == 1) {
			anchorDistance2 = (contact.pointAWorld - patch.anchorPointAWorld[0]).squaredNorm();
			if (anchorDistance2 > duplicateDistance2)
				setFrictionAnchor(sim, patch, count++, contact);
			continue;
		}
		const float distance0 = (contact.pointAWorld - patch.anchorPointAWorld[0]).squaredNorm();
		const float distance1 = (contact.pointAWorld - patch.anchorPointAWorld[1]).squaredNorm();
		if (distance0 > distance1 && distance0 > anchorDistance2) {
			setFrictionAnchor(sim, patch, 1, contact);
			anchorDistance2 = distance0;
		} else if (distance1 >= distance0 && distance1 > anchorDistance2) {
			setFrictionAnchor(sim, patch, 0, contact);
			anchorDistance2 = distance1;
		}
	}
	patch.anchorCount = count;
}

// Assign contacts to compatible patches, then rebuild each patch's representative anchors.
inline void updateFrictionPatches(Simulation& sim) {
	auto& contacts = sim.collision.contacts;
	for (ContactManifold& manifold : sim.data.manifolds) {
		validateFrictionPatchAnchors(sim, manifold);
	}

	auto& manifoldContactIndices = sim.collision.manifoldContactIndices;
	manifoldContactIndices.resize(sim.data.manifolds.size());
	for (auto& indices : manifoldContactIndices)
		indices.clear();
	for (int i = 0; i < static_cast<int>(contacts.size()); ++i)
		manifoldContactIndices[contacts[i].manifoldIndex].push_back(i);

	for (int manifoldIndex = 0; manifoldIndex < static_cast<int>(sim.data.manifolds.size()); ++manifoldIndex) {
		const ContactManifold& manifold = sim.data.manifolds[manifoldIndex];
		auto& patchContactIndices = sim.collision.patchContactIndices;
		if (patchContactIndices.size() < manifold.frictionPatches.size()) {
			patchContactIndices.resize(manifold.frictionPatches.size());
		}
		for (auto& indices : patchContactIndices) {
			indices.clear();
		}

		for (int contactIndex : manifoldContactIndices[manifoldIndex]) {
			Contact& contact = contacts[contactIndex];
			int patchIndex = findFrictionPatch(sim, contact);
			if (patchIndex < 0) {
				patchIndex = createFrictionPatch(sim, contact);
				if (patchContactIndices.size() < manifold.frictionPatches.size()) {
					patchContactIndices.emplace_back();
				}
			}

			contact.patchIndex = patchIndex;
			patchContactIndices[patchIndex].push_back(contactIndex);
		}

		for (int patchIndex = 0; patchIndex < static_cast<int>(manifold.frictionPatches.size()); ++patchIndex) {
			updateFrictionPatchAnchors(sim, manifoldIndex, patchIndex);
		}
	}

	// Group normal rows by persistent patch order while preserving point order.
	std::stable_sort(contacts.begin(), contacts.end(), [](const Contact& a, const Contact& b) {
		if (a.manifoldIndex != b.manifoldIndex) {
			return a.manifoldIndex < b.manifoldIndex;
		}
		return a.patchIndex < b.patchIndex;
	});
}

// PhysX keeps the deepest point, the farthest point, then the two side extremes.
inline const std::vector<int>& chooseReducedContactIndices(Simulation& sim) {
	const auto& contacts = sim.collision.contacts;
	const auto& candidateIndices = sim.collision.pairContactIndices;
	const Contact& firstContact = contacts[candidateIndices.front()];
	const int targetCount = contactPairPointLimit(sim, firstContact.bodyA, firstContact.bodyB);
	if (static_cast<int>(candidateIndices.size()) <= targetCount) {
		return candidateIndices;
	}
	auto& selected = sim.collision.selectedContactIndices;
	selected.clear();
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
			if (distanceToDeepest2 > distanceToFarthest2 && contacts[candidateIndex].separation < farthestSeparation) {
				clusteredIndex = candidateIndex;
			}
		}
		selected[1] = clusteredIndex;
		return selected;
	}

	const Vec3 baseline = contacts[farthestIndex].pointBWorld - contacts[deepestIndex].pointBWorld;
	const Vec3 normalWorld =
		normalizedOrZero(contacts[deepestIndex].normalWorld, sim.settings.minNormalizedVectorSquaredNorm);
	Vec3 sideAxis = normalizedOrZero(cross(baseline, normalWorld), sim.settings.minNormalizedVectorSquaredNorm);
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
		const Vec3 offset = contacts[candidateIndex].pointBWorld - contacts[deepestIndex].pointBWorld;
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
			const Vec3 offset = contacts[candidateIndex].pointBWorld - contacts[deepestIndex].pointBWorld;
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
inline void reduceContactRows(Simulation& sim) {
	auto& contacts = sim.collision.contacts;
	sim.collision.reducedContacts.clear();
	sim.collision.reducedContacts.reserve(contacts.size());
	auto& grouped = sim.collision.grouped;
	grouped.assign(contacts.size(), false);

	for (int firstIndex = 0; firstIndex < static_cast<int>(contacts.size()); ++firstIndex) {
		if (grouped[firstIndex]) {
			continue;
		}

		auto& candidateIndices = sim.collision.pairContactIndices;
		candidateIndices.clear();
		for (int contactIndex = firstIndex; contactIndex < static_cast<int>(contacts.size()); ++contactIndex) {
			if (!grouped[contactIndex] && contacts[firstIndex].bodyA == contacts[contactIndex].bodyA
				&& contacts[firstIndex].bodyB == contacts[contactIndex].bodyB) {
				candidateIndices.push_back(contactIndex);
				grouped[contactIndex] = true;
			}
		}

		const std::vector<int>& selectedIndices = chooseReducedContactIndices(sim);
		for (int selectedIndex : selectedIndices) {
			sim.collision.reducedContacts.push_back(contacts[selectedIndex]);
		}
	}

	contacts.swap(sim.collision.reducedContacts);
}

// Attach persistent normal/friction memory before contact preparation and solving.
inline void updateContacts(Simulation& sim) {
	reduceContactRows(sim);

	// Mark all points unmatched first. Generated contacts will claim matching
	// points, and the rest get refreshed or pruned.
	for (ContactManifold& manifold : sim.data.manifolds) {
		for (CachedContactPoint& point : manifold.points) {
			point.matchedThisFrame = false;
		}
	}
	for (Contact& contact : sim.collision.contacts) {
		updateNewContactFromCache(sim, contact);
	}

	appendStillValidCachedContacts(sim);
	reduceContactRows(sim);
	updateFrictionPatches(sim);
}

// Contact rows write solved normal memory back to persistent points.
inline void writeBackSolvedContactImpulses(Simulation& sim) {
	for (const Contact& contact : sim.collision.contacts) {
		if (contact.pointIndex < 0) {
			continue;
		}

		assert(contact.manifoldIndex >= 0 && contact.manifoldIndex < static_cast<int>(sim.data.manifolds.size()));

		ContactManifold& manifold = sim.data.manifolds[contact.manifoldIndex];
		assert(contact.pointIndex < static_cast<int>(manifold.points.size()));

		CachedContactPoint& point = manifold.points[contact.pointIndex];
		point.normalImpulse = contact.normalImpulse;
		point.separation = contact.separation;
		point.restDistance = contact.restDistance;

		point.pointAWorld = contact.pointAWorld;
		point.normalLocalB = normalizedOrZero(
			bodyLocalVector(sim, manifold.bodyB, contact.normalWorld), sim.settings.minNormalizedVectorSquaredNorm);
	}
}

// Strong-friction rows overwrite anchor tangent memory after the friction solve.
inline void writeBackSolvedFrictionAnchorImpulses(Simulation& sim) {
	for (const ContactConstraint& group : sim.scratch.constraints.contacts) {
		CachedFrictionPatch& patch = sim.data.manifolds[group.manifoldIndex].frictionPatches[group.patchIndex];
		patch.broken = false;
		for (int a = 0; a < patch.anchorCount; ++a) {
			patch.broken = patch.broken || group.frictionBroken[a];
			patch.anchorImpulseWorld[a] = frictionImpulseWorld(group, a);
		}
	}
}

// Anything not matched or refreshed this frame is no longer trusted.
inline void pruneStaleManifolds(Simulation& sim) {
	for (ContactManifold& manifold : sim.data.manifolds) {
		manifold.frictionPatches.erase(
			std::remove_if(manifold.frictionPatches.begin(),
				manifold.frictionPatches.end(),
				[](const CachedFrictionPatch& patch) { return patch.contactCount == 0 || patch.anchorCount == 0; }),
			manifold.frictionPatches.end());

		manifold.points.erase(std::remove_if(manifold.points.begin(),
								  manifold.points.end(),
								  [](const CachedContactPoint& point) { return !point.matchedThisFrame; }),
			manifold.points.end());
	}

	sim.data.manifolds.erase(std::remove_if(sim.data.manifolds.begin(),
								 sim.data.manifolds.end(),
								 [](const ContactManifold& manifold) { return manifold.points.empty(); }),
		sim.data.manifolds.end());
}

// Save solved impulses for the next frame and discard stale cache entries.
inline void finishContactFrame(Simulation& sim) {
	for (const ContactConstraint& group : sim.scratch.constraints.contacts) {
		for (int i = 0; i < static_cast<int>(group.contactIndices.size()); ++i) {
			sim.collision.contacts[group.contactIndices[i]].normalImpulse = group.normalImpulse[i];
		}
	}
	writeBackSolvedContactImpulses(sim);
	writeBackSolvedFrictionAnchorImpulses(sim);
	pruneStaleManifolds(sim);
	// Publish the solved list by handing over its storage.
	sim.data.contacts.swap(sim.collision.contacts);
	sim.collision.contacts.clear();
	for (Contact& contact : sim.data.contacts) {
		contact.manifoldIndex = contact.pointIndex = contact.patchIndex = -1;
	}
}

}  // namespace nanophysx
