#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "contact.h"
#include "types.h"

namespace nanophysx {

// Generate fresh contact points from body pairs and collision geometry.
// Each point includes both witnesses, its normal, separation and combined material.
// Manifold history and solver preparation happen after generation.

// Shared geometry and contact helpers.

inline Vec3 convexCoreSupportWorld(const Body& shape, const Transform3& shapePoseWorld, const Vec3& directionWorld) {
	const Vec3 directionLocal = rotate(shapePoseWorld.q.conjugate(), directionWorld);
	Vec3 supportLocal;
	if (shape.coreType == CollisionShapeType::Segment) {
		supportLocal = Vec3(0.0f, 0.0f, directionLocal.z() >= 0.0f ? shape.halfLength : -shape.halfLength);
	} else {
		supportLocal = Vec3(directionLocal.x() >= 0.0f ? shape.halfExtents.x() : -shape.halfExtents.x(),
			directionLocal.y() >= 0.0f ? shape.halfExtents.y() : -shape.halfExtents.y(),
			directionLocal.z() >= 0.0f ? shape.halfExtents.z() : -shape.halfExtents.z());
	}
	return transformPoint(shapePoseWorld, supportLocal);
}

inline void appendContactCandidate(
	Collision& collision, const Vec3& pointA, const Vec3& pointB, const Vec3& normal, float contactDistance) {
	Contact candidate;
	candidate.pointAWorld = pointA;
	candidate.pointBWorld = pointB;
	candidate.normalWorld = normal;
	candidate.separation = dot(pointA - pointB, normal);
	if (candidate.separation > contactDistance + collision.convexFaceTolerance) {
		return;
	}
	for (const Contact& existing : collision.candidates) {
		if ((0.5f * (candidate.pointAWorld + candidate.pointBWorld)
				- 0.5f * (existing.pointAWorld + existing.pointBWorld))
				.squaredNorm()
			<= collision.convexDistanceTolerance * collision.convexDistanceTolerance) {
			return;
		}
	}
	collision.candidates.push_back(candidate);
}

inline void appendSingleWitnessCandidate(Collision& collision, float contactDistance) {
	appendContactCandidate(collision,
		collision.witnessPointAWorld,
		collision.witnessPointBWorld,
		collision.witnessNormalWorld,
		contactDistance);
}

// Ground collision.

// Convert a shape-local core point into a surface/plane contact candidate.
inline void appendLocalPoint(const Body& shape,
	const Transform3& bodyPose,
	const Vec3& localPoint,
	const Vec3& normal,
	float offset,
	float contactDistance,
	Collision& collision) {
	const Vec3 surfacePoint = transformPoint(bodyPose, localPoint) - normal * shape.margin;
	const float separation = dot(surfacePoint, normal) - offset;
	if (separation >= contactDistance) {
		return;
	}
	const Vec3 groundPoint = surfacePoint - normal * separation;
	appendContactCandidate(collision, surfacePoint, groundPoint, normal, contactDistance);
}

inline void generateConvexPlaneContactCandidates(const Body& shapeA,
	const Transform3& bodyPoseA,
	const Vec3& normal,
	float offset,
	float contactDistance,
	Collision& collision) {
	const Vec3 corePoint = convexCoreSupportWorld(shapeA, bodyPoseA, -normal);
	const Vec3 pointA = corePoint - normal * shapeA.margin;
	const float separation = dot(pointA, normal) - offset;
	if (separation > contactDistance) {
		return;
	}

	if (shapeA.coreType == CollisionShapeType::Segment) {
		appendLocalPoint(
			shapeA, bodyPoseA, Vec3(0.0f, 0.0f, shapeA.halfLength), normal, offset, contactDistance, collision);
		appendLocalPoint(
			shapeA, bodyPoseA, Vec3(0.0f, 0.0f, -shapeA.halfLength), normal, offset, contactDistance, collision);
		return;
	}

	// Test all eight vertices, preserving the original bottom-face winding.
	const std::array<Vec3, 8> vertexSigns = {Vec3(1, 1, -1),
		Vec3(-1, 1, -1),
		Vec3(-1, -1, -1),
		Vec3(1, -1, -1),
		Vec3(1, 1, 1),
		Vec3(-1, 1, 1),
		Vec3(-1, -1, 1),
		Vec3(1, -1, 1)};
	for (const Vec3& signs : vertexSigns) {
		appendLocalPoint(
			shapeA, bodyPoseA, signs.cwiseProduct(shapeA.halfExtents), normal, offset, contactDistance, collision);
	}
}

// Capsule-capsule collision.

inline void closestPointsOnSegments(const SolverSettings& settings,
	const Vec3& a0,
	const Vec3& a1,
	const Vec3& b0,
	const Vec3& b1,
	Vec3& pointA,
	Vec3& pointB) {
	const Vec3 directionA = a1 - a0;
	const Vec3 directionB = b1 - b0;
	const Vec3 startDelta = a0 - b0;
	const float lengthA2 = dot(directionA, directionA);
	const float lengthB2 = dot(directionB, directionB);
	const float directionsDot = dot(directionA, directionB);
	const float directionAStart = dot(directionA, startDelta);
	const float directionBStart = dot(directionB, startDelta);
	float parameterA = 0.0f;
	float parameterB = 0.0f;

	if (lengthA2 > settings.minNormalizedVectorSquaredNorm) {
		const float denominator = lengthA2 * lengthB2 - directionsDot * directionsDot;
		if (lengthB2 > settings.minNormalizedVectorSquaredNorm
			&& denominator > settings.minNormalizedVectorSquaredNorm) {
			parameterA =
				std::clamp((directionsDot * directionBStart - directionAStart * lengthB2) / denominator, 0.0f, 1.0f);
		}
	}
	if (lengthB2 > settings.minNormalizedVectorSquaredNorm) {
		parameterB = std::clamp((directionsDot * parameterA + directionBStart) / lengthB2, 0.0f, 1.0f);
	}
	if (lengthA2 > settings.minNormalizedVectorSquaredNorm) {
		parameterA = std::clamp((directionsDot * parameterB - directionAStart) / lengthA2, 0.0f, 1.0f);
	}
	pointA = a0 + parameterA * directionA;
	pointB = b0 + parameterB * directionB;
}

inline void generateCapsuleCapsuleCandidates(const SolverSettings& settings,
	Collision& collision,
	const Body& shapeA,
	const Transform3& poseA,
	const Body& shapeB,
	const Transform3& poseB,
	float contactDistance) {
	const Vec3 a0 = transformPoint(poseA, Vec3(0.0f, 0.0f, -shapeA.halfLength));
	const Vec3 a1 = transformPoint(poseA, Vec3(0.0f, 0.0f, shapeA.halfLength));
	const Vec3 b0 = transformPoint(poseB, Vec3(0.0f, 0.0f, -shapeB.halfLength));
	const Vec3 b1 = transformPoint(poseB, Vec3(0.0f, 0.0f, shapeB.halfLength));
	const Vec3 axisA = normalizedOrZero(a1 - a0, settings.minNormalizedVectorSquaredNorm);
	const Vec3 axisB = normalizedOrZero(b1 - b0, settings.minNormalizedVectorSquaredNorm);
	const float radiusSum = shapeA.margin + shapeB.margin;
	const int startCount = static_cast<int>(collision.candidates.size());

	if (std::abs(dot(axisA, axisB)) > collision.capsuleParallelThreshold) {
		const Vec3 axis = axisA;
		const std::array<std::array<Vec3, 2>, 2> endpoints = {std::array<Vec3, 2>{a0, a1}, std::array<Vec3, 2>{b0, b1}};
		// Project each endpoint onto the other capsule's actual centerline.
		for (int side = 0; side < 2; ++side) {
			const auto& target = endpoints[1 - side];
			const Vec3 segmentDirection = target[1] - target[0];
			const float segmentLengthSquared = segmentDirection.squaredNorm();
			for (const Vec3& endpoint : endpoints[side]) {
				const float parameter = dot(endpoint - target[0], segmentDirection) / segmentLengthSquared;
				if (parameter < 0.0f || parameter > 1.0f) {
					continue;
				}
				const Vec3 projected = target[0] + parameter * segmentDirection;
				const Vec3 coreA = side == 0 ? endpoint : projected;
				const Vec3 coreB = side == 0 ? projected : endpoint;
				Vec3 normal = normalizedOrZero(coreA - coreB, settings.minNormalizedVectorSquaredNorm);
				if (normal.squaredNorm() <= settings.minNormalizedVectorSquaredNorm) {
					Vec3 centerDelta = poseA.p - poseB.p;
					centerDelta -= axis * dot(centerDelta, axis);
					normal = normalizedOrZero(centerDelta, settings.minNormalizedVectorSquaredNorm);
				}
				if (normal.squaredNorm() <= settings.minNormalizedVectorSquaredNorm) {
					const Vec3 helper = std::abs(axis.x()) < collision.basisReferenceAxisThreshold
						? Vec3(1.0f, 0.0f, 0.0f)
						: Vec3(0.0f, 1.0f, 0.0f);
					normal = normalizedOrZero(cross(axis, helper), settings.minNormalizedVectorSquaredNorm);
				}
				const float coreDistance = (coreA - coreB).norm();
				if (coreDistance - radiusSum <= contactDistance) {
					appendContactCandidate(collision,
						coreA - normal * shapeA.margin,
						coreB + normal * shapeB.margin,
						normal,
						contactDistance);
				}
			}
		}
		if (static_cast<int>(collision.candidates.size()) > startCount) {
			return;
		}
	}

	Vec3 coreA;
	Vec3 coreB;
	closestPointsOnSegments(settings, a0, a1, b0, b1, coreA, coreB);
	const float coreDistance = (coreA - coreB).norm();
	if (coreDistance - radiusSum > contactDistance) {
		return;
	}
	Vec3 normal = coreDistance > collision.convexDistanceTolerance
		? (coreA - coreB) / coreDistance
		: normalizedOrZero(poseA.p - poseB.p, settings.minNormalizedVectorSquaredNorm);
	if (normal.squaredNorm() <= settings.minNormalizedVectorSquaredNorm) {
		const Vec3 helper = std::abs(axisA.x()) < collision.basisReferenceAxisThreshold ? Vec3(1.0f, 0.0f, 0.0f)
																						: Vec3(0.0f, 1.0f, 0.0f);
		normal = axisA.squaredNorm() > settings.minNormalizedVectorSquaredNorm
			? normalizedOrZero(cross(axisA, helper), settings.minNormalizedVectorSquaredNorm)
			: Vec3(1.0f, 0.0f, 0.0f);
	}
	appendContactCandidate(
		collision, coreA - normal * shapeA.margin, coreB + normal * shapeB.margin, normal, contactDistance);
}

// GJK/EPA convex collision: capsule-box and box-box.

// Minkowski support shared by GJK and EPA.
inline Vec3 convexMinkowskiSupport(const Body& shapeA,
	const Transform3& poseA,
	const Body& shapeB,
	const Transform3& poseB,
	const Vec3& directionWorld,
	Vec3& pointA,
	Vec3& pointB) {
	pointA = convexCoreSupportWorld(shapeA, poseA, directionWorld);
	pointB = convexCoreSupportWorld(shapeB, poseB, -directionWorld);
	return pointA - pointB;
}

// GJK: simplex reduction, closest points and core distance.

inline bool solveClosestAffinePoint(const SolverSettings& settings,
	const Collision& collision,
	int mask,
	std::array<float, 4>& weights,
	Vec3& closestPoint) {
	std::array<int, 4> indices = {0, 0, 0, 0};
	int count = 0;
	for (int index = 0; index < collision.simplexCount; ++index) {
		if (mask & (1 << index)) {
			indices[count++] = index;
		}
	}

	weights = {0.0f, 0.0f, 0.0f, 0.0f};
	if (count == 1) {
		weights[indices[0]] = 1.0f;
		closestPoint = collision.simplexPoint[indices[0]];
		return true;
	}

	const Vec3 base = collision.simplexPoint[indices[0]];
	Mat3 gram = Mat3::Zero();
	Vec3 rhs = Vec3::Zero();
	for (int row = 0; row < count - 1; ++row) {
		const Vec3 rowDirection = collision.simplexPoint[indices[row + 1]] - base;
		rhs(row) = -dot(rowDirection, base);
		for (int column = 0; column < count - 1; ++column) {
			const Vec3 columnDirection = collision.simplexPoint[indices[column + 1]] - base;
			gram(row, column) = dot(rowDirection, columnDirection);
		}
	}

	// Remove edge length from the determinant tests and the coordinate solve.
	const float gramScale = gram.diagonal().maxCoeff();
	if (gramScale == 0.0f) {
		return false;
	}
	gram /= gramScale;
	rhs /= gramScale;

	Vec3 coordinates = Vec3::Zero();
	if (count == 2) {
		if (gram(0, 0) <= settings.minMatrixDeterminant) {
			return false;
		}
		coordinates(0) = rhs(0) / gram(0, 0);
	} else if (count == 3) {
		const float determinant = gram(0, 0) * gram(1, 1) - gram(0, 1) * gram(1, 0);
		if (determinant <= settings.minMatrixDeterminant) {
			return false;
		}
		coordinates(0) = (rhs(0) * gram(1, 1) - gram(0, 1) * rhs(1)) / determinant;
		coordinates(1) = (gram(0, 0) * rhs(1) - rhs(0) * gram(1, 0)) / determinant;
	} else {
		const float determinant = gram.determinant();
		if (determinant <= settings.minMatrixDeterminant) {
			return false;
		}
		coordinates = gram.inverse() * rhs;
	}

	float baseWeight = 1.0f;
	for (int index = 0; index < count - 1; ++index) {
		weights[indices[index + 1]] = coordinates(index);
		baseWeight -= coordinates(index);
	}
	weights[indices[0]] = baseWeight;

	float weightSum = 0.0f;
	for (int index = 0; index < collision.simplexCount; ++index) {
		if (weights[index] < -collision.convexFaceTolerance) {
			return false;
		}
		weights[index] = std::max(weights[index], 0.0f);
		weightSum += weights[index];
	}
	if (weightSum <= collision.convexFaceTolerance) {
		return false;
	}

	closestPoint = Vec3::Zero();
	for (int index = 0; index < collision.simplexCount; ++index) {
		weights[index] /= weightSum;
		closestPoint += weights[index] * collision.simplexPoint[index];
	}
	return true;
}

inline Vec3 reduceGjkSimplex(const SolverSettings& settings, Collision& collision) {
	float bestDistanceSquared = std::numeric_limits<float>::max();
	std::array<float, 4> bestWeights = {0.0f, 0.0f, 0.0f, 0.0f};
	Vec3 bestPoint = Vec3::Zero();

	for (int mask = 1; mask < (1 << collision.simplexCount); ++mask) {
		std::array<float, 4> weights;
		Vec3 closestPoint;
		if (!solveClosestAffinePoint(settings, collision, mask, weights, closestPoint)) {
			continue;
		}
		const float distanceSquared = closestPoint.squaredNorm();
		if (distanceSquared < bestDistanceSquared) {
			bestDistanceSquared = distanceSquared;
			bestWeights = weights;
			bestPoint = closestPoint;
		}
	}

	// Selected points move only toward the front, preserving their order.
	int count = 0;
	for (int index = 0; index < collision.simplexCount; ++index) {
		if (bestWeights[index] > collision.convexFaceTolerance) {
			collision.simplexPoint[count] = collision.simplexPoint[index];
			collision.simplexPointAWorld[count] = collision.simplexPointAWorld[index];
			collision.simplexPointBWorld[count] = collision.simplexPointBWorld[index];
			collision.simplexWeight[count] = bestWeights[index];
			++count;
		}
	}
	if (count == 0) {
		int closestIndex = 0;
		for (int index = 1; index < collision.simplexCount; ++index) {
			if (collision.simplexPoint[index].squaredNorm() < collision.simplexPoint[closestIndex].squaredNorm()) {
				closestIndex = index;
			}
		}
		collision.simplexPoint[0] = collision.simplexPoint[closestIndex];
		collision.simplexPointAWorld[0] = collision.simplexPointAWorld[closestIndex];
		collision.simplexPointBWorld[0] = collision.simplexPointBWorld[closestIndex];
		collision.simplexWeight[0] = 1.0f;
		count = 1;
		bestPoint = collision.simplexPoint[0];
	}
	collision.simplexCount = count;
	return bestPoint;
}

inline void computeGjkWitnessPoints(Collision& collision) {
	collision.gjkPointAWorld = Vec3::Zero();
	collision.gjkPointBWorld = Vec3::Zero();
	float weightSum = 0.0f;
	for (int index = 0; index < collision.simplexCount; ++index) {
		collision.gjkPointAWorld += collision.simplexWeight[index] * collision.simplexPointAWorld[index];
		collision.gjkPointBWorld += collision.simplexWeight[index] * collision.simplexPointBWorld[index];
		weightSum += collision.simplexWeight[index];
	}
	if (weightSum > collision.convexFaceTolerance) {
		collision.gjkPointAWorld /= weightSum;
		collision.gjkPointBWorld /= weightSum;
	}
}

inline void computeGjkDistance(const SolverSettings& settings,
	const Body& shapeA,
	const Transform3& poseA,
	const Body& shapeB,
	const Transform3& poseB,
	Collision& collision) {
	Vec3 direction = poseA.p - poseB.p;
	if (direction.squaredNorm() <= settings.minNormalizedVectorSquaredNorm) {
		direction = Vec3(1.0f, 0.0f, 0.0f);
	}

	collision.simplexPoint[0] = convexMinkowskiSupport(
		shapeA, poseA, shapeB, poseB, direction, collision.simplexPointAWorld[0], collision.simplexPointBWorld[0]);
	collision.simplexWeight[0] = 1.0f;
	collision.simplexCount = 1;
	Vec3 closest = collision.simplexPoint[0];

	for (int iteration = 0; iteration < collision.gjkMaxIterations; ++iteration) {
		const float distanceSquared = closest.squaredNorm();
		if (distanceSquared <= collision.convexDistanceTolerance * collision.convexDistanceTolerance
			|| collision.simplexCount == static_cast<int>(collision.simplexPoint.size())) {
			break;
		}

		Vec3 pointA, pointB;
		const Vec3 support = convexMinkowskiSupport(shapeA, poseA, shapeB, poseB, -closest, pointA, pointB);
		bool duplicate = false;
		for (int index = 0; index < collision.simplexCount; ++index) {
			duplicate = duplicate
				|| (support - collision.simplexPoint[index]).squaredNorm()
					<= collision.convexDistanceTolerance * collision.convexDistanceTolerance;
		}
		const float progress = distanceSquared - dot(closest, support);
		const float progressTolerance =
			collision.convexDistanceTolerance * std::max(std::sqrt(distanceSquared), collision.convexDistanceTolerance);
		if (duplicate || progress <= progressTolerance) {
			break;
		}

		collision.simplexPoint[collision.simplexCount] = support;
		collision.simplexPointAWorld[collision.simplexCount] = pointA;
		collision.simplexPointBWorld[collision.simplexCount] = pointB;
		++collision.simplexCount;
		closest = reduceGjkSimplex(settings, collision);
	}

	computeGjkWitnessPoints(collision);
	// A full reduced tetrahedron encloses the origin despite witness roundoff.
	collision.gjkDistance = collision.simplexCount == static_cast<int>(collision.simplexPoint.size())
		? 0.0f
		: (collision.gjkPointAWorld - collision.gjkPointBWorld).norm();
}

// EPA: initial polytope, face expansion and core penetration.

inline bool tetrahedronContainsOrigin(const SolverSettings& settings,
	const Collision& collision,
	const std::vector<Vec3>& vertices,
	int a,
	int b,
	int c,
	int d,
	float& minimumWeight) {
	Mat3 basis;
	basis.col(0) = vertices[b] - vertices[a];
	basis.col(1) = vertices[c] - vertices[a];
	basis.col(2) = vertices[d] - vertices[a];
	const float lengthScale = std::max({basis.col(0).norm(), basis.col(1).norm(), basis.col(2).norm()});
	if (lengthScale == 0.0f) {
		return false;
	}
	basis /= lengthScale;
	if (std::abs(basis.determinant()) <= settings.minMatrixDeterminant) {
		return false;
	}
	const Vec3 coordinates = basis.inverse() * (-vertices[a] / lengthScale);
	const float weightA = 1.0f - coordinates.x() - coordinates.y() - coordinates.z();
	minimumWeight = std::min(std::min(weightA, coordinates.x()), std::min(coordinates.y(), coordinates.z()));
	return minimumWeight >= -collision.convexFaceTolerance;
}

inline void appendUniqueSupport(Collision& collision,
	const Body& shapeA,
	const Transform3& poseA,
	const Body& shapeB,
	const Transform3& poseB,
	const Vec3& direction) {
	Vec3 pointA, pointB;
	const Vec3 support = convexMinkowskiSupport(shapeA, poseA, shapeB, poseB, direction, pointA, pointB);
	for (const Vec3& vertex : collision.epaSeedPoint) {
		if ((support - vertex).squaredNorm() <= collision.convexDistanceTolerance * collision.convexDistanceTolerance) {
			return;
		}
	}
	collision.epaSeedPoint.push_back(support);
	collision.epaSeedPointAWorld.push_back(pointA);
	collision.epaSeedPointBWorld.push_back(pointB);
}

inline bool selectInitialEpaTetrahedron(const SolverSettings& settings,
	const Collision& collision,
	const std::vector<Vec3>& candidates,
	std::array<int, 4>& tetrahedron) {
	float bestMinimumWeight = -std::numeric_limits<float>::max();
	bool found = false;
	// Tetrahedron IDs and the subtracted loop bounds are signed.
	const int candidateCount = candidates.size();
	for (int a = 0; a < candidateCount - 3; ++a) {
		for (int b = a + 1; b < candidateCount - 2; ++b) {
			for (int c = b + 1; c < candidateCount - 1; ++c) {
				for (int d = c + 1; d < candidateCount; ++d) {
					float minimumWeight = 0.0f;
					if (tetrahedronContainsOrigin(settings, collision, candidates, a, b, c, d, minimumWeight)
						&& minimumWeight > bestMinimumWeight) {
						bestMinimumWeight = minimumWeight;
						tetrahedron = {a, b, c, d};
						found = true;
					}
				}
			}
		}
	}
	return found;
}

inline bool buildInitialEpaVertices(const SolverSettings& settings,
	const Body& shapeA,
	const Transform3& poseA,
	const Body& shapeB,
	const Transform3& poseB,
	Collision& collision) {
	collision.epaSeedPoint.clear();
	collision.epaSeedPointAWorld.clear();
	collision.epaSeedPointBWorld.clear();
	collision.epaPoint.clear();
	collision.epaPointAWorld.clear();
	collision.epaPointBWorld.clear();
	for (int index = 0; index < collision.simplexCount; ++index) {
		collision.epaSeedPoint.push_back(collision.simplexPoint[index]);
		collision.epaSeedPointAWorld.push_back(collision.simplexPointAWorld[index]);
		collision.epaSeedPointBWorld.push_back(collision.simplexPointBWorld[index]);
	}

	const std::array<Vec3, 6> worldDirections = {Vec3(1.0f, 0.0f, 0.0f),
		Vec3(-1.0f, 0.0f, 0.0f),
		Vec3(0.0f, 1.0f, 0.0f),
		Vec3(0.0f, -1.0f, 0.0f),
		Vec3(0.0f, 0.0f, 1.0f),
		Vec3(0.0f, 0.0f, -1.0f)};
	for (const Vec3& direction : worldDirections) {
		appendUniqueSupport(collision, shapeA, poseA, shapeB, poseB, direction);
	}
	const std::array<Vec3, 8> diagonalDirections = {Vec3(1.0f, 1.0f, 1.0f),
		Vec3(1.0f, 1.0f, -1.0f),
		Vec3(1.0f, -1.0f, 1.0f),
		Vec3(1.0f, -1.0f, -1.0f),
		Vec3(-1.0f, 1.0f, 1.0f),
		Vec3(-1.0f, 1.0f, -1.0f),
		Vec3(-1.0f, -1.0f, 1.0f),
		Vec3(-1.0f, -1.0f, -1.0f)};
	for (const Vec3& direction : diagonalDirections) {
		appendUniqueSupport(collision, shapeA, poseA, shapeB, poseB, direction);
	}

	std::array<int, 4> tetrahedron;
	if (!selectInitialEpaTetrahedron(settings, collision, collision.epaSeedPoint, tetrahedron)) {
		const Mat3 rotationA = quatToMat3(poseA.q);
		const Mat3 rotationB = quatToMat3(poseB.q);
		for (int axis = 0; axis < 3; ++axis) {
			appendUniqueSupport(collision, shapeA, poseA, shapeB, poseB, rotationA.col(axis));
			appendUniqueSupport(collision, shapeA, poseA, shapeB, poseB, -rotationA.col(axis));
			appendUniqueSupport(collision, shapeA, poseA, shapeB, poseB, rotationB.col(axis));
			appendUniqueSupport(collision, shapeA, poseA, shapeB, poseB, -rotationB.col(axis));
		}
		if (!selectInitialEpaTetrahedron(settings, collision, collision.epaSeedPoint, tetrahedron)) {
			return false;
		}
	}

	for (int index : tetrahedron) {
		collision.epaPoint.push_back(collision.epaSeedPoint[index]);
		collision.epaPointAWorld.push_back(collision.epaSeedPointAWorld[index]);
		collision.epaPointBWorld.push_back(collision.epaSeedPointBWorld[index]);
	}
	return true;
}

inline void writeEpaWitness(const SolverSettings& settings,
	Collision& collision,
	const std::array<int, 3>& face,
	const Vec3& normal,
	float distance) {
	const Vec3& a = collision.epaPoint[face[0]];
	const Vec3& b = collision.epaPoint[face[1]];
	const Vec3& c = collision.epaPoint[face[2]];
	const Vec3 closest = normal * distance;
	const Vec3 v0 = b - a;
	const Vec3 v1 = c - a;
	const Vec3 v2 = closest - a;
	const float d00 = dot(v0, v0);
	const float d01 = dot(v0, v1);
	const float d11 = dot(v1, v1);
	const float d20 = dot(v2, v0);
	const float d21 = dot(v2, v1);
	const float denominator = d00 * d11 - d01 * d01;
	const float gramScale = std::max(d00, d11);
	float weightB = 0.0f;
	float weightC = 0.0f;
	if (denominator > settings.minMatrixDeterminant * gramScale * gramScale) {
		weightB = (d11 * d20 - d01 * d21) / denominator;
		weightC = (d00 * d21 - d01 * d20) / denominator;
	}
	float weightA = 1.0f - weightB - weightC;
	weightA = std::max(weightA, 0.0f);
	weightB = std::max(weightB, 0.0f);
	weightC = std::max(weightC, 0.0f);
	const float sum = weightA + weightB + weightC;
	weightA /= sum;
	weightB /= sum;
	weightC /= sum;

	collision.witnessPointAWorld = weightA * collision.epaPointAWorld[face[0]]
		+ weightB * collision.epaPointAWorld[face[1]] + weightC * collision.epaPointAWorld[face[2]];
	collision.witnessPointBWorld = weightA * collision.epaPointBWorld[face[0]]
		+ weightB * collision.epaPointBWorld[face[1]] + weightC * collision.epaPointBWorld[face[2]];
	collision.witnessNormalWorld = -normal;
	collision.witnessSeparation = -distance;
}

// Keep the three face arrays aligned when adding a valid triangle.
inline void appendEpaFace(Collision& collision, int a, int b, int c) {
	const auto& vertices = collision.epaPoint;
	const Vec3 edge0 = vertices[b] - vertices[a];
	const Vec3 edge1 = vertices[c] - vertices[a];
	Vec3 normal = cross(edge0, edge1);
	const float lengthSquared = normal.squaredNorm();
	const float edgeLengthSquared =
		std::max({edge0.squaredNorm(), edge1.squaredNorm(), (vertices[c] - vertices[b]).squaredNorm()});
	if (lengthSquared <= collision.convexDistanceTolerance * collision.convexDistanceTolerance * edgeLengthSquared) {
		return;
	}
	normal /= std::sqrt(lengthSquared);
	float distance = dot(normal, vertices[a]);
	if (distance < 0.0f) {
		std::swap(b, c);
		normal = -normal;
		distance = -distance;
	}
	collision.epaFaceVertex.push_back({a, b, c});
	collision.epaFaceNormal.push_back(normal);
	collision.epaFaceDistance.push_back(distance);
}

inline bool computeEpaPenetration(const SolverSettings& settings,
	const Body& shapeA,
	const Transform3& poseA,
	const Body& shapeB,
	const Transform3& poseB,
	Collision& collision) {
	collision.epaFaceVertex.clear();
	collision.epaFaceNormal.clear();
	collision.epaFaceDistance.clear();
	auto& horizon = collision.epaHorizon;
	if (!buildInitialEpaVertices(settings, shapeA, poseA, shapeB, poseB, collision)) {
		return false;
	}

	const std::array<std::array<int, 3>, 4> initialFaces = {std::array<int, 3>{0, 1, 2},
		std::array<int, 3>{0, 3, 1},
		std::array<int, 3>{0, 2, 3},
		std::array<int, 3>{1, 3, 2}};
	for (const std::array<int, 3>& indices : initialFaces) {
		appendEpaFace(collision, indices[0], indices[1], indices[2]);
	}
	if (collision.epaFaceVertex.size() != 4) {
		return false;
	}

	std::array<int, 3> closestFace = {};
	Vec3 closestNormal = Vec3::Zero();
	float closestDistance = 0.0f;
	for (int iteration = 0; iteration < collision.epaMaxIterations; ++iteration) {
		int closestIndex = 0;
		for (int index = 1; index < static_cast<int>(collision.epaFaceVertex.size()); ++index) {
			if (collision.epaFaceDistance[index] < collision.epaFaceDistance[closestIndex]) {
				closestIndex = index;
			}
		}
		closestFace = collision.epaFaceVertex[closestIndex];
		closestNormal = collision.epaFaceNormal[closestIndex];
		closestDistance = collision.epaFaceDistance[closestIndex];
		Vec3 pointA, pointB;
		const Vec3 support = convexMinkowskiSupport(shapeA, poseA, shapeB, poseB, closestNormal, pointA, pointB);
		const float supportDistance = dot(closestNormal, support);
		bool duplicate = false;
		for (const Vec3& vertex : collision.epaPoint) {
			duplicate = duplicate
				|| (support - vertex).squaredNorm()
					<= collision.convexDistanceTolerance * collision.convexDistanceTolerance;
		}
		if (duplicate || supportDistance - closestDistance <= collision.convexDistanceTolerance) {
			break;
		}

		const int newVertex = collision.epaPoint.size();
		collision.epaPoint.push_back(support);
		collision.epaPointAWorld.push_back(pointA);
		collision.epaPointBWorld.push_back(pointB);
		horizon.clear();
		for (int index = static_cast<int>(collision.epaFaceVertex.size()) - 1; index >= 0; --index) {
			const auto& face = collision.epaFaceVertex[index];
			if (dot(collision.epaFaceNormal[index], support - collision.epaPoint[face[0]])
				<= collision.convexFaceTolerance) {
				continue;
			}
			const std::array<std::array<int, 2>, 3> edges = {std::array<int, 2>{face[0], face[1]},
				std::array<int, 2>{face[1], face[2]},
				std::array<int, 2>{face[2], face[0]}};
			for (const std::array<int, 2>& edge : edges) {
				bool removedReverse = false;
				for (int edgeIndex = 0; edgeIndex < static_cast<int>(horizon.size()); ++edgeIndex) {
					if (horizon[edgeIndex][0] == edge[1] && horizon[edgeIndex][1] == edge[0]) {
						horizon.erase(horizon.begin() + edgeIndex);
						removedReverse = true;
						break;
					}
				}
				if (!removedReverse) {
					horizon.push_back(edge);
				}
			}
			collision.epaFaceVertex.erase(collision.epaFaceVertex.begin() + index);
			collision.epaFaceNormal.erase(collision.epaFaceNormal.begin() + index);
			collision.epaFaceDistance.erase(collision.epaFaceDistance.begin() + index);
		}
		if (horizon.empty()) {
			break;
		}
		for (const std::array<int, 2>& edge : horizon) {
			appendEpaFace(collision, edge[0], edge[1], newVertex);
		}
		if (collision.epaFaceVertex.empty()) {
			return false;
		}
	}

	writeEpaWitness(settings, collision, closestFace, closestNormal, closestDistance);
	return true;
}

// Combine GJK/EPA witnesses and apply shape margins.

inline void computeConvexWitnessWorld(const SolverSettings& settings,
	const Body& shapeA,
	const Transform3& poseA,
	const Body& shapeB,
	const Transform3& poseB,
	Collision& collision) {
	collision.witnessValid = false;
	computeGjkDistance(settings, shapeA, poseA, shapeB, poseB, collision);
	if (collision.gjkDistance > collision.convexDistanceTolerance) {
		collision.witnessNormalWorld = (collision.gjkPointAWorld - collision.gjkPointBWorld) / collision.gjkDistance;
		collision.witnessPointAWorld = collision.gjkPointAWorld - collision.witnessNormalWorld * shapeA.margin;
		collision.witnessPointBWorld = collision.gjkPointBWorld + collision.witnessNormalWorld * shapeB.margin;
		collision.witnessSeparation = collision.gjkDistance - shapeA.margin - shapeB.margin;
		collision.witnessValid = true;
		return;
	}

	if (!computeEpaPenetration(settings, shapeA, poseA, shapeB, poseB, collision)) {
		collision.witnessNormalWorld = normalizedOrZero(poseA.p - poseB.p, settings.minNormalizedVectorSquaredNorm);
		if (collision.witnessNormalWorld.squaredNorm() <= settings.minNormalizedVectorSquaredNorm) {
			collision.witnessNormalWorld = Vec3(1.0f, 0.0f, 0.0f);
		}
		collision.witnessPointAWorld = convexCoreSupportWorld(shapeA, poseA, -collision.witnessNormalWorld);
		collision.witnessPointBWorld = convexCoreSupportWorld(shapeB, poseB, collision.witnessNormalWorld);
		collision.witnessSeparation =
			dot(collision.witnessPointAWorld - collision.witnessPointBWorld, collision.witnessNormalWorld);
	}

	collision.witnessPointAWorld -= collision.witnessNormalWorld * shapeA.margin;
	collision.witnessPointBWorld += collision.witnessNormalWorld * shapeB.margin;
	collision.witnessSeparation -= shapeA.margin + shapeB.margin;
	collision.witnessValid = collision.witnessNormalWorld.allFinite() && collision.witnessPointAWorld.allFinite()
		&& collision.witnessPointBWorld.allFinite() && std::isfinite(collision.witnessSeparation);
}

// Contact feature generation and clipping.

inline void convexContactFeature(const SolverSettings& settings,
	const Body& shape,
	const Transform3& pose,
	const Vec3& outwardWorld,
	Collision& collision,
	int side) {
	collision.featureCount[side] = 0;
	const Vec3 outwardLocal =
		normalizedOrZero(rotate(pose.q.conjugate(), outwardWorld), settings.minNormalizedVectorSquaredNorm);
	std::array<Vec3, 4> localPoints;
	Vec3 normalLocal = Vec3::Zero();

	if (shape.coreType == CollisionShapeType::Segment) {
		if (std::abs(outwardLocal.z()) < collision.featurePerpendicularThreshold) {
			normalLocal = normalizedOrZero(
				Vec3(outwardLocal.x(), outwardLocal.y(), 0.0f), settings.minNormalizedVectorSquaredNorm);
			localPoints[0] = Vec3(0.0f, 0.0f, shape.halfLength);
			localPoints[1] = Vec3(0.0f, 0.0f, -shape.halfLength);
			collision.featureCount[side] = 2;
		}
	} else {
		for (int axis = 0; axis < 3 && collision.featureCount[side] == 0; ++axis) {
			const int tangent0 = (axis + 1) % 3;
			const int tangent1 = (axis + 2) % 3;
			if (std::abs(outwardLocal(axis)) > collision.featureAlignedThreshold) {
				const float sign = outwardLocal(axis) >= 0.0f ? 1.0f : -1.0f;
				normalLocal(axis) = sign;
				for (Vec3& point : localPoints) {
					point = Vec3::Zero();
					point(axis) = sign * shape.halfExtents(axis);
				}
				localPoints[0](tangent0) = shape.halfExtents(tangent0);
				localPoints[0](tangent1) = shape.halfExtents(tangent1);
				localPoints[1](tangent0) = -shape.halfExtents(tangent0);
				localPoints[1](tangent1) = shape.halfExtents(tangent1);
				localPoints[2](tangent0) = -shape.halfExtents(tangent0);
				localPoints[2](tangent1) = -shape.halfExtents(tangent1);
				localPoints[3](tangent0) = shape.halfExtents(tangent0);
				localPoints[3](tangent1) = -shape.halfExtents(tangent1);
				collision.featureCount[side] = 4;
			}
		}
		for (int axis = 0; axis < 3 && collision.featureCount[side] == 0; ++axis) {
			const int tangent0 = (axis + 1) % 3;
			const int tangent1 = (axis + 2) % 3;
			if (std::abs(outwardLocal(axis)) < collision.featurePerpendicularThreshold
				&& std::abs(outwardLocal(tangent0)) < collision.featureAlignedThreshold
				&& std::abs(outwardLocal(tangent1)) < collision.featureAlignedThreshold) {
				normalLocal(tangent0) = outwardLocal(tangent0);
				normalLocal(tangent1) = outwardLocal(tangent1);
				normalLocal = normalizedOrZero(normalLocal, settings.minNormalizedVectorSquaredNorm);
				for (Vec3& point : localPoints) {
					point = Vec3::Zero();
				}
				localPoints[0](axis) = shape.halfExtents(axis);
				localPoints[1](axis) = -shape.halfExtents(axis);
				for (int tangent : {tangent0, tangent1}) {
					const float sign = outwardLocal(tangent) >= 0.0f ? 1.0f : -1.0f;
					localPoints[0](tangent) = sign * shape.halfExtents(tangent);
					localPoints[1](tangent) = sign * shape.halfExtents(tangent);
				}
				collision.featureCount[side] = 2;
			}
		}
	}

	const Vec3 featureNormalWorld = rotate(pose.q, normalLocal);
	for (int index = 0; index < collision.featureCount[side]; ++index) {
		collision.featurePointWorld[side][index] =
			transformPoint(pose, localPoints[index]) + featureNormalWorld * shape.margin;
	}
}

inline void contactPlaneBasis(
	const SolverSettings& settings, const Collision& collision, const Vec3& normal, Vec3& tangent0, Vec3& tangent1) {
	const Vec3 helper =
		std::abs(normal.x()) < collision.basisReferenceAxisThreshold ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
	tangent0 = normalizedOrZero(cross(normal, helper), settings.minNormalizedVectorSquaredNorm);
	tangent1 = cross(normal, tangent0);
}

inline float cross2(const Eigen::Vector2f& a, const Eigen::Vector2f& b) {
	return a.x() * b.y() - a.y() * b.x();
}

inline void projectedFeaturePolygon(const Collision& collision,
	int side,
	const Vec3& tangent0,
	const Vec3& tangent1,
	std::vector<Eigen::Vector2f>& points) {
	points.clear();
	for (int index = 0; index < collision.featureCount[side]; ++index) {
		points.push_back(Eigen::Vector2f(dot(collision.featurePointWorld[side][index], tangent0),
			dot(collision.featurePointWorld[side][index], tangent1)));
	}
	const int numPoints = points.size();
	if (numPoints < 3) {
		return;
	}

	Eigen::Vector2f center = Eigen::Vector2f::Zero();
	for (const Eigen::Vector2f& point : points) {
		center += point;
	}
	center /= numPoints;
	std::sort(points.begin(), points.end(), [&center](const Eigen::Vector2f& a, const Eigen::Vector2f& b) {
		return std::atan2(a.y() - center.y(), a.x() - center.x()) < std::atan2(b.y() - center.y(), b.x() - center.x());
	});
}

inline void clipProjectedPolygon(Collision& collision) {
	auto& polygon = collision.polygon;
	auto& clipped = collision.clippingBuffer;
	const auto& clipper = collision.projectedB;
	polygon.swap(collision.projectedA);
	const int clipperCount = clipper.size();
	for (int edgeIndex = 0; edgeIndex < clipperCount; ++edgeIndex) {
		if (polygon.empty()) {
			break;
		}
		const Eigen::Vector2f edgeStart = clipper[edgeIndex];
		const Eigen::Vector2f edgeEnd = clipper[(edgeIndex + 1) % clipperCount];
		const Eigen::Vector2f edge = edgeEnd - edgeStart;
		clipped.clear();
		Eigen::Vector2f previous = polygon.back();
		float previousDistance = cross2(edge, previous - edgeStart);
		bool previousInside = previousDistance >= -collision.convexFaceTolerance;
		for (const Eigen::Vector2f& current : polygon) {
			const float currentDistance = cross2(edge, current - edgeStart);
			const bool currentInside = currentDistance >= -collision.convexFaceTolerance;
			if (currentInside != previousInside) {
				const float denominator = previousDistance - currentDistance;
				const float t = previousDistance / denominator;
				clipped.push_back(previous + t * (current - previous));
			}
			if (currentInside) {
				clipped.push_back(current);
			}
			previous = current;
			previousDistance = currentDistance;
			previousInside = currentInside;
		}
		polygon.swap(clipped);
	}
}

inline bool clipProjectedSegment(const Collision& collision,
	const Eigen::Vector2f& segmentStart,
	const Eigen::Vector2f& segmentEnd,
	const std::vector<Eigen::Vector2f>& clipper,
	float& minimumParameter,
	float& maximumParameter) {
	minimumParameter = 0.0f;
	maximumParameter = 1.0f;
	const int clipperCount = clipper.size();
	for (int edgeIndex = 0; edgeIndex < clipperCount; ++edgeIndex) {
		const Eigen::Vector2f edgeStart = clipper[edgeIndex];
		const Eigen::Vector2f edge = clipper[(edgeIndex + 1) % clipperCount] - edgeStart;
		const float startDistance = cross2(edge, segmentStart - edgeStart);
		const float endDistance = cross2(edge, segmentEnd - edgeStart);
		if (startDistance < -collision.convexFaceTolerance && endDistance < -collision.convexFaceTolerance) {
			return false;
		}
		if ((startDistance < 0.0f) != (endDistance < 0.0f)) {
			const float parameter = startDistance / (startDistance - endDistance);
			if (startDistance < 0.0f) {
				minimumParameter = std::max(minimumParameter, parameter);
			} else {
				maximumParameter = std::min(maximumParameter, parameter);
			}
		}
	}
	return minimumParameter <= maximumParameter;
}

inline void clipSegmentFeatures(Collision& collision, float contactDistance) {
	Vec3 directionA = collision.featurePointWorld[0][1] - collision.featurePointWorld[0][0];
	Vec3 directionB = collision.featurePointWorld[1][1] - collision.featurePointWorld[1][0];
	directionA -= collision.witnessNormalWorld * dot(directionA, collision.witnessNormalWorld);
	directionB -= collision.witnessNormalWorld * dot(directionB, collision.witnessNormalWorld);
	const float lengthA = directionA.norm();
	const float lengthB = directionB.norm();
	if (lengthA <= collision.convexDistanceTolerance || lengthB <= collision.convexDistanceTolerance
		|| std::abs(dot(directionA / lengthA, directionB / lengthB)) < collision.segmentParallelThreshold) {
		appendSingleWitnessCandidate(collision, contactDistance);
		return;
	}

	const Vec3 axis = directionA / lengthA;
	const float a0 = dot(collision.featurePointWorld[0][0], axis);
	const float a1 = dot(collision.featurePointWorld[0][1], axis);
	const float b0 = dot(collision.featurePointWorld[1][0], axis);
	const float b1 = dot(collision.featurePointWorld[1][1], axis);
	const float overlapMinimum = std::max(std::min(a0, a1), std::min(b0, b1));
	const float overlapMaximum = std::min(std::max(a0, a1), std::max(b0, b1));
	if (overlapMinimum > overlapMaximum + collision.convexFaceTolerance) {
		appendSingleWitnessCandidate(collision, contactDistance);
		return;
	}

	const std::array<float, 2> values = {overlapMinimum, overlapMaximum};
	const int valueCount = overlapMaximum - overlapMinimum > collision.convexFaceTolerance ? 2 : 1;
	for (int index = 0; index < valueCount; ++index) {
		const float value = values[index];
		const float parameterA =
			std::abs(a1 - a0) > collision.convexDistanceTolerance ? (value - a0) / (a1 - a0) : 0.0f;
		const float parameterB =
			std::abs(b1 - b0) > collision.convexDistanceTolerance ? (value - b0) / (b1 - b0) : 0.0f;
		appendContactCandidate(collision,
			collision.featurePointWorld[0][0]
				+ parameterA * (collision.featurePointWorld[0][1] - collision.featurePointWorld[0][0]),
			collision.featurePointWorld[1][0]
				+ parameterB * (collision.featurePointWorld[1][1] - collision.featurePointWorld[1][0]),
			collision.witnessNormalWorld,
			contactDistance);
	}
}

// Intersect along the contact normal with the actual (possibly inclined) face.
inline Vec3 pointOnFace(const Collision& collision, int side, const Vec3& point) {
	const auto& face = collision.featurePointWorld[side];
	const Vec3 faceNormal = cross(face[1] - face[0], face[2] - face[0]);
	const float normalOffset = dot(faceNormal, face[0] - point) / dot(faceNormal, collision.witnessNormalWorld);
	return point + collision.witnessNormalWorld * normalOffset;
}

inline void clipContactFeatures(const SolverSettings& settings, Collision& collision, float contactDistance) {
	if (collision.featureCount[0] < 2 || collision.featureCount[1] < 2) {
		appendSingleWitnessCandidate(collision, contactDistance);
		return;
	}
	if (collision.featureCount[0] == 2 && collision.featureCount[1] == 2) {
		clipSegmentFeatures(collision, contactDistance);
		return;
	}

	Vec3 tangent0;
	Vec3 tangent1;
	contactPlaneBasis(settings, collision, collision.witnessNormalWorld, tangent0, tangent1);
	projectedFeaturePolygon(collision, 0, tangent0, tangent1, collision.projectedA);
	projectedFeaturePolygon(collision, 1, tangent0, tangent1, collision.projectedB);

	if (collision.featureCount[0] == 2 || collision.featureCount[1] == 2) {
		const bool segmentOnA = collision.featureCount[0] == 2;
		const auto& segment = collision.featurePointWorld[segmentOnA ? 0 : 1];
		const std::vector<Eigen::Vector2f>& polygon = segmentOnA ? collision.projectedB : collision.projectedA;
		const auto& projectedSegment = segmentOnA ? collision.projectedA : collision.projectedB;
		const Vec2& start = projectedSegment[0];
		const Vec2& end = projectedSegment[1];
		float minimumParameter = 0.0f;
		float maximumParameter = 1.0f;
		if (!clipProjectedSegment(collision, start, end, polygon, minimumParameter, maximumParameter)) {
			appendSingleWitnessCandidate(collision, contactDistance);
			return;
		}
		const std::array<float, 2> parameters = {minimumParameter, maximumParameter};
		const int parameterCount = maximumParameter - minimumParameter > collision.convexFaceTolerance ? 2 : 1;
		for (int index = 0; index < parameterCount; ++index) {
			const Vec3 segmentPoint = segment[0] + parameters[index] * (segment[1] - segment[0]);
			if (segmentOnA) {
				const Vec3 pointB = pointOnFace(collision, 1, segmentPoint);
				appendContactCandidate(collision, segmentPoint, pointB, collision.witnessNormalWorld, contactDistance);
			} else {
				const Vec3 pointA = pointOnFace(collision, 0, segmentPoint);
				appendContactCandidate(collision, pointA, segmentPoint, collision.witnessNormalWorld, contactDistance);
			}
		}
		return;
	}

	clipProjectedPolygon(collision);
	const auto& clipped = collision.polygon;
	if (clipped.empty()) {
		appendSingleWitnessCandidate(collision, contactDistance);
		return;
	}
	for (const Eigen::Vector2f& point : clipped) {
		const Vec3 tangentPoint = tangent0 * point.x() + tangent1 * point.y();
		const Vec3 pointA = pointOnFace(collision, 0, tangentPoint);
		const Vec3 pointB = pointOnFace(collision, 1, tangentPoint);
		appendContactCandidate(collision, pointA, pointB, collision.witnessNormalWorld, contactDistance);
	}
}

// Contact generation and workspace reset.

inline void generateConvexContactCandidates(const SolverSettings& settings,
	const Body& shapeA,
	const Transform3& bodyPoseA,
	const Body& shapeB,
	const Transform3& bodyPoseB,
	float contactDistance,
	Collision& collision) {
	if (shapeA.coreType == CollisionShapeType::Segment && shapeB.coreType == CollisionShapeType::Segment) {
		generateCapsuleCapsuleCandidates(settings, collision, shapeA, bodyPoseA, shapeB, bodyPoseB, contactDistance);
		return;
	}

	computeConvexWitnessWorld(settings, shapeA, bodyPoseA, shapeB, bodyPoseB, collision);
	if (!collision.witnessValid || collision.witnessSeparation > contactDistance) {
		return;
	}
	convexContactFeature(settings, shapeA, bodyPoseA, -collision.witnessNormalWorld, collision, 0);
	convexContactFeature(settings, shapeB, bodyPoseB, collision.witnessNormalWorld, collision, 1);
	const auto startCount = collision.candidates.size();
	clipContactFeatures(settings, collision, contactDistance);
	if (collision.candidates.size() == startCount) {
		appendSingleWitnessCandidate(collision, contactDistance);
	}
}

// Geometry fills reusable candidates, then each pair receives one combined material.
inline void generateCandidatePairContacts(
	Simulation& sim, const std::array<int, 2>& pair, const Vec3& planeNormal, float planeOffset) {
	Collision& collision = sim.collision;
	collision.candidates.clear();
	const Body& shapeA = sim.model.bodies[pair[0]];
	const Transform3& poseA = bodyPose(sim, pair[0]);
	float restDistance = shapeA.restOffset;
	if (pair[1] < 0) {
		generateConvexPlaneContactCandidates(shapeA, poseA, planeNormal, planeOffset, shapeA.contactOffset, collision);
	} else {
		const Body& shapeB = sim.model.bodies[pair[1]];
		const Transform3& poseB = bodyPose(sim, pair[1]);
		restDistance += shapeB.restOffset;
		generateConvexContactCandidates(
			sim.settings, shapeA, poseA, shapeB, poseB, shapeA.contactOffset + shapeB.contactOffset, collision);
	}
	if (collision.candidates.empty()) {
		return;
	}
	Contact contact;
	contact.bodyA = pair[0];
	contact.bodyB = pair[1];
	contact.restDistance = restDistance;
	contact.maxNormalImpulse = defaultMaxContactImpulse(sim, pair[0], pair[1]);
	setContactMaterial(contact, sim.model, pair[0], pair[1]);
	for (const Contact& candidate : collision.candidates) {
		contact.pointAWorld = candidate.pointAWorld;
		contact.pointBWorld = candidate.pointBWorld;
		contact.normalWorld = candidate.normalWorld;
		contact.separation = candidate.separation;
		collision.contacts.push_back(contact);
	}
}

inline void generateContacts(Simulation& sim) {
	const float planeScale = 1.0f / sim.model.groundNormal.norm();
	const Vec3 planeNormal = sim.model.groundNormal * planeScale;
	const float planeOffset = sim.model.groundOffset * planeScale;
	sim.collision.contacts.clear();
	for (const auto& pair : sim.model.candidatePairs) {
		generateCandidatePairContacts(sim, pair, planeNormal, planeOffset);
	}
}

}  // namespace nanophysx
