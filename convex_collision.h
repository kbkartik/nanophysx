#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "convex_shape.h"

struct ContactCandidate {
	Vec3 pointAWorld = Vec3::Zero();
	Vec3 pointBWorld = Vec3::Zero();
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);	// From B toward A.
	float separation = 0.0f;					// Positive gap, negative overlap.
};

struct ConvexWitness {
	bool valid = false;
	Vec3 pointAWorld = Vec3::Zero();
	Vec3 pointBWorld = Vec3::Zero();
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	float separation = 0.0f;
};

inline Vec3 convexCoreSupportLocal(const ConvexShape& shape, const Vec3& directionLocal) {
	if (shape.coreType == ConvexCoreType::Segment) {
		return Vec3(0.0f, 0.0f, directionLocal.z() >= 0.0f ? shape.halfLength : -shape.halfLength);
	}

	if (shape.coreType == ConvexCoreType::Box) {
		return Vec3(directionLocal.x() >= 0.0f ? shape.halfExtents.x() : -shape.halfExtents.x(),
			directionLocal.y() >= 0.0f ? shape.halfExtents.y() : -shape.halfExtents.y(),
			directionLocal.z() >= 0.0f ? shape.halfExtents.z() : -shape.halfExtents.z());
	}

	Vec3 radial(directionLocal.x(), directionLocal.y(), 0.0f);
	if (radial.squaredNorm() <= MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
		radial = Vec3(shape.radius, 0.0f, 0.0f);
	} else {
		radial *= shape.radius / radial.norm();
	}
	radial.z() = directionLocal.z() >= 0.0f ? shape.halfLength : -shape.halfLength;
	return radial;
}

inline Vec3 convexCoreSupportWorld(
	const ConvexShape& shape, const Transform3& shapePoseWorld, const Vec3& directionWorld) {
	const Vec3 directionLocal = rotate(shapePoseWorld.q.conjugate(), directionWorld);
	return transformPoint(shapePoseWorld, convexCoreSupportLocal(shape, directionLocal));
}

struct ConvexSupportPoint {
	Vec3 point = Vec3::Zero();
	Vec3 pointA = Vec3::Zero();
	Vec3 pointB = Vec3::Zero();
};

inline ConvexSupportPoint convexMinkowskiSupport(const ConvexShape& shapeA,
	const Transform3& poseA,
	const ConvexShape& shapeB,
	const Transform3& poseB,
	const Vec3& directionWorld) {
	ConvexSupportPoint support;
	support.pointA = convexCoreSupportWorld(shapeA, poseA, directionWorld);
	support.pointB = convexCoreSupportWorld(shapeB, poseB, -directionWorld);
	support.point = support.pointA - support.pointB;
	return support;
}

struct GjkSimplex {
	std::array<ConvexSupportPoint, 4> points;
	std::array<float, 4> weights = {0.0f, 0.0f, 0.0f, 0.0f};
	int count = 0;
};

inline bool solveClosestAffinePoint(
	const GjkSimplex& simplex, int mask, std::array<float, 4>& weights, Vec3& closestPoint) {
	std::array<int, 4> indices = {0, 0, 0, 0};
	int count = 0;
	for (int index = 0; index < simplex.count; ++index) {
		if (mask & (1 << index)) {
			indices[count++] = index;
		}
	}

	weights = {0.0f, 0.0f, 0.0f, 0.0f};
	if (count == 1) {
		weights[indices[0]] = 1.0f;
		closestPoint = simplex.points[indices[0]].point;
		return true;
	}

	const Vec3 base = simplex.points[indices[0]].point;
	Mat3 gram = Mat3::Zero();
	Vec3 rhs = Vec3::Zero();
	for (int row = 0; row < count - 1; ++row) {
		const Vec3 rowDirection = simplex.points[indices[row + 1]].point - base;
		rhs(row) = -dot(rowDirection, base);
		for (int column = 0; column < count - 1; ++column) {
			const Vec3 columnDirection = simplex.points[indices[column + 1]].point - base;
			gram(row, column) = dot(rowDirection, columnDirection);
		}
	}

	Vec3 coordinates = Vec3::Zero();
	if (count == 2) {
		if (gram(0, 0) <= MIN_MATRIX_DETERMINANT) {
			return false;
		}
		coordinates(0) = rhs(0) / gram(0, 0);
	} else if (count == 3) {
		const float determinant = gram(0, 0) * gram(1, 1) - gram(0, 1) * gram(1, 0);
		if (std::abs(determinant) <= MIN_MATRIX_DETERMINANT) {
			return false;
		}
		coordinates(0) = (rhs(0) * gram(1, 1) - gram(0, 1) * rhs(1)) / determinant;
		coordinates(1) = (gram(0, 0) * rhs(1) - rhs(0) * gram(1, 0)) / determinant;
	} else {
		const float determinant = gram.determinant();
		if (std::abs(determinant) <= MIN_MATRIX_DETERMINANT) {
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
	for (int index = 0; index < simplex.count; ++index) {
		if (weights[index] < -CONVEX_COLLISION_FACE_TOLERANCE) {
			return false;
		}
		weights[index] = std::max(weights[index], 0.0f);
		weightSum += weights[index];
	}
	if (weightSum <= CONVEX_COLLISION_FACE_TOLERANCE) {
		return false;
	}

	closestPoint = Vec3::Zero();
	for (int index = 0; index < simplex.count; ++index) {
		weights[index] /= weightSum;
		closestPoint += weights[index] * simplex.points[index].point;
	}
	return true;
}

inline Vec3 reduceGjkSimplex(GjkSimplex& simplex) {
	float bestDistanceSquared = std::numeric_limits<float>::max();
	std::array<float, 4> bestWeights = {0.0f, 0.0f, 0.0f, 0.0f};
	Vec3 bestPoint = Vec3::Zero();

	for (int mask = 1; mask < (1 << simplex.count); ++mask) {
		std::array<float, 4> weights;
		Vec3 closestPoint;
		if (!solveClosestAffinePoint(simplex, mask, weights, closestPoint)) {
			continue;
		}
		const float distanceSquared = closestPoint.squaredNorm();
		if (distanceSquared < bestDistanceSquared) {
			bestDistanceSquared = distanceSquared;
			bestWeights = weights;
			bestPoint = closestPoint;
		}
	}

	GjkSimplex reduced;
	for (int index = 0; index < simplex.count; ++index) {
		if (bestWeights[index] > CONVEX_COLLISION_FACE_TOLERANCE) {
			reduced.points[reduced.count] = simplex.points[index];
			reduced.weights[reduced.count] = bestWeights[index];
			++reduced.count;
		}
	}
	if (reduced.count == 0) {
		int closestIndex = 0;
		for (int index = 1; index < simplex.count; ++index) {
			if (simplex.points[index].point.squaredNorm()
				< simplex.points[closestIndex].point.squaredNorm()) {
				closestIndex = index;
			}
		}
		reduced.points[0] = simplex.points[closestIndex];
		reduced.weights[0] = 1.0f;
		reduced.count = 1;
		bestPoint = reduced.points[0].point;
	}
	simplex = reduced;
	return bestPoint;
}

inline void computeGjkWitnessPoints(
	const GjkSimplex& simplex, Vec3& pointAWorld, Vec3& pointBWorld) {
	pointAWorld = Vec3::Zero();
	pointBWorld = Vec3::Zero();
	float weightSum = 0.0f;
	for (int index = 0; index < simplex.count; ++index) {
		pointAWorld += simplex.weights[index] * simplex.points[index].pointA;
		pointBWorld += simplex.weights[index] * simplex.points[index].pointB;
		weightSum += simplex.weights[index];
	}
	if (weightSum > CONVEX_COLLISION_FACE_TOLERANCE) {
		pointAWorld /= weightSum;
		pointBWorld /= weightSum;
	}
}

struct GjkDistanceResult {
	GjkSimplex simplex;
	Vec3 pointAWorld = Vec3::Zero();
	Vec3 pointBWorld = Vec3::Zero();
	float distance = 0.0f;
};

inline GjkDistanceResult computeGjkDistance(const ConvexShape& shapeA,
	const Transform3& poseA,
	const ConvexShape& shapeB,
	const Transform3& poseB) {
	GjkDistanceResult result;
	Vec3 direction = poseA.p - poseB.p;
	if (direction.squaredNorm() <= MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
		direction = Vec3(1.0f, 0.0f, 0.0f);
	}

	result.simplex.points[0] = convexMinkowskiSupport(shapeA, poseA, shapeB, poseB, direction);
	result.simplex.weights[0] = 1.0f;
	result.simplex.count = 1;
	Vec3 closest = result.simplex.points[0].point;

	for (int iteration = 0; iteration < GJK_MAX_ITERATIONS; ++iteration) {
		const float distanceSquared = closest.squaredNorm();
		if (distanceSquared
			<= CONVEX_COLLISION_DISTANCE_TOLERANCE * CONVEX_COLLISION_DISTANCE_TOLERANCE) {
			break;
		}

		const ConvexSupportPoint support =
			convexMinkowskiSupport(shapeA, poseA, shapeB, poseB, -closest);
		bool duplicate = false;
		for (int index = 0; index < result.simplex.count; ++index) {
			duplicate = duplicate
				|| (support.point - result.simplex.points[index].point).squaredNorm()
					<= CONVEX_COLLISION_DISTANCE_TOLERANCE * CONVEX_COLLISION_DISTANCE_TOLERANCE;
		}
		const float progress = distanceSquared - dot(closest, support.point);
		const float progressTolerance = CONVEX_COLLISION_DISTANCE_TOLERANCE
			* std::max(std::sqrt(distanceSquared), CONVEX_COLLISION_DISTANCE_TOLERANCE);
		if (duplicate || progress <= progressTolerance) {
			break;
		}

		result.simplex.points[result.simplex.count++] = support;
		closest = reduceGjkSimplex(result.simplex);
	}

	computeGjkWitnessPoints(result.simplex, result.pointAWorld, result.pointBWorld);
	result.distance = (result.pointAWorld - result.pointBWorld).norm();
	return result;
}

struct EpaFace {
	int a = 0;
	int b = 0;
	int c = 0;
	Vec3 normal = Vec3::Zero();
	float distance = 0.0f;
};

inline bool makeEpaFace(
	const std::vector<ConvexSupportPoint>& vertices, int a, int b, int c, EpaFace& face) {
	Vec3 normal =
		cross(vertices[b].point - vertices[a].point, vertices[c].point - vertices[a].point);
	const float lengthSquared = normal.squaredNorm();
	if (lengthSquared
		<= CONVEX_COLLISION_DISTANCE_TOLERANCE * CONVEX_COLLISION_DISTANCE_TOLERANCE) {
		return false;
	}
	normal /= std::sqrt(lengthSquared);
	float distance = dot(normal, vertices[a].point);
	if (distance < 0.0f) {
		std::swap(b, c);
		normal = -normal;
		distance = -distance;
	}
	face = {a, b, c, normal, distance};
	return true;
}

inline bool tetrahedronContainsOrigin(const std::vector<ConvexSupportPoint>& vertices,
	int a,
	int b,
	int c,
	int d,
	float& minimumWeight) {
	Mat3 basis;
	basis.col(0) = vertices[b].point - vertices[a].point;
	basis.col(1) = vertices[c].point - vertices[a].point;
	basis.col(2) = vertices[d].point - vertices[a].point;
	if (std::abs(basis.determinant()) <= MIN_MATRIX_DETERMINANT) {
		return false;
	}
	const Vec3 coordinates = basis.inverse() * -vertices[a].point;
	const float weightA = 1.0f - coordinates.x() - coordinates.y() - coordinates.z();
	minimumWeight =
		std::min(std::min(weightA, coordinates.x()), std::min(coordinates.y(), coordinates.z()));
	return minimumWeight >= -CONVEX_COLLISION_FACE_TOLERANCE;
}

inline bool appendUniqueSupport(std::vector<ConvexSupportPoint>& vertices,
	const ConvexShape& shapeA,
	const Transform3& poseA,
	const ConvexShape& shapeB,
	const Transform3& poseB,
	const Vec3& direction) {
	const ConvexSupportPoint support =
		convexMinkowskiSupport(shapeA, poseA, shapeB, poseB, direction);
	for (const ConvexSupportPoint& vertex : vertices) {
		if ((support.point - vertex.point).squaredNorm()
			<= CONVEX_COLLISION_DISTANCE_TOLERANCE * CONVEX_COLLISION_DISTANCE_TOLERANCE) {
			return false;
		}
	}
	vertices.push_back(support);
	return true;
}

inline bool selectInitialEpaTetrahedron(
	const std::vector<ConvexSupportPoint>& candidates, std::array<int, 4>& tetrahedron) {
	float bestMinimumWeight = -std::numeric_limits<float>::max();
	bool found = false;
	for (int a = 0; a < static_cast<int>(candidates.size()) - 3; ++a) {
		for (int b = a + 1; b < static_cast<int>(candidates.size()) - 2; ++b) {
			for (int c = b + 1; c < static_cast<int>(candidates.size()) - 1; ++c) {
				for (int d = c + 1; d < static_cast<int>(candidates.size()); ++d) {
					float minimumWeight = 0.0f;
					if (tetrahedronContainsOrigin(candidates, a, b, c, d, minimumWeight)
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

inline bool buildInitialEpaVertices(const ConvexShape& shapeA,
	const Transform3& poseA,
	const ConvexShape& shapeB,
	const Transform3& poseB,
	const GjkSimplex& gjkSimplex,
	std::vector<ConvexSupportPoint>& vertices) {
	std::vector<ConvexSupportPoint> candidates;
	for (int index = 0; index < gjkSimplex.count; ++index) {
		candidates.push_back(gjkSimplex.points[index]);
	}

	const std::array<Vec3, 6> worldDirections = {Vec3(1.0f, 0.0f, 0.0f),
		Vec3(-1.0f, 0.0f, 0.0f),
		Vec3(0.0f, 1.0f, 0.0f),
		Vec3(0.0f, -1.0f, 0.0f),
		Vec3(0.0f, 0.0f, 1.0f),
		Vec3(0.0f, 0.0f, -1.0f)};
	for (const Vec3& direction : worldDirections) {
		appendUniqueSupport(candidates, shapeA, poseA, shapeB, poseB, direction);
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
		appendUniqueSupport(candidates, shapeA, poseA, shapeB, poseB, direction);
	}

	std::array<int, 4> tetrahedron;
	if (!selectInitialEpaTetrahedron(candidates, tetrahedron)) {
		const Mat3 rotationA = quatToMat3(poseA.q);
		const Mat3 rotationB = quatToMat3(poseB.q);
		for (int axis = 0; axis < 3; ++axis) {
			appendUniqueSupport(candidates, shapeA, poseA, shapeB, poseB, rotationA.col(axis));
			appendUniqueSupport(candidates, shapeA, poseA, shapeB, poseB, -rotationA.col(axis));
			appendUniqueSupport(candidates, shapeA, poseA, shapeB, poseB, rotationB.col(axis));
			appendUniqueSupport(candidates, shapeA, poseA, shapeB, poseB, -rotationB.col(axis));
		}
		if (!selectInitialEpaTetrahedron(candidates, tetrahedron)) {
			return false;
		}
	}

	for (int index : tetrahedron) {
		vertices.push_back(candidates[index]);
	}
	return true;
}

inline void triangleWitnessPoints(const std::vector<ConvexSupportPoint>& vertices,
	const EpaFace& face,
	Vec3& pointAWorld,
	Vec3& pointBWorld) {
	const Vec3& a = vertices[face.a].point;
	const Vec3& b = vertices[face.b].point;
	const Vec3& c = vertices[face.c].point;
	const Vec3 closest = face.normal * face.distance;
	const Vec3 v0 = b - a;
	const Vec3 v1 = c - a;
	const Vec3 v2 = closest - a;
	const float d00 = dot(v0, v0);
	const float d01 = dot(v0, v1);
	const float d11 = dot(v1, v1);
	const float d20 = dot(v2, v0);
	const float d21 = dot(v2, v1);
	const float denominator = d00 * d11 - d01 * d01;
	float weightB = 0.0f;
	float weightC = 0.0f;
	if (std::abs(denominator) > MIN_MATRIX_DETERMINANT) {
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

	pointAWorld = weightA * vertices[face.a].pointA + weightB * vertices[face.b].pointA
		+ weightC * vertices[face.c].pointA;
	pointBWorld = weightA * vertices[face.a].pointB + weightB * vertices[face.b].pointB
		+ weightC * vertices[face.c].pointB;
}

inline bool computeEpaPenetration(const ConvexShape& shapeA,
	const Transform3& poseA,
	const ConvexShape& shapeB,
	const Transform3& poseB,
	const GjkSimplex& gjkSimplex,
	Vec3& pointAWorld,
	Vec3& pointBWorld,
	Vec3& normalWorld,
	float& separation) {
	std::vector<ConvexSupportPoint> vertices;
	if (!buildInitialEpaVertices(shapeA, poseA, shapeB, poseB, gjkSimplex, vertices)) {
		return false;
	}

	std::vector<EpaFace> faces;
	const std::array<std::array<int, 3>, 4> initialFaces = {std::array<int, 3>{0, 1, 2},
		std::array<int, 3>{0, 3, 1},
		std::array<int, 3>{0, 2, 3},
		std::array<int, 3>{1, 3, 2}};
	for (const std::array<int, 3>& indices : initialFaces) {
		EpaFace face;
		if (makeEpaFace(vertices, indices[0], indices[1], indices[2], face)) {
			faces.push_back(face);
		}
	}
	if (faces.size() != 4) {
		return false;
	}

	EpaFace closestFace;
	for (int iteration = 0; iteration < EPA_MAX_ITERATIONS; ++iteration) {
		int closestIndex = 0;
		for (int index = 1; index < static_cast<int>(faces.size()); ++index) {
			if (faces[index].distance < faces[closestIndex].distance) {
				closestIndex = index;
			}
		}
		closestFace = faces[closestIndex];
		const ConvexSupportPoint support =
			convexMinkowskiSupport(shapeA, poseA, shapeB, poseB, closestFace.normal);
		const float supportDistance = dot(closestFace.normal, support.point);
		bool duplicate = false;
		for (const ConvexSupportPoint& vertex : vertices) {
			duplicate = duplicate
				|| (support.point - vertex.point).squaredNorm()
					<= CONVEX_COLLISION_DISTANCE_TOLERANCE * CONVEX_COLLISION_DISTANCE_TOLERANCE;
		}
		if (duplicate
			|| supportDistance - closestFace.distance <= CONVEX_COLLISION_DISTANCE_TOLERANCE) {
			triangleWitnessPoints(vertices, closestFace, pointAWorld, pointBWorld);
			normalWorld = -closestFace.normal;
			separation = -closestFace.distance;
			return true;
		}

		const int newVertex = static_cast<int>(vertices.size());
		vertices.push_back(support);
		std::vector<std::array<int, 2>> horizon;
		for (int index = static_cast<int>(faces.size()) - 1; index >= 0; --index) {
			const EpaFace& face = faces[index];
			if (dot(face.normal, support.point - vertices[face.a].point)
				<= CONVEX_COLLISION_FACE_TOLERANCE) {
				continue;
			}
			const std::array<std::array<int, 2>, 3> edges = {std::array<int, 2>{face.a, face.b},
				std::array<int, 2>{face.b, face.c},
				std::array<int, 2>{face.c, face.a}};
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
			faces.erase(faces.begin() + index);
		}
		if (horizon.empty()) {
			triangleWitnessPoints(vertices, closestFace, pointAWorld, pointBWorld);
			normalWorld = -closestFace.normal;
			separation = -closestFace.distance;
			return true;
		}
		for (const std::array<int, 2>& edge : horizon) {
			EpaFace face;
			if (makeEpaFace(vertices, edge[0], edge[1], newVertex, face)) {
				faces.push_back(face);
			}
		}
		if (faces.empty()) {
			return false;
		}
	}

	triangleWitnessPoints(vertices, closestFace, pointAWorld, pointBWorld);
	normalWorld = -closestFace.normal;
	separation = -closestFace.distance;
	return true;
}

inline ConvexWitness computeConvexWitnessWorld(const ConvexShape& shapeA,
	const Transform3& poseA,
	const ConvexShape& shapeB,
	const Transform3& poseB) {
	ConvexWitness witness;
	const GjkDistanceResult gjk = computeGjkDistance(shapeA, poseA, shapeB, poseB);
	if (gjk.distance > CONVEX_COLLISION_DISTANCE_TOLERANCE) {
		witness.normalWorld = (gjk.pointAWorld - gjk.pointBWorld) / gjk.distance;
		witness.pointAWorld = gjk.pointAWorld - witness.normalWorld * shapeA.margin;
		witness.pointBWorld = gjk.pointBWorld + witness.normalWorld * shapeB.margin;
		witness.separation = gjk.distance - shapeA.margin - shapeB.margin;
		witness.valid = true;
		return witness;
	}

	Vec3 corePointA;
	Vec3 corePointB;
	float coreSeparation = 0.0f;
	if (!computeEpaPenetration(shapeA,
			poseA,
			shapeB,
			poseB,
			gjk.simplex,
			corePointA,
			corePointB,
			witness.normalWorld,
			coreSeparation)) {
		witness.normalWorld = normalizedOrZero(poseA.p - poseB.p);
		if (witness.normalWorld.squaredNorm() <= MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
			witness.normalWorld = Vec3(1.0f, 0.0f, 0.0f);
		}
		corePointA = convexCoreSupportWorld(shapeA, poseA, -witness.normalWorld);
		corePointB = convexCoreSupportWorld(shapeB, poseB, witness.normalWorld);
		coreSeparation = dot(corePointA - corePointB, witness.normalWorld);
	}

	witness.pointAWorld = corePointA - witness.normalWorld * shapeA.margin;
	witness.pointBWorld = corePointB + witness.normalWorld * shapeB.margin;
	witness.separation = coreSeparation - shapeA.margin - shapeB.margin;
	witness.valid = witness.normalWorld.allFinite() && witness.pointAWorld.allFinite()
		&& witness.pointBWorld.allFinite() && std::isfinite(witness.separation);
	return witness;
}

inline ConvexWitness computeConvexWitness(const ConvexShape& shapeA,
	const Transform3& bodyPoseA,
	const ConvexShape& shapeB,
	const Transform3& bodyPoseB) {
	return computeConvexWitnessWorld(shapeA,
		composeTransforms(bodyPoseA, shapeA.localPose),
		shapeB,
		composeTransforms(bodyPoseB, shapeB.localPose));
}

struct ConvexContactFeature {
	std::array<Vec3, 4> points;
	Vec3 normalWorld = Vec3::Zero();
	int count = 0;
};

inline ConvexContactFeature convexContactFeature(
	const ConvexShape& shape, const Transform3& pose, const Vec3& outwardWorld) {
	ConvexContactFeature feature;
	const Vec3 outwardLocal = normalizedOrZero(rotate(pose.q.conjugate(), outwardWorld));
	std::array<Vec3, 4> localPoints;
	Vec3 normalLocal = Vec3::Zero();

	if (shape.coreType == ConvexCoreType::Segment) {
		if (std::abs(outwardLocal.z()) < 0.14f) {
			normalLocal = normalizedOrZero(Vec3(outwardLocal.x(), outwardLocal.y(), 0.0f));
			localPoints[0] = Vec3(0.0f, 0.0f, shape.halfLength);
			localPoints[1] = Vec3(0.0f, 0.0f, -shape.halfLength);
			feature.count = 2;
		}
	} else if (shape.coreType == ConvexCoreType::Box) {
		for (int axis = 0; axis < 3 && feature.count == 0; ++axis) {
			const int tangent0 = (axis + 1) % 3;
			const int tangent1 = (axis + 2) % 3;
			if (std::abs(outwardLocal(axis)) > 0.99f) {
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
				feature.count = 4;
			}
		}
		for (int axis = 0; axis < 3 && feature.count == 0; ++axis) {
			const int tangent0 = (axis + 1) % 3;
			const int tangent1 = (axis + 2) % 3;
			if (std::abs(outwardLocal(axis)) < 0.14f && std::abs(outwardLocal(tangent0)) < 0.99f
				&& std::abs(outwardLocal(tangent1)) < 0.99f) {
				normalLocal(tangent0) = outwardLocal(tangent0);
				normalLocal(tangent1) = outwardLocal(tangent1);
				normalLocal = normalizedOrZero(normalLocal);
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
				feature.count = 2;
			}
		}
	} else if (std::abs(outwardLocal.z()) > 0.99f && shape.radius > 0.0f) {
		const float sign = outwardLocal.z() >= 0.0f ? 1.0f : -1.0f;
		normalLocal = Vec3(0.0f, 0.0f, sign);
		localPoints[0] = Vec3(shape.radius, 0.0f, sign * shape.halfLength);
		localPoints[1] = Vec3(0.0f, shape.radius, sign * shape.halfLength);
		localPoints[2] = Vec3(-shape.radius, 0.0f, sign * shape.halfLength);
		localPoints[3] = Vec3(0.0f, -shape.radius, sign * shape.halfLength);
		feature.count = 4;
	} else if (std::abs(outwardLocal.z()) < 0.14f && shape.halfLength > 0.0f) {
		normalLocal = normalizedOrZero(Vec3(outwardLocal.x(), outwardLocal.y(), 0.0f));
		const Vec3 radial = shape.radius * normalLocal;
		localPoints[0] = radial + Vec3(0.0f, 0.0f, shape.halfLength);
		localPoints[1] = radial + Vec3(0.0f, 0.0f, -shape.halfLength);
		feature.count = 2;
	}

	feature.normalWorld = rotate(pose.q, normalLocal);
	for (int index = 0; index < feature.count; ++index) {
		feature.points[index] =
			transformPoint(pose, localPoints[index]) + feature.normalWorld * shape.margin;
	}
	return feature;
}

inline void contactPlaneBasis(const Vec3& normal, Vec3& tangent0, Vec3& tangent1) {
	const Vec3 helper =
		std::abs(normal.x()) < 0.7f ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
	tangent0 = normalizedOrZero(cross(normal, helper));
	tangent1 = cross(normal, tangent0);
}

inline float cross2(const Eigen::Vector2f& a, const Eigen::Vector2f& b) {
	return a.x() * b.y() - a.y() * b.x();
}

inline std::vector<Eigen::Vector2f> projectedFeaturePolygon(
	const ConvexContactFeature& feature, const Vec3& tangent0, const Vec3& tangent1) {
	std::vector<Eigen::Vector2f> points;
	for (int index = 0; index < feature.count; ++index) {
		points.push_back(Eigen::Vector2f(
			dot(feature.points[index], tangent0), dot(feature.points[index], tangent1)));
	}
	if (points.size() < 3) {
		return points;
	}

	Eigen::Vector2f center = Eigen::Vector2f::Zero();
	for (const Eigen::Vector2f& point : points) {
		center += point;
	}
	center /= static_cast<float>(points.size());
	std::sort(points.begin(),
		points.end(),
		[&center](const Eigen::Vector2f& a, const Eigen::Vector2f& b) {
			return std::atan2(a.y() - center.y(), a.x() - center.x())
				< std::atan2(b.y() - center.y(), b.x() - center.x());
		});
	return points;
}

inline std::vector<Eigen::Vector2f> clipProjectedPolygon(
	std::vector<Eigen::Vector2f> polygon, const std::vector<Eigen::Vector2f>& clipper) {
	for (int edgeIndex = 0; edgeIndex < static_cast<int>(clipper.size()); ++edgeIndex) {
		if (polygon.empty()) {
			break;
		}
		const Eigen::Vector2f edgeStart = clipper[edgeIndex];
		const Eigen::Vector2f edgeEnd = clipper[(edgeIndex + 1) % clipper.size()];
		const Eigen::Vector2f edge = edgeEnd - edgeStart;
		std::vector<Eigen::Vector2f> clipped;
		Eigen::Vector2f previous = polygon.back();
		float previousDistance = cross2(edge, previous - edgeStart);
		bool previousInside = previousDistance >= -CONVEX_COLLISION_FACE_TOLERANCE;
		for (const Eigen::Vector2f& current : polygon) {
			const float currentDistance = cross2(edge, current - edgeStart);
			const bool currentInside = currentDistance >= -CONVEX_COLLISION_FACE_TOLERANCE;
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
		polygon = clipped;
	}
	return polygon;
}

inline bool clipProjectedSegment(const Eigen::Vector2f& segmentStart,
	const Eigen::Vector2f& segmentEnd,
	const std::vector<Eigen::Vector2f>& clipper,
	float& minimumParameter,
	float& maximumParameter) {
	minimumParameter = 0.0f;
	maximumParameter = 1.0f;
	for (int edgeIndex = 0; edgeIndex < static_cast<int>(clipper.size()); ++edgeIndex) {
		const Eigen::Vector2f edgeStart = clipper[edgeIndex];
		const Eigen::Vector2f edge = clipper[(edgeIndex + 1) % clipper.size()] - edgeStart;
		const float startDistance = cross2(edge, segmentStart - edgeStart);
		const float endDistance = cross2(edge, segmentEnd - edgeStart);
		if (startDistance < -CONVEX_COLLISION_FACE_TOLERANCE
			&& endDistance < -CONVEX_COLLISION_FACE_TOLERANCE) {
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

inline void appendContactCandidate(std::vector<ContactCandidate>& contacts,
	const Vec3& pointA,
	const Vec3& pointB,
	const Vec3& normal,
	float contactDistance) {
	ContactCandidate candidate;
	candidate.pointAWorld = pointA;
	candidate.pointBWorld = pointB;
	candidate.normalWorld = normal;
	candidate.separation = dot(pointA - pointB, normal);
	if (candidate.separation > contactDistance + CONVEX_COLLISION_FACE_TOLERANCE) {
		return;
	}
	for (const ContactCandidate& existing : contacts) {
		if ((0.5f * (candidate.pointAWorld + candidate.pointBWorld)
				- 0.5f * (existing.pointAWorld + existing.pointBWorld))
				.squaredNorm()
			<= CONVEX_COLLISION_DISTANCE_TOLERANCE * CONVEX_COLLISION_DISTANCE_TOLERANCE) {
			return;
		}
	}
	contacts.push_back(candidate);
}

inline void appendSingleWitnessCandidate(
	const ConvexWitness& witness, float contactDistance, std::vector<ContactCandidate>& contacts) {
	appendContactCandidate(
		contacts, witness.pointAWorld, witness.pointBWorld, witness.normalWorld, contactDistance);
}

inline void clipSegmentFeatures(const ConvexContactFeature& featureA,
	const ConvexContactFeature& featureB,
	const ConvexWitness& witness,
	float contactDistance,
	std::vector<ContactCandidate>& contacts) {
	Vec3 directionA = featureA.points[1] - featureA.points[0];
	Vec3 directionB = featureB.points[1] - featureB.points[0];
	directionA -= witness.normalWorld * dot(directionA, witness.normalWorld);
	directionB -= witness.normalWorld * dot(directionB, witness.normalWorld);
	const float lengthA = directionA.norm();
	const float lengthB = directionB.norm();
	if (lengthA <= CONVEX_COLLISION_DISTANCE_TOLERANCE
		|| lengthB <= CONVEX_COLLISION_DISTANCE_TOLERANCE
		|| std::abs(dot(directionA / lengthA, directionB / lengthB)) < 0.999f) {
		appendSingleWitnessCandidate(witness, contactDistance, contacts);
		return;
	}

	const Vec3 axis = directionA / lengthA;
	const float a0 = dot(featureA.points[0], axis);
	const float a1 = dot(featureA.points[1], axis);
	const float b0 = dot(featureB.points[0], axis);
	const float b1 = dot(featureB.points[1], axis);
	const float overlapMinimum = std::max(std::min(a0, a1), std::min(b0, b1));
	const float overlapMaximum = std::min(std::max(a0, a1), std::max(b0, b1));
	if (overlapMinimum > overlapMaximum + CONVEX_COLLISION_FACE_TOLERANCE) {
		appendSingleWitnessCandidate(witness, contactDistance, contacts);
		return;
	}

	const std::array<float, 2> values = {overlapMinimum, overlapMaximum};
	const int valueCount =
		overlapMaximum - overlapMinimum > CONVEX_COLLISION_FACE_TOLERANCE ? 2 : 1;
	for (int index = 0; index < valueCount; ++index) {
		const float value = values[index];
		const float parameterA = std::abs(a1 - a0) > CONVEX_COLLISION_DISTANCE_TOLERANCE
			? (value - a0) / (a1 - a0)
			: 0.0f;
		const float parameterB = std::abs(b1 - b0) > CONVEX_COLLISION_DISTANCE_TOLERANCE
			? (value - b0) / (b1 - b0)
			: 0.0f;
		appendContactCandidate(contacts,
			featureA.points[0] + parameterA * (featureA.points[1] - featureA.points[0]),
			featureB.points[0] + parameterB * (featureB.points[1] - featureB.points[0]),
			witness.normalWorld,
			contactDistance);
	}
}

inline void clipContactFeatures(const ConvexContactFeature& featureA,
	const ConvexContactFeature& featureB,
	const ConvexWitness& witness,
	float contactDistance,
	std::vector<ContactCandidate>& contacts) {
	if (featureA.count < 2 || featureB.count < 2) {
		appendSingleWitnessCandidate(witness, contactDistance, contacts);
		return;
	}
	if (featureA.count == 2 && featureB.count == 2) {
		clipSegmentFeatures(featureA, featureB, witness, contactDistance, contacts);
		return;
	}

	Vec3 tangent0;
	Vec3 tangent1;
	contactPlaneBasis(witness.normalWorld, tangent0, tangent1);
	const std::vector<Eigen::Vector2f> polygonA =
		projectedFeaturePolygon(featureA, tangent0, tangent1);
	const std::vector<Eigen::Vector2f> polygonB =
		projectedFeaturePolygon(featureB, tangent0, tangent1);
	const float planeA = dot(witness.normalWorld, featureA.points[0]);
	const float planeB = dot(witness.normalWorld, featureB.points[0]);

	if (featureA.count == 2 || featureB.count == 2) {
		const bool segmentOnA = featureA.count == 2;
		const ConvexContactFeature& segment = segmentOnA ? featureA : featureB;
		const std::vector<Eigen::Vector2f>& polygon = segmentOnA ? polygonB : polygonA;
		const Eigen::Vector2f start(
			dot(segment.points[0], tangent0), dot(segment.points[0], tangent1));
		const Eigen::Vector2f end(
			dot(segment.points[1], tangent0), dot(segment.points[1], tangent1));
		float minimumParameter = 0.0f;
		float maximumParameter = 1.0f;
		if (!clipProjectedSegment(start, end, polygon, minimumParameter, maximumParameter)) {
			appendSingleWitnessCandidate(witness, contactDistance, contacts);
			return;
		}
		const std::array<float, 2> parameters = {minimumParameter, maximumParameter};
		const int parameterCount =
			maximumParameter - minimumParameter > CONVEX_COLLISION_FACE_TOLERANCE ? 2 : 1;
		for (int index = 0; index < parameterCount; ++index) {
			const Vec3 segmentPoint =
				segment.points[0] + parameters[index] * (segment.points[1] - segment.points[0]);
			if (segmentOnA) {
				const Vec3 pointB = segmentPoint
					+ witness.normalWorld * (planeB - dot(witness.normalWorld, segmentPoint));
				appendContactCandidate(
					contacts, segmentPoint, pointB, witness.normalWorld, contactDistance);
			} else {
				const Vec3 pointA = segmentPoint
					+ witness.normalWorld * (planeA - dot(witness.normalWorld, segmentPoint));
				appendContactCandidate(
					contacts, pointA, segmentPoint, witness.normalWorld, contactDistance);
			}
		}
		return;
	}

	std::vector<Eigen::Vector2f> clipped = clipProjectedPolygon(polygonA, polygonB);
	if (clipped.empty()) {
		appendSingleWitnessCandidate(witness, contactDistance, contacts);
		return;
	}
	const int outputCount = std::min(static_cast<int>(clipped.size()), 4);
	for (int index = 0; index < outputCount; ++index) {
		const int clippedIndex = index * static_cast<int>(clipped.size()) / outputCount;
		const Eigen::Vector2f& point = clipped[clippedIndex];
		const Vec3 tangentPoint = tangent0 * point.x() + tangent1 * point.y();
		const Vec3 pointA = tangentPoint + witness.normalWorld * planeA;
		const Vec3 pointB = tangentPoint + witness.normalWorld * planeB;
		appendContactCandidate(contacts, pointA, pointB, witness.normalWorld, contactDistance);
	}
}

inline void closestPointsOnSegments(
	const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1, Vec3& pointA, Vec3& pointB) {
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

	if (lengthA2 > MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
		const float denominator = lengthA2 * lengthB2 - directionsDot * directionsDot;
		if (lengthB2 > MIN_NORMALIZED_VECTOR_SQUARED_NORM
			&& denominator > MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
			parameterA = std::clamp(
				(directionsDot * directionBStart - directionAStart * lengthB2) / denominator,
				0.0f,
				1.0f);
		}
	}
	if (lengthB2 > MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
		parameterB =
			std::clamp((directionsDot * parameterA + directionBStart) / lengthB2, 0.0f, 1.0f);
	}
	if (lengthA2 > MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
		parameterA =
			std::clamp((directionsDot * parameterB - directionAStart) / lengthA2, 0.0f, 1.0f);
	}
	pointA = a0 + parameterA * directionA;
	pointB = b0 + parameterB * directionB;
}

inline int generateCapsuleCapsuleCandidates(const ConvexShape& shapeA,
	const Transform3& poseA,
	const ConvexShape& shapeB,
	const Transform3& poseB,
	float contactDistance,
	std::vector<ContactCandidate>& contacts) {
	const Vec3 a0 = transformPoint(poseA, Vec3(0.0f, 0.0f, -shapeA.halfLength));
	const Vec3 a1 = transformPoint(poseA, Vec3(0.0f, 0.0f, shapeA.halfLength));
	const Vec3 b0 = transformPoint(poseB, Vec3(0.0f, 0.0f, -shapeB.halfLength));
	const Vec3 b1 = transformPoint(poseB, Vec3(0.0f, 0.0f, shapeB.halfLength));
	const Vec3 axisA = normalizedOrZero(a1 - a0);
	const Vec3 axisB = normalizedOrZero(b1 - b0);
	const float radiusSum = shapeA.margin + shapeB.margin;
	const int startCount = static_cast<int>(contacts.size());

	if (std::abs(dot(axisA, axisB)) > 0.9998f) {
		const Vec3 axis = axisA;
		const float aMinimum = std::min(dot(a0, axis), dot(a1, axis));
		const float aMaximum = std::max(dot(a0, axis), dot(a1, axis));
		const float bMinimum = std::min(dot(b0, axis), dot(b1, axis));
		const float bMaximum = std::max(dot(b0, axis), dot(b1, axis));
		const float overlapMinimum = std::max(aMinimum, bMinimum);
		const float overlapMaximum = std::min(aMaximum, bMaximum);
		if (overlapMinimum <= overlapMaximum + CONVEX_COLLISION_FACE_TOLERANCE) {
			const std::array<float, 2> values = {overlapMinimum, overlapMaximum};
			const int count =
				overlapMaximum - overlapMinimum > CONVEX_COLLISION_FACE_TOLERANCE ? 2 : 1;
			for (int index = 0; index < count; ++index) {
				const Vec3 coreA = a0 + axis * (values[index] - dot(a0, axis));
				const Vec3 coreB = b0 + axis * (values[index] - dot(b0, axis));
				Vec3 normal = normalizedOrZero(coreA - coreB);
				if (normal.squaredNorm() <= MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
					Vec3 centerDelta = poseA.p - poseB.p;
					centerDelta -= axis * dot(centerDelta, axis);
					normal = normalizedOrZero(centerDelta);
				}
				if (normal.squaredNorm() <= MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
					const Vec3 helper =
						std::abs(axis.x()) < 0.7f ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
					normal = normalizedOrZero(cross(axis, helper));
				}
				const float coreDistance = (coreA - coreB).norm();
				if (coreDistance - radiusSum <= contactDistance) {
					appendContactCandidate(contacts,
						coreA - normal * shapeA.margin,
						coreB + normal * shapeB.margin,
						normal,
						contactDistance);
				}
			}
			if (static_cast<int>(contacts.size()) > startCount) {
				return static_cast<int>(contacts.size()) - startCount;
			}
		}
	}

	Vec3 coreA;
	Vec3 coreB;
	closestPointsOnSegments(a0, a1, b0, b1, coreA, coreB);
	const float coreDistance = (coreA - coreB).norm();
	if (coreDistance - radiusSum > contactDistance) {
		return 0;
	}
	Vec3 normal = coreDistance > CONVEX_COLLISION_DISTANCE_TOLERANCE
		? (coreA - coreB) / coreDistance
		: normalizedOrZero(poseA.p - poseB.p);
	if (normal.squaredNorm() <= MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
		const Vec3 helper =
			std::abs(axisA.x()) < 0.7f ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
		normal = axisA.squaredNorm() > MIN_NORMALIZED_VECTOR_SQUARED_NORM
			? normalizedOrZero(cross(axisA, helper))
			: Vec3(1.0f, 0.0f, 0.0f);
	}
	appendContactCandidate(contacts,
		coreA - normal * shapeA.margin,
		coreB + normal * shapeB.margin,
		normal,
		contactDistance);
	return static_cast<int>(contacts.size()) - startCount;
}

inline int generateConvexContactCandidates(const ConvexShape& shapeA,
	const Transform3& bodyPoseA,
	const ConvexShape& shapeB,
	const Transform3& bodyPoseB,
	float contactDistance,
	std::vector<ContactCandidate>& contacts) {
	const int startCount = static_cast<int>(contacts.size());
	const Transform3 poseA = composeTransforms(bodyPoseA, shapeA.localPose);
	const Transform3 poseB = composeTransforms(bodyPoseB, shapeB.localPose);
	if (shapeA.coreType == ConvexCoreType::Segment && shapeB.coreType == ConvexCoreType::Segment) {
		return generateCapsuleCapsuleCandidates(
			shapeA, poseA, shapeB, poseB, contactDistance, contacts);
	}

	const ConvexWitness witness = computeConvexWitnessWorld(shapeA, poseA, shapeB, poseB);
	if (!witness.valid || witness.separation > contactDistance) {
		return 0;
	}
	const ConvexContactFeature featureA = convexContactFeature(shapeA, poseA, -witness.normalWorld);
	const ConvexContactFeature featureB = convexContactFeature(shapeB, poseB, witness.normalWorld);
	clipContactFeatures(featureA, featureB, witness, contactDistance, contacts);
	return static_cast<int>(contacts.size()) - startCount;
}

inline int generateConvexPlaneContactCandidates(const ConvexShape& shapeA,
	const Transform3& bodyPoseA,
	const Vec3& planeNormal,
	float planeOffset,
	float contactDistance,
	std::vector<ContactCandidate>& contacts) {
	const int startCount = static_cast<int>(contacts.size());
	const Transform3 poseA = composeTransforms(bodyPoseA, shapeA.localPose);
	const Vec3 normal = normalizedOrZero(planeNormal);
	const Vec3 corePoint = convexCoreSupportWorld(shapeA, poseA, -normal);
	const Vec3 pointA = corePoint - normal * shapeA.margin;
	const float separation = dot(pointA, normal) - planeOffset;
	if (separation > contactDistance) {
		return 0;
	}

	const ConvexContactFeature feature = convexContactFeature(shapeA, poseA, -normal);
	if (feature.count == 0) {
		appendContactCandidate(
			contacts, pointA, pointA - normal * separation, normal, contactDistance);
		return static_cast<int>(contacts.size()) - startCount;
	}
	for (int index = 0; index < feature.count; ++index) {
		const Vec3 featurePoint = feature.points[index];
		const float featureSeparation = dot(featurePoint, normal) - planeOffset;
		appendContactCandidate(contacts,
			featurePoint,
			featurePoint - normal * featureSeparation,
			normal,
			contactDistance);
	}
	return static_cast<int>(contacts.size()) - startCount;
}
