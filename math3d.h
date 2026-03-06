#pragma once

#include <cmath>
#include <Eigen/Core>
#include <Eigen/Geometry>

// Eigen-first nano math layer.
// This intentionally does not preserve the old custom API.
using Vec3 = Eigen::Vector3f;
using Mat3 = Eigen::Matrix3f;
using Quat = Eigen::Quaternionf;

inline float dot(const Vec3 &a, const Vec3 &b) { return a.dot(b); }
inline Vec3 cross(const Vec3 &a, const Vec3 &b) { return a.cross(b); }

inline Vec3 normalizedOrZero(const Vec3 &v) {
  const float n2 = v.squaredNorm();
  if (n2 > 1e-18f) {
    return v / std::sqrt(n2);
  }
  return Vec3::Zero();
}

inline Mat3 inverseOrZero(const Mat3 &m) {
  if (std::abs(m.determinant()) < 1e-12f) {
    return Mat3::Zero();
  }
  return m.inverse();
}

inline Mat3 quatToMat3(const Quat &q) { return q.normalized().toRotationMatrix(); }
inline Vec3 rotate(const Quat &q, const Vec3 &v) { return q * v; }
