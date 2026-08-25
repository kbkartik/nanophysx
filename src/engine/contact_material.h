#pragma once

#include <algorithm>
#include <stdexcept>

enum class MaterialCombineMode {
	Average = 0,
	Minimum = 1,
	Multiply = 2,
	Maximum = 3,
};

// Surface properties carried by each collision shape or static boundary.
struct ContactMaterial {
	float staticFriction = 0.6f;
	float dynamicFriction = 0.45f;
	float restitution = 0.3f;
	MaterialCombineMode frictionCombineMode = MaterialCombineMode::Average;
	MaterialCombineMode restitutionCombineMode = MaterialCombineMode::Average;
};

inline MaterialCombineMode combineMaterialMode(MaterialCombineMode a, MaterialCombineMode b) {
	return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

inline float combineMaterialValue(float a, float b, MaterialCombineMode mode) {
	switch (mode) {
		case MaterialCombineMode::Average:
			return 0.5f * (a + b);
		case MaterialCombineMode::Minimum:
			return std::min(a, b);
		case MaterialCombineMode::Multiply:
			return a * b;
		case MaterialCombineMode::Maximum:
			return std::max(a, b);
	}
	return 0.0f;
}

inline ContactMaterial combineContactMaterials(const ContactMaterial& a, const ContactMaterial& b) {
	if (a.restitution < 0.0f || b.restitution < 0.0f) {
		throw std::invalid_argument(
			"negative restitution requires compliant contacts, which nanoSim does not support");
	}

	ContactMaterial combined;
	combined.frictionCombineMode =
		combineMaterialMode(a.frictionCombineMode, b.frictionCombineMode);
	combined.restitutionCombineMode =
		combineMaterialMode(a.restitutionCombineMode, b.restitutionCombineMode);
	combined.dynamicFriction = std::max(0.0f,
		combineMaterialValue(a.dynamicFriction, b.dynamicFriction, combined.frictionCombineMode));
	combined.staticFriction = std::max(combined.dynamicFriction,
		combineMaterialValue(a.staticFriction, b.staticFriction, combined.frictionCombineMode));
	combined.restitution =
		combineMaterialValue(a.restitution, b.restitution, combined.restitutionCombineMode);
	return combined;
}
