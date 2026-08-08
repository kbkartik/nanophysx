cmake_minimum_required(VERSION 3.20)

project(nanoSim VERSION 0.1.0 LANGUAGES CXX)

find_package(Eigen3 CONFIG REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_nano_pinch_lift MODULE pinch_lift_bindings.cpp)
target_link_libraries(_nano_pinch_lift PRIVATE Eigen3::Eigen)
target_compile_features(_nano_pinch_lift PRIVATE cxx_std_17)
target_compile_definitions(
	_nano_pinch_lift PRIVATE NANOSIM_PINCH_LIFT_VERSION="${PROJECT_VERSION}")
set_target_properties(_nano_pinch_lift PROPERTIES CXX_EXTENSIONS OFF)

install(TARGETS _nano_pinch_lift LIBRARY DESTINATION .)
install(FILES pinch_lift_env.py DESTINATION .)
