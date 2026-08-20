cmake_minimum_required(VERSION 3.20)

project(nanoSim LANGUAGES CXX)

find_package(Eigen3 CONFIG REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
	COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
	OUTPUT_VARIABLE pybind11_DIR
	OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_nano_pinch_lift MODULE eval/pinch_lift_bindings.cpp)
target_include_directories(_nano_pinch_lift PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(_nano_pinch_lift PRIVATE Eigen3::Eigen)
target_compile_features(_nano_pinch_lift PRIVATE cxx_std_17)
set_target_properties(_nano_pinch_lift PROPERTIES CXX_EXTENSIONS OFF)

install(TARGETS _nano_pinch_lift LIBRARY DESTINATION .)
install(FILES eval/rl_config.yaml DESTINATION .)

include(CTest)
if(BUILD_TESTING)
	add_test(
		NAME pinch_lift_eval
		COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/eval/test.py")
	set_tests_properties(pinch_lift_eval PROPERTIES
		WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/eval"
		ENVIRONMENT
			"NANOSIM_EXTENSION=$<TARGET_FILE:_nano_pinch_lift>;PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/eval")
endif()
