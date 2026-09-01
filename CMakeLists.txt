cmake_minimum_required(VERSION 3.20)

project(nanoSim LANGUAGES CXX)

find_package(Eigen3 CONFIG REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
	COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
	OUTPUT_VARIABLE pybind11_DIR
	OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

include(CTest)
if(BUILD_TESTING)
	add_executable(nanosim_articulation_test src/nanophysx/tests/articulation_test.cpp)
	target_include_directories(
		nanosim_articulation_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/nanophysx")
	target_link_libraries(nanosim_articulation_test PRIVATE Eigen3::Eigen)
	target_compile_features(nanosim_articulation_test PRIVATE cxx_std_17)
	add_test(NAME nanosim_articulation COMMAND nanosim_articulation_test)
endif()

pybind11_add_module(_nanosim MODULE src/bindings/nanosim_bindings.cpp)
target_include_directories(_nanosim PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/nanophysx")
target_link_libraries(_nanosim PRIVATE Eigen3::Eigen)
target_compile_features(_nanosim PRIVATE cxx_std_17)
set_target_properties(_nanosim PROPERTIES CXX_EXTENSIONS OFF)

install(TARGETS _nanosim LIBRARY DESTINATION nanosim)
