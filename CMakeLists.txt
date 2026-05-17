cmake_minimum_required(VERSION 3.10)
project(nanophysics)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 QUIET NO_MODULE)
if(Eigen3_FOUND)
  set(NANO_EIGEN_TARGET Eigen3::Eigen)
else()
  find_path(EIGEN3_INCLUDE_DIR Eigen/Dense
    HINTS
      /opt/homebrew/include/eigen3
      /usr/local/include/eigen3)
  if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen3 headers not found")
  endif()
endif()

# Optimise for speed in release, keep debug info in debug
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2")

# All physics code is header-only; only the entry points need compiling.
add_executable(nanophysics main.cpp)
add_executable(nanophysics_aba main_aba.cpp)
add_executable(nanophysics_mixed_contact main_mixed_contact.cpp)
add_executable(nanophysics_maximal_articulation main_maximal_articulation.cpp)
add_executable(nanophysics_test_aba test_aba.cpp)
add_executable(nanophysics_test_mixed_contact test_mixed_contact.cpp)
add_executable(nanophysics_rnea rnea/main_rnea.cpp)

foreach(target
    nanophysics
    nanophysics_aba
    nanophysics_mixed_contact
    nanophysics_maximal_articulation
    nanophysics_test_aba
    nanophysics_test_mixed_contact
    nanophysics_rnea)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/rnea)
  if(Eigen3_FOUND)
    target_link_libraries(${target} PRIVATE ${NANO_EIGEN_TARGET})
  else()
    target_include_directories(${target} PRIVATE ${EIGEN3_INCLUDE_DIR})
  endif()
endforeach()

find_path(RBDL_INCLUDE_DIR rbdl/rbdl.h
  HINTS
    ${CMAKE_CURRENT_SOURCE_DIR}/../rbdl/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../rbdl/build/include)
find_library(RBDL_LIBRARY rbdl
  HINTS
    ${CMAKE_CURRENT_SOURCE_DIR}/../rbdl/build
    ${CMAKE_CURRENT_SOURCE_DIR}/../rbdl/lib)
if(RBDL_INCLUDE_DIR AND RBDL_LIBRARY)
  target_compile_definitions(nanophysics_test_aba PRIVATE NANO_HAVE_RBDL=1)
  target_include_directories(nanophysics_test_aba PRIVATE
    ${RBDL_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../rbdl/build/include)
  target_link_libraries(nanophysics_test_aba PRIVATE ${RBDL_LIBRARY})
  message(STATUS "RBDL support enabled for nanophysics_test_aba")
else()
  message(STATUS "RBDL not found; nanophysics_test_aba will build ABA-only tests")
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Run after build:  ./nanophysics")
message(STATUS "Then visualise:   python3 visualize.py sim_output.csv")
message(STATUS "ABA demo: ./nanophysics_aba")
message(STATUS "Then visualise: python3 visualize_aba.py sim_output_aba.csv")
message(STATUS "Mixed contact demo: ./nanophysics_mixed_contact")
message(STATUS "Then visualise: python3 visualize_mixed_contact.py sim_output_mixed_contact.csv")
message(STATUS "Maximal articulation demo: ./nanophysics_maximal_articulation")
message(STATUS "Then visualise: python3 visualize_maximal_articulation.py sim_output_maximal_articulation.csv")
message(STATUS "Unified ABA tests: ./nanophysics_test_aba")
message(STATUS "Mixed contact tests: ./nanophysics_test_mixed_contact")
message(STATUS "RNEA demo: ./nanophysics_rnea")
