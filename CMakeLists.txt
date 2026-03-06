cmake_minimum_required(VERSION 3.10)
project(nanophysics)

set(CMAKE_CXX_STANDARD 17)
# Optimise for speed in release, keep debug info in debug
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2")

# All physics code is header-only; only main.cpp needs compiling
add_executable(nanophysics main.cpp)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Run after build:  ./nanophysics")
message(STATUS "Then visualise:   python3 ../visualize.py sim_output.csv")
