cmake_minimum_required(VERSION 3.18)
project(fdtd_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(FDTD_OPENMP "Parallelise the update loops with OpenMP if available" ON)
option(FDTD_BUILD_TESTS "Build the GoogleTest C++ unit tests (downloads GoogleTest)" OFF)
option(FDTD_PYTHON "Build the pybind11 extension module" ON)

# --- kernel library (no Python dependency) ---------------------------------
add_library(fdtd_kernels STATIC cpp/src/kernels.cpp)
target_include_directories(fdtd_kernels PUBLIC cpp/include)
if(MSVC)
  target_compile_options(fdtd_kernels PRIVATE /O2 /W4)
else()
  target_compile_options(fdtd_kernels PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

if(FDTD_OPENMP)
  if(APPLE AND NOT OpenMP_ROOT)
    # Homebrew's libomp is keg-only; point FindOpenMP at it when present.
    foreach(_p /opt/homebrew/opt/libomp /usr/local/opt/libomp)
      if(EXISTS ${_p})
        set(OpenMP_ROOT ${_p})
        break()
      endif()
    endforeach()
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(fdtd_kernels PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(fdtd_kernels PUBLIC FDTD_USE_OPENMP)
    message(STATUS "fdtd: OpenMP enabled")
  else()
    message(STATUS "fdtd: OpenMP not found, building single-threaded kernels")
  endif()
endif()

# --- Python extension -------------------------------------------------------
if(FDTD_PYTHON)
  find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core MODULE cpp/src/bindings.cpp)
  target_link_libraries(_core PRIVATE fdtd_kernels)
  install(TARGETS _core LIBRARY DESTINATION fdtd)
endif()

# --- C++ unit tests ---------------------------------------------------------
if(FDTD_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(test_kernels cpp/tests/test_kernels.cpp)
  target_link_libraries(test_kernels PRIVATE fdtd_kernels GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(test_kernels)
endif()
