cmake_minimum_required(VERSION 3.20)
project(adrce VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ADRCE_SANITIZE "" CACHE STRING "e.g. address,undefined or thread")
add_compile_options(-Wall -Wextra -Wpedantic)
if(ADRCE_SANITIZE)
  add_compile_options(-fsanitize=${ADRCE_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
  add_link_options(-fsanitize=${ADRCE_SANITIZE})
endif()

find_package(Threads REQUIRED)
add_library(adrce_core src/common.cpp src/scalar.cpp src/simd.cpp src/parallel.cpp src/dataset.cpp)
target_include_directories(adrce_core PUBLIC include)
target_link_libraries(adrce_core PUBLIC Threads::Threads)

# Keep the scalar baseline scalar.
set(scalar_flags -fno-tree-vectorize)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  list(APPEND scalar_flags -fno-slp-vectorize)
endif()
set_source_files_properties(src/scalar.cpp PROPERTIES COMPILE_OPTIONS "${scalar_flags}")

add_executable(adrce cli/main.cpp)
target_link_libraries(adrce PRIVATE adrce_core)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    # Needs network once. Install GoogleTest system-wide to build fully offline.
    include(FetchContent)
    FetchContent_Declare(googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG v1.15.2)
    FetchContent_MakeAvailable(googletest)
  endif()
  add_executable(adrce_tests tests/test_main.cpp)
  target_link_libraries(adrce_tests PRIVATE adrce_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(adrce_tests DISCOVERY_TIMEOUT 60)
endif()
