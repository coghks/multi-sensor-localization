cmake_minimum_required(VERSION 3.16)
project(loc_eskf LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(Eigen3 REQUIRED NO_MODULE)

# ---- core library: no ROS, Eigen only -------------------------------------------------
add_library(loc_eskf_core src/so3.cpp src/eskf.cpp)
target_include_directories(loc_eskf_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(loc_eskf_core PUBLIC Eigen3::Eigen)
set_target_properties(loc_eskf_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(LOC_ESKF_TESTS test/test_so3.cpp test/test_eskf.cpp test/test_golden.cpp)
set(LOC_ESKF_TEST_DATA "${CMAKE_CURRENT_SOURCE_DIR}/test/golden")

# Two ways to build: colcon (ament_cmake found) or plain CMake (no ROS installed).
find_package(ament_cmake QUIET)
if(ament_cmake_FOUND)
  install(DIRECTORY include/ DESTINATION include)
  install(TARGETS loc_eskf_core EXPORT export_loc_eskf
          ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
  ament_export_targets(export_loc_eskf HAS_LIBRARY_TARGET)
  ament_export_dependencies(Eigen3)
  if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(loc_eskf_test ${LOC_ESKF_TESTS})
    target_link_libraries(loc_eskf_test loc_eskf_core)
    target_compile_definitions(loc_eskf_test PRIVATE LOC_ESKF_TEST_DATA="${LOC_ESKF_TEST_DATA}")
  endif()
  ament_package()
else()
  option(BUILD_TESTING "Build tests" ON)
  if(BUILD_TESTING)
    find_package(GTest REQUIRED)
    enable_testing()
    add_executable(loc_eskf_test ${LOC_ESKF_TESTS})
    target_link_libraries(loc_eskf_test loc_eskf_core GTest::gtest GTest::gtest_main)
    target_compile_definitions(loc_eskf_test PRIVATE LOC_ESKF_TEST_DATA="${LOC_ESKF_TEST_DATA}")
    include(GoogleTest)
    gtest_discover_tests(loc_eskf_test)
  endif()
endif()
