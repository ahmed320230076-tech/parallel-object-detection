cmake_minimum_required(VERSION 3.16)
project(parallel_object_detection LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio dnn)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(MPI REQUIRED COMPONENTS CXX)

add_library(detection STATIC
  src/detector.cpp
  src/frames.cpp
  src/options.cpp
  src/report.cpp)
target_include_directories(detection PUBLIC src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(detection PUBLIC ${OpenCV_LIBS})
target_compile_options(detection PRIVATE -Wall -Wextra)

add_executable(detect_sequential src/sequential.cpp)
target_link_libraries(detect_sequential PRIVATE detection)

add_executable(detect_openmp src/openmp.cpp src/openmp_worker.cpp)
target_link_libraries(detect_openmp PRIVATE detection OpenMP::OpenMP_CXX)

add_executable(detect_hybrid src/hybrid.cpp src/openmp_worker.cpp)
target_link_libraries(detect_hybrid PRIVATE detection OpenMP::OpenMP_CXX MPI::MPI_CXX)

enable_testing()
add_test(NAME all_versions_agree
  COMMAND bash ${CMAKE_SOURCE_DIR}/tests/compare_versions.sh ${CMAKE_BINARY_DIR}
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(all_versions_agree PROPERTIES SKIP_RETURN_CODE 77)
