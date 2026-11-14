cmake_minimum_required(VERSION 3.20)
project(samp_real_threshold_smokes LANGUAGES CXX)

find_package(OpenFHE CONFIG REQUIRED)

add_executable(bfv_threshold_aborts bfv_threshold_aborts.cpp)
target_compile_features(bfv_threshold_aborts PRIVATE cxx_std_17)
target_include_directories(bfv_threshold_aborts PRIVATE
    ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke
    ${OpenFHE_INCLUDE}/binfhe
)
target_link_libraries(bfv_threshold_aborts PRIVATE ${OpenFHE_SHARED_LIBRARIES})

add_executable(bfv_workload_benchmark bfv_workload_benchmark.cpp)
target_compile_features(bfv_workload_benchmark PRIVATE cxx_std_17)
target_include_directories(bfv_workload_benchmark PRIVATE
    ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke
    ${OpenFHE_INCLUDE}/binfhe
)
target_link_libraries(bfv_workload_benchmark PRIVATE ${OpenFHE_SHARED_LIBRARIES})
