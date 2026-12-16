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

# Python extension for t-of-n resharing (optional: needs pybind11). Build with
# real_threshold/cpp/build_shamir.sh; the BFV service imports it through
# real_threshold/bfv_shamir.py.
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
    pybind11_add_module(samp_bfv_shamir MODULE samp_bfv_shamir.cpp)
    target_compile_features(samp_bfv_shamir PRIVATE cxx_std_17)
    target_include_directories(samp_bfv_shamir PRIVATE
        ${OpenFHE_INCLUDE}
        ${OpenFHE_INCLUDE}/core
        ${OpenFHE_INCLUDE}/pke
        ${OpenFHE_INCLUDE}/binfhe
    )
    target_link_libraries(samp_bfv_shamir PRIVATE ${OpenFHE_SHARED_LIBRARIES})
    # Default visibility: cereal compares typeid across the module and the
    # OpenFHE dylibs when it serializes keys (CryptoContextImpl is not
    # registered as a polymorphic type), so RTTI must not be module-local.
    set_target_properties(samp_bfv_shamir PROPERTIES
        CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF)
    # Prefer the OpenFHE copy that openfhe-python loads, so one process holds
    # one copy of the library.
    if(SAMP_OPENFHE_PYTHON_LIB)
        set_target_properties(samp_bfv_shamir PROPERTIES
            BUILD_RPATH "${SAMP_OPENFHE_PYTHON_LIB};${OpenFHE_LIBDIR}")
    endif()
endif()
