add_library(IBrepPreprocess STATIC SecondDerivativeBounds.cpp)
# Let each executable link the current CUDA objects from CadDistCore.
# This host-only archive must not capture a stale device registration table.
set_target_properties(IBrepPreprocess PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
target_include_directories(IBrepPreprocess PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(IBrepPreprocess PUBLIC CadDist::Core)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(IBrepPreprocess PRIVATE OpenMP::OpenMP_CXX)
endif()

caddist_executable(extendIBrep ExtendIBrep.cpp)
target_link_libraries(extendIBrep PRIVATE IBrepPreprocess)
caddist_executable(splitIBrepKnots SplitIBrepKnots.cpp)
target_link_libraries(splitIBrepKnots PRIVATE IBrepPreprocess)
caddist_executable(validateIBrep2 ValidateIBrep2.cu)

option(CADDIST_BUILD_OBB_TOOL "Build the optional Eigen-based OBB fitting tool" OFF)
if(CADDIST_BUILD_OBB_TOOL)
    find_package(Eigen3 CONFIG REQUIRED)
    caddist_executable(fillIBrepOBBs FillIBrepOBBs.cpp)
    target_link_libraries(fillIBrepOBBs PRIVATE Eigen3::Eigen)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(fillIBrepOBBs PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

caddist_executable(benchmarkMix BenchmarkMix.cpp)
target_include_directories(benchmarkMix PRIVATE "${PROJECT_SOURCE_DIR}/Source")
