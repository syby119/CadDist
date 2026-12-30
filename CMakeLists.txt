cmake_minimum_required(VERSION 3.25)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

project(CadDist LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(CADDIST_USE_DOUBLE "Use double precision for NURBS and distance queries" OFF)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Vendor/GGM/CMakeLists.txt" OR
   NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Vendor/CCCL/CMakeLists.txt")
    message(FATAL_ERROR "Initialize GGM and CCCL with git submodule update --init -- Vendor/GGM Vendor/CCCL")
endif()
add_subdirectory(Vendor/CCCL EXCLUDE_FROM_ALL)

# The IBrep validator evaluates extracted Bezier control nets in Bernstein form.
# They have no cached power coefficients, unlike the runtime B-spline surfaces.
set(GGM_USE_BEZIER_POWER_BASIS OFF)
add_subdirectory(Vendor/GGM EXCLUDE_FROM_ALL)

add_library(CadDistCore STATIC
    Source/App/BrepLoader.cpp
    Source/App/CadUntrimLoader.cpp
    Source/App/GpuPatches.cpp
    Source/App/GpuSurfaces.cpp
    Source/App/NurbsSurface.cpp
    Source/App/DistanceQuery.cpp
    Source/Distance/ModelBvh.cu
    Source/Distance/PatchPairDistanceBounds.cu
    Source/Distance/PatchPairRefinement.cu
    Source/Distance/LocalDistanceQuery.cu
    Source/Query/GlobalDistanceTaskBacklog.cpp
    Source/Distance/GlobalDistanceQuery.cu
    Source/Distance/GlobalDistanceSearch.cu
)
add_library(CadDist::Core ALIAS CadDistCore)
target_include_directories(CadDistCore PUBLIC Include Base PRIVATE Source)
target_link_libraries(CadDistCore PUBLIC CCCL::CCCL GGM::GGM)
target_compile_definitions(CadDistCore PUBLIC CADDIST_USE_DOUBLE=$<BOOL:${CADDIST_USE_DOUBLE}>)
set_target_properties(CadDistCore PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
if(MSVC)
    target_compile_options(CadDistCore PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor;/utf-8>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor;-Xcompiler=/utf-8>")
endif()

function(caddist_executable target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE CadDist::Core)
    set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        # MSBuild resolves relative library paths against the link directories
        # when deciding whether changes to CadDistCore require a new device link.
        target_link_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        if(source MATCHES "\\.cpp$")
            # C++ entry points still need a CUDA source to trigger device linking.
            target_sources(${target} PRIVATE "${PROJECT_SOURCE_DIR}/Source/CudaDeviceLink.cu")
        endif()
    endif()
endfunction()

caddist_executable(CadDist Source/Main.cpp)
target_compile_definitions(CadDist PRIVATE CADDIST_ASSET_DIR="${PROJECT_SOURCE_DIR}/Assets")

add_subdirectory(Tools)
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(Test)
endif()
