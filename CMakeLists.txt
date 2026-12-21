# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)

# Set before project(), because enabling CUDA makes CMake probe nvcc for a
# default architecture and that probe fails on a Tegra target -- "Failed to
# detect a default CUDA architecture" -- where there is no local GPU to ask.
# The default T4SPARSE_ARCHS depends on the toolkit, so 120 stands in until then.
# CMake before 4.1 refuses the family suffix `f` here (not in a target's
# CUDA_ARCHITECTURES), so the probe gets the `a` target in its place.
if(DEFINED T4SPARSE_ARCHS)
  string(REGEX REPLACE "([0-9])f" "\\1a" CMAKE_CUDA_ARCHITECTURES "${T4SPARSE_ARCHS}")
else()
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

project(t4sparse LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- what gets compiled -------------------------------------------------------
# These two decide the -gencode flags and which instantiation units are
# compiled, which keeps the kernel count small. CUDA 13 renamed Thor from sm_101
# to sm_110.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
  set(T4SPARSE_ARCHS "110a;120" CACHE STRING "CUDA architectures to compile kernels for")
else()
  set(T4SPARSE_ARCHS "120" CACHE STRING "CUDA architectures to compile kernels for")
endif()
set(T4SPARSE_DTYPES "f16;bf16;e4m3" CACHE STRING "Element types to instantiate (f16;bf16;s8;e4m3)")
option(T4SPARSE_BUILD_TESTS "Build the conformance tests" ON)
option(T4SPARSE_TEST_FIXTURES "Download the PTv3 encoder and generate the test fixtures" ON)
# The TensorRT plugin wrapper and plugin library (built when TensorRT is found)
# and the command-line tools. Off for the pip build of the torch extension,
# which needs the library and the extension only.
option(T4SPARSE_BUILD_TRT "Build the TensorRT plugin wrapper and plugin library" ON)
option(T4SPARSE_BUILD_TOOLS "Build the command-line tools and benches" ON)
# Training support: the shared C library (t4sparse/c_api.h) the t4sparse
# package loads; see python/CMakeLists.txt. Off by default so an inference build
# compiles nothing it cannot use.
option(T4SPARSE_BUILD_TORCH "Build the C library the t4sparse package loads (training)" OFF)
# The training kernels (t4sparse/train.hpp: the weight gradient). Off by default
# for the same reason; the C library needs them, so T4SPARSE_BUILD_TORCH turns
# them on.
option(T4SPARSE_BUILD_TRAINING "Compile the training kernels (weight gradient)" OFF)
if(T4SPARSE_BUILD_TORCH)
  set(T4SPARSE_BUILD_TRAINING ON)
endif()

set(CMAKE_CUDA_ARCHITECTURES ${T4SPARSE_ARCHS})
message(STATUS "t4sparse: archs=[${T4SPARSE_ARCHS}] dtypes=[${T4SPARSE_DTYPES}] training=${T4SPARSE_BUILD_TRAINING}")

# --- dependencies -------------------------------------------------------------
find_package(CUDAToolkit REQUIRED)

# CUTLASS: the checkout scripts/bootstrap_thirdparty.sh makes, or, when there is
# none (a pip build from a bare clone), the same commit as a source tarball
# fetched into the build tree. The commit is the one the bootstrap script pins;
# keep the two in step.
set(T4SPARSE_CUTLASS_COMMIT 6c68991985ca8b09594ac6fd43abbfd5830c4140)  # v4.7.0
set(CUTLASS_DIR "${CMAKE_SOURCE_DIR}/third_party/cutlass" CACHE PATH "CUTLASS checkout")
if(NOT EXISTS "${CUTLASS_DIR}/include/cutlass/cutlass.h")
  message(STATUS "t4sparse: no CUTLASS at ${CUTLASS_DIR}, fetching ${T4SPARSE_CUTLASS_COMMIT}")
  include(FetchContent)
  FetchContent_Declare(cutlass
    URL "https://github.com/NVIDIA/cutlass/archive/${T4SPARSE_CUTLASS_COMMIT}.tar.gz")
  FetchContent_GetProperties(cutlass)
  if(NOT cutlass_POPULATED)
    FetchContent_Populate(cutlass)  # headers only: CUTLASS's own CMake is not entered
  endif()
  set(CUTLASS_DIR "${cutlass_SOURCE_DIR}")
  if(NOT EXISTS "${CUTLASS_DIR}/include/cutlass/cutlass.h")
    message(FATAL_ERROR "CUTLASS fetch into ${CUTLASS_DIR} did not produce the headers")
  endif()
endif()

add_library(cutlass_headers INTERFACE)
target_include_directories(cutlass_headers SYSTEM INTERFACE
  "${CUTLASS_DIR}/include" "${CUTLASS_DIR}/tools/util/include")

# --- the library --------------------------------------------------------------
# One instantiation unit per element type. T4SPARSE_DTYPES decides which of them
# are compiled and, through T4SPARSE_ENABLE_*, which contribute to the kernel
# table in src/registry/registry.cpp.
set(T4SPARSE_KERNEL_SOURCES "")
set(T4SPARSE_ENABLE_DEFS "")
foreach(dtype IN LISTS T4SPARSE_DTYPES)
  string(TOLOWER "${dtype}" dtype)
  if(NOT EXISTS "${CMAKE_SOURCE_DIR}/src/conv/kernels_${dtype}.cu")
    message(FATAL_ERROR "t4sparse: no instantiation unit for dtype '${dtype}'")
  endif()
  list(APPEND T4SPARSE_KERNEL_SOURCES "src/conv/kernels_${dtype}.cu")
  string(TOUPPER "${dtype}" DTYPE)
  list(APPEND T4SPARSE_ENABLE_DEFS "T4SPARSE_ENABLE_${DTYPE}")
endforeach()

# The tcgen05 kernels are gated on the architecture list: the instruction family
# exists only on sm_100/101/103/110, for the `a` and `f` targets (kind::i8 is `a`
# only and absent on sm_103), and on Thor it is the only fp8 path to the tensor
# core. Their units are compiled for those targets only, because ptxas rejects
# `tcgen05` and `tensormap.replace` on any other; KernelDesc::max_arch keeps them
# from being selected on other devices.
set(T4SPARSE_UMMA_SOURCES "")
set(T4SPARSE_UMMA_ARCHS "")
foreach(arch IN LISTS T4SPARSE_ARCHS)
  if(arch MATCHES "^(10[013]|110)[af](-real|-virtual)?$")
    list(APPEND T4SPARSE_UMMA_ARCHS "${arch}")
  elseif(arch MATCHES "^(10[013]|110)(-real|-virtual)?$")
    message(WARNING "t4sparse: ${arch} gets no tcgen05 kernels; ${CMAKE_MATCH_1}a or ${CMAKE_MATCH_1}f does")
  endif()
endforeach()
if(T4SPARSE_UMMA_ARCHS)
  foreach(dtype e4m3 f16 bf16 s8)
    if("${dtype}" IN_LIST T4SPARSE_DTYPES)
      string(TOUPPER "${dtype}" DTYPE)
      message(STATUS "t4sparse: tcgen05 ${dtype} kernels enabled")
      list(APPEND T4SPARSE_UMMA_SOURCES "src/conv/kernels_umma_${dtype}.cu")
      list(APPEND T4SPARSE_ENABLE_DEFS "T4SPARSE_ENABLE_UMMA_${DTYPE}")
    endif()
  endforeach()
  if("s8" IN_LIST T4SPARSE_DTYPES)
    foreach(arch IN LISTS T4SPARSE_UMMA_ARCHS)
      if(NOT arch MATCHES "^(10[01]|110)a")
        message(FATAL_ERROR "t4sparse: tcgen05 s8 (kind::i8) needs 100a, 101a or 110a, not ${arch}")
      endif()
    endforeach()
  endif()
endif()

add_library(t4sparse_rt
  src/status.cpp
  src/device.cpp
  src/index/build.cu
  src/conv/implicit_gemm.cu
  src/registry/registry.cpp
  src/tune/tune.cpp
  src/tune/synthetic.cu
  ${T4SPARSE_KERNEL_SOURCES}
)
target_compile_definitions(t4sparse_rt PRIVATE ${T4SPARSE_ENABLE_DEFS})
add_library(t4sparse::rt ALIAS t4sparse_rt)
if(T4SPARSE_BUILD_TRAINING)
  message(STATUS "t4sparse: training kernels enabled")
  target_sources(t4sparse_rt PRIVATE src/train/weight_grad.cu)
  target_compile_definitions(t4sparse_rt PUBLIC T4SPARSE_ENABLE_TRAINING)
endif()

target_include_directories(t4sparse_rt
  PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>
  PRIVATE ${CMAKE_SOURCE_DIR}/src)
# cudart is PUBLIC: the public headers take a cudaStream_t.
target_link_libraries(t4sparse_rt PUBLIC CUDA::cudart PRIVATE cutlass_headers)
target_compile_definitions(t4sparse_rt PRIVATE $<$<BOOL:${T4SPARSE_TRACE_INDEX}>:T4SPARSE_TRACE_INDEX>)
target_compile_options(t4sparse_rt PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

# The tcgen05 units live in their own object library so they can carry their
# own CUDA_ARCHITECTURES (the tcgen05-capable subset) while everything else in
# t4sparse_rt is built for the full T4SPARSE_ARCHS list.
if(T4SPARSE_UMMA_SOURCES)
  add_library(t4sparse_umma OBJECT ${T4SPARSE_UMMA_SOURCES})
  set_target_properties(t4sparse_umma PROPERTIES
    CUDA_ARCHITECTURES "${T4SPARSE_UMMA_ARCHS}")
  target_compile_definitions(t4sparse_umma PRIVATE ${T4SPARSE_ENABLE_DEFS})
  target_include_directories(t4sparse_umma PRIVATE
    ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(t4sparse_umma PRIVATE CUDA::cudart cutlass_headers)
  target_compile_options(t4sparse_umma PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  target_sources(t4sparse_rt PRIVATE $<TARGET_OBJECTS:t4sparse_umma>)
  message(STATUS "t4sparse: tcgen05 units built for archs=[${T4SPARSE_UMMA_ARCHS}]")
endif()

# --- TensorRT plugin wrapper --------------------------------------------------
# Optional: the standalone library must build and test with no TensorRT present.
# CMAKE_LIBRARY_ARCHITECTURE is x86_64-linux-gnu or aarch64-linux-gnu, so the
# same hints serve x86 and Thor. Both are cache variables: where the headers come
# from an SDK rather than from a package, -DTENSORRT_INCLUDE=<dir> points at them.
if(T4SPARSE_BUILD_TRT)
find_path(TENSORRT_INCLUDE NvInferRuntime.h
  HINTS ${TENSORRT_ROOT}/include /usr/include/${CMAKE_LIBRARY_ARCHITECTURE} /usr/include /usr/local/include
        /usr/local/cuda/targets/${CMAKE_SYSTEM_PROCESSOR}-linux/include)
find_library(TENSORRT_LIB nvinfer
  HINTS ${TENSORRT_ROOT}/lib /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} /usr/local/lib
        /usr/local/cuda/targets/${CMAKE_SYSTEM_PROCESSOR}-linux/lib)

if(TENSORRT_INCLUDE AND TENSORRT_LIB)
  message(STATUS "t4sparse: TensorRT found, building the plugin wrapper")
  add_library(t4sparse_trt src/trt/log.cpp src/trt/plugins.cpp src/trt/subm_plugins.cpp
    src/trt/subm_contract.cpp)
  target_include_directories(t4sparse_trt PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    SYSTEM PUBLIC ${TENSORRT_INCLUDE})
  target_link_libraries(t4sparse_trt PUBLIC t4sparse_rt ${TENSORRT_LIB})
  set(T4SPARSE_HAVE_TRT ON)

  # The loadable plugin library; it registers its creators when loaded.
  add_library(t4sparse_trt_plugins SHARED src/trt/plugin_library.cpp)
  target_link_libraries(t4sparse_trt_plugins PRIVATE t4sparse_trt)
  set_target_properties(t4sparse_trt_plugins PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  install(TARGETS t4sparse_trt_plugins LIBRARY DESTINATION share/${PROJECT_NAME}/plugins)
else()
  message(STATUS "t4sparse: TensorRT not found, skipping the plugin wrapper")
  set(T4SPARSE_HAVE_TRT OFF)
endif()
endif()  # T4SPARSE_BUILD_TRT

# The compiled kernel table and which of its entries run on this device.
if(T4SPARSE_BUILD_TOOLS)
  add_executable(list_kernels tools/list_kernels/main.cpp)
  target_link_libraries(list_kernels PRIVATE t4sparse_rt)
endif()

if(T4SPARSE_BUILD_TOOLS)
  add_subdirectory(tools/spconv_reference)
endif()

if(T4SPARSE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(T4SPARSE_BUILD_TORCH)
  add_subdirectory(python)
endif()

# In a ROS 2 environment, register the package in the ament index so that
# $(find-pkg-share t4sparse) resolves. Never in a wheel.
if(NOT SKBUILD)
  find_package(ament_cmake QUIET)
  if(ament_cmake_FOUND)
    ament_package()
  endif()
endif()
