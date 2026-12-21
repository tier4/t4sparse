# SPDX-License-Identifier: Apache-2.0
# Reference-data generator, built when spconv 2.3.8 from the spconv_cpp packages
# is found; tests/ runs it to produce the spconv fixture. Its headers need curand,
# which a Thor CUDA install may lack, so it can be switched off.
option(T4SPARSE_BUILD_SPCONV_REF "Build the spconv reference-data generator" ON)
if(NOT T4SPARSE_BUILD_SPCONV_REF)
  message(STATUS "t4sparse: spconv reference generator disabled")
  return()
endif()

find_library(SPCONV_LIB spconv HINTS /usr/local/lib)
find_path(SPCONV_INCLUDE spconvlib/spconv/csrc/sparse/all/SpconvOps.h HINTS /usr/local/include)

if(NOT SPCONV_LIB OR NOT SPCONV_INCLUDE)
  message(STATUS "t4sparse: spconv not found, skipping the reference generator")
  return()
endif()

message(STATUS "t4sparse: spconv reference generator enabled (${SPCONV_LIB})")
add_executable(spconv_reference main.cu)
target_include_directories(spconv_reference PRIVATE "${SPCONV_INCLUDE}")
target_link_libraries(spconv_reference PRIVATE "${SPCONV_LIB}" CUDA::cudart CUDA::cuda_driver)
target_compile_definitions(spconv_reference PRIVATE TV_CUDA TV_USE_CUDA_DRIVER=1)
target_compile_options(spconv_reference PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcudafe --diag_suppress=implicit_return_from_non_void_function>)
