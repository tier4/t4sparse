# SPDX-License-Identifier: Apache-2.0
#
# The shared C library the t4sparse package loads (t4sparse/c_api.h over
# t4sparse_rt, plus the row gather). It links only cudart, so one build serves
# every torch, Python and CUDA minor version. scikit-build-core builds it from
# the repository root (`pip install .`, or `pip install -e .` for development)
# into the wheel as t4sparse/libt4sparse_c.so. Its RPATH also reaches the
# libcudart of the pip CUDA runtime package, nvidia/cu13 for CUDA 13.

add_library(t4sparse_c SHARED csrc/c_api.cpp csrc/gather.cu)
target_include_directories(t4sparse_c PRIVATE "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(t4sparse_c PRIVATE t4sparse_rt)
set_target_properties(t4sparse_c PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "$ORIGIN;$ORIGIN/../nvidia/cu13/lib;$ORIGIN/../nvidia/cuda_runtime/lib")
install(TARGETS t4sparse_c LIBRARY DESTINATION t4sparse)
