# SPDX-License-Identifier: Apache-2.0
find_package(GTest REQUIRED)
include(GoogleTest)

set(T4SPARSE_DATA_DIR "${CMAKE_CURRENT_BINARY_DIR}/data")
if(T4SPARSE_TEST_FIXTURES)
  # The fixtures are the committed point cloud, the encoder weights of
  # AutowareFoundation/ptv3 (Apache-2.0), and, with spconv installed, spconv's output.
  set(onnx "${T4SPARSE_DATA_DIR}/ptv3_encoder.onnx")
  file(DOWNLOAD
    "https://huggingface.co/AutowareFoundation/ptv3/resolve/d62e52800ecb7de41fa9cc530df2d5d18624cf2b/ptv3_encoder.onnx"
    "${onnx}" EXPECTED_HASH SHA256=a8f93bf3fda957b44e8d8b8dede3a605e772cdec4aa5b7b2611353dce8cfb28d)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(tools "${CMAKE_SOURCE_DIR}/tools")
  set(fixtures "${T4SPARSE_DATA_DIR}/ptv3_encoder_weights.rbg" "${T4SPARSE_DATA_DIR}/ptv3_encoder_rulebooks.rbg")
  add_custom_command(OUTPUT "${T4SPARSE_DATA_DIR}/ptv3_encoder_weights.rbg"
    COMMAND Python3::Interpreter "${tools}/inspect_onnx.py" "${onnx}"
      --weights "${T4SPARSE_DATA_DIR}/ptv3_encoder_weights.rbg"
    DEPENDS "${onnx}" "${tools}/inspect_onnx.py" "${tools}/golden.py")
  add_custom_command(OUTPUT "${T4SPARSE_DATA_DIR}/ptv3_encoder_rulebooks.rbg"
    COMMAND Python3::Interpreter "${tools}/capture_rulebooks.py"
      --cloud "${CMAKE_CURRENT_SOURCE_DIR}/data/pointcloud.rbg" --out-dir "${T4SPARSE_DATA_DIR}"
    DEPENDS data/pointcloud.rbg "${tools}/capture_rulebooks.py" "${tools}/preprocess.py" "${tools}/golden.py")
  if(TARGET spconv_reference)
    add_custom_command(OUTPUT "${T4SPARSE_DATA_DIR}/ptv3_encoder_spconv_reference.rbg"
      COMMAND spconv_reference "${T4SPARSE_DATA_DIR}/ptv3_encoder_rulebooks.rbg"
        "${T4SPARSE_DATA_DIR}/ptv3_encoder_spconv_reference.rbg"
      DEPENDS spconv_reference ${fixtures})
    list(APPEND fixtures "${T4SPARSE_DATA_DIR}/ptv3_encoder_spconv_reference.rbg")
  endif()
  add_custom_target(t4sparse_fixtures ALL DEPENDS ${fixtures})
endif()
configure_file(paths.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/paths.hpp" @ONLY)

set(T4SPARSE_TEST_SOURCES
  test_golden.cpp
  test_rulebook.cpp
  test_conv.cpp
  test_registry.cpp
  test_tune.cpp
  test_bench.cpp
)
if(T4SPARSE_HAVE_TRT)
  list(APPEND T4SPARSE_TEST_SOURCES test_trt_plugin.cpp test_subm_plugin.cpp
    test_subm_contract.cpp)
endif()
if(T4SPARSE_BUILD_TRAINING)
  list(APPEND T4SPARSE_TEST_SOURCES test_weight_grad.cpp)
endif()

add_executable(t4sparse_tests ${T4SPARSE_TEST_SOURCES})
target_include_directories(t4sparse_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(t4sparse_tests PRIVATE t4sparse_rt GTest::gtest GTest::gtest_main)
if(T4SPARSE_HAVE_TRT)
  target_link_libraries(t4sparse_tests PRIVATE t4sparse_trt)
endif()
gtest_discover_tests(t4sparse_tests DISCOVERY_MODE PRE_TEST)
