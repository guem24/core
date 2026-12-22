# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

file(GLOB_RECURSE PASSES_SOURCES *.cpp)

add_mlir_library(
  MLIRQAssertTransforms
  ${PASSES_SOURCES}
  LINK_LIBS
  PRIVATE
  MLIRIR
  MLIRPass
  MLIRQAssertDialect
  DEPENDS
  MLIRQAssertTransformsIncGen)

mqt_mlir_target_use_project_options(MLIRQAssertTransforms)

file(GLOB_RECURSE PASSES_HEADERS_SOURCE
     ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QAssert/Transforms/*.h)
file(GLOB_RECURSE PASSES_HEADERS_BUILD
     ${MQT_MLIR_BUILD_INCLUDE_DIR}/mqt/Dialect/QAssert/Transforms/*.inc)

target_sources(
  MLIRQAssertTransforms
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${PASSES_HEADERS_SOURCE}
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_BUILD_INCLUDE_DIR}
    FILES ${PASSES_HEADERS_BUILD})
