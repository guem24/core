/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qassert_pipeline.cpp
/// End-to-end tests that compile programs with QAssert operations.

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"

#include "gtest/gtest.h"

#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

using namespace mlir;

/// Returns a program that calls a function with all four assertions. With
/// @p withAssertions false, the assertions are left out. No assertion sits
/// between gates that cancel or merge, so both versions must compile to the
/// same output. The function ends with an h that cancels with the h after the
/// call, but only once the call is inlined. Every pair of qubits interacts, so
/// a line needs routing.
[[nodiscard]] static QCOProgram makeProgram(bool withAssertions) {
  const std::string assertions = withAssertions ? R"mlir(
        %a4 = qassert.sup %a3 : !qco.qubit
        %a5, %b4 = qassert.ent %a4, %b3 : !qco.qubit, !qco.qubit
        %a6, %b5 = qassert.span ["00", "11"] %a5, %b4 : !qco.qubit, !qco.qubit
        %c4 = qassert.eq %c3 == [1, 0] : !qco.qubit
        %c5 = qco.h %c4 : !qco.qubit
        return %a6, %b5, %c5 : !qco.qubit, !qco.qubit, !qco.qubit
  )mlir"
                                                : R"mlir(
        %c5 = qco.h %c3 : !qco.qubit
        return %a3, %b3, %c5 : !qco.qubit, !qco.qubit, !qco.qubit
  )mlir";
  return llvm::cantFail(QCOProgram::fromMLIRString(R"mlir(
    module {
      func.func private @prepare(
          %a0 : !qco.qubit, %b0 : !qco.qubit, %c0 : !qco.qubit)
          -> (!qco.qubit, !qco.qubit, !qco.qubit) {
        %a1 = qco.h %a0 : !qco.qubit
        %a2, %b1 = qco.ctrl(%a1) targets (%t0 = %b0) {
          %t1 = qco.x %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %b3, %c1 = qco.ctrl(%b1) targets (%t0 = %c0) {
          %t1 = qco.x %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a3, %c3 = qco.ctrl(%a2) targets (%t0 = %c1) {
          %t1 = qco.x %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
  )mlir" + assertions + R"mlir(
      }
      func.func @main() -> (i1, i1, i1) attributes {mqt.entry_point} {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %c0 = qco.alloc : !qco.qubit
        %a1, %b1, %c1 = func.call @prepare(%a0, %b0, %c0)
            : (!qco.qubit, !qco.qubit, !qco.qubit)
            -> (!qco.qubit, !qco.qubit, !qco.qubit)
        %a2, %ra = qco.measure %a1 : !qco.qubit
        %b2, %rb = qco.measure %b1 : !qco.qubit
        %ch = qco.h %c1 : !qco.qubit
        %c2, %rc = qco.measure %ch : !qco.qubit
        qco.sink %a2 : !qco.qubit
        qco.sink %b2 : !qco.qubit
        qco.sink %c2 : !qco.qubit
        return %ra, %rb, %rc : i1, i1, i1
      }
    }
  )mlir"));
}

[[nodiscard]] static size_t countAssertions(const QCOProgram& program) {
  size_t count = 0;
  program.module()->walk([&](Operation* op) {
    if (op->getName().getDialectNamespace() == "qassert") {
      ++count;
    }
  });
  return count;
}

/// Returns a three-qubit target with native `u`, `cz`, and `measure`.
[[nodiscard]] static TargetEnvironment
makeEnvironment(const CompilerTarget::Connectivity& connectivity) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, connectivity,
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  return {target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                      ProgramFormat::QIRBase))};
}

namespace {

//===----------------------------------------------------------------------===//
// Without a target
//===----------------------------------------------------------------------===//

struct OutputCase {
  const char* name;
  ProgramFormat format;
  const char* pipeline;
};

class QAssertOutputTest : public ::testing::TestWithParam<OutputCase> {
protected:
  /// Compiles @p program to the output of this case and returns its text.
  [[nodiscard]] static std::optional<std::string> compile(QCOProgram program) {
    auto output = runDefaultPipeline(CompilerInput{std::move(program)},
                                     GetParam().format, GetParam().pipeline);
    if (!output) {
      ADD_FAILURE() << llvm::toString(output.takeError());
      return std::nullopt;
    }
    return std::visit(
        [](const auto& value) -> std::string {
          using T = std::remove_cvref_t<decltype(value)>;
          if constexpr (std::is_base_of_v<Program, T>) {
            return value.str();
          } else if constexpr (std::is_same_v<T, OpenQASMProgram>) {
            return std::string(value.source());
          } else {
            ADD_FAILURE() << "unexpected output format";
            return {};
          }
        },
        *output);
  }
};

TEST_P(QAssertOutputTest, AssertionsDoNotChangeOutput) {
  const auto expected = compile(makeProgram(/*withAssertions=*/false));
  const auto actual = compile(makeProgram(/*withAssertions=*/true));
  ASSERT_TRUE(expected);
  ASSERT_TRUE(actual);
  EXPECT_FALSE(expected->empty());
  EXPECT_EQ(*actual, *expected);
}

INSTANTIATE_TEST_SUITE_P(
    Outputs, QAssertOutputTest,
    ::testing::Values(
        OutputCase{"QC", ProgramFormat::QC, "mqt-qco-default"},
        OutputCase{"OpenQASM3", ProgramFormat::OpenQASM3, "mqt-qco-default"},
        OutputCase{"Jeff", ProgramFormat::Jeff, "mqt-qco-default"},
        OutputCase{"QIRBase", ProgramFormat::QIRBase, "mqt-qco-default"},
        OutputCase{"QIRAdaptive", ProgramFormat::QIRAdaptive,
                   "mqt-qco-default"},
        OutputCase{"QIRBaseCustomPasses", ProgramFormat::QIRBase,
                   "simplify-quantum"}),
    [](const ::testing::TestParamInfo<OutputCase>& info) {
      return std::string(info.param.name);
    });

TEST(QAssertPipelineOutputTest, OptimizedQCOKeepsAssertions) {
  auto output =
      runDefaultPipeline(CompilerInput{makeProgram(/*withAssertions=*/true)},
                         ProgramFormat::QCOOptimized);
  ASSERT_TRUE(static_cast<bool>(output)) << llvm::toString(output.takeError());
  EXPECT_EQ(countAssertions(std::get<QCOProgram>(*output)), 4);
}

//===----------------------------------------------------------------------===//
// With a target
//===----------------------------------------------------------------------===//

/// A way to compile a QCO program for a target.
struct TargetCase {
  const char* name;
  /// Whether the target is a line, which needs routing, or all-to-all.
  bool line;
  LogicalResult (*compile)(QCOProgram&, const TargetEnvironment&);
};

class QAssertTargetTest : public ::testing::TestWithParam<TargetCase> {};

TEST_P(QAssertTargetTest, AssertionsDoNotChangeCompiledProgram) {
  const auto environment = makeEnvironment(
      GetParam().line
          ? CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}})
          : CompilerTarget::Connectivity::allToAll());
  auto expected = makeProgram(/*withAssertions=*/false);
  auto actual = makeProgram(/*withAssertions=*/true);

  // Routing stalls on assertions, so stop here if the preparation keeps them.
  auto prepared = actual.copy();
  ASSERT_TRUE(succeeded(
      prepared.runPassPipeline("mqt-target-prepare", {}, &environment, true)));
  ASSERT_EQ(countAssertions(prepared), 0);

  ASSERT_TRUE(succeeded(GetParam().compile(expected, environment)));
  ASSERT_TRUE(succeeded(GetParam().compile(actual, environment)));
  EXPECT_EQ(countAssertions(actual), 0);
  EXPECT_EQ(actual.str(), expected.str());
}

INSTANTIATE_TEST_SUITE_P(
    Targets, QAssertTargetTest,
    ::testing::Values(
        TargetCase{"Compile", true,
                   [](QCOProgram& program, const TargetEnvironment& target) {
                     return program.compileForTarget(target);
                   }},
        TargetCase{"Synthesize", false,
                   [](QCOProgram& program, const TargetEnvironment& target) {
                     return program.synthesizeForTarget(target);
                   }},
        TargetCase{"StagedPasses", true,
                   [](QCOProgram& program, const TargetEnvironment& target) {
                     return program.runPassPipeline(
                         "mqt-target-prepare,place-and-route,"
                         "mqt-target-finalize",
                         {}, &target, true);
                   }}),
    [](const ::testing::TestParamInfo<TargetCase>& info) {
      return std::string(info.param.name);
    });

} // namespace
