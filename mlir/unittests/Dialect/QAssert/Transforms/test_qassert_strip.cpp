/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qassert_strip.cpp
/// Unit tests for the qassert-strip pass.

#include "mqt/Dialect/QAssert/IR/QAssertDialect.h"
#include "mqt/Dialect/QAssert/IR/QAssertOps.h"
#include "mqt/Dialect/QAssert/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Support/Passes.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <memory>
#include <string>

using namespace mlir;

namespace {
class QAssertStripTest : public ::testing::Test {
protected:
  std::unique_ptr<MLIRContext> context;

  void SetUp() override {
    DialectRegistry registry;
    registry
        .insert<arith::ArithDialect, func::FuncDialect, qassert::QAssertDialect,
                qco::QCODialect, scf::SCFDialect>();
    context = std::make_unique<MLIRContext>(registry);
    context->loadAllAvailableDialects();
  }

  /// Parses @p source, runs qassert-strip, and checks that the result is
  /// linear and contains no assertion.
  [[nodiscard]] OwningOpRef<ModuleOp> strip(StringRef source) const {
    auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
    if (!moduleOp) {
      ADD_FAILURE() << "failed to parse the program";
      return nullptr;
    }
    PassManager pm(context.get());
    pm.addPass(qassert::createStripAssertions());
    EXPECT_TRUE(pm.run(*moduleOp).succeeded());
    EXPECT_TRUE(qco::verifyLinearity(*moduleOp).succeeded());
    size_t assertions = 0;
    moduleOp->walk([&](Operation* op) {
      if (isa<qassert::QAssertDialect>(op->getDialect())) {
        ++assertions;
      }
    });
    EXPECT_EQ(assertions, 0);
    return moduleOp;
  }

  [[nodiscard]] static std::string print(ModuleOp moduleOp) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    moduleOp->print(stream);
    return text;
  }
};

/// One assertion on `%a1, %b0` that defines `%a2, %b1`.
struct AssertionCase {
  const char* name;
  const char* assertion;
};

class QAssertStripEachTest
    : public QAssertStripTest,
      public ::testing::WithParamInterface<AssertionCase> {};

TEST_P(QAssertStripEachTest, RemovesAssertionAndKeepsWires) {
  // The two-qubit gate after the assertion must get the qubits in the same
  // order as the assertion.
  const std::string program = std::string(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1 = qco.h %a0 : !qco.qubit
        )mlir") + GetParam().assertion +
                              R"mlir(
        %a3, %b2 = qco.swap %a2, %b1 : !qco.qubit, !qco.qubit
        qco.sink %a3 : !qco.qubit
        qco.sink %b2 : !qco.qubit
        return
      }
    }
  )mlir";
  auto moduleOp = strip(program);
  ASSERT_TRUE(moduleOp);

  qco::SWAPOp swap;
  moduleOp->walk([&](qco::SWAPOp op) { swap = op; });
  ASSERT_TRUE(swap);
  EXPECT_TRUE(swap.getOperand(0).getDefiningOp<qco::HOp>());
  EXPECT_TRUE(swap.getOperand(1).getDefiningOp<qco::AllocOp>());
}

INSTANTIATE_TEST_SUITE_P(
    AllAssertions, QAssertStripEachTest,
    ::testing::Values(
        AssertionCase{"Sup", "%a2, %b1 = qassert.sup %a1, %b0 : !qco.qubit, "
                             "!qco.qubit"},
        AssertionCase{"Ent", "%a2, %b1 = qassert.ent %a1, %b0 : !qco.qubit, "
                             "!qco.qubit"},
        AssertionCase{"Eq", "%a2, %b1 = qassert.eq %a1, %b0 == [1, 0, 0, 0] "
                            ": !qco.qubit, !qco.qubit"},
        AssertionCase{"Span", "%a2, %b1 = qassert.span [\"00\"] %a1, %b0 : "
                              "!qco.qubit, !qco.qubit"}),
    [](const ::testing::TestParamInfo<AssertionCase>& info) {
      return std::string(info.param.name);
    });

TEST_F(QAssertStripTest, RemovesAssertionsInControlFlowAndFunctions) {
  auto moduleOp = strip(R"mlir(
    module {
      func.func private @check(%q0 : !qco.qubit) -> !qco.qubit {
        %q1 = qassert.sup %q0 : !qco.qubit
        %q2 = qassert.span ["0", "1"] %q1 : !qco.qubit
        return %q2 : !qco.qubit
      }
      func.func @main(%c : i1) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qco.if %c args(%x0 = %a0, %y0 = %b0)
            -> (!qco.qubit, !qco.qubit) {
          %y1, %x1 = qassert.ent %y0, %x0 : !qco.qubit, !qco.qubit
          qco.yield %x1, %y1 : !qco.qubit, !qco.qubit
        } else args(%x0 = %a0, %y0 = %b0) {
          qco.yield %x0, %y0 : !qco.qubit, !qco.qubit
        }
        %a2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%q = %a1)
            -> (!qco.qubit) {
          %h = qco.h %q : !qco.qubit
          %e = qassert.eq %h == [1, 0] : !qco.qubit
          scf.yield %e : !qco.qubit
        }
        %a3 = func.call @check(%a2) : (!qco.qubit) -> !qco.qubit
        qco.sink %a3 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
}

TEST_F(QAssertStripTest, KeepsProgramWithoutAssertions) {
  constexpr StringRef source = R"mlir(
    module {
      func.func @main() -> i1 {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.h %q0 : !qco.qubit
        %q2, %bit = qco.measure %q1 : !qco.qubit
        qco.sink %q2 : !qco.qubit
        return %bit : i1
      }
    }
  )mlir";
  auto expected = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(expected);
  auto moduleOp = strip(source);
  ASSERT_TRUE(moduleOp);
  EXPECT_EQ(print(*moduleOp), print(*expected));
}

TEST_F(QAssertStripTest, IsRegisteredByName) {
  // Pass lists given by name, as in mqt-core compile, find the pass.
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.sup %q0 : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runPassPipeline(*moduleOp, "qassert-strip").succeeded());

  size_t assertions = 0;
  moduleOp->walk([&](qassert::SupOp) { ++assertions; });
  EXPECT_EQ(assertions, 0);
}

} // namespace
