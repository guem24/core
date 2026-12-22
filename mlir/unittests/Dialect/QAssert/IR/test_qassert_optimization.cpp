/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qassert_optimization.cpp
/// Unit tests for QAssert operations in QCO optimization passes.

#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QAssert/IR/QAssertDialect.h"
#include "mqt/Dialect/QAssert/IR/QAssertOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Support/Passes.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>

using namespace mlir;

namespace {
class QAssertOptimizationTest : public ::testing::Test {
protected:
  std::unique_ptr<MLIRContext> context;

  void SetUp() override {
    DialectRegistry registry;
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    qassert::QAssertDialect, qco::QCODialect>();
    func::registerInlinerExtension(registry);
    context = std::make_unique<MLIRContext>(registry);
    context->loadAllAvailableDialects();
  }

  [[nodiscard]] OwningOpRef<ModuleOp> parse(StringRef source) const {
    return parseSourceString<ModuleOp>(source, context.get());
  }

  [[nodiscard]] LogicalResult runPass(ModuleOp moduleOp,
                                      std::unique_ptr<Pass> pass) const {
    PassManager pm(context.get());
    pm.addPass(std::move(pass));
    return pm.run(moduleOp);
  }

  /// Runs simplify-quantum, canonicalize, then remove-dead-gates, on
  /// @p moduleOp. simplify-quantum cancels adjacent inverse gates.
  [[nodiscard]] LogicalResult runCleanup(ModuleOp moduleOp) const {
    PassManager pm(context.get());
    pm.addPass(mqt::createSimplifyQuantum());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(qco::createRemoveDeadGates());
    return pm.run(moduleOp);
  }

  /// Returns the number of operations of type @p OpT in @p moduleOp.
  template <typename OpT> static size_t count(ModuleOp moduleOp) {
    size_t n = 0;
    moduleOp->walk([&](OpT) { ++n; });
    return n;
  }

  /// Returns the operations of type @p OpT in @p moduleOp in program order.
  template <typename OpT> static SmallVector<OpT> collect(ModuleOp moduleOp) {
    SmallVector<OpT> ops;
    moduleOp->walk([&](OpT op) { ops.push_back(op); });
    return ops;
  }
};

//===----------------------------------------------------------------------===//
// Single assertions
//===----------------------------------------------------------------------===//

/// One assertion kind. Every case asserts on the same two qubits, so the tests
/// below share one program.
struct AssertionCase {
  const char* name;
  /// The operation name, such as `qassert.sup`.
  const char* opName;
  /// The assertion. It takes `%a1, %b0` and defines `%a2, %b1`.
  const char* assertion;
};

class QAssertSingleAssertionTest
    : public QAssertOptimizationTest,
      public ::testing::WithParamInterface<AssertionCase> {
protected:
  /// Returns @p program with its `ASSERTION` line replaced by the assertion of
  /// this case.
  [[nodiscard]] static std::string withAssertion(StringRef program) {
    constexpr StringRef placeholder = "ASSERTION";
    const size_t pos = program.find(placeholder);
    return (program.take_front(pos) + GetParam().assertion +
            program.drop_front(pos + placeholder.size()))
        .str();
  }

  /// Returns the operations named like the assertion of this case.
  [[nodiscard]] static SmallVector<Operation*> assertions(ModuleOp moduleOp) {
    SmallVector<Operation*> ops;
    moduleOp->walk([&](Operation* op) {
      if (op->getName().getStringRef() == GetParam().opName) {
        ops.push_back(op);
      }
    });
    return ops;
  }
};

TEST_P(QAssertSingleAssertionTest, SimplifyQuantumKeepsAssertion) {
  auto moduleOp = parse(withAssertion(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %ah = qco.h %a0 : !qco.qubit
        %a1 = qco.h %ah : !qco.qubit
        ASSERTION
        qco.sink %a2 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir"));
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runPass(*moduleOp, mqt::createSimplifyQuantum()).succeeded());

  EXPECT_EQ(count<qco::HOp>(*moduleOp), 0);
  EXPECT_EQ(assertions(*moduleOp).size(), 1);
  EXPECT_EQ(count<qco::AllocOp>(*moduleOp), 2);
}

TEST_P(QAssertSingleAssertionTest, RemoveDeadGatesKeepsObservedGates) {
  auto moduleOp = parse(withAssertion(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1 = qco.h %a0 : !qco.qubit
        ASSERTION
        %a3 = qco.x %a2 : !qco.qubit
        qco.sink %a3 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir"));
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runPass(*moduleOp, qco::createRemoveDeadGates()).succeeded());

  EXPECT_EQ(count<qco::XOp>(*moduleOp), 0);
  EXPECT_EQ(count<qco::HOp>(*moduleOp), 1);
  auto ops = assertions(*moduleOp);
  ASSERT_EQ(ops.size(), 1);
  EXPECT_TRUE(ops.front()->getOperand(0).getDefiningOp<qco::HOp>());
}

TEST_P(QAssertSingleAssertionTest, RemoveDeadGatesKeepsAssertionInIf) {
  // The if contains only the assertion. remove-dead-gates keeps a region
  // operation that contains an assertion, and with it the gate before it.
  auto moduleOp = parse(withAssertion(R"mlir(
    module {
      func.func @main() -> i1 {
        %m0 = qco.alloc : !qco.qubit
        %p0 = qco.alloc : !qco.qubit
        %q0 = qco.alloc : !qco.qubit
        %m1, %c = qco.measure %m0 : !qco.qubit
        %p1 = qco.h %p0 : !qco.qubit
        %p2, %q1 = qco.if %c args(%a1 = %p1, %b0 = %q0)
            -> (!qco.qubit, !qco.qubit) {
          ASSERTION
          qco.yield %a2, %b1 : !qco.qubit, !qco.qubit
        } else args(%a1 = %p1, %b0 = %q0) {
          qco.yield %a1, %b0 : !qco.qubit, !qco.qubit
        }
        qco.sink %m1 : !qco.qubit
        qco.sink %p2 : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return %c : i1
      }
    }
  )mlir"));
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runPass(*moduleOp, qco::createRemoveDeadGates()).succeeded());

  EXPECT_EQ(count<qco::IfOp>(*moduleOp), 1);
  EXPECT_EQ(assertions(*moduleOp).size(), 1);
  EXPECT_EQ(count<qco::HOp>(*moduleOp), 1);
}

TEST_P(QAssertSingleAssertionTest, InlinerCopiesAssertionToEachCall) {
  // The second call swaps the qubits, so each copy must use the qubits of its
  // own call.
  auto moduleOp = parse(withAssertion(R"mlir(
    module {
      func.func private @check(%a1 : !qco.qubit, %b0 : !qco.qubit)
          -> (!qco.qubit, !qco.qubit) {
        ASSERTION
        return %a2, %b1 : !qco.qubit, !qco.qubit
      }
      func.func @main() {
        %p0 = qco.alloc : !qco.qubit
        %q0 = qco.alloc : !qco.qubit
        %p1, %q1 = func.call @check(%p0, %q0)
            : (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
        %p2 = qco.h %p1 : !qco.qubit
        %q2 = qco.x %q1 : !qco.qubit
        %q3, %p3 = func.call @check(%q2, %p2)
            : (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
        qco.sink %p3 : !qco.qubit
        qco.sink %q3 : !qco.qubit
        return
      }
    }
  )mlir"));
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runPass(*moduleOp, createInlinerPass()).succeeded());

  EXPECT_EQ(count<func::CallOp>(*moduleOp), 0);
  EXPECT_EQ(count<func::FuncOp>(*moduleOp), 1);
  EXPECT_TRUE(qco::verifyLinearity(*moduleOp).succeeded());
  auto ops = assertions(*moduleOp);
  ASSERT_EQ(ops.size(), 2);
  EXPECT_TRUE(ops[0]->getOperand(0).getDefiningOp<qco::AllocOp>());
  EXPECT_TRUE(ops[0]->getOperand(1).getDefiningOp<qco::AllocOp>());
  EXPECT_TRUE(ops[1]->getOperand(0).getDefiningOp<qco::XOp>());
  EXPECT_TRUE(ops[1]->getOperand(1).getDefiningOp<qco::HOp>());
}

INSTANTIATE_TEST_SUITE_P(
    AllAssertions, QAssertSingleAssertionTest,
    ::testing::Values(
        AssertionCase{"Sup", "qassert.sup",
                      "%a2, %b1 = qassert.sup %a1, %b0 : !qco.qubit, "
                      "!qco.qubit"},
        AssertionCase{"Ent", "qassert.ent",
                      "%a2, %b1 = qassert.ent %a1, %b0 : !qco.qubit, "
                      "!qco.qubit"},
        AssertionCase{"Eq", "qassert.eq",
                      "%a2, %b1 = qassert.eq %a1, %b0 == [1, 0, 0, 0] : "
                      "!qco.qubit, !qco.qubit"},
        AssertionCase{"Span", "qassert.span",
                      "%a2, %b1 = qassert.span [\"00\"] %a1, %b0 : "
                      "!qco.qubit, !qco.qubit"}),
    [](const ::testing::TestParamInfo<AssertionCase>& info) {
      return std::string(info.param.name);
    });

TEST_F(QAssertOptimizationTest, RemoveDeadGatesRemovesIfWithoutAssertion) {
  // Control: the same dead if with a gate instead of an assertion is removed
  // together with the gate before it.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() -> i1 {
        %m0 = qco.alloc : !qco.qubit
        %p0 = qco.alloc : !qco.qubit
        %m1, %c = qco.measure %m0 : !qco.qubit
        %p1 = qco.h %p0 : !qco.qubit
        %p2 = qco.if %c args(%x0 = %p1) -> (!qco.qubit) {
          %x1 = qco.x %x0 : !qco.qubit
          qco.yield %x1 : !qco.qubit
        } else args(%x0 = %p1) {
          qco.yield %x0 : !qco.qubit
        }
        qco.sink %m1 : !qco.qubit
        qco.sink %p2 : !qco.qubit
        return %c : i1
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runPass(*moduleOp, qco::createRemoveDeadGates()).succeeded());

  EXPECT_EQ(count<qco::IfOp>(*moduleOp), 0);
  EXPECT_EQ(count<qco::HOp>(*moduleOp), 0);
}

//===----------------------------------------------------------------------===//
// Several assertions
//===----------------------------------------------------------------------===//

TEST_F(QAssertOptimizationTest, RemoveDeadGatesKeepsAssertionInElseOrNestedIf) {
  // The assertion sits only in the else branch, or in an if inside an if.
  // remove-dead-gates must look through every region of the outer if.
  struct Case {
    const char* name;
    const char* program;
  };
  for (const auto& [name, program] : {
           Case{
               .name = "ElseBranch",
               .program = R"mlir(
    module {
      func.func @main() -> i1 {
        %m0 = qco.alloc : !qco.qubit
        %p0 = qco.alloc : !qco.qubit
        %m1, %c = qco.measure %m0 : !qco.qubit
        %p1 = qco.h %p0 : !qco.qubit
        %p2 = qco.if %c args(%x0 = %p1) -> (!qco.qubit) {
          qco.yield %x0 : !qco.qubit
        } else args(%x0 = %p1) {
          %x1 = qassert.sup %x0 : !qco.qubit
          qco.yield %x1 : !qco.qubit
        }
        qco.sink %m1 : !qco.qubit
        qco.sink %p2 : !qco.qubit
        return %c : i1
      }
    }
  )mlir",
           },
           Case{
               .name = "NestedIf",
               .program = R"mlir(
    module {
      func.func @main() -> i1 {
        %m0 = qco.alloc : !qco.qubit
        %p0 = qco.alloc : !qco.qubit
        %m1, %c = qco.measure %m0 : !qco.qubit
        %p1 = qco.h %p0 : !qco.qubit
        %p2 = qco.if %c args(%x0 = %p1) -> (!qco.qubit) {
          %x1 = qco.x %x0 : !qco.qubit
          %x2 = qco.if %c args(%y0 = %x1) -> (!qco.qubit) {
            %y1 = qassert.sup %y0 : !qco.qubit
            qco.yield %y1 : !qco.qubit
          } else args(%y0 = %x1) {
            qco.yield %y0 : !qco.qubit
          }
          qco.yield %x2 : !qco.qubit
        } else args(%x0 = %p1) {
          qco.yield %x0 : !qco.qubit
        }
        qco.sink %m1 : !qco.qubit
        qco.sink %p2 : !qco.qubit
        return %c : i1
      }
    }
  )mlir",
           },
       }) {
    SCOPED_TRACE(name);
    auto moduleOp = parse(program);
    ASSERT_TRUE(moduleOp);

    ASSERT_TRUE(runPass(*moduleOp, qco::createRemoveDeadGates()).succeeded());

    EXPECT_EQ(count<qassert::SupOp>(*moduleOp), 1);
    EXPECT_EQ(count<qco::HOp>(*moduleOp), 1);
  }
}

TEST_F(QAssertOptimizationTest, ChainedAssertionsSurviveCleanup) {
  // Bell pair, then all four assertions directly after each other.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1 = qco.h %a0 : !qco.qubit
        %a2, %b1 = qco.ctrl(%a1) targets (%t0 = %b0) {
          %t1 = qco.x %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a3, %b2 = qassert.sup %a2, %b1 : !qco.qubit, !qco.qubit
        %a4, %b3 = qassert.ent %a3, %b2 : !qco.qubit, !qco.qubit
        %a5, %b4 = qassert.eq %a4, %b3 == [0.707, 0, 0, 0.707]
            : !qco.qubit, !qco.qubit
        %a6, %b5 = qassert.span ["00", "11"] %a5, %b4 : !qco.qubit, !qco.qubit
        qco.sink %a6 : !qco.qubit
        qco.sink %b5 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runCleanup(*moduleOp).succeeded());

  EXPECT_EQ(count<qco::HOp>(*moduleOp), 1);
  EXPECT_EQ(count<qco::CtrlOp>(*moduleOp), 1);
  auto sups = collect<qassert::SupOp>(*moduleOp);
  auto ents = collect<qassert::EntOp>(*moduleOp);
  auto eqs = collect<qassert::EqOp>(*moduleOp);
  auto spans = collect<qassert::SpanOp>(*moduleOp);
  ASSERT_EQ(sups.size(), 1);
  ASSERT_EQ(ents.size(), 1);
  ASSERT_EQ(eqs.size(), 1);
  ASSERT_EQ(spans.size(), 1);

  // The chain keeps its order and every qubit keeps its position.
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_TRUE(sups[0].getQubitsIn()[i].getDefiningOp<qco::CtrlOp>());
    EXPECT_EQ(ents[0].getQubitsIn()[i], sups[0].getQubitsOut()[i]);
    EXPECT_EQ(eqs[0].getQubitsIn()[i], ents[0].getQubitsOut()[i]);
    EXPECT_EQ(spans[0].getQubitsIn()[i], eqs[0].getQubitsOut()[i]);
  }
}

TEST_F(QAssertOptimizationTest, OverlappingAssertionsKeepWires) {
  // GHZ on a, b, c. Each qubit flows through several assertions.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %c0 = qco.alloc : !qco.qubit
        %a1 = qco.h %a0 : !qco.qubit
        %a2, %b1 = qco.ctrl(%a1) targets (%t0 = %b0) {
          %t1 = qco.x %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %b2, %c1 = qco.ctrl(%b1) targets (%u0 = %c0) {
          %u1 = qco.x %u0 : !qco.qubit
          qco.yield %u1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a3, %b3 = qassert.ent %a2, %b2 : !qco.qubit, !qco.qubit
        %b4, %c2 = qassert.ent %b3, %c1 : !qco.qubit, !qco.qubit
        %a4, %c3 = qassert.sup %a3, %c2 : !qco.qubit, !qco.qubit
        %a5, %b5, %c4 = qassert.span ["000", "111"] %a4, %b4, %c3
            : !qco.qubit, !qco.qubit, !qco.qubit
        qco.sink %a5 : !qco.qubit
        qco.sink %b5 : !qco.qubit
        qco.sink %c4 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runCleanup(*moduleOp).succeeded());

  EXPECT_EQ(count<qco::HOp>(*moduleOp), 1);
  EXPECT_EQ(count<qco::CtrlOp>(*moduleOp), 2);
  auto ents = collect<qassert::EntOp>(*moduleOp);
  auto sups = collect<qassert::SupOp>(*moduleOp);
  auto spans = collect<qassert::SpanOp>(*moduleOp);
  ASSERT_EQ(ents.size(), 2);
  ASSERT_EQ(sups.size(), 1);
  ASSERT_EQ(spans.size(), 1);

  auto entAB = ents[0];
  auto entBC = ents[1];
  // b leaves the first ent at position 1 and enters the second at position 0.
  EXPECT_EQ(entBC.getQubitsIn()[0], entAB.getQubitsOut()[1]);
  // sup takes a from the first ent and c from the second.
  EXPECT_EQ(sups[0].getQubitsIn()[0], entAB.getQubitsOut()[0]);
  EXPECT_EQ(sups[0].getQubitsIn()[1], entBC.getQubitsOut()[1]);
  // span gets a, b, c back in that order.
  EXPECT_EQ(spans[0].getQubitsIn()[0], sups[0].getQubitsOut()[0]);
  EXPECT_EQ(spans[0].getQubitsIn()[1], entBC.getQubitsOut()[0]);
  EXPECT_EQ(spans[0].getQubitsIn()[2], sups[0].getQubitsOut()[1]);
}

TEST_F(QAssertOptimizationTest, ReorderedOperandsKeepWires) {
  // a = |1>, b = |0>. The second span lists the qubits as (b, a), so its
  // bitstring is "01"; eq is back in the order (a, b), so "10" is index 2.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1 = qco.x %a0 : !qco.qubit
        %a2, %b1 = qassert.span ["10"] %a1, %b0 : !qco.qubit, !qco.qubit
        %b2, %a3 = qassert.span ["01"] %b1, %a2 : !qco.qubit, !qco.qubit
        %a4, %b3 = qassert.eq %a3, %b2 == [0, 0, 1, 0] : !qco.qubit, !qco.qubit
        qco.sink %a4 : !qco.qubit
        qco.sink %b3 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runCleanup(*moduleOp).succeeded());

  EXPECT_EQ(count<qco::XOp>(*moduleOp), 1);
  auto spans = collect<qassert::SpanOp>(*moduleOp);
  auto eqs = collect<qassert::EqOp>(*moduleOp);
  ASSERT_EQ(spans.size(), 2);
  ASSERT_EQ(eqs.size(), 1);

  auto straight = spans[0];
  auto swapped = spans[1];
  EXPECT_TRUE(straight.getQubitsIn()[0].getDefiningOp<qco::XOp>());
  EXPECT_EQ(swapped.getQubitsIn()[0], straight.getQubitsOut()[1]);
  EXPECT_EQ(swapped.getQubitsIn()[1], straight.getQubitsOut()[0]);
  EXPECT_EQ(eqs[0].getQubitsIn()[0], swapped.getQubitsOut()[1]);
  EXPECT_EQ(eqs[0].getQubitsIn()[1], swapped.getQubitsOut()[0]);
}

TEST_F(QAssertOptimizationTest, InterleavedAssertionsBlockGateCancellation) {
  // h, cx, cx, h is the identity, so without the assertions the cleanup
  // cancels both pairs. Each assertion observes the state between two gates of
  // a pair, so the pairs must not cancel. The measurement keeps the gates from
  // being removed as dead.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() -> i1 {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1 = qco.h %a0 : !qco.qubit
        %a2 = qassert.sup %a1 : !qco.qubit
        %a3, %b1 = qco.ctrl(%a2) targets (%t0 = %b0) {
          %t1 = qco.x %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a4, %b2 = qassert.ent %a3, %b1 : !qco.qubit, !qco.qubit
        %a5, %b3 = qco.ctrl(%a4) targets (%u0 = %b2) {
          %u1 = qco.x %u0 : !qco.qubit
          qco.yield %u1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a6 = qco.h %a5 : !qco.qubit
        %a7, %b4 = qassert.span ["00"] %a6, %b3 : !qco.qubit, !qco.qubit
        %a8 = qco.y %a7 : !qco.qubit
        %a9, %bit = qco.measure %a8 : !qco.qubit
        qco.sink %a9 : !qco.qubit
        qco.sink %b4 : !qco.qubit
        return %bit : i1
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runCleanup(*moduleOp).succeeded());

  EXPECT_EQ(count<qco::YOp>(*moduleOp), 1);
  EXPECT_EQ(count<qco::HOp>(*moduleOp), 2);
  EXPECT_EQ(count<qco::CtrlOp>(*moduleOp), 2);
  auto sups = collect<qassert::SupOp>(*moduleOp);
  auto ents = collect<qassert::EntOp>(*moduleOp);
  auto spans = collect<qassert::SpanOp>(*moduleOp);
  ASSERT_EQ(sups.size(), 1);
  ASSERT_EQ(ents.size(), 1);
  ASSERT_EQ(spans.size(), 1);

  // Each assertion still sits between the same gates.
  EXPECT_TRUE(sups[0].getQubitsIn()[0].getDefiningOp<qco::HOp>());
  EXPECT_TRUE(ents[0].getQubitsIn()[0].getDefiningOp<qco::CtrlOp>());
  EXPECT_TRUE(ents[0].getQubitsIn()[1].getDefiningOp<qco::CtrlOp>());
  EXPECT_TRUE(spans[0].getQubitsIn()[0].getDefiningOp<qco::HOp>());
  EXPECT_TRUE(spans[0].getQubitsIn()[1].getDefiningOp<qco::CtrlOp>());
}

TEST_F(QAssertOptimizationTest, CleanupCancelsPairsWithoutAssertions) {
  // Control for InterleavedAssertionsBlockGateCancellation: without the
  // assertions, the cleanup cancels both pairs. The measured y stays.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() -> i1 {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1 = qco.h %a0 : !qco.qubit
        %a3, %b1 = qco.ctrl(%a1) targets (%t0 = %b0) {
          %t1 = qco.x %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a5, %b3 = qco.ctrl(%a3) targets (%u0 = %b1) {
          %u1 = qco.x %u0 : !qco.qubit
          qco.yield %u1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a6 = qco.h %a5 : !qco.qubit
        %a8 = qco.y %a6 : !qco.qubit
        %a9, %bit = qco.measure %a8 : !qco.qubit
        qco.sink %a9 : !qco.qubit
        qco.sink %b3 : !qco.qubit
        return %bit : i1
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(runCleanup(*moduleOp).succeeded());

  EXPECT_EQ(count<qco::HOp>(*moduleOp), 0);
  EXPECT_EQ(count<qco::CtrlOp>(*moduleOp), 0);
  EXPECT_EQ(count<qco::YOp>(*moduleOp), 1);
}

//===----------------------------------------------------------------------===//
// QCO pipelines
//===----------------------------------------------------------------------===//

/// Counts of the operation kinds that the control test compares.
struct KindCounts {
  size_t h;
  size_t ctrl;
  size_t rx;
  size_t x;
  size_t ifs;
  size_t allocs;
};

/// A QCO pipeline from `mqt/Support/Passes.h`.
struct PipelineCase {
  const char* name;
  void (*populate)(OpPassManager&);
  /// The kinds that the pipeline must reduce in PIPELINE_PROGRAM without its
  /// assertions (true = must reduce).
  struct {
    bool h;
    bool ctrl;
    bool rx;
    bool x;
    bool ifs;
    bool allocs;
  } reduces;
  /// Whether the pipeline cancels the controlled and X pairs completely.
  bool cancelsPairs;
};

class QAssertPipelineTest : public QAssertOptimizationTest,
                            public ::testing::WithParamInterface<PipelineCase> {
};

/// A program in which each assertion sits between two gates that the
/// pipelines would cancel or merge without it. Two more assertions sit before a
/// sink: one after an h that remove-dead-gates would remove, and one on a qubit
/// that the cleanup would remove as unused.
constexpr const char* PIPELINE_PROGRAM = R"mlir(
    module {
      func.func private @check(%q0 : !qco.qubit) -> !qco.qubit {
        %t = arith.constant 0.5 : f64
        %q1 = qco.rx(%t) %q0 : !qco.qubit
        // No pass evaluates assertions, so the reference need not match.
        %q2 = qassert.eq %q1 == [0.707, 0.707] : !qco.qubit
        %q3 = qco.rx(%t) %q2 : !qco.qubit
        return %q3 : !qco.qubit
      }
      func.func @main() -> (i1, i1, i1) {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %m0 = qco.alloc : !qco.qubit
        %a1 = qco.h %a0 : !qco.qubit
        %a2 = qassert.sup %a1 : !qco.qubit
        %a3 = qco.h %a2 : !qco.qubit
        %a4, %b1 = qco.ctrl(%a3) targets (%s0 = %b0) {
          %s1 = qco.x %s0 : !qco.qubit
          qco.yield %s1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %a5, %b2 = qassert.ent %a4, %b1 : !qco.qubit, !qco.qubit
        %a6, %b3 = qco.ctrl(%a5) targets (%s0 = %b2) {
          %s1 = qco.x %s0 : !qco.qubit
          qco.yield %s1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %m1 = qco.h %m0 : !qco.qubit
        %m2, %c = qco.measure %m1 : !qco.qubit
        %b4 = qco.if %c args(%x0 = %b3) -> (!qco.qubit) {
          %x1 = qco.x %x0 : !qco.qubit
          %x2 = qassert.span ["0", "1"] %x1 : !qco.qubit
          %x3 = qco.x %x2 : !qco.qubit
          qco.yield %x3 : !qco.qubit
        } else args(%x0 = %b3) {
          qco.yield %x0 : !qco.qubit
        }
        %a7 = func.call @check(%a6) : (!qco.qubit) -> !qco.qubit
        %a8, %ra = qco.measure %a7 : !qco.qubit
        %b5, %rb = qco.measure %b4 : !qco.qubit
        qco.sink %a8 : !qco.qubit
        qco.sink %b5 : !qco.qubit
        qco.sink %m2 : !qco.qubit
        %u0 = qco.alloc : !qco.qubit
        %u1 = qco.h %u0 : !qco.qubit
        %u2 = qassert.span ["0", "1"] %u1 : !qco.qubit
        qco.sink %u2 : !qco.qubit
        %v0 = qco.alloc : !qco.qubit
        %v1 = qassert.span ["0"] %v0 : !qco.qubit
        qco.sink %v1 : !qco.qubit
        return %c, %ra, %rb : i1, i1, i1
      }
    }
  )mlir";

// Assertions are pure wire operations, so a QCO pass could remove them or
// move gates across them. Without the assertions, every pipeline changes
// PIPELINE_PROGRAM (see PipelineChangesProgramWithoutAssertions).
TEST_P(QAssertPipelineTest, KeepsEveryAssertionOnItsWire) {
  auto moduleOp = parse(PIPELINE_PROGRAM);
  ASSERT_TRUE(moduleOp);

  PassManager pm(context.get());
  GetParam().populate(pm);
  ASSERT_TRUE(pm.run(*moduleOp).succeeded());
  ASSERT_TRUE(qco::verifyLinearity(*moduleOp).succeeded());

  auto sups = collect<qassert::SupOp>(*moduleOp);
  auto ents = collect<qassert::EntOp>(*moduleOp);
  auto eqs = collect<qassert::EqOp>(*moduleOp);
  auto spans = collect<qassert::SpanOp>(*moduleOp);
  ASSERT_EQ(sups.size(), 1);
  ASSERT_EQ(ents.size(), 1);
  ASSERT_EQ(eqs.size(), 1);
  ASSERT_EQ(spans.size(), 3);

  // Each qubit of an assertion must come from the first gate of its pair and
  // go on to the second gate.
  const auto expectBetween = [](Operation* assertion, auto isFirst,
                                auto isSecond) {
    SCOPED_TRACE(assertion->getName().getStringRef().str());
    Operation* first = assertion->getOperand(0).getDefiningOp();
    ASSERT_NE(first, nullptr);
    EXPECT_TRUE(isFirst(first));
    ASSERT_TRUE(assertion->getResult(0).hasOneUse());
    Operation* second = *assertion->getResult(0).getUsers().begin();
    EXPECT_TRUE(isSecond(second));
    for (size_t i = 1; i < assertion->getNumOperands(); ++i) {
      EXPECT_EQ(assertion->getOperand(i).getDefiningOp(), first);
      ASSERT_TRUE(assertion->getResult(i).hasOneUse());
      EXPECT_EQ(*assertion->getResult(i).getUsers().begin(), second);
    }
  };
  const auto isH = [](Operation* op) { return isa<qco::HOp>(op); };
  const auto isCtrl = [](Operation* op) { return isa<qco::CtrlOp>(op); };
  const auto isRX = [](Operation* op) { return isa<qco::RXOp>(op); };
  const auto isX = [](Operation* op) { return isa<qco::XOp>(op); };
  expectBetween(sups.front(), isH, isH);
  expectBetween(ents.front(), isCtrl, isCtrl);
  expectBetween(eqs.front(), isRX, isRX);
  // reuse-qubits replaces a sink followed by an allocation with a reset.
  const auto isSinkOrReset = [](Operation* op) {
    return isa<qco::SinkOp, qco::ResetOp>(op);
  };
  const auto isAllocOrReset = [](Operation* op) {
    return isa<qco::AllocOp, qco::ResetOp>(op);
  };
  // The span in the qco.if, and the two before a sink: after the h it allows
  // two states, after the allocation only "0".
  const auto inIf = [](qassert::SpanOp span) {
    return span->getParentOfType<qco::IfOp>() != nullptr;
  };
  const auto beforeSink = [&](size_t numStates) {
    return llvm::find_if(spans, [&](qassert::SpanOp span) {
      return !inIf(span) && span.getStates().size() == numStates;
    });
  };
  auto* spanInIf = llvm::find_if(spans, inIf);
  auto* spanAfterH = beforeSink(2);
  auto* spanAfterAlloc = beforeSink(1);
  ASSERT_NE(spanInIf, spans.end());
  ASSERT_NE(spanAfterH, spans.end());
  ASSERT_NE(spanAfterAlloc, spans.end());
  expectBetween(*spanInIf, isX, isX);
  expectBetween(*spanAfterH, isH, isSinkOrReset);
  expectBetween(*spanAfterAlloc, isAllocOrReset, isSinkOrReset);
}

// Control for KeepsEveryAssertionOnItsWire: without the assertions, each
// pipeline changes the program, so the assertions are what keeps it.
TEST_P(QAssertPipelineTest, PipelineChangesProgramWithoutAssertions) {
  auto moduleOp = parse(PIPELINE_PROGRAM);
  ASSERT_TRUE(moduleOp);
  SmallVector<Operation*> assertionOps;
  moduleOp->walk([&](Operation* op) {
    if (isa<qassert::QAssertDialect>(op->getDialect())) {
      assertionOps.push_back(op);
    }
  });
  for (Operation* op : assertionOps) {
    op->replaceAllUsesWith(op->getOperands());
    op->erase();
  }

  const auto countKinds = [&] {
    return KindCounts{
        .h = count<qco::HOp>(*moduleOp),
        .ctrl = count<qco::CtrlOp>(*moduleOp),
        .rx = count<qco::RXOp>(*moduleOp),
        .x = count<qco::XOp>(*moduleOp),
        .ifs = count<qco::IfOp>(*moduleOp),
        .allocs = count<qco::AllocOp>(*moduleOp),
    };
  };
  const auto before = countKinds();

  PassManager pm(context.get());
  GetParam().populate(pm);
  ASSERT_TRUE(pm.run(*moduleOp).succeeded());

  const auto after = countKinds();
  const auto& reduces = GetParam().reduces;
  if (reduces.h) {
    EXPECT_LT(after.h, before.h);
  }
  if (reduces.ctrl) {
    EXPECT_LT(after.ctrl, before.ctrl);
  }
  if (reduces.rx) {
    EXPECT_LT(after.rx, before.rx);
  }
  if (reduces.x) {
    EXPECT_LT(after.x, before.x);
  }
  if (reduces.ifs) {
    EXPECT_LT(after.ifs, before.ifs);
  }
  if (reduces.allocs) {
    EXPECT_LT(after.allocs, before.allocs);
  }
  if (GetParam().cancelsPairs) {
    EXPECT_EQ(after.ctrl, 0);
    EXPECT_EQ(after.x, 0);
  }
}

INSTANTIATE_TEST_SUITE_P(
    SharedPipelines, QAssertPipelineTest,
    ::testing::Values(
        // Removes the qubit that only the last span uses.
        PipelineCase{
            .name = "Cleanup",
            .populate =
                [](OpPassManager& pm) { populateQCOCleanupPipeline(pm); },
            .reduces = {.h = false,
                        .ctrl = false,
                        .rx = false,
                        .x = false,
                        .ifs = false,
                        .allocs = true},
            .cancelsPairs = false,
        },
        // Cancels or merges the pairs around sup, ent, eq, and the span in the
        // qco.if.
        PipelineCase{
            .name = "DefaultOptimization",
            .populate = populateDefaultQCOOptimizationPipeline,
            .reduces = {.h = true,
                        .ctrl = true,
                        .rx = true,
                        .x = true,
                        .ifs = true,
                        .allocs = false},
            .cancelsPairs = true,
        },
        // Removes the h before the span that precedes a sink.
        PipelineCase{
            .name = "QubitReuse",
            .populate = populateQubitReusePipeline,
            .reduces = {.h = true,
                        .ctrl = false,
                        .rx = false,
                        .x = false,
                        .ifs = false,
                        .allocs = false},
            .cancelsPairs = false,
        }),
    [](const ::testing::TestParamInfo<PipelineCase>& info) {
      return std::string(info.param.name);
    });

} // namespace
