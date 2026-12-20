/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qassert_ir.cpp
/// Unit tests for the QAssert MLIR dialect.

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QAssert/IR/QAssertDialect.h"
#include "mqt/Dialect/QAssert/IR/QAssertOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <complex>
#include <cstddef>
#include <memory>
#include <string>

using namespace mlir;

namespace {
class QAssertIRTest : public ::testing::Test {
protected:
  std::unique_ptr<MLIRContext> context;

  void SetUp() override {
    DialectRegistry registry;
    registry
        .insert<arith::ArithDialect, func::FuncDialect, mqt::MQTDialect,
                qassert::QAssertDialect, qco::QCODialect, scf::SCFDialect>();
    context = std::make_unique<MLIRContext>(registry);
    context->loadAllAvailableDialects();
  }

  [[nodiscard]] OwningOpRef<ModuleOp> parse(StringRef source) const {
    return parseSourceString<ModuleOp>(source, context.get());
  }

  /// Expects that parsing @p source fails with a diagnostic containing
  /// @p expected.
  void expectRejected(StringRef source, StringRef expected) const {
    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& message) {
      diagnostics += message.str();
      diagnostics += '\n';
      return success();
    });
    EXPECT_FALSE(parse(source));
    EXPECT_TRUE(StringRef(diagnostics).contains(expected)) << diagnostics;
  }

  /// Returns the only operation of type @p OpT in @p moduleOp, or a null op.
  template <typename OpT> static OpT findSingle(ModuleOp moduleOp) {
    OpT found;
    size_t count = 0;
    moduleOp->walk([&](OpT op) {
      found = op;
      ++count;
    });
    return count == 1 ? found : OpT();
  }
};

//===----------------------------------------------------------------------===//
// Rules shared by all assertions
//===----------------------------------------------------------------------===//

/// An invalid assertion and the diagnostic the verifier must report.
struct RejectionCase {
  const char* name;
  /// The invalid operation. It may use the qubits `%a` and `%b`.
  const char* op;
  const char* message;
};

class QAssertRejectionTest
    : public QAssertIRTest,
      public ::testing::WithParamInterface<RejectionCase> {
public:
  /// Names each test after its case, such as `Sup`.
  [[nodiscard]] static std::string
  caseName(const ::testing::TestParamInfo<RejectionCase>& info) {
    return info.param.name;
  }
};

TEST_P(QAssertRejectionTest, RejectsInvalidAssertion) {
  const auto source = (R"mlir(
    module {
      func.func @main() {
        %a = qco.alloc : !qco.qubit
        %b = qco.alloc : !qco.qubit
        )mlir" + Twine(GetParam().op) +
                       R"mlir(
        return
      }
    }
  )mlir")
                          .str();
  expectRejected(source, GetParam().message);
}

constexpr const char* TOO_FEW_QUBITS = "number of qubits must be at least 1";
constexpr const char* COUNT_MISMATCH = "input and output qubit types match";

INSTANTIATE_TEST_SUITE_P(
    TooFewQubits, QAssertRejectionTest,
    ::testing::Values(
        RejectionCase{"Sup", R"mlir("qassert.sup"() : () -> ())mlir",
                      TOO_FEW_QUBITS},
        RejectionCase{"Ent", R"mlir(%r = qassert.ent %a : !qco.qubit)mlir",
                      "number of qubits must be at least 2"},
        RejectionCase{
            "Eq",
            R"mlir("qassert.eq"() <{reference = dense<[(1.0, 0.0)]> : tensor<1xcomplex<f64>>}> : () -> ())mlir",
            TOO_FEW_QUBITS},
        RejectionCase{
            "Span", R"mlir("qassert.span"() <{states = ["0"]}> : () -> ())mlir",
            TOO_FEW_QUBITS}),
    QAssertRejectionTest::caseName);

INSTANTIATE_TEST_SUITE_P(
    ResultCountMismatch, QAssertRejectionTest,
    ::testing::Values(
        RejectionCase{
            "Sup",
            R"mlir(%r = "qassert.sup"(%a, %b) : (!qco.qubit, !qco.qubit) -> !qco.qubit)mlir",
            COUNT_MISMATCH},
        RejectionCase{
            "Ent",
            R"mlir(%r = "qassert.ent"(%a, %b) : (!qco.qubit, !qco.qubit) -> !qco.qubit)mlir",
            COUNT_MISMATCH},
        RejectionCase{
            "Eq",
            R"mlir(%r = "qassert.eq"(%a, %b) <{reference = dense<[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]> : tensor<4xcomplex<f64>>}> : (!qco.qubit, !qco.qubit) -> !qco.qubit)mlir",
            COUNT_MISMATCH},
        RejectionCase{
            "Span",
            R"mlir(%r = "qassert.span"(%a, %b) <{states = ["00"]}> : (!qco.qubit, !qco.qubit) -> !qco.qubit)mlir",
            COUNT_MISMATCH}),
    QAssertRejectionTest::caseName);

//===----------------------------------------------------------------------===//
// `qassert.sup`
//===----------------------------------------------------------------------===//

TEST_F(QAssertIRTest, ParsesSupSingleQubitAssertion) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.h %q0 : !qco.qubit
        %q2 = qassert.sup %q1 : !qco.qubit
        qco.sink %q2 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto sup = findSingle<qassert::SupOp>(*moduleOp);
  ASSERT_TRUE(sup);
  EXPECT_EQ(sup.getQubitsIn().size(), 1);
  EXPECT_EQ(sup.getQubitsOut().size(), 1);
}

TEST_F(QAssertIRTest, ParsesSupMultiQubitAssertion) {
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
        qco.sink %a3 : !qco.qubit
        qco.sink %b2 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto sup = findSingle<qassert::SupOp>(*moduleOp);
  ASSERT_TRUE(sup);
  EXPECT_EQ(sup.getQubitsIn().size(), 2);
  EXPECT_EQ(sup.getQubitsOut().size(), 2);
}

//===----------------------------------------------------------------------===//
// `qassert.ent`
//===----------------------------------------------------------------------===//

TEST_F(QAssertIRTest, ParsesEntAssertion) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %c0 = qco.alloc : !qco.qubit
        %a1, %b1, %c1 = qassert.ent %a0, %b0, %c0 : !qco.qubit, !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        qco.sink %c1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto ent = findSingle<qassert::EntOp>(*moduleOp);
  ASSERT_TRUE(ent);
  EXPECT_EQ(ent.getQubitsIn().size(), 3);
  EXPECT_EQ(ent.getQubitsOut().size(), 3);
}

//===----------------------------------------------------------------------===//
// `qassert.eq` syntax
//===----------------------------------------------------------------------===//

TEST_F(QAssertIRTest, ParsesEqAssertion) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.eq %a0, %b0 == [0.707, 0, 0, 0.707]
            : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto eq = findSingle<qassert::EqOp>(*moduleOp);
  ASSERT_TRUE(eq);
  EXPECT_EQ(eq.getQubitsIn().size(), 2);
  EXPECT_EQ(eq.getQubitsOut().size(), 2);
  EXPECT_EQ(eq.getReference().getNumElements(), 4);
  EXPECT_DOUBLE_EQ(eq.getSimilarityThreshold().convertToDouble(), 0.99999);
}

TEST_F(QAssertIRTest, ParsesEqThreshold) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [0.707, 0.707] threshold 0.999 : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto eq = findSingle<qassert::EqOp>(*moduleOp);
  ASSERT_TRUE(eq);
  EXPECT_DOUBLE_EQ(eq.getSimilarityThreshold().convertToDouble(), 0.999);
}

TEST_F(QAssertIRTest, ParsesEqRealAndComplexAmplitudes) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [0.707, (-0.5, 0.5)] : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto eq = findSingle<qassert::EqOp>(*moduleOp);
  ASSERT_TRUE(eq);
  const auto amplitudes =
      llvm::to_vector(cast<DenseElementsAttr>(eq.getReference())
                          .getValues<std::complex<double>>());
  ASSERT_EQ(amplitudes.size(), 2);
  EXPECT_EQ(amplitudes[0], std::complex<double>(0.707, 0.0));
  EXPECT_EQ(amplitudes[1], std::complex<double>(-0.5, 0.5));
}

TEST_F(QAssertIRTest, PrintsEqInParsableSyntax) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [0.707, (0.0, -0.707)] threshold 0.999
            : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  std::string printed;
  llvm::raw_string_ostream stream(printed);
  moduleOp->print(stream);
  EXPECT_TRUE(StringRef(printed).contains("qassert.eq %")) << printed;
  EXPECT_TRUE(StringRef(printed).contains("== [")) << printed;
  EXPECT_TRUE(StringRef(printed).contains("threshold")) << printed;

  auto reparsed = parse(printed);
  ASSERT_TRUE(reparsed) << printed;
  auto original = findSingle<qassert::EqOp>(*moduleOp);
  auto roundTripped = findSingle<qassert::EqOp>(*reparsed);
  ASSERT_TRUE(roundTripped);
  EXPECT_EQ(roundTripped.getReference(), original.getReference());
  EXPECT_EQ(roundTripped.getSimilarityThreshold(),
            original.getSimilarityThreshold());
}

TEST_F(QAssertIRTest, ParsesEqKetNotation) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.eq %a0, %b0 == 0.6|01> - (0, 0.8)|10>
            : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto eq = findSingle<qassert::EqOp>(*moduleOp);
  ASSERT_TRUE(eq);
  const auto amplitudes =
      llvm::to_vector(cast<DenseElementsAttr>(eq.getReference())
                          .getValues<std::complex<double>>());
  ASSERT_EQ(amplitudes.size(), 4);
  EXPECT_EQ(amplitudes[0], std::complex<double>(0.0, 0.0));
  EXPECT_EQ(amplitudes[1], std::complex<double>(0.6, 0.0));
  EXPECT_EQ(amplitudes[2], std::complex<double>(0.0, -0.8));
  EXPECT_EQ(amplitudes[3], std::complex<double>(0.0, 0.0));
}

TEST_F(QAssertIRTest, ParsesEqKetDefaultsAndRepeats) {
  // A missing coefficient is 1, and a repeated bitstring adds up.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == |0> - 0.5|1> + 0.5|1> : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto eq = findSingle<qassert::EqOp>(*moduleOp);
  ASSERT_TRUE(eq);
  const auto amplitudes =
      llvm::to_vector(cast<DenseElementsAttr>(eq.getReference())
                          .getValues<std::complex<double>>());
  ASSERT_EQ(amplitudes.size(), 2);
  EXPECT_EQ(amplitudes[0], std::complex<double>(1.0, 0.0));
  EXPECT_EQ(amplitudes[1], std::complex<double>(0.0, 0.0));
}

TEST_F(QAssertIRTest, ParsesEqKetZeroCoefficients) {
  // A zero coefficient, also -0.0, is the same as a missing term.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.eq %a0, %b0 == -0.0|00> + 0.0|01> - 0.0|10> + 1|11>
            : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto eq = findSingle<qassert::EqOp>(*moduleOp);
  ASSERT_TRUE(eq);
  const auto amplitudes =
      llvm::to_vector(cast<DenseElementsAttr>(eq.getReference())
                          .getValues<std::complex<double>>());
  ASSERT_EQ(amplitudes.size(), 4);
  EXPECT_EQ(amplitudes[0], std::complex<double>(0.0, 0.0));
  EXPECT_EQ(amplitudes[1], std::complex<double>(0.0, 0.0));
  EXPECT_EQ(amplitudes[2], std::complex<double>(0.0, 0.0));
  EXPECT_EQ(amplitudes[3], std::complex<double>(1.0, 0.0));
}

TEST_F(QAssertIRTest, RejectsEqKetAllZeroCoefficients) {
  // A zero vector cannot be scaled to length 1.
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == 0.0|0> - 0.0|1> : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "squared reference amplitudes must sum to 1");
}

TEST_F(QAssertIRTest, RejectsEqKetDifferentLengths) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.eq %a0, %b0 == 0.707|0> + 0.707|11> : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "all ket bitstrings must have 1 qubits");
}

TEST_F(QAssertIRTest, RejectsEqKetInvalidBitstring) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.eq %a0, %b0 == |02> : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "expected a bitstring of '0' and '1', but got '02'");
}

TEST_F(QAssertIRTest, RejectsEqKetTooManyQubits) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.eq %a0, %b0 == |000000000000000000000> : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "ket bitstrings can have at most 20 qubits");
}

TEST_F(QAssertIRTest, RejectsEqHexadecimalAmplitude) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [0x1, 0] : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "expected a decimal number");
}

TEST_F(QAssertIRTest, RejectsEqKeywordAmplitude) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [true, false] : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "expected a decimal number");
}

TEST_F(QAssertIRTest, RejectsEqDoubleMinusAmplitude) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [--1, 0] : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "expected a decimal number");
}

//===----------------------------------------------------------------------===//
// `qassert.eq` verifier
//===----------------------------------------------------------------------===//

TEST_F(QAssertIRTest, RejectsEqRankTwoReference) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = "qassert.eq"(%q0) <{reference = dense<[[(1.0, 0.0)], [(0.0, 0.0)]]> : tensor<2x1xcomplex<f64>>}> : (!qco.qubit) -> !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "reference must be a rank-one tensor");
}

TEST_F(QAssertIRTest, RejectsEqNonComplexReference) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = "qassert.eq"(%q0) <{reference = dense<[1.0, 0.0]> : tensor<2xf64>}> : (!qco.qubit) -> !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "reference elements must have type complex<f64>");
}

TEST_F(QAssertIRTest, RejectsEqWrongReferenceLength) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [1, 0, 0, 0] : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "reference must have 2^n amplitudes");
}

TEST_F(QAssertIRTest, RejectsEqNaNReference) {
  // NaN, not infinity: an infinite amplitude already fails the norm check.
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = "qassert.eq"(%q0) <{reference = dense<[(0x7FF8000000000000, 0.0), (0.0, 0.0)]> : tensor<2xcomplex<f64>>}> : (!qco.qubit) -> !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "reference amplitudes must be finite");
}

TEST_F(QAssertIRTest, RejectsEqUnnormalizedReference) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [1, 1] : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "squared reference amplitudes must sum to 1");
}

TEST_F(QAssertIRTest, RejectsEqThresholdAboveOne) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [1, 0] threshold 1.5 : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "similarity threshold must be in [0, 1]");
}

TEST_F(QAssertIRTest, RejectsEqNaNThreshold) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.eq %q0 == [1, 0] threshold 0x7FF8000000000000
            : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "similarity threshold must be in [0, 1]");
}

//===----------------------------------------------------------------------===//
// `qassert.span`
//===----------------------------------------------------------------------===//

TEST_F(QAssertIRTest, ParsesSpanAssertion) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.span ["00", "11"] %a0, %b0 : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto span = findSingle<qassert::SpanOp>(*moduleOp);
  ASSERT_TRUE(span);
  EXPECT_EQ(span.getQubitsIn().size(), 2);
  EXPECT_EQ(span.getQubitsOut().size(), 2);
  ASSERT_EQ(span.getStates().size(), 2);
  EXPECT_EQ(cast<StringAttr>(span.getStates()[0]).getValue(), "00");
}

TEST_F(QAssertIRTest, ParsesSpanBasisState) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.x %q0 : !qco.qubit
        %q2 = qassert.span ["1"] %q1 : !qco.qubit
        qco.sink %q2 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto span = findSingle<qassert::SpanOp>(*moduleOp);
  ASSERT_TRUE(span);
  EXPECT_EQ(span.getStates().size(), 1);
}

TEST_F(QAssertIRTest, RejectsSpanEmptyStates) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qassert.span [] %q0 : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "states must contain at least one bitstring");
}

TEST_F(QAssertIRTest, RejectsSpanWrongBitstringLength) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.span ["0"] %a0, %b0 : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "state '0' must have one '0' or '1'");
}

TEST_F(QAssertIRTest, RejectsSpanInvalidCharacter) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.span ["02"] %a0, %b0 : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "state '02' must have one '0' or '1'");
}

TEST_F(QAssertIRTest, RejectsSpanDuplicateState) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.span ["00", "00"] %a0, %b0 : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "state '00' appears more than once");
}

//===----------------------------------------------------------------------===//
// Use in QCO
//===----------------------------------------------------------------------===//

// QCO rejects every non-unitary operation in modifier bodies with one shared
// check, so one assertion per modifier is enough.
constexpr const char* MODIFIER_BODY_ERROR =
    "body must contain only unitary operations";

TEST_F(QAssertIRTest, RejectsAssertionInControlBody) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qco.ctrl(%a0) targets (%t0 = %b0) {
          %t1 = qassert.sup %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 MODIFIER_BODY_ERROR);
}

TEST_F(QAssertIRTest, RejectsAssertionInInverseBody) {
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.inv(%t0 = %q0) {
          %t1 = qassert.sup %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 MODIFIER_BODY_ERROR);
}

TEST_F(QAssertIRTest, RejectsAssertionInPowerBody) {
  expectRejected(R"mlir(
    module {
      func.func @main(%exponent : f64) {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.pow(%exponent) (%t0 = %q0) {
          %t1 = qassert.sup %t0 : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                 MODIFIER_BODY_ERROR);
}

TEST_F(QAssertIRTest, RejectsAssertionInNestedModifierBody) {
  // Each modifier verifies its own body, so an assertion in a modifier nested
  // in another is rejected too.
  expectRejected(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qco.ctrl(%a0) targets (%t0 = %b0) {
          %t1 = qco.inv(%u0 = %t0) {
            %u1 = qco.x %u0 : !qco.qubit
            %u2 = qassert.sup %u1 : !qco.qubit
            qco.yield %u2 : !qco.qubit
          } : {!qco.qubit} -> {!qco.qubit}
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 MODIFIER_BODY_ERROR);
}

TEST_F(QAssertIRTest, RejectsAssertionInUnitaryFunction) {
  // A modifier body can call an `mqt.unitary` function, so the function body
  // also runs on only one branch of a superposition.
  expectRejected(R"mlir(
    module {
      func.func private @check(%q0 : !qco.qubit) -> !qco.qubit
          attributes {mqt.unitary} {
        %q1 = qassert.sup %q0 : !qco.qubit
        return %q1 : !qco.qubit
      }
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qco.ctrl(%a0) targets (%t0 = %b0) {
          %t1 = qco.call @check(%t0) : (!qco.qubit) -> !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir",
                 "unitary QCO function body contains an unsupported operation");
}

TEST_F(QAssertIRTest, AssertionsArePureWireOps) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1 = qassert.sup %a0 : !qco.qubit
        %a2, %b1 = qassert.ent %a1, %b0 : !qco.qubit, !qco.qubit
        %b2 = qassert.eq %b1 == [1, 0] : !qco.qubit
        %b3 = qassert.span ["0"] %b2 : !qco.qubit
        qco.sink %a2 : !qco.qubit
        qco.sink %b3 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  auto sup = findSingle<qassert::SupOp>(*moduleOp);
  auto ent = findSingle<qassert::EntOp>(*moduleOp);
  auto eq = findSingle<qassert::EqOp>(*moduleOp);
  auto span = findSingle<qassert::SpanOp>(*moduleOp);
  ASSERT_TRUE(sup);
  ASSERT_TRUE(ent);
  ASSERT_TRUE(eq);
  ASSERT_TRUE(span);
  // Assertions are pure wire operations, not unitaries.
  for (Operation* op : {
           sup.getOperation(),
           ent.getOperation(),
           eq.getOperation(),
           span.getOperation(),
       }) {
    SCOPED_TRACE(op->getName().getStringRef().str());
    EXPECT_TRUE(isPure(op));
    EXPECT_TRUE(isa<qco::WireOpInterface>(op));
    EXPECT_FALSE(isa<qco::UnitaryOpInterface>(op));
  }
}

TEST_F(QAssertIRTest, InterfaceMapsResultsToOperandsByPosition) {
  // QCO's wire iterator and passes follow a qubit through an assertion with
  // these two methods.
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qassert.ent %a0, %b0 : !qco.qubit, !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  auto ent = findSingle<qassert::EntOp>(*moduleOp);
  ASSERT_TRUE(ent);

  auto wires = cast<qco::WireOpInterface>(ent.getOperation());
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(wires.getInputForOutput(ent.getQubitsOut()[i]),
              ent.getQubitsIn()[i]);
    EXPECT_EQ(wires.getOutputForInput(ent.getQubitsIn()[i]),
              ent.getQubitsOut()[i]);
  }
  // A value of another operation has no corresponding wire, as for QCO's own
  // wire operations.
  EXPECT_FALSE(wires.getInputForOutput(ent.getQubitsIn()[0]));
  EXPECT_FALSE(wires.getOutputForInput(ent.getQubitsOut()[0]));
}

/// A program that uses an assertion where QCO checks that each qubit leaving
/// a region or function continues the qubit that entered it.
struct ControlFlowCase {
  const char* name;
  const char* program;
};

class QAssertControlFlowTest
    : public QAssertIRTest,
      public ::testing::WithParamInterface<ControlFlowCase> {
public:
  /// Names each test after its case, such as `QcoIf`.
  [[nodiscard]] static std::string
  caseName(const ::testing::TestParamInfo<ControlFlowCase>& info) {
    return info.param.name;
  }
};

TEST_P(QAssertControlFlowTest, AcceptsAssertionInControlFlow) {
  auto moduleOp = parse(GetParam().program);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
}

constexpr const char* QCO_IF_PROGRAM = R"mlir(
    module {
      func.func @main(%c : i1) {
        %a0 = qco.alloc : !qco.qubit
        %b0 = qco.alloc : !qco.qubit
        %a1, %b1 = qco.if %c args(%x = %a0, %y = %b0)
            -> (!qco.qubit, !qco.qubit) {
          %x1, %y1 = qassert.ent %x, %y : !qco.qubit, !qco.qubit
          qco.yield %x1, %y1 : !qco.qubit, !qco.qubit
        } else args(%x = %a0, %y = %b0) {
          qco.yield %x, %y : !qco.qubit, !qco.qubit
        }
        qco.sink %a1 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        return
      }
    }
  )mlir";

constexpr const char* SCF_FOR_PROGRAM = R"mlir(
    module {
      func.func @main() {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = scf.for %i = %c0 to %c2 step %c1 iter_args(%arg = %q0)
            -> (!qco.qubit) {
          %h = qco.h %arg : !qco.qubit
          %a = qassert.sup %h : !qco.qubit
          scf.yield %a : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";

constexpr const char* FUNCTION_ARGUMENT_PROGRAM = R"mlir(
    module {
      func.func @check(%q : !qco.qubit) -> !qco.qubit {
        %a = qassert.sup %q : !qco.qubit
        return %a : !qco.qubit
      }
      func.func @main() {
        %q0 = qco.alloc : !qco.qubit
        %q1 = func.call @check(%q0) : (!qco.qubit) -> !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";

INSTANTIATE_TEST_SUITE_P(
    AllCarriers, QAssertControlFlowTest,
    ::testing::Values(ControlFlowCase{"QcoIf", QCO_IF_PROGRAM},
                      ControlFlowCase{"ScfFor", SCF_FOR_PROGRAM},
                      ControlFlowCase{"FunctionArgument",
                                      FUNCTION_ARGUMENT_PROGRAM}),
    QAssertControlFlowTest::caseName);

} // namespace
