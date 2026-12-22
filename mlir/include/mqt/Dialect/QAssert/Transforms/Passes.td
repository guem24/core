// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QASSERT_TRANSFORMS_PASSES_TD
#define MLIR_DIALECT_QASSERT_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def StripAssertions : Pass<"qassert-strip", "mlir::ModuleOp"> {
  let summary = "Strip QAssert operations from the module";
  let description = [{
    This pass removes every `qassert.sup`, `qassert.ent`, `qassert.eq`, and
    `qassert.span` operation. An assertion returns its qubits unchanged and in
    the same order, so each result is replaced by the matching operand.

    Run it before a program leaves QCO, because QC, QIR, OpenQASM, and jeff
    have no assertion operations.
  }];
}

#endif // MLIR_DIALECT_QASSERT_TRANSFORMS_PASSES_TD
