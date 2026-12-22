/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QAssert/IR/QAssertOps.h"
#include "mqt/Dialect/QAssert/Transforms/Passes.h"

#include "mlir/IR/Operation.h"

namespace mlir::qassert {

#define GEN_PASS_DEF_STRIPASSERTIONS
#include "mqt/Dialect/QAssert/Transforms/Passes.h.inc"

namespace {

/// Removes every assertion and replaces its results with its operands.
struct StripAssertions final : impl::StripAssertionsBase<StripAssertions> {
  using StripAssertionsBase::StripAssertionsBase;

protected:
  void runOnOperation() override {
    getOperation().walk([](Operation* op) {
      if (!isa<SupOp, EntOp, EqOp, SpanOp>(op)) {
        return;
      }
      // An assertion returns its qubits unchanged and in the same order, so
      // each result can be replaced by the matching operand. Only operations
      // that do this can be stripped this way, so new QAssert operations are
      // added here on purpose.
      op->replaceAllUsesWith(op->getOperands());
      op->erase();
    });
  }
};

} // namespace

} // namespace mlir::qassert
