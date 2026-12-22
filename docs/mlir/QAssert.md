---
tocdepth: 3
---

```{include} Dialects/QAssertDialect.md

```

## Use with QCO

No pass evaluates assertions yet; `qassert-strip` removes them. Assertions are
pure and implement QCO's `WireOpInterface`, so they can be used inside `qco.if`,
loops, and functions. Inlining a function copies its assertions to each call.

The compiler runs `qassert-strip` while it prepares a program for a target and
before it converts QCO to QC or jeff. Optimized QCO without a target keeps its
assertions.

## Passes

```{include} Passes/QAssertTransforms.md

```
