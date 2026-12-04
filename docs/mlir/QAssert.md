---
tocdepth: 3
---

```{include} Dialects/QAssertDialect.md

```

## Use with QCO

No pass evaluates, lowers, or removes assertions yet. Assertions are pure and
implement the QCO `WireOpInterface`, which describes how each output qubit
continues an input qubit. QCO therefore follows their qubits through `qco.if`,
loops, and functions, so assertions can be used inside them. Assertions are not
unitaries: optimization passes do not merge or move gates across them, and
`remove-dead-gates` keeps an assertion directly before a sink or reset, and a
`qco.if` or other region operation that contains one.
