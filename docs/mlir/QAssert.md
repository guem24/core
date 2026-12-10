---
tocdepth: 3
---

```{include} Dialects/QAssertDialect.md

```

## Use with QCO

No pass evaluates, lowers, or removes assertions yet. Assertions are pure and
implement QCO's `WireOpInterface`, so they can be used inside `qco.if`, loops,
and functions.
