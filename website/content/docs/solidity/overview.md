---
title: Overview
weight: 1
---

The Solidity frontend converts smart contract source files into ESBMC's internal representation, allowing the engine's bounded model checker and SMT backend to verify program properties.

## What does ESBMC check?

ESBMC explores program executions symbolically: instead of running the contract on concrete inputs, it reasons about *all* inputs at once and asks an SMT solver whether a property can ever fail.

The [dispatcher harness](#4-harness-generation) runs an unbounded number of transactions, so every run needs one of these modes:

- **Bounded model checking (BMC)**, with `--unwind N --no-unwinding-assertions`: checks every sequence of at most `N` transactions (and at most `N` iterations of each loop). A counterexample is a violating sequence of calls in ESBMC's model of the contract ([Limitations](/docs/solidity/limitations) lists known false alarms). `VERIFICATION SUCCESSFUL` means only that no violation exists within the bound. `--incremental-bmc` raises the bound automatically.
- **k-induction** (`--k-induction`): combines a base-case BMC check with an inductive step. When the inductive step succeeds, the property holds after every sequence of transactions, within the frontend's model of Solidity execution (see [Limitations](/docs/solidity/limitations)). If it finds neither a violation nor a proof up to `--max-k-step` (default 50), the result is `VERIFICATION UNKNOWN`.

Without one of these options ESBMC unwinds the dispatcher loop forever. `--unwind N` without `--no-unwinding-assertions` fails the dispatcher loop's unwinding assertion, so it reports `VERIFICATION FAILED` even for a correct contract. See [Choosing a Bound](/docs/solidity/usage#choosing-a-bound) for examples.

## Pipeline

The frontend has four stages before ESBMC's backend takes over:

```
contract.sol
   │
   ▼  (1) solc --ast-compact-json
contract.solast (JSON AST)
   │
   ▼  (2) AST normalisation & multi-file merge
clean AST
   │
   ▼  (3) AST → symbol table (type/expr/decl converters)
symbol table
   │
   ▼  (4) harness generation
GOTO program  ──►  symbolic execution  ──►  SMT formula  ──►  solver
```

### 1. Solc Invocation

ESBMC invokes the [Solidity compiler](https://soliditylang.org) to obtain a JSON Abstract Syntax Tree:

```bash
solc --ast-compact-json contract.sol
```

The solc binary is resolved in this order: `--solc-bin <path>`, then the `$SOLC` environment variable, then `solc` on `$PATH`. Solidity ≥ 0.5.0 is supported; ≥ 0.7 is recommended. ESBMC reads the lower bound of the source's `pragma solidity` and rejects the file if it is below 0.5.0, whatever solc version compiles it.

You can also bypass solc entirely by supplying a pre-generated AST as `contract.solast`:

```bash
solc --ast-compact-json contract.sol > contract.solast
esbmc --sol contract.sol contract.solast --contract MyContract --unwind 3 --no-unwinding-assertions
```

### 2. AST Normalisation

The frontend strips JSON-null fields (which different solc versions emit inconsistently) and merges multi-file imports into a single AST.

### 3. AST → symbol table

The cleaned AST is traversed and each contract, function, type, and expression is mapped to ESBMC's typed internal representation (`exprt`/`typet` symbols, as the C frontend produces). State variables become module-level symbols and functions become methods. Mappings, dynamic arrays, `bytes`, strings, addresses, ABI encoding and the blockchain context (`msg`, `block`, `tx`) are backed by C operational models in `src/c2goto/library/solidity/`.

### 4. Harness Generation

Smart contract verification differs from C verification: there is no `main()`. ESBMC synthesises one automatically — a *dispatcher harness*:

```c
constructor();                     // run state initialisation
while (nondet_bool()) {            // unbounded sequence of calls
    set_msg_context();             // nondet sender, value, etc.
    switch (nondet_uint()) {       // nondet function selection
        case 0: f1(...); break;
        case 1: f2(...); break;
        ...
    }
    // each assert is checked when the function containing it runs
}
```

Up to the chosen bound (or, under a successful k-induction proof, without one), this explores every contract state reachable through a sequence of public-function calls. Use `--focus-function <name>` to restrict the dispatcher to a single function while still running the constructor.

### 5. Backend

Once the GOTO program is built, ESBMC's backend runs symbolic execution to produce SSA (static single-assignment) form, encodes the result as a first-order SMT formula, and discharges it with an SMT solver.

The default solver for Solidity is **Bitwuzla** when the build includes it. Otherwise ESBMC falls back to CVC5, then Boolector, then Z3; under `--k-induction`, `--incremental-bmc` and `--falsification` it uses ESBMC's general default order instead (Bitwuzla, Boolector, Z3, ...). Pass `--bitwuzla`, `--z3`, or `--cvc5` to pick a specific backend.
