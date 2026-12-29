---
title: Limitations
weight: 4
---

> **Note**: The following limitations apply to the current release of ESBMC-Solidity. Many are actively being addressed. Check the [issue tracker](https://github.com/esbmc/esbmc/issues?q=is%3Aissue+is%3Aopen+%5Bsolidity%5D) for the latest status.

## Bounds Are Required

The dispatcher harness is an unbounded loop. Every run needs
`--unwind N --no-unwinding-assertions`, `--incremental-bmc` or
`--k-induction`; without them ESBMC does not terminate, and with `--unwind N`
alone the dispatcher's unwinding assertion fails. A `VERIFICATION SUCCESSFUL`
under `--no-unwinding-assertions` covers only sequences of at most `N`
transactions. See [Choosing a Bound](/docs/solidity/usage#choosing-a-bound).

## Checked Arithmetic

Since Solidity 0.8, arithmetic outside `unchecked { }` reverts with
`Panic(0x11)` on overflow. ESBMC does not model that revert: the result wraps
and execution continues
([#12871](https://github.com/esbmc/esbmc/issues/12871)).

- Without `--overflow-check`, an assertion that relies on the revert can fail
  spuriously. For `total = a + b; assert(total >= a);` with `uint8` operands,
  ESBMC reports the assertion as violated.
- With `--overflow-check`, ESBMC reports the overflow (for example
  `arithmetic overflow on add`, or `Narrowing cast overflow on typecast` for
  types narrower than 32 bits) but continues the path with the wrapped value,
  so assertions after it can also fail under `--multi-property`.

Arithmetic inside `unchecked { }` wraps, as Solidity specifies, and is never
reported as an overflow.

## Inline Assembly (Yul)

Inline assembly blocks are not translated. ESBMC assigns a nondeterministic value to each Solidity variable the block references (including a state variable referenced through `.slot`) and models nothing else the block does; a block that references no Solidity variable becomes a no-op. The surrounding logic may therefore produce spurious counterexamples or miss real bugs, for example a write through `sstore` to a computed storage slot. Contracts that rely heavily on assembly to enforce invariants are best verified by rewriting the relevant routines in plain Solidity for analysis.

## Unsupported or Partially Supported Constructs

- **Mappings as storage parameters.** A `mapping` storage parameter of an
  internal function or constructor, and an array of mappings passed as a
  storage parameter, stop the conversion with an internal error
  ([#12834](https://github.com/esbmc/esbmc/issues/12834),
  [#12835](https://github.com/esbmc/esbmc/issues/12835),
  [#12864](https://github.com/esbmc/esbmc/issues/12864)).
- **Library storage arguments that alias.** A library call whose storage
  arguments refer to the same storage is reported as unsupported
  ([#12972](https://github.com/esbmc/esbmc/pull/12972)).
- **Public struct getters across contracts.** Without `--bound`, an external
  call to the getter of a public struct returns an arbitrary value
  ([#12818](https://github.com/esbmc/esbmc/issues/12818)).
- **Fixed-size array members of structs.** In storage structs that were never
  assigned, in `S[2] memory`, in the default elements of `new S[](n)` and after
  `delete`, such a member is left NULL, which gives a false null-dereference
  failure ([#12965](https://github.com/esbmc/esbmc/pull/12965)).
- **Low-level calls to created contracts.** `call` and `delegatecall` to a
  contract created with `new` apply their effects to the contract type's static
  instance, not to the created one
  ([#12931](https://github.com/esbmc/esbmc/pull/12931)).

## Dynamic Arrays

- **Multi-call mutation patterns** — `push` and `pop` interactions across many dispatcher iterations may not converge under k-induction. Bounded BMC (`--unwind N --no-unwinding-assertions`) usually finds bugs in these patterns; full proofs may require restructuring the harness.
- **Symbolic-size arrays** are zero-initialised; the length itself is non-deterministic but constrained to `0 ≤ len ≤ size_t_max` once observed.

## K-Induction

The auto-generated `while(nondet) dispatch()` harness is structurally unbounded — there is no fixed iteration count after which all reachable states are covered.

- **Inductive step coverage gaps** — Some safety properties pass under bounded BMC but cannot be discharged by the inductive step. ESBMC currently does not synthesise loop invariants from contract state, so user-supplied properties that depend on subtle invariants may report `UNKNOWN` under `--k-induction`. For example, the true invariant `(x + y) % 2 == 0` of the `Robot` contract in [Example 2](/docs/solidity/usage#example-2-state-invariant-across-multiple-calls) gives `VERIFICATION UNKNOWN`.
- **Recommendation** — Start with `--unwind N --no-unwinding-assertions` (or `--incremental-bmc`) for bug-finding, and reach for `--k-induction` only when you need a full correctness proof and you have control over the harness shape.

## Reentrancy Check

`--reentry-check` reports any call into a contract's public functions while
one of its external calls is in progress. It does not judge whether the
re-entry is harmful: a function that updates its state before the external
call (checks-effects-interactions) is reported as well. See
[Example 4](/docs/solidity/usage#example-4-reentrancy-detection).

## ABI Encoding

- `bytesN` (fixed-size byte arrays) and function-reference arguments are folded with reduced precision: ESBMC distinguishes them by length only.
- Total argument width above ~2048 bits triggers a fallback to non-deterministic bytes for the encoded result. The hash collision probability is then formally unconstrained — sound for verification, but assertions that depend on specific encoded bytes may report spurious counterexamples.
- Calldata slicing (`msg.data[i:j]`) before an `abi.*` call is handled under bounded BMC but not under k-induction.

## Balance Model

- Without `--bound`, external calls are modelled as arbitrary behaviour and every read of `address(x).balance`, including `address(this).balance`, returns an arbitrary value.
- With `--bound`, a contract's own balance is tracked. The balance of an address that is not a contract of the run is still arbitrary.
- Within one call of a `view` function, reads of an arbitrary balance through the same variable, constant or `address(this)` agree. Two reads can differ in any other function, between two calls, in a modifier, through two variables that hold the same address, and where the address comes from a function call, a contract variable, or a mapping or array element.

## Solver Compatibility

- Unless you pick a solver, ESBMC selects Bitwuzla when it is built in (see [Backend](/docs/solidity/overview#5-backend)), because Z3 is much slower on 256-bit bit-vector arithmetic.
- Z3, MathSAT, CVC5, and Boolector also work, but performance for Solidity workloads has been less thoroughly tuned.

## Solidity Version Support

- Solidity ≥ **0.5.0** is the minimum. A source whose `pragma solidity` lower bound is below 0.5.0 (for example `>=0.4.26`) is rejected, whichever solc compiles it.
- Solidity ≥ **0.7** is recommended; ≥ **0.8** is the most thoroughly tested.
