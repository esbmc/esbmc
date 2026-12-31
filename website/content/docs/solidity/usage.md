---
title: Usage
weight: 2
---

## Prerequisites

ESBMC must be built with the Solidity frontend enabled:

```bash
cmake -GNinja -Bbuild -S . \
  -DDOWNLOAD_DEPENDENCIES=On \
  -DENABLE_SOLIDITY_FRONTEND=On \
  -DENABLE_BITWUZLA=On \
  -DENABLE_Z3=On \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C build
```

The Solidity compiler `solc` (≥ 0.5.0; ≥ 0.7 recommended) must be reachable through one of:

- `--solc-bin /path/to/solc`
- the `$SOLC` environment variable
- `solc` on `$PATH`

## Basic Invocation

Pass a `.sol` file directly, either as a positional argument or via `--sol`,
together with a bound (see [Choosing a Bound](#choosing-a-bound)):

```bash
esbmc contract.sol --unwind 3 --no-unwinding-assertions
esbmc --sol contract.sol --k-induction
```

If the source declares more than one contract, name the entry point with `--contract`:

```bash
esbmc contract.sol --contract MyContract --unwind 3 --no-unwinding-assertions
```

You can also pre-compile the AST and pass it explicitly:

```bash
solc --ast-compact-json contract.sol > contract.solast
esbmc --sol contract.sol contract.solast --contract MyContract --unwind 3 --no-unwinding-assertions
```

## Choosing a Bound

The [dispatcher harness](/docs/solidity/overview#4-harness-generation) is a
loop that runs an arbitrary number of transactions, so it has no fixed bound.
Without `--unwind`, `--incremental-bmc` or `--k-induction`, ESBMC unwinds it
forever and the run does not terminate. Pick one of:

| Options | What a result means |
|---|---|
| `--unwind N` | The dispatcher loop's unwinding assertion fails (`unwinding assertion loop ...`), so the run ends in `VERIFICATION FAILED` even for a correct contract. Not useful on its own. |
| `--unwind N --no-unwinding-assertions` | Checks every sequence of at most `N` transactions after the constructor. `VERIFICATION FAILED` comes with a violating sequence of calls; `VERIFICATION SUCCESSFUL` says nothing about longer sequences. |
| `--incremental-bmc` | Raises the bound step by step up to `--max-k-step` (default 50). Reports violations; otherwise usually `VERIFICATION UNKNOWN`. |
| `--k-induction` | Can prove a property for every sequence of transactions. May end in `VERIFICATION UNKNOWN` when the property is not inductive. |

`N` also bounds every loop inside the contract's functions, so set it to at
least the largest loop count you want to cover. For the `Counter` contract
below, both solvers give:

```
$ esbmc counter.sol --unwind 3
VERIFICATION FAILED            # unwinding assertion loop 93 (the dispatcher)
$ esbmc counter.sol --unwind 3 --no-unwinding-assertions
VERIFICATION SUCCESSFUL        # up to 3 transactions
$ esbmc counter.sol --k-induction
VERIFICATION SUCCESSFUL        # Solution found by the inductive step (k = 2)
```

## Useful Flags

Solidity-specific flags (a full list is available via `esbmc --help`):

| Flag | Description |
|---|---|
| `--sol <path>` | Solidity source file (also accepted as a positional argument) |
| `--contract <name>` | Set contract name; required when the source declares more than one contract |
| `--solc-bin <path>` | Path to the solc binary (default: `$SOLC` or `solc` on `$PATH`) |
| `--focus-function <name>` | Restrict the dispatcher loop to one function. The constructor still runs. |
| `--no-visibility` | Verify every function, including unreachable internal/private ones |
| `--unbound` | Model external function calls as arbitrary behaviour (default) |
| `--bound` | Model inter-contract function calls within a bounded system |
| `--reentry-check` | Report any re-entry into a contract while one of its external calls is in progress (see [Example 4](#example-4-reentrancy-detection)) |

Common ESBMC flags that work with Solidity:

| Flag | Description |
|---|---|
| `--unwind N` | Set the global loop unwind bound to `N` |
| `--no-unwinding-assertions` | Do not check that `N` iterations suffice; results then hold only up to the bound |
| `--incremental-bmc` | Increase the unwind bound incrementally until a bug is found or the maximum is reached |
| `--k-induction` | Use the k-induction proof rule (unbounded proofs when it succeeds) |
| `--max-k-step N` | Bound for k-induction iteration |
| `--multi-property` | Continue verification after the first failure, reporting all violated properties |
| `--overflow-check` | Enable arithmetic overflow / underflow checks (see [Limitations](/docs/solidity/limitations#checked-arithmetic)) |
| `--negating-property <spec>` | Negate the `assert`s of one function, named `[contract:]function[:line]`; with a line, only the asserts on that line (all of the function's asserts if none is there). If both an assertion and its negation verify, the assertion is unreachable. This is a general option; see [Negating Assertions](/docs/coverage#negating-assertions) |
| `--bitwuzla` / `--z3` / `--cvc5` | Pick a specific SMT solver |

## Writing Verification Harnesses

You write properties directly inside contract functions using `assert` and `__ESBMC_assume` (declared as an empty stub, see [Verification Harness Primitives](/docs/solidity/supported-features#verification-harness-primitives)). Inputs are non-deterministic through the arguments of the public functions:

```solidity
pragma solidity >=0.8.0;

contract Counter {
    uint public x;

    function add(uint n) public {
        x = x + n;
    }

    function inv() public view {
        assert(x >= 0);   // checked whenever the dispatcher calls inv()
    }
}
```

You don't write a `main` function. The frontend generates a dispatcher loop that:

1. Runs the constructor.
2. Repeats a non-deterministic number of times: pick any public function and any arguments, and call it.

Each `assert` is checked when the function containing it runs, in the state
left by the calls before it. A property you want to hold between all
transactions therefore goes in a function such as `inv()` above. Use
`--focus-function inv` to restrict the dispatcher to a single function while
still running the constructor.

---

## Examples

Each command below was run with Bitwuzla (the default) and with `--z3`; both
solvers gave the verdict shown. Outputs are trimmed.

### Example 1: Out-of-Bounds Array Access

```solidity
pragma solidity >=0.8.0;

contract MyContract {
    function func_array_loop() external pure {
        uint8[2] memory a;
        a[0] = 100;
        for (uint8 i = 1; i < 3; ++i) {
            a[i] = 100;
            assert(a[i-1] == 100);
        }
    }
}
```

```bash
esbmc contract.sol --contract MyContract --incremental-bmc
```

```
Violated property:
  file contract.sol line 8 function func_array_loop
  dereference failure: array bounds violated: heap object
  CWE: CWE-122, CWE-125, CWE-129, CWE-131, CWE-193, CWE-787

VERIFICATION FAILED
```

The second loop iteration writes `a[2]` on a length-2 array. ESBMC reports the
out-of-bounds write before the assertion on the next line is reached. The
pragma's lower bound must be at least 0.5.0: with `pragma solidity >=0.4.26;`
ESBMC stops with `The minimum Solidity version (0.4.26) < 0.5.0 is not
supported`.

---

### Example 2: State Invariant Across Multiple Calls

A property that depends on the *sequence* of calls, typical for stateful smart
contracts:

```solidity
pragma solidity >=0.8.0;

contract Robot {
    int x = 0;
    int y = 0;

    function moveLeftUp()    public { --x; ++y; }
    function moveLeftDown()  public { --x; --y; }
    function moveRightUp()   public { ++x; ++y; }
    function moveRightDown() public { ++x; --y; }

    function inv() public view {
        assert(x < 2);   // fails after two moves to the right
    }
}
```

```bash
esbmc contract.sol --contract Robot --unwind 3 --no-unwinding-assertions
```

```
Violated property:
  file contract.sol line 13 function inv
  assertion this->x < 2
  this->x < 2

VERIFICATION FAILED
```

The violation needs three transactions: two moves to the right, then `inv()`.
With `--unwind 2 --no-unwinding-assertions` the same run reports
`VERIFICATION SUCCESSFUL`, which only means that no sequence of two
transactions violates the assertion. The default trace omits the first call
because slicing removes assignments the violation does not depend on; add
`--no-slice` to see `moveRightUp` set `this->x` to 1 and then 2.

A true invariant such as `assert((x + y) % 2 == 0)` is not always provable:
`--k-induction` reports `VERIFICATION UNKNOWN` for it with Bitwuzla after
k = 50, and the Z3 run did not finish within 110 s.

---

### Example 3: Integer Overflow in an `unchecked` Block

```solidity
pragma solidity >=0.8.0;

contract Adder {
    uint256 total;

    function add(uint256 a, uint256 b) public {
        unchecked {
            total = a + b;        // wraps on overflow
        }
        assert(total >= a);       // can be false
    }
}
```

```bash
esbmc contract.sol --contract Adder --unwind 2 --no-unwinding-assertions
```

```
Violated property:
  file contract.sol line 10 function add
  assertion this->total >= a
  this->total >= a

VERIFICATION FAILED
```

Arithmetic inside `unchecked` wraps, as Solidity specifies, and ESBMC never
reports it as an overflow, even under `--overflow-check`. The wrapped sum makes
the assertion fail. Outside `unchecked`, Solidity 0.8 reverts on overflow, but
ESBMC currently wraps there too; see
[Checked arithmetic](/docs/solidity/limitations#checked-arithmetic).

---

### Example 4: Reentrancy Detection

```solidity
pragma solidity >=0.8.0;

contract Vault {
    mapping(address => uint) public balances;

    function deposit() public payable {
        balances[msg.sender] += msg.value;
    }

    function withdraw() public {
        uint bal = balances[msg.sender];
        require(bal > 0);
        (bool sent, ) = msg.sender.call{value: bal}("");  // external call first
        require(sent);
        balances[msg.sender] = 0;                         // state update after it
    }
}
```

```bash
esbmc contract.sol --contract Vault --reentry-check --unwind 2 --no-unwinding-assertions
```

```
Violated property:
  file /esbmc-vfs/libc/library/solidity/solidity_misc.c line 97 column 5 function _ESBMC_check_reentrancy
  called from file contract.sol line 10 function withdraw
  assertion !"Reentrancy behavior detected"

VERIFICATION FAILED
```

`--reentry-check` sets a per-contract flag around each external call and
asserts, on entry to each public function, that the flag is clear. It
therefore reports *every* re-entry during an external call, not only harmful
ones: the same contract with `balances[msg.sender] = 0;` moved before the call
(the checks-effects-interactions pattern) is also reported. The re-entered
function in the trace depends on the solver; Z3 reports the re-entry into
`deposit`.

---

### Example 5: Multi-Contract Bounded Verification

```solidity
pragma solidity >=0.8.0;

contract Counter {
    uint public n;
    function inc() external { n += 1; }
}

contract Probe {
    function check() external {
        Counter c = new Counter();
        c.inc();
        assert(c.n() == 1);
    }
}
```

```bash
esbmc contract.sol --contract Probe --bound --unwind 2 --no-unwinding-assertions
```

```
VERIFICATION SUCCESSFUL
```

`--bound` wires inter-contract calls into the same verification run, so
ESBMC executes `Counter.inc` and the getter `n()`. Without `--bound`
(the `--unbound` default), external calls are arbitrary behaviour and the
getter returns any value:

```
Violated property:
  file contract.sol line 12 function check
  assertion NONDET(unsigned _ExtInt(256)) == 1
  NONDET(unsigned _ExtInt(256)) == 1

VERIFICATION FAILED
```

Under `--bound`, `assert(c.n() == 2)` fails, as it should.
