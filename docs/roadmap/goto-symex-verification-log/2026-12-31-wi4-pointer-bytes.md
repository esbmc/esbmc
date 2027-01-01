# A pointer stored in a byte buffer was not known when read back

- **Belongs to:** §13.6 WI-4; the second change is in the code of §16 Q7
- **Continues:** "The size of a `new` object followed later writes to its
  variable" (`2026-12-30-wi4-new-size.md`), whose next step this is

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, 15 GB, master `d4e19d875`. No Q step was taken: #14434 has Q5, #14413 has
Q6, and Q7 waits on SV-COMP. #14469 has WI-5.

The `level1t` driver with a write ran out of memory in the solver. The cause is
not in the solver: every value in the driver is concrete, but symex could not
fold the tests in immer's release path and explored all of it. immer keeps a node
in a `::operator new(n)` block, which is an array of bytes. A pointer stored there
was split into eight bytes and read back as their concatenation, with no link to
the pointer. It needs no C++:

```c
struct node *n = alloc(sizeof(struct node)); /* returns malloc(size) */
n->next = head;
...
for (p = head; p != NULL; p = p->next)       /* never ends, without --unwind */
```

- `goto_symext` now remembers which byte of which pointer an SSA generation of a
  byte array stored. A read of all bytes of one pointer, in order, folds to it.
  This applies to NULL and to the address of an object plus a constant.
- `(unsigned char)(signed char)b` folds to `b`, and the bits of such a pointer
  cast back to a pointer fold to the pointer.
- `record_flattened_pointer` recorded a pointer again at each step that reuses its
  bits, and tied each record to all earlier ones. A record equal to an earlier
  one, guard included, is now reused, since its ties are already asserted.

The driver of 2026-12-30: two `set`s and a `find`, shadow pool, `--unwind 3
--no-unwinding-assertions`, one run each, memory limited to 4.5 GB unless given:

| Driver | Master | Change |
|---|---|---|
| `level1t` | 25,146 assignments, no verdict in 70 s (Bitwuzla, 7.5 GB) | 6,292 assignments, right verdict in 13 s under both solvers |
| `level1t`, mutant | not run | right verdict in 13 s under both |
| `persistent_map<unsigned, unsigned, H>` | out of memory (Bitwuzla) | right verdict in 2.2 s under both |

So a write to `level1t` meets WI-4's 60 s gate, with the small pool. At `--unwind
1` master meets it too, in 21 s, and its mutant fails.

This is also one of the directions #9693 suggests. Its small reproducer,
`--unwind 6 --no-unwinding-assertions`, SMT-LIB size in bytes, and solving time,
three runs each:

| `malloc` | Size, master / change | Z3 (s) | Bitwuzla (s) |
|---|---|---|---|
| may fail | 8,126,879 / 729,718 | 0.91 to 1.59 / 0.78 to 0.94 | 1.90 to 1.96 / 1.87 to 2.39 |
| `--force-malloc-success` | 6,520,350 / 25,267 | 0.14 to 0.15 / 0.001 | 0.02 to 0.04 / 0.001 |

The first row is the third change alone: a `malloc` that may fail returns no
single address, so nothing folds.

Tried and not kept: carrying the bytes in the array's value, so that no table is
needed. It gives the same folds, but where paths merge nothing folds and the bytes
stay in the formula. One random program then took Z3 over 100 s against 1.8 s on
master. With the table the formula has the bytes only as on master.

`wi4_pointer_bytes_{list,header}{,_fail}` give no verdict on master in 12 s. The
other five pin verdicts and pass on master too: `_mixed_fail` turns `SUCCESSFUL`
when the bytes of two pointers are taken for one, and `_halves_fail` when their
order is not checked. No test was found that needs the guard in the comparison of
records: without it, 1,181 `esbmc/` and `esbmc-unix/` tests give the same results.

460 random programs that store, copy, swap and overwrite pointer bytes in
`malloc`, `operator new` and static buffers, half under each solver, give the
verdict computed over every input, on both binaries. Solving takes 46 s in all
against 50 s on master; single programs go both ways under Z3.

The 1,028 unit tests pass (the Python frontend was not built). Of 1,525
regression tests named after allocation, pointers, casts or bytes, less the
Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`, none fails and one is skipped. With `--z3`
appended, 1,101 of the 1,108 in the `esbmc*` suites that name no solver match
their `test.desc`; the other seven do not on master either. In random order, 45 s
per test, cut after 575 s: 1,632 `esbmc/` and 993 `esbmc-cpp*` tests pass, and
none fails.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still read
back as bytes:

- A pointer that `malloc` may have left NULL. #9731 avoids this for a `malloc` of
  one `sizeof(T)`, by giving the block that type.
- A pointer copied byte by byte, a buffer that is a member of a struct, and a
  block made in a placement `new`, `new (::operator new(n)) T`.

Next run: a driver that calls `level1t::rename` itself, or the first of these.
