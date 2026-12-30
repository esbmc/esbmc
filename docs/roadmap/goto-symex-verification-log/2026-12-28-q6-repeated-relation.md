# The int-to-pointer fold, bounded by a variable used in several arms

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a condition held in a
  variable" (`2026-12-27-q6-held-condition.md`), whose last remaining shape this
  closes

Linux x86-64, Release, Bitwuzla 0.9 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4 cores,
master `7004afa10`.

`(int *)((uintptr_t)g + 4 * i)` under `n <= m && m <= 16 && (i < m || i < n)`
still built the chain of casts. A query followed the relations of each variable
once: `n` was followed while bounding `m` in the first arm, so the second arm saw
only the constants compared with `n`. `narrow_by_assumptions` now refuses a
variable only while it is being followed, and allows eight repeats per query
besides the eight variables it followed before.

Repeats alone doubled the worst case (`if_plain` below, 10 s to 20 s). A bound
needs one side of the range of the other variable, so only the relations that
give that side are followed now.

Folding now: that shape; `o <= r && r <= q && q <= 16 && (k < r || k < o)`; and
`(c <= a && a <= 16 && j < c) || (c <= b && b <= 9 && j < c)`.

Probe: C blocks of `int n, m, i; if (n <= m && m <= 16 && i >= 0 && (i < m || i <
n)) s += *(int *)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s
!= 123456789 || nondet_int()` asserted, `--no-pointer-check --no-bounds-check
--no-align-check --no-slice`, "Runtime decision procedure", one run each, master
/ change; `VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.741 / 0.007 | 0.785 / 0.001 |
| 8 | 4.759 / 0.014 | 2.066 / 0.002 |
| 16 | 30.404 / 0.027 | 11.447 / 0.004 |

The cost where nothing folds, symex time, 30 stores in an `if` on all 435 `x_a <=
x_b` of 30 variables, three runs each, master / change:

| variables | symex (s) |
|---|---|
| `int x`, `x >= 0` (`if_plain`) | 9.6 to 9.9 / 4.4 |
| `int x = y * 3 + 1`, `x >= 0` | 10.5 / 13.8 to 13.9 |
| `unsigned x = y * 3 + 1` | 9.8 to 10.0 / 13.0 to 13.2 |

A bound on a computed value needs both sides of its range, so the last two pay
for the repeats and gain nothing from the filter.

`q6_repeated_relation_formula` has `int_to_ptr` on master and none with the
change. It also fails if repeats are refused, if they count against the limit on
first visits, and if a lower bound ignores `(unsigned)t < a`, which shows `t >=
0`. `q6_repeated_relation_arm_fail` turns `SUCCESSFUL` if the bound found for a
variable in one arm is reused in another. `q6_repeated_relation_dense` gives no
verdict in 30 s without the limits. `q6_repeated_relation{,_fail}` pin verdicts
and pass both ways. All give the same results under both solvers.

160 random programs over such conditions, half under each solver, give the same
verdict on both binaries, and the 109 whose index stays inside the array agree
with their value computed over every input. 29 newly fold and one loses its fold,
under an ASSUME that contradicts itself. Of 250 random programs over denser
relations between seven variables, 229 fold against 154 on master, and none loses
its fold.

The 1,114 unit tests pass. `ctest -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|cast|shl|pointer_arith|switch|path_guard|ternary|conditional|choice'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 928. The 293 `esbmc/` tests
named `q5_`, `q6_` or `path_guard` pass with `--z3` appended. `ctest -L
'^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 570 s: 3,203
pass and 13 fail, all 13 on master too. Nine need Boolector (not built here),
`github_302` and `github_12417_cone` exceed the cap, and
`bundled_headers_from_vfs` and `shufflevector_nonconstant` are failures earlier
entries record.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain: a `?:` compared with 1, or with the zero on the left (`0 !=
(k ? ...)`); an index with a value excluded in one arm only, `(i <= 16 && i !=
16) || i == 3`; and an index bounded inside a sum or a product, `i + n < 16` with
`n >= 0`, `i - 1 < n`, `i * 2 < n`, or by a difference, `i < n - m`. Next run: the
excluded value.
