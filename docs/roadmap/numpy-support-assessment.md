# ESBMC NumPy — Remaining Work

**Updated:** 2026-12-07.

This file tracks only what is **not yet implemented, broken, risky, or queued
as backlog** in the NumPy module. If an item is not listed here as a gap, TODO,
or backlog entry, treat it as already implemented and covered by git history
and `regression/numpy/`.

Architectural decisions that gate specific pendencies here are referenced as
`ADR-NP-XXX`. The file meant to hold them, `numpy-architecture-decisions.md`,
was never committed, so the only definitions are the uses in this document and
in `src/python-frontend/` comments: ADR-NP-003 is the shared-buffer view model
and its stages, ADR-NP-004 the SMT-array scalability decision, and "principle
3" the rule that an unsupported case rejects with a diagnostic.

---

## Missing indexing / slicing

| Feature | Status | Notes |
|---|---|---|
| General NumPy array returns from user functions | Partial | Concrete array/view/descriptor returns from supported constructors, bare parameters, parameter subscript/subarrays, supported descriptor calls over parameters, and element-wise arithmetic over constructors or array parameters (`return a * 2`, `b = a + 1; return b`, `return (a * 2)[1]`) are implemented; arrays built by `np.zeros`/`ones`/`full`/`empty`/`arange`/`eye`/`identity`/`linspace` with literal arguments, bound to a name or written inline as the argument, are passed to functions like `np.array` literals, with their `dtype=`. A returned element-wise result (`first(make())` with `make` returning `a / 2` over a literal array or a local bound once to one), a positional call to a function that is one slice of a parameter (`mutate(tail(a))`), and such a constructor written as an argument inside a `lambda` or an `and`/`or` operand are also passed directly. Remaining gaps, each rejected with its own `TypeError`: one function called with arrays of different shapes or element types; such a constructor in a loop condition; a returned view passed by keyword or from a function that does more than slice. Genuinely symbolic parameter shapes are rejected when unsupported metadata/view consumers need concrete shape information; `len()` on such parameters remains supported through its independent path. |
| Shared-buffer view model | Partial | ADR-NP-003 etapa 3: every supported view is a pointer into its source's storage plus a per-axis shape and stride, which may be run-time values. This covers 1-D to rank 4 slices (literal or symbolic bounds and steps, multi-axis tuples), row/column/subarray views, `transpose`/`.T` (also indexed inline, `x.T[0][1]`)/`swapaxes`/`moveaxis`, `reshape`/`ravel`/`.flat` (a view when NumPy's no-copy rule allows, otherwise a copy), `squeeze`, `expand_dims`, read-only `broadcast_to`, `diagonal`, and views of array parameters. Reads and writes, including symbolic indices, go through one address computation, so aliasing holds in both directions. Copies (`np.copy`, `view.copy()`, `np.array(view)`, and the same three over an inline slice such as `a[1:3].copy()`), `tolist()`, flattened reducers, `any`/`all` and basic `nditer` accept these views. A view also keeps its metadata when it leaves direct local use: a call to a function that is a single return expression over its parameters (after any local aliases) is folded into the caller, so views passed in or returned alias as written; a literal `list`/`tuple`/`dict` holding views binds each element to its own view and is read back by literal index or key; `alias = view` carries shape, strides and read-only state; a name bound on two paths to views with the same layout over the same array is one view. A 1-D view passed to `sum`, `any`, `all`, `min`, `max`, `tuple`, `reversed`, `print`, `list` or `sorted` is read as `view.tolist()`, `sorted`/`min`/`max` with `key=` (and `reverse=` or `default=`, constant or run-time) included, and a copied view (of a list-backed source) is read as it is by the same builtins except `list`; a view passed to an ndarray method, a user method, a class constructor or a module-level lambda over its parameters binds like a function parameter. Remaining gaps, each rejected with its own `TypeError`: a view passed to `list()` when it is a copy, to a lambda that is passed on as a callback, through `**kwargs`, or to a function of another non-NumPy module; a view passed to a user function that is not a single return expression when its layout cannot be read from every call site (the source is `np.full` with an unbounded size or with an `order=`/`device=`/`like=` keyword; call sites disagree on the element type or the rank); a view whose layout the callee reads at run time (run-time bounds, or one callee called with different layouts) when the call's arguments contain calls or it sits in a short-circuit operand, a comprehension or a loop condition; a view returned by such a function unless every `return` yields the same parameter; such calls to the right of an array name or attribute in the same expression; a view stored by `append`, item assignment or a comprehension, in a nested container, an attribute or a global; a container of views that is mutated, indexed by a run-time key, bound inside a branch or loop, or used as a whole; views returned from more than one path; a source name rebound inside a branch or loop to anything but a constructor with literal arguments while views of it are alive; a name bound on different paths to views with a different rank, element type or read-only state, or to different layouts or arrays inside a loop or while a nested function reads the name; an array rebound while a view bound per path to it or to another array is alive; `reshape`/`ravel` of an N-D view whose stride is only known at run time (whether NumPy copies depends on that stride); an N-D slice with run-time bounds that is used without being bound to a name. |

---

## Missing API surface

| Category | Missing items |
|---|---|
| Array creation | `object`, void, non-native byte order, structured/record dtypes and `np.dtype(...)` objects reject explicitly, as does a dtype in a name bound more than once. Integer and float arrays are stored at the dtype's width, and `complex64` as two `float32` components. Views, copies and calls keep the dtype. A function over a narrow operand outside the set that reads the element type (`dot`, `cumsum`, `abs`, `sqrt`, ...) rejects, and so does rebinding a name that holds a narrow scalar, or a rebound name holding a NumPy scalar used as an operand of a NumPy operation. A narrow scalar rejects when stored in an attribute or container, read with `.item()` or passed to `str`/`repr`. A `mean` or `sum` over `float16`, or over 8 or more `float32` elements (NumPy's pairwise summation), `full_like` over a narrow dtype and `np.array(array, dtype=...)` reject. uint64 rejects shifts, mixing with anything but a non-negative constant, `int()` and `tolist()`. Two bool arrays reject `- % // << >> **`. An in-place operator that NumPy's same_kind rule refuses rejects, or raises `TypeError` for a real scalar. `astype` to a string converts integers, bools and strings; floats and complex reject, and so does complex to real. String arrays are fixed-width: element reads and writes, `==`/`!=` of elements and of whole arrays, `len`, `in`, `list`, `tuple`, iteration, `copy`, `tolist`, `np.random.choice`, calls and returns are modelled. A slice or row with literal bounds over a literal array reads and writes its source; run-time bounds reject, and so does a slice that is aliased or passed to a function, and an element bound to a name when the array is written or the element measured with `len()`. Any other function, method, attribute, builtin or operator over a string array rejects (also `sort`, `min`, `max`, which NumPy provides), and so does a literal mixing strings with numbers, or with non-ASCII or NUL characters. Only an integer converts to a string dtype. Bytes arrays need an explicit `S<n>` dtype and a literal source, and support element comparison, element store and shape; `itemsize`, iteration, `np.zeros` with `S<n>` and any other use reject. Complex arrays support element reads and writes, element comparison, `.real`/`.imag` of an element, `abs` of an element, copies, slices, iteration, `+ - * /`, unary plus and minus, `sum`, `prod`, `mean`, `any`, `all`, builtin `sum`, `list`, calls and returns, and the reshaping functions. Any other consumer rejects, including `.real`/`.imag` of an array, `dot`, `conj`, `where`, `concatenate`, `flatten`, `*_like`, ordering and comparison of whole arrays. An attribute of an unnamed call result (`a.astype(str).itemsize`) rejects. `np.linspace` with `axis=`/`device=`, `retstep=True` not unpacked into two names, or a non-constant `start`/`stop`/`num`, and `arange`/`linspace` above 10000 elements reject. A constructor imported by name (`from numpy import full`) is not recognised. Broad constructor parity beyond `zeros`/`ones`/`full`/`array`/`eye`/`identity`/`linspace`/`arange`. |
| Element-wise operators | `+ - * / // ** % & \| ^ << >>` follow NumPy's broadcasting between numeric arrays of concrete shapes and numbers, with NumPy's result dtype; `%` takes the divisor's sign for floats as well, from `fmod` as NumPy's `divmod` does, `//` of floats takes the quotient `divmod` snaps from `fmod` (`1.0 // 0.1` is `9.0`), an integer array raised to a negative integer power raises NumPy's `ValueError`, and a bitwise operator with a float operand raises its `TypeError`. Incompatible shapes raise NumPy's broadcasting `ValueError` when the operator runs, so it can be caught; the functional forms (`np.add` and the like) still reject them during conversion. Any operator over a string array rejects; over a complex array `** % //` and the comparisons of whole arrays reject. |
| Sorting / searching | Symbolic array shapes and symbolic `sorter=` operands for `searchsorted` reject explicitly. Genuine 2-D array input is also rejected, matching NumPy's `ValueError: object too deep for desired array`; 1-D row/column views remain supported. |
| Direct constructor chaining | Supported for the current concrete constructor subset and direct literal `np.array(...)` receivers across the pinned reducers/views (`sum`, `mean`, `min`, `max`, `argsort`, `searchsorted`, `flatten`, `ravel`, `transpose`, `.T`, `reshape`, `argmin`, `argmax`, `diagonal`, `prod`, `std`, and `var`). Remaining gaps are method forms tied to unsupported constructors, symbolic constructor payloads, or broader unsupported APIs. |
| Statistics | `a.sum()`/`a.mean()`/`a.min()`/`a.max()`/`a.any()`/`a.all()`/`a.argmin()`/`a.argmax()` method forms and their `axis=0/1` variants are supported over concrete 1-D/2-D ndarrays (including function-returned arrays), sharing the same reducer/comparison policy as the functional forms. Still missing: axis/keepdims/out/overwrite/nan-policy style variants beyond concrete flattened/literal `median` and `percentile`, and reducer axes outside 2-D concrete `axis=0/1`. |
| Linear algebra | Constant matrices up to 6x6: `det`, `inv` and `solve` (with a 1-D or 2-D right-hand side, each column of a 2-D one solved alone, also for run-time matrices); `eigvals` and `eig` of matrices with distinct eigenvalues, real or with complex conjugate pairs (each pair exactly conjugate with the positive imaginary part first, the blocks in any order; diagonal and triangular ones exactly), and of complex matrices up to 3x3 (eigenvalues in any order and in no conjugate pairs, each eigenvector with its largest component real, a real eigenvalue's included); `eigvals` and `eig` of a symmetric matrix with repeated or close eigenvalues (each within `2e-12 ||A||` plus its cluster's spread of the computed value, any order, real unless its disc overlaps another's; `eig`'s vector for each is any vector of its cluster's subspace, orthogonal within `1.6e-6 / n` to the eigenvectors of the eigenvalues at least `1.25e-6 n ||A||` away, each part within 1 and real for a real eigenvalue, with no residual, norm or orthogonality relation inside the cluster); `eigvals` and `eig` of a non-symmetric matrix with a repeated, defective or close eigenvalue, singular ones included (the eigenvalues in disjoint squares, each holding as many of LAPACK's as of the computed ones, which Rouché's theorem certifies against the exact characteristic polynomial; a square's half-width grows as the m-th root of the rounding for an m-fold eigenvalue, about `2.4e-5` for a double one of a 3x3 matrix with `||A||_F` about 6.5, and close groups merge into one square; `eig`'s vector for each is any unit vector within the square's bound of the near-null space of `A - c`, `c` its centre, so the vectors of a cluster may be dependent, real for a real eigenvalue and exactly conjugate within a pair); `svd` values and `U`, `S`, `Vh` factors of square and rectangular matrices (a pair of repeated singular values gets vectors that are any rotation or reflection of their plane, the same in `U` and `Vh`; three or more get any combination of the computed basis, the same in `U` and `Vh`, bound by `A v - s u` within rounding of zero but not kept orthonormal), with `full_matrices` (default) and `full_matrices=False` shapes and `compute_uv=False` building no factors (diagonal ones exactly; past the rank, a zero singular value has independent signs, a single completing vector is fixed up to its sign, the vectors of a two-dimensional null space, such as a 1x3 matrix's full `Vh` or a rank-one 2x3 matrix's second row of `Vh`, are any orthonormal pair in it, and those of a larger one, such as a 1x4 matrix's full `Vh`, any combination of a basis of it with `A v` within rounding of zero, not kept orthonormal); `svd(hermitian=True, compute_uv=False)` of a real square matrix, from its lower triangle as NumPy's `eigvalsh` reads it (a run-time one up to 3x3, any values when that triangle is not finite, as `eigvalsh` raises nothing); `svd(hermitian=True)` factors of a constant real one (the vectors of a repeated singular value in any basis of their space, diagonal matrices included, and a zero row of `Vh` allowed for a zero singular value, which NumPy before 2.5 returns); `norm` of vectors (orders 1, 2, inf, -inf, 0 and any other number `p` as `sum(|x|**p)**(1/p)` within a derived rounding bound) and matrices (fro, nuc, 1, -1, inf, -inf, 2 and -2) with an integer `axis`, a one- or two-axis tuple (`(1, 0)` takes the transpose's norm) and `keepdims`. Matrices with run-time entries: `det`, `inv` and `solve` up to 3x3; `eigvals` and `eig` of 2x2 and 3x3 matrices, symmetric or not; `svd` values and factors of matrices up to 3x3, square or not; the vector and Frobenius norms; and matrix norms of orders 2, -2 and `nuc` up to 3x3. `eig` and `eigvals` return complex128, as NumPy 2.5 does for every real input (checked against NumPy 2.5.1 and 2.5.5, whose `eig` casts both results to complex whatever the spectrum). Results are bounded around the extended-precision value or bound by the relations LAPACK's backward stability guarantees: eigenvector residual and norm in the complex form a program spells them; for run-time spectra the trace, the sum of principal minors and a deflated characteristic root; for singular values the sums of squared minors (Cauchy-Binet); for factors the reconstruction and orthogonality. Eigenvectors and singular vectors keep either sign (a complex eigenvector any normalisation LAPACK's largest-real-component rule allows; a run-time one any phase), and eigenvalues any order. Shape errors raise what NumPy raises and the program can catch: `LinAlgError` for a 0-d, 1-d or non-square operand, `ValueError` for ragged rows and for a `solve` right-hand side of the wrong size; `eig`/`eigvals` of a non-finite matrix raise `LinAlgError`, and `svd` raises `SVD did not converge`. `svd` reads `full_matrices`, `compute_uv` and `hermitian` once, as constants. The names `eig`'s and `svd`'s results are unpacked into are arrays of their own, with `.shape`, `.ndim` and `.size` (`Vh` full or reduced as `full_matrices` says). Missing: complex matrices past 3x3 or with run-time entries, and complex `det`, `inv`, `solve`, `svd` and `norm`, `eig` and `eigvals` of a non-symmetric matrix whose clustered eigenvalues no grouping into squares certifies (rejected), `svd(hermitian=True)` factors of run-time matrices and complex operands (rejected), run-time decompositions and `inv`/`solve`/`det` past 3x3, a run-time 3x3 symmetric matrix's eigenvalues proved real (the model admits a conjugate pair), a matrix literal whose entries call functions (rejected during conversion, as `np.array` of such a literal is), stacked `solve` right-hand sides past 2-D, which NumPy solves as a batch, and ones with no columns (rejected), `norm` order `p` of run-time vectors, matrix norms past 3x3 at run time, and a constant vector's `p` norm whose powers or root over- or underflow or whose bound passes the tolerance (rejected), matrices past 6x6 and the 0x0 matrix. |
| Math functions | `exp`, `expm1`, `exp2`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `cbrt`, the trigonometric and hyperbolic functions and their inverses (with the `asin`/`asinh`-style aliases) of run-time numbers, and of literal lists, arrays and views of constant shape element by element, are bounded; `math.pow`/`np.power` and `math.gamma`/`math.lgamma` are bounded too: `pow` keeps C99's special values, the sign an odd integral exponent gives a negative base, the side of 1 and of the base that monotonicity gives, the exact product for a literal integral exponent up to 8 when it is exact (within its ulps otherwise; sqrt for 0.5, exact for a literal base whose root squares back to it), and overflows where the binary exponents say it must; `gamma`/`lgamma` follow CPython's own implementation (within 64 ulps, exact at 1..23 and lgamma's zeros), with `math domain error` at the poles and `gamma`'s sign between the negative ones. `hypot` and `arctan2`/`atan2` of numbers, arrays and views broadcast as NumPy does; the elements of named arrays and views are bound by `r^2` within the ulps of `x^2 + y^2` and `arctan2` of elements constant after symex is the C library's value within the ulps bound, as literal elements are; symbolic elements keep the quadrant relation. `math.hypot` takes any number of arguments; `np.isnan`/`np.isinf`/`np.isfinite` and `np.inf`/`np.nan` work on numbers, arrays and views; `math.*` shares the model with Python's `ValueError`/`OverflowError`, literal arguments included; `np.ndarray` annotations say no more than no annotation. `where=` (a constant, a literal, an array, a view, or `<`/`<=`/`>`/`>=`/`==`/`!=`, `~`, `&`, `|`, `^` of these, evaluated element-wise) and `out=` (an array or a view, by keyword, as a one-element tuple or as the positional argument after the inputs) work for all of these ufuncs and for `add`, `subtract`, `multiply`, `divide`, `power` (integers by squaring, wrapping in int64, and NumPy's `ValueError` for a selected negative exponent), the `true_divide`/`square` aliases, the unary `negative`, `positive` and `absolute`, and `floor_divide`, `remainder`/`mod` (NumPy's `//` and `%`), `fmod` (C's, with the dividend's sign), `float_power` (the bounded `pow` in float64), `reciprocal` (`1/x` truncated for integers, any value at an integer zero, which NumPy leaves to the platform) and `fabs` (in float64), and broadcast with the inputs; an integer zero divisor gives 0 and `-1` wraps the smallest integer, as NumPy's loops do; an element the mask leaves out keeps the value of `out=`, or is any value without it, as NumPy leaves it uninitialised; `out=` is written whole or through its view, overlapping an input included; NumPy's shape, `same_kind` cast, `ArrayType`, read-only and mask safe-cast errors are raised where the call runs, before anything is written, so they can be caught; `r = np.f(x, out=o)` binds `r` to `o` (a name, or a subscript without calls), and `out=` may be a call such as `np.empty(2)`. Numbers and calls among the arguments and the mask are evaluated once, in Python's order, also when the result is assigned; a string operand of these ufuncs, or a complex one of the real-only `floor_divide`, `remainder`, `fmod` and `fabs`, raises NumPy's `TypeError` where the call runs; `math.hypot` gives an infinite argument precedence over NaN, and NaN over an overflowing sum. Missing: complex arguments, string arrays and arrays or views of run-time shape reject; so do any other keyword (`dtype=float` aside), `out=` of a fancy-indexed subscript, `where=`/`out=` on the other ufuncs (`maximum`, `floor`, ...),; a bool operand of the arithmetic ufuncs, whose result NumPy gives in int8 or float16, and a complex one of `float_power` or `reciprocal` reject. A call with `out=` naming an array whose result is returned, stored, or passed to a function that is not NumPy's raises `TypeError`, as it would be a copy where NumPy returns `out=` itself. `math.erf`/`math.erfc` are bounded like the other functions, and a number literal passed to `math.cbrt`/`math.erf`/`math.erfc` is bounded rather than computed by the approximate Python models; `np.erf`/`np.erfc` raise NumPy's `AttributeError`. |
| Random | `np.random.default_rng()` and `default_rng(seed)` create a bounded logical generator descriptor; `None` and an omitted seed select the nondeterministic model, while a non-negative integer is validated. `np.random.seed(seed)` advances the module descriptor version, without claiming a concrete sequence. Generator aliases share their descriptor, module functions use a separate global descriptor, and `random`, `uniform`, `normal`, `standard_normal`, `exponential`, `poisson`, `binomial`, `geometric`, `lognormal`, `beta`, `gamma`, `weibull`, `chisquare` and `integers` accept the supported scalar or bounded `size` forms. `integers` validates `endpoint`, integer dtype and bounds. `choice(p=...)` accepts literal finite non-negative probabilities whose length matches the population and whose sum is within the supported tolerance; the selected index is constrained to the population, without claiming statistical weights. Parameters are evaluated once and invalid calls reject before sampling. `RandomState`, `BitGenerator`, `SeedSequence`, `get_state`, `set_state`, `shuffle`, `permutation`, unsupported keywords, symbolic parameters and unbounded shapes still raise explicit `TypeError`/`ValueError`. The model does not reproduce NumPy's concrete PRNG sequence or provide statistical guarantees. |
| Structured arrays | Record dtypes. |
| Views / strides | Views passed to lambdas used as callbacks, through `**kwargs` or to other modules' functions; views passed to multi-statement functions outside the subset whose layout is read from the call sites (see the shared-buffer view model row); views stored by mutation, in attributes or globals; `reshape`/`ravel` of N-D views with a run-time stride; arrays whose shape has no static upper bound (`np.zeros(n)` with `n` unconstrained). |
| Iteration | `np.nditer` supports the flags `multi_index`, `c_index`, `f_index`, `external_loop`, `buffered`, `grow_inner`, `zerosize_ok` and `refs_ok`; several operands with broadcasting; per-operand `readonly`/`readwrite`/`writeonly`; `op_dtypes` with `casting`; `op_axes`; the orders C, F, A and K; the protocol (`next`, `iternext`, `iter(it)` in a loop, `value`, `finished`, `iterindex`, `index`, `multi_index`, `shape`, `ndim`, `itersize`, `nop`, `operands`, `reset`, `close` and `with`); and buffered write-back through a cast at exhaustion or close. Missing, each rejected: an iterator used as a value (passed to a function, `list(it)`, `iter(it) is it`); the flags `ranged`, `reduce_ok`, `common_dtype`, `copy_if_overlap` and `delay_bufalloc`; a buffered cast write over more than 64 elements or a layout known only at run time; `reset` with buffered writes pending; `shape`/`ndim` of an iterator tracking an index without a multi-index; rebinding an operand's source inside a branch or loop while the iterator is alive. |

---

## Soundness / performance concerns

1. **Some math results stay loose or use C models.** `cmath` still runs
   models whose values are not those of the C library, so an exact
   comparison can give a wrong success. `math.pow` of a run-time exponent
   that is not a literal integer up to 8 (or 0.5) knows only its sign, its
   side of 1 and of the base, and where it overflows; `gamma` between the
   negative poles knows only its sign and `lgamma` there only that it is
   finite. A result next to a range limit (`expm1` towards -1) is within the
   ulps bound rather than exact, and the bounded unary functions of a
   run-time number lie between fixed breakpoints. An assertion tighter than
   those bounds can fail although NumPy meets it. `arctan2` of symbolic
   arguments is only placed in its eighth of the circle.
2. **Element-wise broadcasting** still requires concrete shapes at conversion
   time; symbolic shapes work only for selected array creation paths.
3. **Scalability wall** (#5121, closed): arrays are still represented as fully
   unrolled value lists. Large arrays can explode even when the operation is
   conceptually simple; see ADR-NP-004.
4. **Views alias through pointers, not through copied mirrors.** A symbolic
   index on an array or a view is normalized like NumPy's and an out-of-range
   one raises a catchable `IndexError`. Arrays with no static bound on their
   shape remain out of scope.
5. **A left operand that could fail is not read ahead of a conditional
   arm.** A call in a right operand otherwise runs after the left operand is
   read, in lambda bodies and chained comparisons too; a chained comparison
   with a call inside a larger term rejects in a loop condition or a
   conditional arm, where nothing can be bound first.
6. **A NumPy array rebound on a path** gets one variable per binding and a tag
   when every binding is a constructor with literal arguments, so a read on an
   unknown path runs per binding. Any other binding, a `try` or `with` around
   a read, a `while` test over the name, a lambda or generator reading it, a
   writer through `global`, or a statement binding the array itself on an
   unknown path rejects with a `TypeError`. A program valid only on the path
   taken (`a[1][1]` under a guard, `a` 1-D otherwise) rejects too, because
   each read is converted for every binding.
7. **Linear algebra and math results are over-approximated.** They are
   bounded rather than exact, so `det(m) == -2` fails as in NumPy, and a
   comparison that holds in NumPy only by its exact rounding
   (`np.exp(1.0) >= np.e`) is reported as a possible failure unless
   `--python-math-ulps 0` assumes a correctly rounded C library (unsound
   where NumPy uses SVML). A math function of a run-time number is bounded
   between fixed breakpoints, so a property tighter than the gap between
   two breakpoints fails; `sin`/`cos` beyond ±8 and `tan` beyond ±4.5 keep
   only their range. An argument that is constant after symex propagation
   gets the literal result. In linear algebra, elimination tracks the
   rounding on each entry and rejects a pivot within it, as LAPACK's order of
   operations may make that pivot zero; `det`'s bound uses the magnitudes of
   its terms, and concrete norms are bounded unless exact in every IEEE
   implementation. With run-time entries, `inv`/`solve` may raise
   `LinAlgError` whenever `|det|` is within `1e-12 n ||A|| max|adj A|` of
   zero, so an exactly singular run-time matrix may also report a result.
   Any result has `|A X - B|` within `1e-12 (2n ||A|| max|X| + |B|)`, LU's
   backward error, unless `X` or that bound is not finite: near singularity
   that bounds the residual of a finite `X` but not `X` itself, which may
   also be infinite or NaN there. A run-time relation
   whose bound or target (trace, determinant, squared norm) overflows
   constrains nothing. Eigenvectors carry
   residual and norm relations that hold at every point of their bounds,
   bounding the real and imaginary parts rather than `abs()` (a square root
   in an assumption makes counterexamples take minutes); a program's
   `abs(residual)` still takes a square root of its own. Dense `svd`
   factors carry orthogonality relations, and reconstruction ones only up
   to 12 products of three results (a 2x3 or 3x2 matrix): for a 3x3 matrix
   the nine reconstruction relations make a counterexample take 240 to
   270 s (a bound five times looser changes nothing), and without them a
   property over all nine reconstructed entries takes 166 s to prove, so
   neither fits a 120 s test (orthogonality of every pair of singular
   vectors went from 161 s to 43 s). Measured again later: with the nine
   relations, a property over two entries takes 3 s to prove instead of
   36 s, and both a wrong reconstruction and
   `np_linalg_svd_dense_factors_fail` time out at 120 s, with the bound
   tight or at `1e-10`; relations `A v - s u` for every triple instead,
   linear in the results, leave proof and counterexample times as they
   were (38 s and 7 s). The vectors of a two-dimensional null
   space are a rotation `a b1 + b b2` of a computed basis of the plane, with
   `a^2 + b^2` within `1e-10` of 1 and a slack per component that covers how
   far LAPACK's plane lies from it; they carry `A v` (or `A^T u`) within
   rounding of zero as a relation, and no reconstruction relation. Their
   orthonormality holds by construction but is slow to prove, and an
   orthonormality relation over them makes a counterexample take minutes
   (the rotation the counterexample needs takes 70 s to find under a
   four-test load). A pair of repeated singular values gets the same
   rotation, shared by `U` and `Vh`, and no reconstruction or orthogonality
   relation over the pair's vectors. Three or more repeated values, and a
   null space of three or more dimensions, get free coefficients over the
   computed basis instead: with rotations kept orthonormal (one Givens
   pair per two dimensions), every test of a triple value or of a
   three-dimensional null space took over 120 s. The vectors of a
   symmetric matrix's eigenvalue cluster carry no residual or norm
   relation: with them, a counterexample over the cluster's vectors, and
   even a proof of the product of the eigenvalues, take over 120 s on a
   3x3 matrix, and every test of a 4x4 cluster does. A run-time 3x3
   spectrum takes the
   solver one root at a time (a deflated real eigenvalue, then a quadratic),
   and a counterexample whose eigenvalues depend on the run-time entry
   still takes minutes. Past 3x3 the relations do not scale: with the
   Cauchy-Binet relations extended to a 4x4 matrix with one run-time entry,
   a property of its singular values took 16 s to prove but a
   counterexample, even to `s[0] < 4` where the largest is about 4.4 for
   every entry, took over 300 s, so run-time decompositions stay limited to
   3x3. Measured again on a dense 4x4 matrix with eigenvalues
   `{x, 2, 3, 5}` and `x` in `[0, 1]`, at a 120 s cap: the power sums
   `trace(A^k)`, `k = 1..4`, prove the sum of the eigenvalues in 88 s but
   time out on every counterexample and on the sum of their squares, with
   Bitwuzla and with Z3; matching the characteristic polynomial's
   coefficients through quadratic factors times out on all three; and the
   Cauchy-Binet relations for the singular values time out on all three
   properties tried. Measured again (2026-12-09, Bitwuzla and Z3,
   `--incremental-bmc`, 120 s cap) on 4x4 routes built over these relations
   (Vieta on four free complex roots, Cauchy-Binet sums of squared minors
   with a `4k^2 C(4,k)^2 tol S^{2k}` bound): fixing the conjugate pairs at
   positions (0,1) and (2,3) proved a false property in 8 s, as LAPACK
   can return `[real, pair, real]` for dense 4x4 matrices; with the pairs
   placed anywhere, and with the singular-value bound sized for k = 4, the
   proofs hold but every counterexample of `eigvals`, `eig` and `svd`
   factors, and of the singular values, times out with both solvers. The
   routes were dropped and the limit stays 3x3; the code measured is
   `9b01f4f82f` of #11760 (`refs/pull/11760/head`). Measured again
   (2026-12-07, Bitwuzla, `--unwind 4`,
   120 s cap) on the 3x3 matrix of `np_linalg_svd_dense_factors_success`:
   without reconstruction relations a wrong reconstructed entry fails in
   5 s and a property over all nine entries times out; with the nine
   relations that property takes 3 s and both the wrong entry and
   `np_linalg_svd_dense_factors_fail` time out, so the relations stay
   limited to 12 products. A non-symmetric matrix's clustered eigenvalues
   are bounded by squares from the exact characteristic polynomial
   (Rouché), which certify multiplicities however defective the eigenvalue
   but are loose: a triple root is only known within about `7e-4`, and
   large-norm 6x6 matrices tend to merge into a single square, which is
   sound but keeps little. Their eigenvectors as residual relations over
   free vectors, with or without a quadratic norm, time out at 120 s on a
   3x3 proof; as a combination of the near-null basis of `A - c` with the
   tiny basis entries folded into the bound, and the unit norm kept on the
   combination's coefficients rather than on the vector's parts (where it
   makes the counterexample time out), the 3x3 proof takes 34 s and the
   counterexample 12 s. The basis comes from `(A - c)^T (A - c)`, which
   squares the conditioning: a singular value of `A - c` below about
   `1e-6 ||A||` leaves the vector free within its unit box, with no norm
   relation (8-12 % of the columns in a fuzz of defective 3x3 to 6x6
   matrices), which is sound but keeps nothing; the model also assumes LAPACK's residual relative to `A`,
   not to dgeev's balanced matrix, which a fuzz with balancing scales up to
   `1e4` did not break. A singular defective eigenvalue takes the same
   route (9 s and 3 s on a 3x3 nilpotent block). Run-time `inv`/`solve`
   stay as described above: a tiny but non-zero pivot can make `X` huge,
   infinite or NaN without an exception, so no bound on `X` itself was
   found below the threshold.
8. **The suite's cost was a fixed cost per test, now mostly gone.** Each of
   the 2609 tests paid about 5 s to canonicalise and convert the whole
   `numpy` and `math` models; the build now stores the canonicalised models
   and only the model functions a program can reach are converted
   (docs/ci/python-regression-runtime.md). On the measurement host the
   suite's summed time fell from 17639 s to 6255 s and its wall time at
   `-j3` from 5885 s to 2091 s (medians of three rounds each). The slowest
   tests are now the linear algebra ones (40 to 50 s each, at most 1 % of
   the sum): a run-time 3x3 `solve` with two unknown entries takes minutes,
   and the dense 3x3 `eig` pair takes 10 to 50 s. In CI the suite's tests
   take 44 minutes (median of seven runs) where they took 103 to 115.
   Splitting only the NumPy job is not expected to shorten a PR: in those
   runs the Python job took 37 to 94 minutes longer.

9. **A scalar read from an array divides like a Python number.** `a[0] / 0`
   with a real or complex128 element raises `ZeroDivisionError`, where NumPy
   returns inf or nan: a false alarm, and a wrong success when the program
   catches the exception. Whole-array division and complex64 scalars follow
   NumPy.

10. **A default-dtype scalar that left its array reads as a Python number.**
    `l = [a[0]]`, then `c + l[0]` with an `int8` array `c`, applies the weak
    scalar rule where NumPy promotes to `int64`, so the verdict can be wrong.
    The name-bound form `x = a[0]` is tracked; a container or a return is not.

11. **Results NumPy leaves to the platform follow one model.** A float out of
    an integer dtype's range under `astype` is undefined in C, and complex64
    multiplication that overflows follows the plain formula (NaN), where a
    NumPy build using fused multiply-add can return an infinity.

12. **Some NumPy forms still report a false alarm instead of rejecting.**
    `m.trace()` raises `AttributeError`, `range(a[0])[1]` reports an invalid
    pointer, and `len()` of `np.array([], dtype="U2") == "ab"` reads the wrong
    length. `len(f())` with `f` returning a narrow array, and `a[0] = 1` on a
    string array, stop on an internal assertion.

---

## Community testing readiness

ESBMC's standard across every frontend (C, C++, Solidity, Java/Kotlin) is
sound-but-incomplete, not full language/library coverage: whatever falls
outside the currently supported subset must reject with an explicit
diagnostic (ADR-NP principle 3) rather than silently return a wrong
verdict. Gaps in "Missing indexing / slicing" and "Missing API
surface" should reject explicitly; any known false alarm must be listed as a
separate gap instead of treated as supported behavior.

The known wrong successes are item 1 (`math.*` functions outside the bounded
set), item 9 (a zero divisor in a scalar `except`), item 10 (a scalar read back
from a container) and item 11 (platform-defined results). Every other remaining
item is documented backlog.

`regression/numpy` pins one `KNOWNBUG` test (2026-10-25):

| test | expected | today |
|---|---|---|
| `e` | SUCCESSFUL | `VERIFICATION FAILED` (false alarm: `np.exp(1.0)` lies within 8 ulps of the C library's value, and SVML may return a value below `np.e`; `SUCCESSFUL` with `--python-math-ulps 0`, item 7) |

A view passed to a multi-statement user function keeps its shape, strides
and aliasing: subviews taken in the callee, nested and recursive callees,
row slices of a 2-D array, views with run-time bounds or with a different
layout per call site, view expressions and view-returning calls inside a
larger expression (operands to their left are read first, as in Python),
callees defined after their caller, methods, class constructors,
module-level lambdas, and sources that are an alias,
`np.zeros`/`np.ones`/`np.full`/`np.eye`/`np.identity`/`np.arange`/`np.linspace`,
or a function's literal array. A view name bound on
different paths to views with different layouts or of different arrays
keeps the metadata of the path taken. The cases still outside that subset
reject, each pinned by a `CORE` test:

| test | NumPy | ESBMC |
|---|---|---|
| `view_general_lambda_escape_fail` | a lambda that receives the view stores it elsewhere | rejected: the lambda is not a plain function |
| `view_general_external_method_fail` | a function of another module receives the view | rejected: function of a non-NumPy module |
| `view_param_element_type_conflict_fail` | one function takes an int view and a float view | rejected: view passed to a multi-statement function |
| `view_param_branch_source_rebind_fail` | the source array is rebound inside a branch before the view is taken | rejected: rebinding a numpy array to another shape inside a branch, as the view would hold another array per path |
| `view_param_operand_array_name_fail` | `b + f(v)[0]` with an array name `b` to the left of a view-returning call | rejected: an array operand is not bound to a temporary, which a later call could change through an alias |
| `view_param_return_multi_path_fail` | a function returns one of two view parameters | rejected: returning a copied numpy view |
| `view_branch_merge_loop_fail` | a view name rebound to another layout inside a loop | rejected: different shape, strides or storage on different paths |
| `view_branch_merge_nested_function_fail` | a view name rebound on a path while a nested function reads it | rejected: different shape, strides or storage on different paths |
| `view_branch_element_type_fail` | a name bound per branch to an int view and a float view | rejected: different shape, strides or storage on different paths |
| `view_branch_storage_rebind_fail` | an array is rebound while a view bound per branch to it or to another array is alive | rejected: which storage the view points at is only known at run time |

---

## Prioritised next steps

1. **Linear algebra remainder** — factors for `svd(hermitian=True)` of
   run-time matrices, whose solver cost has not been measured, and of complex
   matrices once complex `svd` exists; stacked and column-free `solve`
   right-hand sides;
   run-time `eigvals`, `eig` and `svd` past 3x3, for which no relation tried
   keeps a 4x4 counterexample under 120 s; reconstruction relations for
   square dense `svd` factors past 2x2 that keep counterexamples fast;
   orthonormality kept for three or more repeated singular values or
   null-space dimensions; tighter squares for non-symmetric clusters of large
   norm; and run-time `inv`/`solve` results near singularity, which no
   certificate bounds yet.

The residual view forms in the table above (lambdas passed on, `**kwargs`, a
per-type copy of a callee) are narrow and each needs something outside the
view model; they stay rejected.

---

## Suggested next PRs

The next linear algebra PR should target the remaining certified gaps without
reopening the measured 4x4 encodings:

1. **Run-time hermitian SVD factors and cheaper dense relations** — extend
   the constant `svd(hermitian=True)` factors to run-time matrices if a proof
   and a counterexample both fit 120 s, and look for reconstruction relations
   of dense factors that keep counterexamples fast.
2. **Runtime and clustered spectra** — investigate a new encoding for 4x4
   counterexamples under 120 s, repeated or ill-conditioned clusters and
   near-singular `inv`/`solve`; retain the 3x3 limit when the solver budget is
   exceeded.

---

## Out of scope

- True SMT-array scalability beyond the current `array_typet` lowering; see
  ADR-NP-004.
- Extending the runtime-list model to hold array-typed elements; this remains
  disproportionately risky for current NumPy goals.
