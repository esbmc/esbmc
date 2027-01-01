---
title: Limitations
weight: 4
---

> **Note**: The following limitations apply to the current version of ESBMC-Python. Many are actively being addressed. Check the [issue tracker](https://github.com/esbmc/esbmc/issues) for the latest status.

## Numbers

- By default `int` is a 64-bit bit-vector that wraps silently, so a program whose integers leave the 64-bit range can be reported `VERIFICATION SUCCESSFUL` for a property that fails in CPython. `--ir` and `--ir-ieee` make `int` unbounded but change how `float` is encoded. An integer literal of `2**63` or more is refused in the default mode; `--ir` and `--ir-ieee` accept it up to 512 bits. See [Usage: Integer and float semantics](/docs/python/usage#integer-and-float-semantics).

## Control Flow and Loops

- `for` loops support direct iteration over `range()`, lists, strings (including the result of a `str(...)` call, e.g. `for digit in str(n)`), tuples, and generators (functions using `yield` and generator expressions).
- `match` statements are lowered to `if`/`elif` only when every pattern is a literal, value, `None`/`True`/`False`, capture, wildcard, `as` or `|` pattern; sequence, mapping and class patterns, and a guard containing a nested scope (a lambda or comprehension), are refused.
- `yield from` is supported as a statement; the expression form (`r = yield from g()`) is refused, and `send()`/`throw()` are not modelled.
- `for ... else` and `while ... else` are supported: the `else` clause is lowered into a did-not-break flag, so it runs only when the loop completes without `break` (a `break` inside a nested loop stays bound to that inner loop).
- List, set, dictionary, and generator comprehensions are supported. Dictionary comprehensions populate a real dict (see [Supported Features — Dictionaries](/docs/python/supported-features#dictionaries)); the iterable must be a `range(...)`, a list of tuples, or a `d.items()` view (with an optional `if` filter). Comprehensions over other iterables (e.g. another dict comprehension or an arbitrary generator) may not be handled.
- A generator expression or `reversed()` bound once to a name is read when it is consumed and is empty afterwards. ESBMC refuses a program that may read it more than once unless each read is a whole `for` loop, `str.join()`, or `list()`, `tuple()`, `set()`, `frozenset()`, `sorted()`, `sum()`, `min()` or `max()` that always runs, and one that may change what it reads first where the creation cannot be moved to its reader. An iterator read inside another function than the one that creates it is refused too. A name bound more than once still holds a copy made at creation.
- Iteration over dictionaries via `d.keys()`, `d.values()`, and `d.items()` is supported inside `for` loops (see [Supported Features — Dictionaries](/docs/python/supported-features#dictionaries)). The destructuring form `for u, v in d:` over a dict with tuple keys works for **local dict literals** and for **unannotated parameter dicts** with scalar or integer-tuple keys (recovered from the call sites); so do the deferred form `for edge in d:` followed by `u, v = edge`, and iteration over `sorted(d)`. Passing a custom `key=` to `sorted` disables that path, and string-tuple-keyed parameter dicts are still not handled ([#5571](https://github.com/esbmc/esbmc/issues/5571)).

## Lists

- `list.sort()` supports `reverse`. `xs.sort(key=...)` is rewritten to
  `xs = sorted(xs, key=...)`, so it carries `sorted()`'s restrictions — and the
  rewrite needs a bare name as the receiver and no positional argument.
- `sorted()` supports `reverse`, and applies `key=` only where the iterable's
  shape is known at conversion time — see [Built-in Functions](#built-in-functions).
- `sort()` of a list that becomes mixed after it is created (`xs = [2]`, then
  `xs.append(1.5)`) is refused with `Unsupported: sort() over a list mixing int
  and float` ([#10483](https://github.com/esbmc/esbmc/pull/10483)). A list
  literal that mixes them is accepted.
- A tuple slice needs a constant step. Its bounds may be run-time values if the
  members of the tuple share one type ([#14133](https://github.com/esbmc/esbmc/pull/14133)). A list slice may have a
  run-time step if it is an `int` ([#14165](https://github.com/esbmc/esbmc/pull/14165)).

## Sets

- The supported set methods are `.add()`, `.discard()`, `.remove()`, `.pop()`, `.clear()`, `.copy()`, `.issubset()`, `.issuperset()`, `.isdisjoint()`, `.symmetric_difference()`, `.update()`, and the variadic `.union()`/`.intersection()`/`.difference()` (see [Supported Features — Sets](/docs/python/supported-features#sets)). A wrong number of arguments, as in `s.discard(1, 2)`, is a conversion error. The in-place forms `.intersection_update()`, `.difference_update()` and `.symmetric_difference_update()` take exactly one argument ([#13965](https://github.com/esbmc/esbmc/pull/13965)). A `bytes` argument is refused, and so is a `str` in a program with non-ASCII literals.

## Dictionaries

- Supported operations are: literals, subscript access/assignment, `del`, `in`/`not in`, equality, iteration over `keys()`/`values()`/`items()`, `update()`, `get()`, `setdefault()`, `pop()`, `popitem()`, `clear()`, `copy()`, and merging with `{**a, **b}`, `a | b` and `a |= b`. Other methods are not yet implemented.
- Adding a key to a dict while iterating over it fails a check `RuntimeError: dictionary changed size during iteration` ([#11667](https://github.com/esbmc/esbmc/pull/11667)). The check is a property, not a raised exception, so an `except RuntimeError:` around the loop does not catch it and the program is reported `VERIFICATION FAILED` although CPython handles the error.

## Complex Numbers

- The `complex()` constructor accepts literal strings and a limited set of frontend-folded string expressions (for example, conditionals between literal complex strings). Arbitrary runtime strings are still rejected with the error `complex() does not support non-literal string arguments`.


## Built-in Functions

- `min()` and `max()` support two-argument form and single-list form only (`default` is supported). `key=` is folded over **constant** lists for the `lambda x: x[K]`, `key=abs` and `key=len` forms, and otherwise lowered to a linear scan that really applies the key, including over a list literal whose elements are symbolic *scalars*. Ties keep the first occurrence (as CPython does), and an empty iterable raises `IndexError` where CPython raises `ValueError`. A shape the scan cannot lower — a list literal containing tuples, a dict view call (`d.keys()`/`.values()`/`.items()`), a bound method as the key, an element the key subscripts arriving as a subscripted parameter — is refused with a named error rather than answered with the key dropped.
- `any()` and `all()` accept a list, tuple or set (literal or variable), a `range()` and a generator expression. Any other argument, such as a dict or a string, stops conversion with `any() currently only supports list/tuple/set literals or list, set, or tuple variables` (or `all() ...`).
- `sum()` supports `int` and `float` element types only.
- `sorted()` supports `int`, `float`, and `str` element types, plus a homogeneous list of tuples (the element types are carried through, so `for u, v in sorted(pairs)` unpacks). `reverse=` is supported. `key=` is applied over a list literal whose elements are symbolic scalars, and over a constant list or dict literal — the latter read through `d.__getitem__` — with a lambda or an undecorated, never-rebound module-level `def` as the key, including when the call is a `for` loop's iterable. A list *of tuples* has only the constant-fold path: with symbolic tuple elements the scan declines it. A dict with a symbolic value, a bound method other than `__getitem__` (`key=d.get`), or any other shape the preprocessor cannot fold is refused with `sorted() with key= is only supported over a constant iterable` rather than sorted in natural order.
- `input()` is modelled as a nondeterministic string of at most `--nondet-str-length` characters (default 16), an under-approximation: a property that fails only on longer input is reported `VERIFICATION SUCCESSFUL`.
- `print()` evaluates each argument expression once (so safety checks and call side effects reach the GOTO program) but produces no actual output during verification.
- `enumerate()` supports the iterable + `start` keyword forms, and a nested target (`for i, (a, b) in enumerate(xs)`) over any iterable, including a typed parameter or a `zip()` result. A nested target with a non-constant `start` is refused.
- `map()` is lowered only when consumed whole and once; a map read twice is refused. `itertools.chain`/`repeat` are lowered only when drained at once by `list`, `tuple`, `sorted`, `set`, `sum`, `min` or `max`.

## Bytes and `bytearray`

- `bytearray` supports the constructor forms and operations listed under [Supported Features: Bytes and Integers](/docs/python/supported-features#bytes-and-integers). Slicing, the other methods, operators, `bytes()` of a bytearray and comparison with `bytes` stop conversion with a located error, such as `unsupported: slicing a bytearray is not modelled`.

## Walrus Operator

- The walrus operator `:=` is supported only where the target is evaluated exactly once: `if`/`elif` conditions, `while` conditions, standalone assignment expressions, and comprehension filters (see [Supported Features](/docs/python/supported-features#basic-constructs)).
- Use inside a boolean (`and`/`or`) operand is supported in an `if` or `while` condition, and refused elsewhere (`x = a and (b := 3)`): `ERROR: Walrus operator ':=' in a boolean (and/or) operand is not supported`.
- In a `while` condition, a walrus inside a lambda or comprehension is refused, because its lowering would defer or hoist the binding: `ERROR: Walrus operator ':=' in a while-loop condition is not supported`.

## Lambda Expressions

- The return type follows a body that returns an `int`, `bool`, `str`, tuple,
  `Optional` value or function; any other body returns `float`.
- A parameter's type is recovered from the calls made through the bound name
  when every call agrees on it: a scalar or `str` literal, a name whose every
  binding in the enclosing scope is a top-level assignment, a call to a
  function with an annotated return type, a list literal for a subscripted
  parameter, and a class instance read from a list literal (`cars[0]`).
  Anything less certain (a parameter, a `global` write or a branch-local
  rebinding as the argument) keeps the `float` default.

## F-Strings

- Complex expressions inside f-strings may have limited support.
- Custom format specifications for user-defined types are not supported.
- `!r`, `!a` and `=` are modelled for ints, bools, floats, `None` and ASCII strings. `str()`, `repr()`, `!r` and `%r` of a list whose elements are ints, floats, bools or strs render as CPython does ([#11713](https://github.com/esbmc/esbmc/pull/11713)). Any other container, a non-ASCII string, and any `!r`/`!a` field that also has a format spec (`f"{x!r:>6}"`) yield an unconstrained string, so an assertion on the exact text reports `VERIFICATION FAILED`.
- `str()` of a runtime float is exact only for integral values below 2**53 and values in [1e-4, 2**32) whose 6-digit decimal reads back as the same value; any other runtime float renders as an unconstrained string. Float constants are always rendered exactly.

## Strings

- Most `str.*()` methods now degrade to a sound nondeterministic over-approximation when the receiver is not a compile-time constant (see [Supported Features — Strings](/docs/python/supported-features#strings)). A growing set have precise runtime operational models: the case transforms `swapcase`, `upper`, `lower`, `capitalize`, `title` (which cap the receiver at ~255 characters, asserting on longer input — `upper` truncates instead); the predicates `isupper`, `islower`, `isalpha`, `isdigit`, `isalnum`, `isspace`; `count`; and `find`/`rfind`. `str.join` likewise has a precise model (bounded to a 511-character result) when its iterable is a variable whose initialiser cannot be folded (e.g. a `List[str]` parameter) or a call to `sorted()`, `reversed()` or `list()`, but falls back to a nondet `char *` when the iterable is another non-foldable expression, such as a comprehension or a call to a user function. Other methods (`casefold`, `isnumeric`, `isidentifier`, `removeprefix`, `removesuffix`, `center`, `ljust`, `rjust`, `zfill`, `expandtabs`, `partition`, `format`, `format_map`, `splitlines`, etc.) return a nondet value of the appropriate shape, so assertions on their specific functional result will report `VERIFICATION FAILED` on symbolic input.
- With a width that is not a constant, `center()`, `ljust()`, `rjust()` and `zfill()` return the receiver unchanged where the width cannot add padding (at most the length of a constant receiver, or at most 0 for a non-constant one), and otherwise fail a check `Unsupported: <method>() symbolic width may require padding` ([#10730](https://github.com/esbmc/esbmc/pull/10730)).
- `partition()` on a non-constant receiver returns `("", "", "")` — the same shape Python uses when the separator is not found.
- `splitlines()` on a non-constant receiver returns an empty list.
- Strings are stored as UTF-8 bytes. `len()` counts code points for a literal, `chr(n)` and a `str` parameter ([#10933](https://github.com/esbmc/esbmc/pull/10933)), and `ord()` decodes the first code point. When the program has a non-ASCII `str` literal, indexing (`s[i]`) counts code points too ([#11717](https://github.com/esbmc/esbmc/pull/11717)), and slicing always does ([#12364](https://github.com/esbmc/esbmc/pull/12364)). So do the positions of `find()`, `index()` and `count()`, the widths of `center()`, `ljust()`, `rjust()` and `zfill()`, and the conversion to a list, also when the character comes from `chr()` ([#14279](https://github.com/esbmc/esbmc/pull/14279), [#14354](https://github.com/esbmc/esbmc/pull/14354), [#14239](https://github.com/esbmc/esbmc/pull/14239)). A string built at run time by repetition or concatenation is still measured in bytes: with `n == 233` known only at run time, `assert len(chr(n) * 2) == 2` reports `VERIFICATION FAILED`.
- `isdigit()`, `isalnum()`, `isnumeric()`, `isalpha()`, `isupper()` and `islower()` of a string with characters beyond ASCII can have either result, because ESBMC has no Unicode tables: both `"\u00b2".isdigit()` and its negation are reported as failing ([#13947](https://github.com/esbmc/esbmc/pull/13947)).

## Dynamic Typing

A variable whose type diverges across an `if`/`else` is carried as a tagged
value (see [Supported Features — Dynamic Typing](/docs/python/supported-features#dynamic-typing)),
within these bounds:

- A tag holds one of `bool`, `int`, `float` or `str`. `isinstance` against an aggregate or a user class is therefore answered `False`, not consulted.
- Arithmetic (`+`, `-`, `*`, `/`) is supported against a **literal** operand, and `+`, `-` and `/` between two tagged operands; `+` additionally concatenates strings. A non-numeric operand raises `TypeError`. The compound forms `+=`, `-=`, `/=` desugar to the same dispatch, and unary `-x` is supported; any other compound operator is refused cleanly rather than crashing.
- A tagged scalar can be **passed as a function argument**: an unannotated parameter is promoted to the tagged type when a call site feeds it a branch-divergent variable, and a concrete numeric or string argument is boxed into one. Indirect calls and list elements, where no parameter type is known, are still refused.
- A tagged scalar can be **stored in a list** and read back. The push and insert paths use a bounded copy, because a tagged scalar's size can be symbolic after a branch join and the generic `memcpy`-based copy never finishes unwinding over it.
- Ordered comparisons (`<`, `<=`, `>`, `>=`) work against a literal and between two tagged operands, raising `TypeError` when a `str` meets a number. `bool`, `int` and `float` compare by value, as in CPython (`True == 1`, `2.0 == 2`), and a NaN makes every ordering false ([#10449](https://github.com/esbmc/esbmc/pull/10449)). On a tag holding a `float`, only `+`, `-` ([#12623](https://github.com/esbmc/esbmc/pull/12623)) and `/` ([#11664](https://github.com/esbmc/esbmc/pull/11664)) are modelled; `*`, `%` and `//` fail a check `Unsupported: arithmetic on a dynamically-typed value holding a float`, or stop conversion with an error when the other operand is a float or no check can be emitted.
- Divergence is detected across an `if`/`elif`/`else` chain when every branch assigns the name, and across an `if`/`elif` chain with no `else` whose arms assign it different types; an `if`/`else` chain with a branch that leaves it unassigned is not tagged.
- An element of a list mixing strings and numbers (`[3.0, "+", 2.0]`) is read as a tagged value, so `isinstance` answers per element.
- An augmented assignment that gives an `int` name a `float` (`x /= 2`, `total += 0.5`) rebinds it to a `float`, as in CPython. It is refused with `... rebinds 'x' from an int to a float, which not every use of it can follow` for a `global` or `nonlocal` name and for one a nested function uses. In a loop or a branch it is also refused for a parameter, for a name bound to an `int` other than a literal of at most `2**53`, and for a name already read as an `int` outside a comparison. An attribute that holds an `int` cannot take a `float`.
- Inside a function, `isinstance()` and `type()` on a name bound to an `int` on one path and a `float` on another are refused with `... holds an int or a float depending on the path, is not supported` ([#10790](https://github.com/esbmc/esbmc/pull/10790)).
- `x is None` is folded only against a literal `None`. A computed operand is not folded, since that would drop its side effects.
- Rebinding a tagged variable to a list, tuple or class instance is refused inside a loop or a conditional body, where the join of the retyped aliases is not modelled.

## Identity Comparisons

- `is` between two `int` values is answered by value where CPython's answer does not depend on how the ints were made: unequal ints are never one object, and equal ints in -5..256 always are. Two equal ints outside that range fail a check `Unsupported: 'is' between two equal ints outside -5..256 that are not known to be one object`, unless both sides are the same name or names bound to one module-level object, so `a = 1000; b = 1000; assert a is b` reports `VERIFICATION FAILED` although CPython passes it ([#10932](https://github.com/esbmc/esbmc/pull/10932)).

## Union and Any Types

- A union whose members are **all scalars** is resolved to the widest of them (`float > int > bool`) at verification time; true union semantics are not maintained.
- A union **mixing a scalar with a container** — `int | list[int]`, in the PEP 604, `typing.Union`, chained, keyword and module-qualified spellings — is opaque rather than narrowed to one member. Narrowing it to the scalar folded a comparison against the returned list to false and its negation to true, proving a property that is false ([#7872](https://github.com/esbmc/esbmc/issues/7872)); on a parameter it also made `--strict-types` reject a valid list argument ([#7876](https://github.com/esbmc/esbmc/issues/7876)). An argument whose type the annotation does not name is still rejected. A union containing `None` keeps its existing typing.
- `Optional[int|float|bool]` and `T | None` use the `Optional<T>` struct; `Optional[str]`, `Optional[List]` and `Optional[Set]` use a pointer with `None` as NULL. `Optional[Tuple]` is a struct holding the tuple: a stored tuple is wrapped, and `len()`, unpacking and subscripting (`v[0]`) read it, raising `TypeError` on `None` ([#11363](https://github.com/esbmc/esbmc/pull/11363)). `Optional[Dict]` is partial: a dict literal can be stored into an `Optional[Dict[K, V]]` variable ([#12422](https://github.com/esbmc/esbmc/pull/12422)), but subscripting a returned `Optional[Dict[str, int]]` stops conversion with an error.
- Union types containing types beyond basic primitives (`int`, `float`, `bool`) may default to pointer types.
- Type narrowing based on runtime type checks within Union-typed functions is not tracked.
- `Any` type inference only supports primitive return types (`int`, `float`, `bool`) and expressions evaluating to those types.
- Other return types (`objects`, `arrays`, `null`) are not supported for `Any`-typed functions; inference defaults to `double` when no type can be determined.

## Regular Expressions (`re` module)

- Only `re.match()`, `re.search()`, `re.fullmatch()` and `re.compile()` (whose `Pattern` has the same three methods) are supported, plus `re.sub()` for a pattern with no regex metacharacter, a `repl` with no backslash, no flags and a non-negative `count`; any other `re.sub()` fails a `not modelled` check.
- Group-capture methods (`.group()`, `.groups()`, `.span()`) are rewritten by the parser into direct calls to internal helpers, and only the `(\d+)` pattern is recognised precisely; everything else returns a nondeterministic value.
- The result of `re.match` / `re.search` / `re.fullmatch` is a `bool`, not an `Optional[Match]`: `if m:` works, `if m is None:` does not.
- Complex patterns beyond the explicitly supported constructs exhibit nondeterministic behavior.
- Not supported: lookahead/lookbehind assertions, backreferences, named groups, conditional patterns, Unicode property escapes.

## Random Module

- Functions beyond `random()`, `uniform()`, `randint()`, `getrandbits()`, `randrange()`, `choice()`, `shuffle()`, `sample()`, and `seed()` are not yet supported.
- `random.shuffle(lst)` is an under-approximation that leaves the list untouched.
- `random.sample(population, k)` is an under-approximation that returns the first `k` elements of `population` rather than `k` distinct nondeterministic indices. An assertion on the order after `shuffle` or on which elements `sample` returns can therefore be reported `VERIFICATION SUCCESSFUL` although it fails in CPython (see [Random Module](/docs/python/random-operational-model#randomshufflelst)).
- `random.choice()` and `random.sample()` dispatch on the sequence type, so a `str`, a tuple, or a list of floats or strings no longer runs the int-list model and reports a dereference failure. `sample` over a tuple is still refused as an unsupported sequence rather than given a bogus claim.
- `random.seed(a)` is a no-op; the model is stateless, so seeding cannot make subsequent calls deterministic.

## Collections Module

- `defaultdict`: subscript access/assignment and the common type-factory forms are supported — `defaultdict(list)` (with `.append()` on the materialised list), the built-in scalar factories `defaultdict(int)` / `float` / `bool` / `str`, and nullary `lambda` factories whose body is a constant or built-in constructor (e.g. `defaultdict(lambda: float('inf'))`). On an unannotated dict the value type is also inferred from a constant literal subscript assignment (`d[k] = 5`). The `__missing__` hook and other methods are not.
- `Counter`: only `__getitem__`, `__setitem__` (with `int`, `str` or `(int, int)` keys), `values()`, `items()`, `keys()` ([#11533](https://github.com/esbmc/esbmc/pull/11533)), `clear()`, `update()` with no argument, and truthiness are supported. `update()` with an argument fails a check `Counter.update with an argument is not modelled`, and a keyword argument (`c.update(a=1)`) is refused at conversion ([#10551](https://github.com/esbmc/esbmc/pull/10551)). `most_common()` fails a check `Counter.most_common is not modelled` ([#4665](https://github.com/esbmc/esbmc/issues/4665)). `elements()`, `subtract()`, and arithmetic operators are not supported. `dict.update()` accepts keyword arguments.
- `c = Counter(xs)` counts the elements when `xs` is a list display or a `str` constant ([#13522](https://github.com/esbmc/esbmc/pull/13522)). A non-empty list held in a name or a parameter fails a check `Counter with a non-empty argument is not modelled`, and a mapping argument is reported as an out-of-bounds read in the list model. `Counter()` and `Counter([])` start empty, but `len()` of an empty one raises a false `TypeError`.
- `OrderedDict` supports construction and basic indexing / append / `__setitem__`. `deque` adds the FIFO-front methods `popleft()` and `appendleft()` on top of construction / indexing / `append` / `__setitem__`; `extend` works as on a list; `rotate` and `extendleft` raise a false `AttributeError`, and `maxlen` is ignored, so the `deque` can grow past it. A `namedtuple` class is supported only at module level and is lowered to plain tuples, so a field is read only on a name bound by its constructor; other uses of the class are refused. `ChainMap` and other `collections` types are not supported.

## Datetime Module

- Only the `datetime.datetime` class is supported: its constructor (with optional time fields) and `replace()`. A field out of its range, such as 29 February 2027, raises `ValueError` ([#13914](https://github.com/esbmc/esbmc/pull/13914)). Time zones are not modelled (`tzinfo` may only be `None`), and the `date`, `time`, and `timedelta` classes are not supported.
- Date arithmetic, string formatting (`strftime`), and parsing (`strptime`, `fromisoformat`) are not supported.

## Decimal Module

- `Decimal()` supports construction from strings (e.g., `Decimal("10.5")`), integers, and no arguments; other forms may not be handled.
- `quantize()`, rounding modes, and decimal context operations are not supported.

## Heapq Module

- Only `int` and tuple elements are fully modelled. With `float` or `str` elements, `heapify()` and index reads are exact but the value-returning operations give an unconstrained result, so an assertion that holds in CPython can be reported `VERIFICATION FAILED`.
- A heap of tuples takes its element type from the caller's tuples, so `d, n = heappop(h)` unpacks. A heap built from an empty `[]` takes it from the tuples pushed by `heappush` imported with `from heapq import heappush`; pushes through `heapq.heappush(...)` are not used to infer it.
- One program can use `heapq` on only one element type. If it uses both a tuple heap and an `int` heap, the tuple heap is modelled with `int` elements, and an assertion that fails in CPython can be reported `VERIFICATION SUCCESSFUL` (`regression/python/github_5931_mixed_heap_knownbug_fail`).
- `nlargest()`, `nsmallest()`, and `merge()` are not supported.

## Time Module

- `time.time()` is modelled as a monotonically increasing counter (increments by 1.0 per call), not real wall-clock time.
- Other functions (`monotonic()`, `perf_counter()`, `strftime()`, `gmtime()`, `localtime()`, etc.) are not supported.

## NumPy Module

- Arrays are modelled with a restricted subset: `.shape` is available for modelled arrays, tuple indexing is lowered through chained indexing, and the element-wise operators broadcast a scalar or combine arrays of the same shape. Full NumPy dtype semantics remain unsupported: the `object` dtype, structured dtypes, `np.dtype(...)` objects and a dtype held in a variable are rejected; a slice of a string array parameter is rejected; a bytes array needs an explicit `S<n>` dtype; and a complex array rejects `**`, `%`, `//` and comparisons of whole arrays.
- `numpy.array(x)` of a name bound to a Python list (a parameter or a local) is refused with a `TypeError`, rather than typed as a rank-1 array of unknown contents ([#9077](https://github.com/esbmc/esbmc/issues/9077)).
- `numpy.random` draws are nondeterministic over-approximations of their distributions; a seed does not make them reproducible, and `choice(p=...)` does not model the weights. A `size` read at run time, `RandomState`, `permutation`, `shuffle`, `get_state`/`set_state` and a method called directly on `default_rng(...)` are rejected.
- Sorting and searching (`np.sort`, `np.argsort`, `np.searchsorted`, and the `a.sort()` / `a.argsort()` method forms) accept concrete ndarray variables, row and column views (`a[i]`, `a[:, j]`), and 2-D arrays with an `axis` argument given positionally or as `axis=` — not both. Each row or column is sorted independently by a conversion-time sorting network capped at `max_numpy_sort_elements`. `kind='stable'`, `'mergesort'` and `None` are accepted. `searchsorted` takes a vector of values, a symbolic value, and a `sorter=` argument. Still missing: `searchsorted` on a genuine 2-D array as opposed to a 1-D view of one (rejected, as NumPy rejects it), and symbolic arrays.
- Element-wise `np.add`/`np.subtract`/`np.multiply`/`np.divide`/`np.power` support literal list-backed 1D/2D inputs with NumPy-style broadcasting. Runtime-constructed inputs and higher-dimensional inputs are rejected with deterministic frontend errors rather than falling through to the SMT backend.
- Only the NumPy functions listed in [Supported Features — NumPy](/docs/python/supported-features#numpy-module-numpy) have executable support.
- The reductions (`sum`/`prod`/`min`/`max`/`mean`/`argmin`/`argmax`), comparison/logical ufuncs (`greater`/`less`/`equal`/`logical_*`/`where`), and constructors (`arange`/`full`/`eye`/`identity`/`linspace`) are constant-folded over list-backed (1D/2D) inputs and constant shapes; runtime-constructed inputs and higher-rank shapes are rejected with deterministic frontend errors.
- `np.arange()` materialises its result at conversion time, so its arguments must be constant — a name bound to a literal is resolved first, but a function parameter is rejected with `TypeError: numpy.arange() currently supports constant numeric inputs only` rather than routed through the operational model's while loop, which did not terminate in practice. A range past 10000 elements is declined for the same reason, and `step=0` raises `ValueError`.
- A returned array keeps its metadata only for the shapes listed under [Supported Features — NumPy](/docs/python/supported-features#numpy-module-numpy). A **2-D array parameter** now keeps its full shape through the C-ABI row-pointer decay, so `.shape`, `.ndim`, `.size` and `numpy.transpose` / `.T` / `.transpose()` read it rather than the decayed 1-D type — this was the one shape here that produced a silently wrong array value rather than an explicit rejection, and it is now a `CORE` regression test rather than a `KNOWNBUG` ([#7722](https://github.com/esbmc/esbmc/pull/7722)). An unannotated function that builds an array through a local before returning it now keeps the array's type ([#7925](https://github.com/esbmc/esbmc/pull/7925)). One gap remains pinned as `KNOWNBUG` and surfaces as an explicit wrong verdict: a captured list mutated without a `global` declaration. A parameter with a genuinely symbolic shape is rejected with `numpy array parameter shape must be concrete` when `.shape`, `.ndim`, `.size`, `.T`, `transpose()`, `sort()` or `argsort()` reads it.
- Views alias their source for any rank and for run-time bounds, steps and indices, but a view that escapes through an unknown call, or a shape with no static bound, is rejected; so is rebinding the source array inside a branch or loop while views of it are alive. `np.diagonal` is read-only, and a diagonal used inline (`np.diagonal(a)[i]`) rather than bound to a name is declined. `np.fill_diagonal` requires a value whose length matches the diagonal exactly.
- `np.arccos`, `np.fmod`, `np.transpose`, `np.dot`, and `np.matmul` now lower to executable models (they were previously type-inference-only stubs), each under a stated restriction: `np.fmod` rejects a Python list held in a variable (`TypeError: numpy.fmod() of this operand is not supported`); `np.transpose` is limited to 2D and rejects higher rank; `np.dot`/`np.matmul` cover 1D/2D integer and float inputs.
- `numpy.linalg` results are bounded rather than exact (see [Supported Features — NumPy](/docs/python/supported-features#numpy-module-numpy)). Constant matrices are limited to 6x6 (complex ones to 3x3 for `eig` and `eigvals`) and matrices with run-time entries to 3x3. Repeated, close or ill-conditioned spectra beyond the cases listed there, `svd` factors that are not determined up to sign or a rotation in a plane, `svd(hermitian=True)` factors of matrices with run-time entries, complex determinants and other `numpy.linalg` operations are not supported.
- The transcendental functions of a run-time argument (`exp`, `log`, `sin`, …, in NumPy and `math`) return a value within `--python-math-ulps` ulps (default 8) of the C library's, not the exact one, so an exact comparison against a constant can fail. `--python-math-ulps 0` removes the band but is unsound where NumPy uses SVML.

## Exception Handling

- Core built-in exception types are supported, but not all Python standard library exceptions; custom exception hierarchies with complex inheritance patterns may not be fully handled.
- A function that assigns a `global` name inside a `try` or `except` body can stop conversion with `ERROR: Type undefined for "n"`.
- `try`/`finally` is supported (including bare `try`/`finally`), and a `return`/`break`/`continue` escaping the `try`, a handler, or the `finally` runs the `finally` first. Two shapes are refused at parse time rather than lowered unsoundly: a `finally` that itself escapes, and an escape nested under another `try` or `with`, where the two cleanups would have to run innermost-first.

## Methods Without an Operational Model

- A method the model lacks raises `AttributeError` on a container, whether a literal or a name ([#13143](https://github.com/esbmc/esbmc/pull/13143)). That matches CPython for a method that does not exist (`[1].foobar()`), but is a false alarm for one that ESBMC does not model yet. The set relations `issubset`, `issuperset` and `isdisjoint` are modelled on a set literal receiver ([#12390](https://github.com/esbmc/esbmc/pull/12390)).
- An attribute assigned from a method whose return type is not the enclosing class, then used as a receiver (`self.pub = self.make_publisher()` followed by `self.pub.publish(...)`), is not resolved: an assertion on the attribute's state afterwards can be reported as a false `VERIFICATION FAILED`.
- `self.attr = self.method()` types `attr` by the **enclosing** class and does not perform virtual dispatch, so a subclass override is ignored and a valid polymorphic program can be reported as a false `VERIFICATION FAILED` (pinned by `regression/python/github_6242_override`, which expects that verdict).

## Classes

- `sorted()`, `list.sort()`, `min()` and `max()` do not call a user `__lt__` or `__gt__`; `in`, `list.count()`, `list.index()` and `list.remove()` do not call `__eq__`; and set and dict insertion, lookup, membership and `del` do not call `__hash__` or `__eq__`. Where an item's class, or a subclass of it, defines such a method, the operation fails a check `Unsupported: <operation> does not call <method> of class '<C>'` (or, where no check can be emitted, stops conversion with that message) rather than being answered without the call, even where CPython would not call the method (`c in [c]` matches by identity first) ([#10930](https://github.com/esbmc/esbmc/pull/10930)). A class imported from another module is refused if it, a base in its module, or a subclass in the program defines the method, and always if it is not found in a single imported module or has a base that module does not define ([#10980](https://github.com/esbmc/esbmc/pull/10980)).
- A method called through a class name (`Base.m(self)`) follows Python's C3 method resolution order when every class involved is bound once in the file by its own `class` statement; if the class that binds the name has no converted method yet at the call, the call is refused rather than bound to another class's method. Hierarchies with imported, rebound or qualified bases keep a depth-first search.
- Two classes of the same name at different scopes of one program (module level and inside a function or method) are refused, listing the conflicting lines; a class nested directly in a class body is not affected. A program class that shares its name with a class in an imported module is renamed apart, unless the name is also bound by a parameter or `except ... as`, comes from a star, late or function-local import, or is read before the local class; those remain refused.
- `cls(...)` in a `@classmethod` is rewritten to the class the method runs on only where that class is known statically.
- `__init_subclass__` runs after each subclass, but one that uses its class is refused, as is a class that defines `__setattr__`, `__delattr__`, `__instancecheck__`, `__subclasscheck__` or `__set_name__`.
- `len(xs[i])` dispatches to `__len__` when the program defines a single class; with several classes, or an index that is not a plain read, conversion stops with an error.

## Class Attributes

- Type inference for class attributes requires values with clear, determinable types; complex expressions may require explicit type annotations.
- Recovering a self-referential attribute's type from constructor arguments (the linked-list / tree pattern, e.g. `self.successor = successor` set via `Node(2, a)`) works both within a module and across the module boundary for an imported class (`from node import Node`). It relies on unifying against module-level `ClassName(...)` instantiations: if the class is never instantiated at module scope with the relevant positional argument, the attribute type cannot be recovered and an explicit annotation is required.

## Callable Attributes

- A callable member's signature is recovered from an explicit `Callable[...]` annotation or from the parameter an unannotated `self.fn = fn` names. A callable chosen at runtime (the assigned value varies by path) and a container of callables such as `List[Callable]` are not supported.

## Missing Return Detection

- Does not analyze return statements inside lambda expressions within the main function body.

## Concurrency

- **Thread shapes refused at parse time** with explicit errors:
  - Lambda or runtime-variable `target=`
  - Positional argument forms (`Thread(f, (a, b))`)
  - `args=` bound to a variable instead of a tuple literal (`Thread(target=f, args=payload)`)
  - `daemon=`, `name=`, `kwargs=`, `group=` keyword arguments
  - `Thread` construction inside loops or comprehensions
  - `Thread` reassignment within the same scope
  - `Thread` as a class attribute (`class C: t = Thread(...)`)
  - `target` defined after the caller in source order
  - `from threading import *`
- **`Thread` subclassing is supported** (see [Supported Features](/docs/python/supported-features#thread-subclassing)), with these shapes refused at parse time: multiple inheritance, a class below module scope, a missing `run`, an overridden `start`, a non-bare `super().__init__()`, a class defined after its constructing function, instance reassignment, binding by anything other than a simple assignment, construction inside a loop, and assignment to a `global`/`nonlocal` name from a function.
- **Other `threading` primitives are not supported**: `RLock`, `Semaphore`, `Condition`, `Event`, `Barrier`, `Timer` are refused at parse time. The `queue` module now has a single-threaded model (`queue.Queue`/`LifoQueue`; see [Supported Features — Queue](/docs/python/supported-features#queue-module-queue)), but its blocking `put()`/`get()` semantics are not modelled, so it does not provide thread synchronisation.
- **The CPython Global Interpreter Lock (GIL) is not modelled** ([#4579](https://github.com/esbmc/esbmc/issues/4579)). Translated programs execute under sequentially-consistent POSIX semantics rather than GIL-serialised bytecode execution, so the analysis over-approximates the set of feasible interleavings compared to actual CPython execution. This preserves safety but may produce spurious concurrency counterexamples.

## Unittest Module

- The model covers the assertion vocabulary listed under
  [Supported Features — Unittest](/docs/python/supported-features#unittest-module-unittest);
  `assertRaises`, `assertAlmostEqual`, the `subTest` context manager and the
  class-level `setUpClass` / `tearDownClass` hooks are not modelled.
- `unittest.main()` runs the tests *discovered in the file being verified*.
  `test.support` and `sys.path`-aware module resolution — what a CPython
  regression test relies on — are not implemented
  ([#6745](https://github.com/esbmc/esbmc/issues/6745)).

## Module System

- `typing.get_origin` and `typing.get_args` are modelled only when imported by name (`from typing import get_origin`); the qualified call `typing.get_origin(C)` fails a check `Unsupported function 'get_origin' is reached`.
- Built-in variable support is limited to `__name__` and `__file__`; `__doc__`, `__package__`, and other built-ins are not yet supported.
- `dir()`, `globals()`, `locals()` and `vars()` are not modelled; a call stops conversion with `ERROR: <name>() is not supported` ([#11557](https://github.com/esbmc/esbmc/pull/11557)).
- A module CPython imports but that ESBMC has no AST for — a builtin such as `sys`, or a stdlib file the resolver filters out such as `json` — is skipped rather than aborting the run with a raw temp path. `sys` has a data-only model. A function-scope import of an absent module verifies clean, matching module scope ([#7674](https://github.com/esbmc/esbmc/issues/7674)).
- A module that fails to compile is reported as `module-parse-failed` and one whose body raises as `module-import-failed`, instead of escaping as a CPython traceback with no verdict. A module whose body raises is still converted when a module-level `import m` or `from m import *` imports it, so its exception is reported as an uncaught exception; a nested import or a named `from m import f` drops the module, and a call into it fails as an unsupported function. A rejection from the preprocessor is reported as the frontend's located `ERROR:` diagnostic with exit 4; anything raised outside the preprocessor keeps its traceback, so a real parser crash is still visible.
