---
title: Supported Features
weight: 3
---

This page is a reference of all Python language constructs, data structures, and standard library modules currently supported by ESBMC-Python.

## Basic Constructs

- **Control flow**: `if`/`elif`/`else`, `for` (with `range()`), `while`, `for ... else` and `while ... else` (the `else` clause runs when the loop completes without `break`; both are lowered via a did-not-break flag)
- **Arithmetic**: `+`, `-`, `*`, `/`, `//`, `%`, `**`
- **Logical operations**: `and`, `or`, `not`
- **Identity comparisons**: `is`, `is not` (including `x is None`, `x is not None`)
- **Tuple-unpacking assignment**: `a, b = b, a` and cross-binding forms like `a, b = b, a % b` evaluate the entire right-hand side before binding any target (Python's parallel-assignment semantics), so swaps and idioms such as the Euclidean-GCD loop `while b: a, b = b, a % b` are lowered correctly. The simple non-cross-binding shape (`x, y = 1, 2`) uses direct assignment. Unpacking targets may be subscripts or attributes (`a[i], b.x = ...`), and may be **nested** (`(a, b), c = ((1, 2), 3)`, including over a runtime right-hand side such as a for-loop element or function return: `for (u, v), w in items:`).
- **Walrus operator** (PEP 572 `:=`): assignment expressions in the contexts where the target is evaluated exactly once — an `if`/`elif` condition (`if (n := len(data)) > 2:`), a standalone assignment expression (`x = (y := 5)`), and a comprehension filter (`[d for v in data if (d := v * 2) > 4]`). The expression evaluates to the bound value. A `while` condition may bind one too (`while (m := n - k) > 0:`, `while words and (w := words.pop()):`): the binding is evaluated before every test of the condition, as in CPython. An `and`/`or` operand of an `if` condition may bind one as well. A walrus in an `and`/`or` operand elsewhere (`x = a and (b := 3)`), and one inside a lambda or comprehension in a `while` condition, are refused with a clear diagnostic (see [Limitations](/docs/python/limitations#walrus-operator)).
- **`match` statements**: a `match` whose patterns are literals, values, `None`/`True`/`False`, captures, the wildcard `_`, `as` or `|` alternatives, with optional guards, is lowered to an `if`/`elif` chain that evaluates the subject once. Sequence, mapping and class patterns are refused with a message naming them
- **`nonlocal`**: a nested function that is only called may rebind an enclosing function's local by plain assignment, including under recursion. A nested function that is returned, stored, passed or decorated, or that rebinds the name other than by plain assignment, is refused
- **None handling**: Proper type distinction from `int`, `bool`, `str`, etc.; correctly falsy in boolean contexts (`None and True` → `None`, `None or 1` → `1`)
- **Global variables**: The `global` keyword for accessing and modifying global scope from within functions
- **`del` of a name**: reading a local or global name after `del x` raises `NameError` until the name is bound again, and so does reading a module-level class after `del C`; instances made before the `del` keep working ([#12890](https://github.com/esbmc/esbmc/pull/12890), [#12974](https://github.com/esbmc/esbmc/pull/12974))
- **Context managers**: `with` and `async with` statements via preprocessor desugaring into explicit `__enter__`/`__exit__` calls:
  - `with EXPR as VAR: BODY` — binds the return value of `__enter__()` to `VAR`
  - `with EXPR: BODY` — context manager used without variable binding
  - `with A as a, B as b: BODY` — multiple context managers in one statement; expanded left-to-right, `__exit__` called in reverse order
  - `async with` is handled identically to `with`
  - `__exit__` runs on every way out of the body: normal completion, an exception, and a `return`, `break` or `continue`
  - Exception suppression: when the body raises, `__exit__(type, value, traceback)` is called and the exception is re-raised iff the return value is falsy, matching CPython semantics. This covers static `return True`, conditional returns (`return self.flag`, `return et is ValueError`), implicit-`None` bodies (propagate by default), and single-level base-class inheritance of `__exit__`.

## Functions and Methods

- **Function definitions**: Parameters, return values, and calls
- **Variadic parameters**: `*args` syntax for variable-length positional argument lists, and `**kwargs`: each direct call gets a specialised copy of the function in which `kwargs` is a dict of the extra keywords in call order. A class whose `__init__` takes `**kwargs` is handled when every construction passes the same keywords ([#10832](https://github.com/esbmc/esbmc/pull/10832)). Calls that cannot be specialised — methods, calls through a function value, `**` splats at the call, constructions that pass different keyword sets — are refused
- **`**` splats at a call**: `f(**{"a": 1, "b": 2})`, or `f(**kw)` with `kw` a name bound only to such a literal and read only as a splat, is spelled out as the keywords `a=1, b=2` when every key is a constant `str`. Any other `**` splat is refused ([#9523](https://github.com/esbmc/esbmc/pull/9523))
- **Decorators the program defines**: a decorator whose body defines and returns a wrapper is applied to a function or a method, including a decorator factory with constant arguments (`@times(3)`), stacked decorators, and a decorator defined in the same function body as the decorated `def`. A class decorator that only sets attributes of its class and returns it is applied too. A factory argument that calls a function, and decorators on dunder methods, are refused
- **`eval`, `exec` and `compile` of a string literal**: the code is converted in place of the call, for `exec` at module level and `eval` at module level, in class bodies and in functions not nested in another function. `exec(code)` also works when the module binds `code` only by module-level assignments of such strings (or `compile()` of one), and so do `exec(compile(code, "<string>", "exec"))` and a `c = compile(code, "<string>", "exec")` that only `exec` reads ([#10443](https://github.com/esbmc/esbmc/pull/10443)). Code that does not compile, a string built at run time, and code that would resolve names differently once inlined are left as the original call
- **Generators with `yield from`**: a `yield from it` statement is rewritten to `for v in it: yield v`, in recursive and delegating generators alike. The expression form (`r = yield from g()`) is refused, since `send()`/`throw()` are not modelled
- **Iterator protocol**: a `for` loop or comprehension over an instance of a class that defines or inherits `__iter__` — a constructor call, a name bound only to one, or a module-function parameter whose every call passes one — runs through `__iter__()`/`__next__()` until `StopIteration`. `g = iter(xs)` over a list or a user iterator, read only by `next(g)`, is lowered the same way
- **Type annotations**: Basic types (`int`, `float`, `bool`, `str`), `Any`, `Union[T1, T2]`, PEP 604 `T1 | T2` syntax (including `T | None` on class attributes), subscripted forms (`list[int]`), **string forward references** (`node: 'Foo'`) and **dotted** annotations (`node: pkg.mod.Robot`, resolved on the last component). An annotation that cannot be resolved degrades to a clean error rather than a crash
- **Fixed-width unsigned types**: a value typed by one of the names `uint`, `uint64`, `Epoch`, `Slot` and `Gwei` (64-bit) or `uint256` and `BLSFieldElement` (256-bit), as in the Ethereum consensus specifications, is an unsigned bit-vector. `+`, `-`, `*`, `<<`, `&`, `|` and `^` wrap at its width, comparisons and `/`, `//`, `%` and `>>` against a Python `int` are exact, and `>>` is a logical shift ([#10772](https://github.com/esbmc/esbmc/pull/10772))
- **Union types**: Both `Union[int, bool]` and `int | bool` syntax are supported, including chained unions with multiple members
- **Type widening**: ESBMC selects the widest type from Union members using the hierarchy `float > int > bool`
- **Any type**: When a function is annotated `-> Any`, ESBMC infers the actual return type by analyzing return statements in the function body; supports `int`, `float`, `bool`, and expressions evaluating to those types
- **Variable inference**: Variables annotated with `Any` that are assigned from function calls inherit the function's inferred return type
- **`Optional[T]` equality**: Equality (`==`, `!=`, `is`, `is not`) between an `Optional[T]` value and a matching primitive succeeds after an `is not None` round-trip — the primitive side is implicitly cast to the pointer-backed representation. Ordered comparisons (`<`, `>`, `<=`, `>=`) on `Optional[T]` are deliberately disabled (they would compare addresses, not values).
- **`Optional[T]` return type**: A function annotated `-> Optional[T]` (the `typing.Optional` subscript form) can return `None` as a distinct value, so a body that returns `None` on some path verifies correctly. `None` comparisons (`is`, `is not`, `==`, `!=`) applied directly to such a call — `f() is None`, `f() == None` — are evaluated against the function's return type rather than collapsed to a constant. For `int`, `float` and `bool`, `Optional[T]` uses the same `Optional<T>` struct as the PEP 604 `T | None` annotation — in variables, returns, parameters, fields and dict values — so a stored `0` is distinguished from `None`, and a `None` returned from a function declared `-> int` is reported. Over `str`, `List` and `Set`, `None` is a NULL pointer, including for an unannotated caller of an `Optional[T]` function and for `T if c else None`.
- **Parameter type recovery**: A bare `list` annotation, or no annotation at all, does not stop the parameter being typed. A body that uses the parameter as a list (`len(x)`, `x[i]`, a list mutator, or an unpack such as `first, *rest = arr`) refines it to the list model — in an imported module as well as the entry file — and the *element* type is recovered from the statically resolvable call sites when they agree on one, so `x[i] + 1` behaves as it does under a `list[T]` annotation instead of reading as `Any`
- **Default arguments**: A parameter whose default is a `list`, `dict` or `set` literal receives that container when the argument is omitted, rather than `None`. Defaults are also filled in for a call into an imported module and for an imported class's constructor
- **Callables in containers**: A function name stored in a list decays to a function pointer, so a callable read back out of the list can be invoked
- **Closures**: a nested `def` may read a scalar of the enclosing function and write through a captured list (`c[0] += 1`), provided nothing rebinds the captured name after the `def`; a nested `c = [9]` binds its own local rather than the enclosing list. Each module-level call of a closure factory (bound once, undecorated, returning a lambda or nested `def` that reads one of its names) gets its own copy of the closure, so `add1 = adder(1)` and `add2 = adder(2)` keep separate captured values ([#12275](https://github.com/esbmc/esbmc/pull/12275)). A factory call that runs more than once, such as one in a loop, still shares one capture cell, whose value is then unconstrained
- **`Callable[[A], R]` annotations** on a return type or a variable carry the spelled signature, so a call through the value returns `R` rather than a nondeterministic value; a bare `Callable` takes its signature from the assigned function
- **Dunder spellings of operators**: `d.__getitem__(k)`, `xs.__len__()` and `d.__contains__(k)` are rewritten to `d[k]`, `len(xs)` and `k in d`, and dispatch to a user class's own dunder as the operators do
- **Lambda expressions**: Single-expression lambdas with multiple parameters; converted to regular functions and stored as function pointers; can be assigned to variables and called indirectly. A lambda whose body returns an `int`, `bool`, `str`, tuple, `Optional` value or function keeps that return type ([#12953](https://github.com/esbmc/esbmc/pull/12953)); any other body returns `float`. A parameter's type is taken from the calls made through the bound name when they all agree, so a lambda whose body subscripts its parameter (`f = lambda p: p[0]`) is typed as the list it is called with instead of defaulting to `float` and reporting `'float' object is not subscriptable`
- **`f.__name__`** of a `def` or lambda folds to `"f"` or `"<lambda>"` when that definition is the only binding of `f` in the module, is a top-level statement and comes before the read. Any other `__name__` read on a function is refused with `__name__ of a function not known statically is not supported` ([#10618](https://github.com/esbmc/esbmc/pull/10618))

## Object-Oriented Programming

- **Classes**: Definitions, methods, and attributes
- **Class attributes**: Class-level variables shared across all instances; supports both explicit type annotations and automatic type inference from assigned values; accessible via both `instance.attr` and `ClassName.attr`
- **PEP 604 attribute annotations**: `self.x: T | None` (and other `T1 | T2` `BinOp` annotations) are recognised and mapped to the same pointer-to-`T` encoding used for `Optional[T]`
- **`Callable[...]` attributes**: a member annotated `Callable[[A], R]` is typed as a function pointer, so the class both constructs and dispatches — `self.fn = fn` in `__init__` followed by `self.fn(v)` calls the stored function. The unannotated spelling works too: an assignment from a parameter takes that parameter's spelled signature, so a bare `self.fn = fn` behaves as the annotated form rather than degrading to a signature-less pointer and reporting a spurious `AttributeError` at the call
- **Instance variables**: Attributes defined in `__init__`
- **Object reference semantics**: When an instance attribute is assigned an aliased class-instance reference (e.g. `self.head = head` from a constructor parameter), the field is stored as a reference, so mutating the object through one binding is visible through the attribute (and vice versa). This makes linked-list, queue, and tree patterns that reassign such attributes through chained references (`curr = q.head; curr = curr.nxt; q.head = curr`) verify correctly. A fresh-constructor RHS (`self.a: A = A()`) is still constructed in place by value.
- **Return-by-reference for class instances**: A function whose return annotation resolves to a user-defined class returns a `Cls*` reference to the heap-allocated object rather than a value copy, so the returned object survives the callee frame and preserves identity/aliasing across the call boundary (`y = f(x); y.v = 1` is observed through `x` when `f` returns its argument). This matches CPython and the pointer representation already used for locals, parameters, and `self`; `return self` / `return param` and `return ClassName(...)` are all handled.
- **Self-referential instance attributes**: When an attribute set in `__init__` from a `param=None`-defaulted parameter (e.g. `self.successor = successor`) is populated at construction time (`Node(2, a)`), its field type is recovered by unifying the matching positional constructor argument across module-level `ClassName(...)` calls — enabling linked-list / tree patterns and multi-level attribute chains such as `c.successor.successor`. This also works when the class is imported from another module (`from node import Node`): the attribute types are inferred across the module boundary, so a nested read like `node.successor.value` on an imported-class instance resolves.
- **Inheritance**: Single and multi-level inheritance; verification of scenarios involving overridden methods
- **`super()` calls**: `super().__init__(...)` and other `super().method(...)` calls continue in the method resolution order of the object's class, also under multiple inheritance ([#13908](https://github.com/esbmc/esbmc/pull/13908))
- **Private names**: `self.__x` in a class `C` is renamed to `_C__x`, so a base class and a subclass can each have their own `__x` ([#13820](https://github.com/esbmc/esbmc/pull/13820))
- **Frozen dataclasses**: assigning to or deleting a field of a `@dataclass(frozen=True)` instance raises `FrozenInstanceError` ([#13918](https://github.com/esbmc/esbmc/pull/13918))
- **Explicit base-class `__init__`**: unbound parent-constructor calls of the form `Base.__init__(self, ...)` (the pre-`super()` idiom) are dispatched to the base constructor with `self` bound correctly
- **`@staticmethod` and `@classmethod`**: receiver binding is taken from the method's decorator list rather than guessed from the first parameter's name. A `@staticmethod` receives no implicit receiver (so `M.twice(6)` binds `6` to the first real parameter), and a `@classmethod`'s `cls` parameter is typed against the enclosing class, so `cls.<attr>` resolves and `cls(...)` constructs the class the method runs on, including a subclass that inherits it. The decorator lookup walks the base classes, stopping at the first class that declares the method, so an **inherited** `@staticmethod` called through an instance (`D().add(10, 4)`, where `add` is on `D`'s base) binds its arguments to the right slots and a derived override still wins
- **`@property` getters**: reading a `@property`-decorated attribute (`obj.area`) invokes the decorated getter method rather than looking up a struct field; inherited properties resolve through the base class
- **`__bool__` truth-testing**: a class's `__bool__` is called in every truth context — `if obj:`, `while obj:`, ternaries, `bool(obj)`, `and`/`or` operands, and also `not obj` and a bare `assert obj`, so `assert falsy_obj` fails exactly as CPython raises. A class without `__bool__` but with `__len__` is true when `__len__()` is nonzero, as in CPython ([#12603](https://github.com/esbmc/esbmc/pull/12603), [#12641](https://github.com/esbmc/esbmc/pull/12641))
- **Constructor temporaries**: calling a method directly on a fresh instance (`C().get()`) works without binding the instance to a name first — `__init__` runs on the temporary, its own methods win over same-named ones from other classes, and dunder methods (e.g. `C() == x`, `len(C())`) dispatch on it
- **Classes as first-class values**: a class name passed as a bare value (`register(Twist)`) — the class object itself, not an instance — is modelled as an opaque placeholder for inert uses (storing/forwarding the class), while normal construction through the name (`Twist()`) is unaffected
- **Class-method defaults**: `Name` defaults referencing `ESBMC_default_*` helpers are hoisted past the enclosing `ClassDef` so they remain visible at call sites
- **Abstract base classes**: a class derived from `abc.ABC` converts, and constructing one whose methods still resolve to an `@abstractmethod` raises `TypeError`, as CPython does
- **`Cls.__mro__`**: a tuple of the classes in C3 order, ending in `object`
- **`getattr` and `hasattr`** with a literal attribute name: `getattr(obj, "a")` reads the attribute when every instance of the class binds it, and the three-argument form returns the default when none does. Where the attribute is set on only some paths, the three-argument `getattr` and `hasattr` answer per path. Dunder names, subclasses, `del` and receivers from other modules are refused
- **`type(None)`** is the `NoneType` class object, so `t is type(None)` compares classes

## String Formatting and Literals

- Basic variable interpolation: `f"Hello {name}!"`; multiple variables in one f-string
- Built-in variable access in f-strings: `f"Running as: {__name__}"`
- Integer format specs: `f"{num:d}"`, `f"{num:i}"`, and `x`, `X`, `o`, `b` (`f"{n:x}"` → `"ff"` for `n = 255`), also for an `int` known only at run time ([#11985](https://github.com/esbmc/esbmc/pull/11985))
- Float format specs: `f"{val:.2f}"`, `f"{price:.1f}"`
- Full format specs applied to f-string fields: fill/alignment (`<`, `>`, `^`, and sign-aware `=`), width, zero-padding, and the `+`/`-`/space sign flags — e.g. `f"{x:03d}"` → `"007"`, `f"{n:05d}"` → `"-0042"`, `f"{s:>5}"` → `"   ab"`, `f"{v:07.2f}"` → `"0001.50"`
- Boolean formatting: automatic conversion to `True`/`False` strings
- Empty and literal f-strings: `f""`, `f"Just a string"`
- F-string concatenation with other strings
- IEEE 754–compliant 32-bit and 64-bit float-to-string conversion
- **Shortest-repr floats**: `str()`, `repr()`, f-string interpolation and empty-`{}` `format()` share one renderer that reproduces CPython's `repr` — a whole value below `1e16` renders as `N.0`, everything else uses the fewest significant digits that read back as the same `double`, with the same fixed/exponential cut-over. So `str(0.1 + 0.2)` is `"0.30000000000000004"`, `str(1e-5)` is `"1e-05"` and `repr(0.1234567)` is exact, where a previous release degraded these to a nondeterministic string (which made a correct assertion report a spurious `VERIFICATION FAILED`)

## Data Structures

### Lists

- `append(x)`: Add element to end
- `clear()`: Remove all elements
- `pop([i])`: Remove and return element at index (default: last)
- `remove(x)`: Remove first occurrence of value
- `copy()`: Return a shallow copy
- `extend(iterable)`: Append all elements from an iterable (list, string, tuple, or function-call result)
- `reverse()`: Reverse in place
- `sort()`: Sort in place, with `reverse=`. `xs.sort(key=...)` on a bare name is rewritten to `xs = sorted(xs, key=...)`, so it is supported exactly where `sorted()`'s `key=` is (see [Built-in Functions](#built-in-functions))
- `insert(i, x)`: Insert at position; handles index at/beyond end, within bounds, and empty lists
- `count(x)`: Return the number of occurrences of a value
- `index(x[, start[, end]])`: Return the position of the first occurrence of a value; the optional `start`/`end` bounds search the slice `l[start:end]` and return the absolute index (CPython slice-clamping semantics), raising `ValueError` if not found
- `in` operator: Membership testing (`2 in [1, 2, 3]`), including membership of a user-class instance by identity (`obj in [obj]`) for a class that, with its subclasses, defines no `__eq__`
- `del l[i]`: Remove the element at a constant index; `del l[i:j]` removes a slice
- **Slice assignment**: `l[i:j] = src` and the extended form `l[i:j:k] = src`, including grow/shrink replacement (step 1), step > 1 (CPython requires matching lengths), and negative step (`l[::-1] = src`)
- `+` operator: List concatenation (`[1,2] + [3,4]`). A definite non-list right operand (`[1,2] + 3`, `[1,2] + "x"`) raises a catchable `TypeError`, matching CPython's `can only concatenate list (not "int") to list`; an unknown/`Any`-typed operand is left alone rather than misfiring on imprecise typing
- **Repetition**: `lst * n` with both literal and variable lists
- **Nested lists**: Method calls on subscripted elements (e.g., `nested[i].append(v)`)
- **Typed instance attributes**: `self.attr: List[T]` instance attributes with full method support

### Strings

**Predicates**: `startswith()`, `endswith()`, `isspace()`, `isalpha()`, `isdigit()`, `islower()`, `isupper()`, `isalnum()`, `isnumeric()`, `isidentifier()`, `istitle()`, `isascii()`, `isdecimal()`, `isprintable()`

`startswith()`/`endswith()` also accept a **tuple of affixes** (`s.startswith(("ab", "x"))` is true if `s` matches any element) and the optional **position arguments** `s.startswith(prefix, start[, end])`, evaluated as `s[start:end].startswith(prefix)` with Python slice clamping over constant receivers.

**Case conversion**: `lower()`, `upper()`, `capitalize()`, `title()`, `swapcase()`, `casefold()`. On a constant receiver (a literal or a name bound to one), `upper()` and `lower()` map non-ASCII letters as CPython does (`"é".upper()` is `"É"`, `"ß".upper()` is `"SS"`) ([#12232](https://github.com/esbmc/esbmc/pull/12232)). On other receivers the runtime model maps the letters of two UTF-8 bytes, such as `é`

**Search**: `find()`, `rfind()`, `index()`, `rindex()`, `count()` (with optional range arguments). `index()`/`rindex()` are the raising forms of `find()`/`rfind()` — they return the first/last position and raise `ValueError` when the substring is absent (rather than returning `-1`). All four are constant-folded when receiver and argument are both constants, so the answer is exact and independent of `--unwind`; `index`/`rindex` decline the fold on a miss, leaving the model to raise.

**Modification**: `replace()` (constant-folded when receiver, needle and replacement are all constants, whatever spelling the receiver has; otherwise a single-scan runtime model; the optional `count` may be a run-time value), `strip()`, `lstrip()`, `rstrip()`, `removeprefix()`, `removesuffix()`, `translate(str.maketrans(...))` (constant-folded over ASCII operands; the two- and three-argument `maketrans` forms map and delete characters, matching CPython)

**Splitting/joining**: `split()`, `rsplit()`, `splitlines()`, `partition()`, `rpartition()`, `join()`. `split("")` and `rsplit("")` raise `ValueError`, as CPython does

**Padding**: `center()`, `ljust()`, `rjust()`, `zfill()`, `expandtabs()`

**Formatting**: `format()` with `{}`, `{0}`, `{name}` placeholders, including **format specs** on any positional, indexed, or keyword field (`"{:.2f}"`, `"{:>5}"`, `"{:^6}"`, `"{:05d}"`, `"{:+d}"`, `"{:08.2f}"` — fill/alignment, width, zero-pad, sign, and precision, applied to the original constant value); `format_map()` with constant dicts

**Printf-style `%` operator**: bare conversions (`"%s=%d" % ("x", 5)`, `"%x" % 255`), flags/width/precision (`"%.2f" % 3.14159`, `"%05d" % 7`, `"%-5d" % 42`, `"%+d" % 5`, `"%8.2f"`, `"%e"`, sign-aware zero padding `"%07.2f" % -3.1`), integer precision as a minimum digit count (`"%.3d" % 5` → `"005"`), string width/precision truncation (`"%10s"`, `"%.3s"`), and the `%(name)s` mapping form against a right-hand dict (`"%(n)d" % {"n": 5}`, repeated keys, `%%` literal percent). With **non-constant operands**, a literal format using only flag-free `%s`, `%d`, `%i` and `%%`, and `%f` with a precision of up to 15 digits (`"%.2f" % x`), is lowered as the matching f-string (`"id %d" % i`); the operand may be a name, an attribute, a call or a subscript, and calls and subscripts are evaluated once, in order. `%x`, `%X` and `%o` of a non-constant `int` are lowered too, with an optional width and zero fill (`"%04x" % n`) ([#12287](https://github.com/esbmc/esbmc/pull/12287)). `%d` accepts only an `int` or `bool` there; a `str` operand of a numeric conversion (`%d`, `%x`, `%f`) raises `TypeError`, as in CPython ([#12529](https://github.com/esbmc/esbmc/pull/12529)). A literal `None` under `%s` gives `"None"`; a `None` held in a variable is refused

**Slicing**: `s[start:end]`, omitted bounds (`s[:end]`, `s[start:]`), negative indices (`s[-3:]`), steps (`s[::2]`, `s[::-1]`), empty slices. Bounds and steps count code points, so `"aéb"[0:2]` is `"aé"` ([#12364](https://github.com/esbmc/esbmc/pull/12364))

**Operators**: `in` (substring test), `*` (repetition: `"a" * 3`, `3 * "a"`, boolean multipliers)

**Comparison**: `==`, `!=`, and the ordered comparisons `<`, `<=`, `>`, `>=` over constant strings, evaluated lexicographically by code point (characters compared as unsigned bytes, so high-bit characters order as in CPython)

**Non-constant receivers**: Calls with a non-constant string receiver no longer abort GOTO conversion. Three layers cooperate to give a sound result:

1. **Constant folding (symex layer).** When the receiver and arguments are compile-time constants — either as literals or after AST-level const-propagation of a single `Assign`/`AnnAssign` in the enclosing function — the result folds to an exact value. Folded methods include `swapcase`, `upper`, `lower`, `casefold`, `capitalize`, `title`, `isalpha`, `isdigit`, `isalnum`, `isspace`, `isupper`, `islower`, `startswith`, `endswith`, `count`, `find`, `rfind`, `index`, `strip`, `lstrip`, and `rstrip`.
2. **Runtime operational models.** A growing set of `str` methods lower to bounded operational models in `src/c2goto/library/python/string.c` rather than a bare nondet. These include the case transforms `lower()`, `upper()`, `swapcase()`, `capitalize()`, `title()` (`__python_str_lower`/`_upper`/`_swapcase`/`_capitalize`/`_title`), the predicates `isupper()`, `islower()`, `isalpha()`, `isdigit()`, `isalnum()`, `isspace()`, the counter `count(sub)`, and the searches `find()`/`rfind()`. Concrete arguments fold via symex's constant propagation; symbolic receivers get a real symbolic count, predicate, or returned string rather than an unconstrained nondet. The string-returning models cap the receiver at ~255 characters (a 256-byte buffer): an over-length receiver trips an explicit assertion (e.g. `String too long for swapcase() - exceeds 255 characters`), except `upper()`, which truncates at the buffer bound. `str.join(iterable)` also lowers to a runtime model (`__python_str_join`, 511-character result bound) when its iterable is a variable whose initialiser cannot be folded (e.g. a `List[str]` parameter): an empty list yields `""` and a non-empty list is concatenated element-by-element with the separator.
3. **Nondet fallback.** For all other string methods, a non-constant receiver yields a sound symbolic value (nondet `char *`, `bool`, or `int`) instead of aborting. `partition()` falls back to the 3-tuple `("", "", "")` so `len(t) == 3` holds; `splitlines()` falls back to an empty list. `format()` and `format_map()` follow the same shape when their format string or arguments are non-constant. `join()` falls back to a nondet `char *` when its iterable argument is neither a variable, a foldable literal list, nor a call to `sorted()`, `reversed()` or `list()` (those reach the runtime model, [#12614](https://github.com/esbmc/esbmc/pull/12614)); a list comprehension or a call to another function takes the fallback, so such calls convert instead of aborting. The result is a sound over-approximation: specific functional values are not preserved, but safety checks downstream remain meaningful.

### Sets

- **Literals**: `{1, 2, 3}`. A `list`, `set` or `dict` used as an element, or as a dict key, raises `TypeError` ([#13921](https://github.com/esbmc/esbmc/pull/13921))
- **Empty set**: `set()` (note: `{}` creates an empty dict, not a set)
- **From iterable**: `set(list)`, `set(str)`, `set(d.keys())`, `set(d.values())`
- **Operators**: `-` (difference), `&` (intersection), `|` (union), `^` (symmetric difference, equivalent to `.symmetric_difference()`); `|=`, `&=`, `-=` and `^=` update the set in place, so its aliases see the change ([#13827](https://github.com/esbmc/esbmc/pull/13827))
- **Ordering**: `a <= b` and `a >= b` are the subset and superset tests; `a < b` and `a > b` also require that the sets differ
- **Methods**: `add(x)`, `discard(x)`, `remove(x)` (raises `KeyError` if absent), `pop()`, `clear()`, `copy()`, `issubset(other)`, `issuperset(other)`, `isdisjoint(other)`, `symmetric_difference(other)`, `update(other)`, and the variadic method forms `union(*others)`, `intersection(*others)`, `difference(*others)` (non-mutating; they accept any number of operands, route to the same builders as the `|`/`&`/`-` operators, and return a fresh set). Subset/superset/disjointness relations are evaluated directly over the operand lists (a set-materialization bypass), so `set(iterable).issuperset(...)` works without first building the set.
- **Membership**: `x in s`, `x not in s`
- **Equality**: `s1 == s2`, `s1 != s2` (order-independent)
- **`len()`** built-in

### Tuples

- Literals: `(1, 2, 3)`, `()`, `(5,)` (single-element)
- Mixed types: `(42, "hello", 3.14)`
- Nested tuples: `((1, 2), (3, 4))`
- Constant-index access with bounds checking: `t[0]`, `t[2]`
- Generic annotation (`t: tuple`) and parameterized annotation (`-> tuple[int, int]`)
- Equality comparison: `t1 == (1, 2, 3)`
- Ordering comparison (`<`, `<=`, `>`, `>=`): element-wise **lexicographic**, matching CPython (`(1, 2) < (1, 3)`)
- `tuple(...)` constructor: `tuple(t)` returns the tuple unchanged; `tuple(list)` (a literal, variable, or list-returning call such as `sorted(...)`) builds a shallow copy of the list; `tuple("ab")` over a constant string yields a tuple of single-character strings (`('a', 'b')`). `tuple(bytes)` is rejected with a clean error (CPython would produce a tuple of ints).
- `len()` built-in
- `isinstance(obj, tuple)` type checking

### Dictionaries

- **Literals**: `{"a": 1, "b": 2}`
- **Constructor**: `dict()` (empty), `dict(a=1, b=2)` (keyword form), and `dict([("k", 9)])` (positional iterable of key/value pairs)
- **Subscript access**: `d["a"]`; raises `KeyError` if absent
- **Subscript assignment**: `d["c"] = 3`
- **Membership**: `"a" in d`, `"a" not in d`
- **Deletion**: `del d["a"]`; raises `KeyError` if absent
- **Equality**: `d1 == d2` (order-independent)
- **Iteration**: `for` loops over `d.keys()`, `d.values()`, `d.items()`, and directly over the dict (`for k in d:`). For a **local dict literal** with tuple keys, the destructuring form `for u, v in d:` is also supported — each key is unrolled as a tuple literal so it unpacks correctly. Iteration, dict comprehensions, and `.items()` unpacking over an **unannotated parameter dict** are sound for **scalar keys** and **integer-tuple keys** — the concrete `dict[K, V]` is recovered (scope-aware) from the call sites, and an ambiguous shape stays a clean error rather than a wrong guess. String-tuple-keyed parameter dicts remain a known gap ([#5571](https://github.com/esbmc/esbmc/issues/5571)).
- **`update(other)`**: Merge another dict; also accepts keyword arguments (`d.update(a=1, b=2)`)
- **`get(key[, default])`**: Return value or default; returns `Optional[T]` when no default is provided
- **`setdefault(key[, default])`**: Insert key with default if absent, then return value; supports `int`, `float`, `bool`, `str`
- **`pop(key[, default])`**: Remove and return value; raises `KeyError` if absent and no default
- **`popitem()`**: Remove and return last inserted `(key, value)` pair; raises `KeyError` if empty
- **`clear()`**: Remove all entries in place; the dict stays usable afterwards (`len(d) == 0`)
- **`copy()`**: Return a shallow copy; adding a key to the copy leaves the original unchanged, and the copy is iterated by its keys
- **Nested dicts**: `dict[int, dict[int, int]]`
- **`Optional[T]` values**: `dict[str, Optional[T]]` storage and retrieval
- **Dict comprehensions**: `{k: v for ...}` is lowered to an empty dict plus a population loop. Supported iterables include `range(...)` (constant or symbolic bound), a list of tuples, and `d.items()` with a `(key, value)` tuple target (`{k: v + 1 for k, v in d.items()}`), with optional `if` filters. A comprehension with several `for` clauses (`{(i, j): i * j for i in range(3) for j in range(2)}`) is lowered to nested loops. Subsequent key lookups return the populated values rather than raising `KeyError`. A comprehension over a dict may appear in any expression (`return {v: 0 for u, v in g}`) and its targets do not rebind names in the enclosing scope; a tuple target may also range over a list parameter or an `enumerate`/`zip` call
- **Merging**: `{**a, **b}` applies the entries in order to a new dict, `a | b` builds a new dict from both operands, and `a |= b` updates `a` in place, so its aliases see the change
- **`dict(zip(keys, values))`** is lowered to a loop that fills an empty dict, so it works over nondeterministic lists as well

## Complex Numbers

- **Literals**: `3+4j`, `1j`, `0j`
- **Constructor**: `complex(real, imag)` with `int`, `float`, or `bool` arguments
- **Attributes**: `.real`, `.imag` (read-only `float`)
- **Methods**: `.conjugate()` — returns complex conjugate
- **Arithmetic**: `+`, `-`, `*`, `/`, `**`; augmented assignment (`+=`, `-=`, `*=`, `/=`)
- **Promotion**: `int`, `float`, and `bool` operands are automatically promoted to `complex`
- **`abs(z)`**: Returns the magnitude as a `float` (IEEE-754 hypot)
- **Boolean context**: `bool(z)` is `False` only when both `.real` and `.imag` are `0.0` (signed-zero aware)
- **Equality**: `==`, `!=`; ordering operators (`<`, `<=`, `>`, `>=`) and `//`, `%` raise `TypeError`
- **Annotations**: `z: complex`; `Optional[complex]`, `Union[complex, float]`

## Enum Module (`enum`)

- **`Enum`** base class: members store `value: int` and `name: str`; `len()`, `list()` and `tuple()` of the class read its members ([#13910](https://github.com/esbmc/esbmc/pull/13910))
- **Comparison**: `==`, `!=`
- **Hash**: `__hash__()` returns `value`
- **Representation**: `__str__()` and `__repr__()` return `name`

## Bytes and Integers

Byte sequences and integer class methods:

- **`nondet_bytes(n)`** — a `bytes` value of constant length `n` whose bytes are independent nondeterministic values; it can be returned from a `-> bytes` function, sliced, indexed and concatenated with `+`
- **`bytes(...)` constructor** — `bytes(iterable-of-ints)` (e.g. `bytes([1, 2, 3])`) and `bytes(n)` (`n` zero bytes) build a real byte array, like a `b"..."` literal, so `len()` and indexing work; byte literals (`b"abc"`) are also supported
- **`int.from_bytes(bytes_data, byteorder, *, signed=False)`** — converts a byte sequence to an integer; supports big- and little-endian, signed and unsigned. Endianness may be given positionally (`int.from_bytes(b, "big")`) or as the `byteorder=` keyword (`int.from_bytes(b, byteorder="big")`), and defaults to `"big"`; an alias such as `f = int.from_bytes` honours it. A byteorder that is not a literal (or a module name bound once to one) is refused with a located error rather than guessed
- **`int.to_bytes(length=1, byteorder='big', *, signed=False)`** — converts an integer to a byte sequence. `length` and `byteorder` may each be passed positionally or by keyword, and both default (CPython 3.11+: `(5).to_bytes()` → one big-endian byte). `byteorder` may also be a variable bound to a constant; only a genuinely non-constant one is rejected, with a clean error rather than a silent default to big-endian
- **`bytes.hex([sep[, bytes_per_sep]])`** — constant-folds a literal `bytes` object to its hex string. With the optional one-character `sep` (and optional `bytes_per_sep` group size) it reproduces CPython grouping exactly: `bytes([1, 2, 3]).hex("-")` → `"01-02-03"`, `bytes([0xb9, 0x01, 0x9e, 0xf3]).hex("_", 2)` → `"b901_9ef3"` (positive group size counts from the right, negative from the left)
- **`bytes.fromhex(s)`** — constant-folds a hex string to a `bytes` object (the inverse of `.hex()`); accepts upper/lowercase digits and ASCII whitespace *between* byte pairs, and raises CPython's `ValueError` on odd-length or non-hex input
- **`bytes.startswith`/`endswith`/`find`/`rfind` over literal operands** — folded directly over the byte-array representation when the receiver (and affix/sub argument) are literal `bytes([...])` constructors, so `bytes([1,2,3]).endswith(bytes([2,3]))` is `True` and `bytes([1,2,3]).find(bytes([2,3]))` is `1`. `find`/`rfind` also accept a single integer byte. Non-literal receivers, `b"..."` literals, and the position-argument forms fall through to the existing dispatch unchanged
- **`bytes.index`/`rindex` over literal operands** — the raising counterparts of `find`/`rfind`, folded over the byte-array representation: `bytes([1,2,3]).index(bytes([2,3]))` is `1`, `rindex` returns the last occurrence, a single integer byte is accepted (`bytes([1,2,3]).index(2)`), NUL bytes are treated as ordinary data, and an absent subsequence raises a catchable `ValueError` (rather than `find`'s `-1`)
- **`int.bit_length(n)`** — returns the number of bits required to represent `n` in binary. The operational model bounds the loop length by `512`, which covers narrow 64-bit `IntWide` and 512-bit `--ir` bignum receivers and guarantees termination on symbolic `n` without an explicit `--unwind`.
- **`int.conjugate()`** — returns the integer unchanged (the conjugate of a real integer is itself; part of the numeric-tower API)
- **Numeric-tower properties** — `int.numerator` / `int.denominator` (an `int` is the ratio `n/1`), `int.real` / `int.imag`, and `float.real` / `float.imag`. `float.numerator` / `float.denominator` and these properties on a `bool` deliberately raise a clean `AttributeError` (CPython's `float` is not a `Rational`).
- **`float.is_integer()`** — constant-folds on a literal float receiver (e.g. `(2.0).is_integer()` → `True`), evaluated as `isfinite(d) && d == trunc(d)` to match CPython
- **`float.as_integer_ratio()` / `int.as_integer_ratio()`** — folds a numeric literal to its exact `(numerator, denominator)` pair in lowest terms (`(2.5).as_integer_ratio()` → `(5, 2)`, `(5).as_integer_ratio()` → `(5, 1)`, `(-2.5)` → `(-5, 2)`), including the exact dyadic ratio of a non-representable decimal (`(0.1).as_integer_ratio()`); the folded tuple unpacks (`n, d = (1.5).as_integer_ratio()`)
- **`float.hex()`** — folds a literal float receiver to CPython's exact hexadecimal string (`(3.5).hex()` → `"0x1.c000000000000p+1"`), including negative and subnormal magnitudes and the special `-0.0` / `0.0` spellings. A `Name` receiver is not folded
- **`float.fromhex(s)`** — the exact inverse over a **constant string**, matched against the strict C99 hex-float grammar `[sign]0x<hex>[.<hex>]p[sign]<dec>` that `float.hex()` emits, so the `hex → fromhex` round trip is exact. CPython's lenient spellings (no `0x` prefix, missing `p` exponent, `inf`/`nan`, out-of-range input) are rejected rather than folded
- **`str.encode()` / `bytes.decode()`** — standalone constant-folded conversions over **ASCII** data (`s.encode()` → byte array of ordinals, `b.decode()` → string of byte values); a non-ASCII / multi-byte character falls through to a clean error, matching CPython's `UnicodeDecodeError`. The round-trip form `s.encode().decode()` is also supported. `str(b, encoding)` (or `encoding=`) is read as `b.decode(encoding)` ([#12884](https://github.com/esbmc/esbmc/pull/12884))
- **`bytearray`**: modelled as a list of ints in which every store raises `ValueError` outside `range(0, 256)`, as CPython does. The constructor forms are `bytearray()`, `bytearray(n)` with an `int` `n`, and a list, tuple or bytes literal. Supported: indexing, item assignment, `len()`, truthiness, `in`, `==`, iteration, `append()`, `extend()` and `pop()`, and `bytearray` in an annotation or `isinstance`. Any other use (slicing, other methods, operators, `bytes()` of a bytearray, comparison with `bytes`) is refused with its location, for example `unsupported: slicing a bytearray is not modelled` ([#12658](https://github.com/esbmc/esbmc/pull/12658))

## Error Handling

- **`try`/`except`** blocks with multiple handlers and `except ExceptionType as var` binding
- **`try`/`finally`** blocks: the `finally` body runs on normal completion, after a caught exception, when an exception propagates uncaught (run `finally`, then re-raise), and on the `return` / `break` / `continue` edges that escape the `try`, a handler, or the `finally` itself. A returned expression is spilled to a temporary before the `finally` runs, as CPython evaluates it first. Bare `try`/`finally` (no `except`) is supported. Shapes that cannot be lowered soundly are refused with a clean diagnostic (see [Limitations](/docs/python/limitations#exception-handling))
- **`raise`** statements with exception instantiation and custom messages, including an f-string message that interpolates a symbolic value (`raise ValueError(f"bad {x}")`); bare `raise` re-raises the active exception inside an `except` handler, and so does `raise e` for the `e` of an enclosing `except ... as e` that the handler does not rebind, keeping the caught exception's own type ([#10270](https://github.com/esbmc/esbmc/pull/10270))
- **`assert`** statements for property verification
- **`__ESBMC_assume`** for constraining non-deterministic inputs
- **`ImportError` guards**: Imports inside `try/except ImportError` are handled statically

**Built-in exception hierarchy**:
- `BaseException` → `Exception` → `AssertionError`, `ValueError`, `TypeError`, `ArithmeticError`, `LookupError`, `ImportError`
- `ArithmeticError` → `ZeroDivisionError`, `OverflowError`, `FloatingPointError`
- `LookupError` → `IndexError`, `KeyError`
- `BaseException` → `KeyboardInterrupt` (raisable and catchable; like `BaseException` itself, its `__init__` takes a required argument)
- `OSError` → `FileNotFoundError`, `FileExistsError`, `PermissionError`

Exception instances expose a message attribute and support `__str__()`. A builtin exception raised without arguments has an empty message (`str(OSError())` is `""`), and `str(e)` of one raised with constant non-`str` arguments follows CPython: `str(ValueError(5))` is `"5"` and `str(ValueError("a", "b"))` is `"('a', 'b')"` ([#12925](https://github.com/esbmc/esbmc/pull/12925), [#12955](https://github.com/esbmc/esbmc/pull/12955)).

Built-in operations raise the exception CPython raises, which the program can catch:

- `ZeroDivisionError` for `divmod(a, 0)`, a float `% 0.0`, `0 ** n` with a negative int `n`, a `Decimal` divided by zero, and a `False` divisor
- `ValueError` for a negative `k` in `math.perm(n, k)` ([#13915](https://github.com/esbmc/esbmc/pull/13915)), for a format code its literal value does not support (`"{:q}".format(5)`) ([#13937](https://github.com/esbmc/esbmc/pull/13937)), for a negative shift count, for a zero `range()` step in a `for` loop ([#10471](https://github.com/esbmc/esbmc/pull/10471)), and for `math.log(x, base)` with `x <= 0` or `base <= 0`; `ZeroDivisionError` for a base of 1. Also `ValueError` for `math.fmod(x, y)` and `math.remainder(x, y)` with an infinite `x` or a zero `y`, and for `math.fsum` of values that include both infinities ([#12944](https://github.com/esbmc/esbmc/pull/12944)); and for `float()` of a hex-float or NaN-payload string (`float("0x1p3")`) and `int(s, 0)` of a decimal with a leading zero (`int("010", 0)`) ([#12922](https://github.com/esbmc/esbmc/pull/12922))
- `IndexError` for an out-of-range tuple index, for an out-of-range index into a `bytes` parameter, and for an out-of-range list index, including one computed by `len()` such as `xs[len(xs)]` ([#10726](https://github.com/esbmc/esbmc/pull/10726)), and for `list.pop(i)` with any out-of-range `i` ([#12924](https://github.com/esbmc/esbmc/pull/12924))
- `TypeError` for `-` between two `str` operands, for `+`, `-` and `/` between a `str` and a number, for `@` and the bitwise and shift operators on `str` or `bytes` operands ([#10404](https://github.com/esbmc/esbmc/pull/10404)), for an operator on a class that defines no matching method, for a call with an unexpected keyword argument, and for calling a value that is not callable: a module ([#10435](https://github.com/esbmc/esbmc/pull/10435)), a name whose one module-level binding is a constant, called after that binding ([#10440](https://github.com/esbmc/esbmc/pull/10440)), or a function-or-`None` variable that holds `None` ([#10593](https://github.com/esbmc/esbmc/pull/10593)). Also `TypeError` for `None + str`, for a `float` list index or slice bound ([#12403](https://github.com/esbmc/esbmc/pull/12403)), and for `len()` of a generator, of `reversed(...)`, or of a call to a function that returns one of these ([#12930](https://github.com/esbmc/esbmc/pull/12930), [#12740](https://github.com/esbmc/esbmc/pull/12740), [#12963](https://github.com/esbmc/esbmc/pull/12963))
- `AttributeError` for reading an attribute that was set on a different instance of the class, and for calling a method on an attribute that holds `None` (`h.c.val()`) ([#12753](https://github.com/esbmc/esbmc/pull/12753))
- `OverflowError` when `int.to_bytes()` is given a value that does not fit in `length`, or a negative one without `signed=True` ([#13916](https://github.com/esbmc/esbmc/pull/13916)), when `math.expm1()` or `math.ldexp()` overflows, and when a float `**` of finite operands overflows (`10.0 ** 400`) ([#12292](https://github.com/esbmc/esbmc/pull/12292))
- `NameError` for reading a name or class after `del` (see [Basic Constructs](#basic-constructs))

## Concurrency (`threading` module)

ESBMC-Python lowers `threading` primitives onto ESBMC's existing pthread operational model in `src/c2goto/library/pthread_lib.c`, so symex's interleaving exploration, deadlock detection, and data-race detection apply.

### `threading.Lock`

`Lock.acquire()` and `Lock.release()` mirror `pthread_mutex_lock_noassert` via `__ESBMC_atomic_begin / __ESBMC_assume / __ESBMC_atomic_end`. Supported usage:

- `lock = threading.Lock()` at module scope or as a class instance attribute
- `lock.acquire()` / `lock.release()`
- Multiple `Lock` instances co-existing on the same object (e.g. paired `mutex` and `lock` fields)
- `from threading import Lock` aliasing

### `threading.Thread`

For each `Thread(target=f, args=(...))` construction site, the frontend synthesises a per-call-site trampoline `__pythread_trampoline_<N>` plus three helpers in `pthread_lib.c` (`__pyt_init_tid`, `__pyt_terminate`, `__pyt_join`) that mirror `pthread_create` / `pthread_join` bookkeeping. The resulting GOTO program is a direct call (not a function pointer), so symex preserves precision.

Supported `Thread` shapes:

- `target=f` — `f` must be a function statically resolvable at the construction site (a `Name` or attribute chain). Lambdas and runtime-callable values are out of scope.
- `args=(...)` — must be a tuple literal whose elements are expressions evaluable at the construction site. Passing simple values (ints, floats, bools, strings) works end-to-end.
- `t.start()` and `t.join()` — lower to `pthread_create` and `pthread_join` semantics; `join` establishes happens-before.
- Multiple construction sites per program, with independent trampolines.

### `Thread` subclassing

A subclass of `threading.Thread` that overrides `run` is lowered the same way, with the `run` body taking the place of `target`:

```python
import threading

shared: int = 0

class Worker(threading.Thread):
    def __init__(self) -> None:
        super().__init__()

    def run(self) -> None:
        global shared
        shared = 42

w: Worker = Worker()
w.start()
w.join()
assert shared == 42
```

The class must be defined at module scope, but the instance may be constructed inside a function: a function-local instance is hoisted onto a synthesised module global so the spawned thread can reach it, including constructor arguments stored on `self`. Race detection applies to subclass threads exactly as it does to `target=` ones.

The shapes the lowering cannot express are refused at parse time with a named error rather than being mis-modelled: multiple inheritance, a class defined below module scope, a missing `run`, an overridden `start`, a `super().__init__()` that is not a bare statement-level call, a class defined after the function that constructs it, an instance reassigned in the same scope, an instance bound by anything other than a simple assignment (for example inside a module-level `if`), construction inside a loop, and assignment to a `global`/`nonlocal` name from inside a function.

### Data-race detection

Python module-level globals (declared with `x: T = …` or `x = …` at module scope) are flagged in the symbol table so they are visible to ESBMC's race-assertion pass. Two threads writing to the same global without synchronisation are detected under `--data-races-check`:

```python
import threading

shared: int = 0

def writer_a() -> None:
    global shared
    shared = 1

def writer_b() -> None:
    global shared
    shared = 2

t1 = threading.Thread(target=writer_a)
t2 = threading.Thread(target=writer_b)
t1.start(); t2.start(); t1.join(); t2.join()
```

`esbmc race.py --incremental-bmc --data-races-check` reports `W/W data race on py:race.py@shared` and `VERIFICATION FAILED`.

## Function Contracts

`__ESBMC_requires` / `__ESBMC_ensures` clauses at the top of a function body
are lowered for `--enforce-contract` and `--replace-call-with-contract`, with
`__ESBMC_return_value` typed from the return annotation; the clauses are inert
under a plain BMC run. A clause may take `len` of a list and index a list with a
constant (`l[0]`, `l[-1]`). Any other call, `len` of a `str`, an index that is
not a constant, an untypeable reference, or `__ESBMC_return_value` in `requires`
or on a `-> None` function is rejected with a diagnostic naming the clause and
line. `__ESBMC_old(...)` is available over scalars and module globals, and
`__ESBMC_assigns(...)` declares the modification frame over module globals and
attributes. See
[Function Contracts](/docs/function-contracts#contracts-in-python).

## Cover Properties and Reachability

`__ESBMC_cover(cond)` checks whether a condition is satisfiable at a given program point (inverted assertion semantics: a counterexample means the condition *is* reachable).

Use with `--multi-property` to report all reachable/unreachable points without stopping at the first result.

```python
x: int = __VERIFIER_nondet_int()
if x > 0:
    __ESBMC_cover(x > 100)  # Is this branch reachable?
```

## Dynamic Typing

A variable whose type diverges across an `if`/`else` — or an `if`/`elif`/`else`
chain in which every branch assigns it — `x = 1` in one branch and
`x = "hello"` in the other — is given a *tagged* representation carrying a
runtime type tag alongside the value, instead of being forced to one branch's
type. This covers a variable created inside the branches and one that already
had a native type before them:

```python
def main() -> None:
    flag: bool = __VERIFIER_nondet_bool()
    x = 1
    if flag:
        x = "hello"
    else:
        x = 2
    assert isinstance(x, str) or isinstance(x, int)
    assert not isinstance(x, float)
```

Supported on a tagged variable:

- **`isinstance(x, T)`** for `bool`, `int`, `float` and `str`, compared against
  the runtime tag. An aggregate or user class is answered `False` rather than
  refused, since a tag cannot hold one.
- **`x is None`**, folded against a literal `None` — a tagged variable never
  holds one.
- **`==` between two tagged variables**, dispatched on the tag, with the numeric
  arm fixed-width and the `str` arm under a compile-time bound. `bool`,
  `int` and `float` compare by value, so `True == 1` and `2.0 == 2` hold as they
  do in CPython ([#10449](https://github.com/esbmc/esbmc/pull/10449)).
- **`<`, `<=`, `>`, `>=`** against a literal and between two tagged variables,
  dispatched through a shared three-way result and composed against zero with
  the operator asked for. Comparing a tagged variable with a string literal
  reuses the literal's own length as the loop bound, so it stays a compile-time
  constant. A `str` against a number raises `TypeError`; an `int` against a
  `float` is compared exactly.
- **`+`, `-`, `*`, `/` against a literal**, numeric (for a tag holding a `float`,
  only `+`, `-` and `/`, [#12623](https://github.com/esbmc/esbmc/pull/12623)), plus string concatenation
  for `+`; **`+`, `-` and `/` between two tagged operands**, raising `TypeError`
  when either turns out non-numeric. The result of `+` is itself tagged, since
  whether it added or concatenated is not known until run time — and an
  untagged target assigned such an addition becomes tagged with it.
- **Rebinding to a container** — a list, tuple or class instance assigned to a
  tagged variable gets its own slot, as Python rebinds the name outright.
- **Function return values**: a function whose `return` statements diverge in
  type across an `if`/`else` reconciles both branches into one tagged return
  type, instead of the type of whichever `return` was reached first.

See [Limitations](/docs/python/limitations#dynamic-typing) for what a tag cannot hold.

## Strict Type Checking

The `--strict-types` flag enables type compatibility validation for function arguments at verification time. When a type mismatch is detected, a `TypeError` is generated with a descriptive message. Instance methods, class methods, and static methods are all handled with appropriate implicit-parameter awareness.

## Code Quality Analysis

- **Missing return statement detection**: Statically detects non-void functions lacking return statements on all paths; reports as verification failures; excludes `__init__` automatically

## Module System

- **`__name__`**: Set to `"__main__"` when run directly; set to the module name when imported. Enables `if __name__ == "__main__":` idioms.
- **Imports**: Standard `import` and `from ... import ...` styles validated at verification time. Module-level and function-local imports are also processed when verifying a single function with `--function`, so calls through imported modules (including operational models such as `math` and `random`) resolve there too
- **Multiple files on the command line**: `esbmc a.py b.py` converts each file as its own translation unit of the same program — its own imports, its own global pre-registration, its own `__name__`/`__file__` — and appends each into `python_user_main`, mirroring how the C frontend merges several `.c` files. (Earlier releases kept only the last file, so a violated assertion in `a.py` silently dropped out of verification.)
- **Source encoding**: a source file is decoded by its byte-order mark or its PEP 263 `coding` declaration, as CPython decodes it, so a `# -*- coding: latin-1 -*-` file verifies ([#11794](https://github.com/esbmc/esbmc/pull/11794))
- **Relative imports**: `from .module import X` resolves as before. The no-module forms `from . import X` and `from .. import X` are treated as *unresolved* — the importing module still converts and verifies — instead of aborting
- **Base classes bound by `from ... import`**: a class spelled `class T(Base)` after `from module import Base` resolves its inherited methods and `__init__` against the imported module, as the dotted `module.Base` spelling already did. The last binding of the name wins, and a local binding that shadows the import is respected
- **Local bindings shadow imported modules**: When a name is both an imported module and a local binding (e.g. a parameter `node` while `from node import Node` is in scope), attribute access such as `node.value` resolves to the local binding, following Python's LEGB rule, rather than to a module member.
- **Selective imports preserve module-level constants**: `from M import f, C` retains plain `Assign` bindings such as `INT_BOUND = 1024` in addition to `AnnAssign` ones. Tuple-unpacking targets are treated atomically.
- **Parser package layout**: The Python parser ships as a package under `src/python-frontend/parser/` (entrypoint `parser/__main__.py`, public facade `parser/__init__.py`, import resolution in `parser/import_resolver.py`). The resolver emits deterministic, review-friendly diagnostics for missing modules, cyclic imports, and relative-import rewrites.

## Built-in Functions

| Function | Notes |
|---|---|
| `abs`, `divmod` | Standard arithmetic. `abs()` of the smallest 64-bit `int` (`-2**63`), whose result does not fit the 64-bit `int` model, fails a check `Unsupported: abs() of the smallest int, whose result is too large to represent` rather than wrapping (see [Usage](/docs/python/usage#writing-verification-harnesses) for the range of `nondet_int()`) |
| `round(x[, n])` | A literal is rounded as CPython rounds it (ties to even on the exact binary value), raising `OverflowError` where CPython does. `round(i, n)` of an `int` with a constant `n >= 0` returns `i`. Any other `round(x, n)` of a non-literal fails a check marked `Unsupported`, or stops conversion where no check can be placed |
| `int`, `float`, `bool`, `chr`, `ord`, `str`, `repr`, `hex`, `oct`, `bin`, `ascii` | Type conversions and representations. `bin`, `hex`, and `oct` accept non-literal integer arguments: a compile-time-foldable expression (e.g. `bin(round(3.0))`) folds to the exact literal, while a genuinely symbolic operand (a function parameter or variable) lowers to a runtime operational model (`__python_int_to_{bin,hex,oct}`) producing the correctly prefixed string (`0b`/`0x`/`0o`, a leading `-` for negatives, lowercase hex digits); a non-integer argument still raises `TypeError`. `bin` is `LLONG_MIN`-safe; `ascii` emits `\xNN`/`\uNNNN`/`\UNNNNNNNN` escapes for non-ASCII codepoints. |
| `pow(b, e)` | Shares the `**` operator lowering (integer, float, bool operands) |
| `pow(b, e, m)` | 3-argument modular exponentiation: exact `BigInt` for constant integer operands; symbolic operands raise an unsupported diagnostic rather than emit unsound floating-point modulo |
| `format(value[, spec])` | Builtin formatting (distinct from the `str.format()` method). Constant-folds a literal integer with a bare presentation-type spec (`'d'`/`'x'`/`'X'`/`'o'`/`'b'` or empty) — `format(255, "x")` → `"ff"` (no `0x`/`0o`/`0b` prefix, leading `-` for negatives, `LLONG_MIN`-safe) — and a constant string with the default spec to itself. A **typeless float spec** (no presentation type) is folded too: width, alignment, sign and zero-padding (`format(1.5, "10")`, `format(-1.5, "08")`, `format(1.5, "=+10")`) render the digits through the shared shortest-repr renderer and then pad, and `,`/`_` grouping groups the integer part by 3 as CPython does (`format(1234.5, ",")` → `"1,234.5"`). Combinations that are *not* modelled — typeless precision (`format(1.5, ".2")`), grouping with an explicit float type (`",.1f"`), grouping plus zero/`=` padding (`"08,"`) — and variable arguments raise a clean error rather than a wrong fold |
| `callable(obj)`, `issubclass(cls, base)` | Resolved at compile time from the symbol table and AST class hierarchy. A builtin function such as `len` or `print` is callable unless the program may rebind its name ([#10507](https://github.com/esbmc/esbmc/pull/10507)) |
| `len` | Works on lists, sets, strings, tuples. On a class instance it dispatches to `__len__`, walking the ancestry so an inherited one is found; a class that defines none raises `TypeError` as CPython does, rather than measuring the struct with `strlen` and answering 0. This also holds for an instance returned by a call or an operator (`len(make())`, `len(C(2) * 3)`), which raises `TypeError` when the value is `None`; there, a class that another class derives from is refused ([#10530](https://github.com/esbmc/esbmc/pull/10530), [#10534](https://github.com/esbmc/esbmc/pull/10534)) |
| `range` | Used in `for` loops |
| `min(a, b)`, `max(a, b)` | Two-argument form only; promotes `int` to `float` |
| `min([...])`, `max([...])` | Single-list form; supports `int`, `float`, and `str` element types. `key=` is folded over **constant** lists for the `lambda x: x[K]`, `key=abs`, and `key=len` forms, and otherwise lowered to an explicit linear scan, so a lambda or a named function applies to a list literal of symbolic scalars too (`max([a, a + 1], key=neg)`). Ties keep the first occurrence, as CPython does; an empty iterable raises `IndexError` where CPython raises `ValueError`. A shape the scan cannot lower is refused rather than answered with the key dropped |
| `sum([...])` | Sum of list elements; supports `int` and `float`. Floats are summed with Neumaier compensation, as CPython 3.12 does, so `sum([0.1] * 10) == 1.0` holds ([#11559](https://github.com/esbmc/esbmc/pull/11559)) |
| `sum(range(EXPR))` | Single-arg `sum` of a single-arg `range` is rewritten to the Gauss closed form `EXPR * (EXPR - 1) // 2 if EXPR > 0 else 0`, yielding an exact value (and `0` for `EXPR <= 0`) instead of a nondet result |
| `sorted(iterable)` | Returns a new sorted list; supports `int`, `float`, and `str` elements and homogeneous lists of tuples, whose element types are carried through (as `reversed()` and `list()` also do). `key=` is applied wherever the iterable's shape is known at conversion time: a list literal of symbolic scalars, a constant list literal, and a constant dict literal ordered by value through `d.__getitem__`; the key itself may be a lambda or an undecorated, never-rebound module-level `def`. A list of *tuples* has only the constant-fold path — the scan declines it, so its elements must be constants. This holds when the call is a `for` loop's iterable (`for edge in sorted(w, key=w.__getitem__):`) as well. A dict with a symbolic value, a bound method other than `__getitem__` such as `d.get`, and any other unfoldable shape are refused with `sorted() with key= is only supported over a constant iterable` rather than silently sorted in natural order |
| `any(iterable)` | A list, tuple or set (literal or variable), a `range()` or a generator expression; other iterables are refused (see [Limitations](/docs/python/limitations#built-in-functions)) |
| `all(iterable)` | Same arguments as `any()` |
| `enumerate(iterable, start=0)` | Tuple unpacking and single-variable forms; optional `start` |
| `zip(a, b, ...)` | Lowered to an index-based `while` loop in `for` form, mirroring `enumerate` |
| `reversed(iter)` | Lowered to an index-based `while` loop in `for` form; `reversed(range(...))` is rewritten to an equivalent forward `range(...)`. `reversed(s)` of a `str` gives its characters, last first, as one-character strings ([#13003](https://github.com/esbmc/esbmc/pull/13003)) |
| `filter(pred, iter)` | Lowered to an index-based `while` loop guarded by `pred` in `for` form |
| `map(f, iter)` | Lowered when the map is consumed whole and once — by `list()`, by unpacking (`a, b = map(int, xs)`) or by a `for` loop — including a map bound to a name whose only use is the next statement. A map read twice is refused, because a second pass over CPython's exhausted iterator yields nothing |
| `hash(x)` | An `int` hashes as CPython does (`n mod 2**61 - 1`, with `-1` mapped to `-2`), a `str` through a deterministic model, and an instance whose class defines `__hash__` through that method (`-1` mapped to `-2`) ([#10930](https://github.com/esbmc/esbmc/pull/10930)); equal arguments of these kinds hash equally. An instance of a class that defines `__eq__` but not `__hash__` fails an `Unsupported:` check; any other instance gets an unconstrained value on each call |
| `list()` | Zero-arg constructor lowers to an empty list literal. `list(iterable)` over a list, `range`, or tuple (`list((2, 3))`, `list(t)`) builds a real list; `list("abc")` over a constant string yields a list of single-character strings. `list(bytes)` is rejected with a clean diagnostic (CPython would produce a list of ints). |
| `isinstance(obj, type)` | Runtime type checking, including over a [dynamically-typed](#dynamic-typing) variable. `isinstance(x, object)` is `True` unless the program defines its own class named `object` |
| `float("nan")`, `float("inf")` | Special values (case-insensitive, whitespace-tolerant) |
| `int(s)` | An invalid literal raises a catchable `ValueError`, as `float()` does |
| `input()` | A nondeterministic string of at most `--nondet-str-length` characters (default 16) with no NUL byte |
| `print(...)` | Arguments evaluated for side effects; no output produced |

`sum`, `min`, `max`, `sorted`, `any` and `all` over a `range()` with run-time
bounds read its elements ([#11532](https://github.com/esbmc/esbmc/pull/11532)).

`sum`, `min`, `max` and `sorted` over a **generator expression** keep the
generator's `if` clauses, so `sum(x for x in xs if x > 2)` filters rather than
summing every element.

## Complex Math Module (`cmath`)

All functions accept `complex`, `float`, `int`, or `bool` arguments. Real inputs are promoted to complex automatically.

**Constants**: `pi`, `e`, `tau`, `inf`, `nan`, `infj`, `nanj`

**Conversion**: `phase(z)`, `polar(z)` → `(r, φ)`, `rect(r, φ)` → `complex`

**Power/log**: `exp(z)`, `log(z[, base])`, `log10(z)`, `sqrt(z)`

**Trigonometric**: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`

**Hyperbolic**: `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`

**Utilities**: `isnan(z)`, `isinf(z)`, `isfinite(z)`, `isclose(a, b[, rel_tol, abs_tol])`

## Math Module (`math`)

**Constants**: `pi`, `e`, `inf`, `tau`, `nan`

**Rounding**: `floor(x)`, `ceil(x)`, `trunc(x)`, `fabs(x)`, `modf(x)`

**Power/log**: `exp(x)`, `expm1(x)`, `exp2(x)`, `log(x[, base])` (the two-argument form is `log(x) / log(base)`, as in CPython), `log1p(x)`, `log2(x)`, `log10(x)`, `pow(x, y)`

**Trigonometric**: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`

**Hyperbolic**: `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`

**Integer helpers**: `factorial(n)`, `gcd(*ints)`, `lcm(*ints)` (variadic — any number of integer arguments, including the 0- and 1-argument forms, folded via the binary model and working on symbolic operands), `isqrt(n)`, `perm(n[, k])`, `comb(n, k)`, `prod(lst[, start])` (expects `list[int]`)

**Geometry**: `hypot(*coordinates)` (any number of arguments), `dist(p, q)` (expects `list[float]`)

**Utilities**: `fmod(x, y)`, `remainder(x, y)` (the exact IEEE 754 remainder, [#12117](https://github.com/esbmc/esbmc/pull/12117)), `copysign(x, y)`, `degrees(x)`, `radians(x)`, `isclose(a, b)`, `isfinite(x)`, `isnan(x)`, `isinf(x)`

**Advanced**: `cbrt(x)`, `erf(x)`, `erfc(x)`, `gamma(x)`, `lgamma(x)`, `frexp(x)` → `(mantissa, exponent)`, `ldexp(x, i)`, `nextafter(x, y)`, `ulp(x)`, `sumprod(a, b)` (expects `list[float]`), `fsum(values)` (expects `list[float]`)

**Transcendental functions of run-time arguments**: `exp`, `expm1`, `exp2`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `cbrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh` and `atanh` in `math` and in NumPy (`np.arcsin` and so on), and `math.erf` and `math.erfc`, on scalars and element by element on arrays or views of constant shape — return any double within `--python-math-ulps` ulps (default 8) of the C library's value, clamped to the function's range (`sin` in [-1, 1], `cosh >= 1`). NaN propagates, an argument outside the domain gives NaN, infinities and signed zeros give exact results, and `sqrt` stays the correctly rounded root. `math.*` raises `ValueError("math domain error")` and `OverflowError("math range error")` where CPython does. An argument that is constant after propagation gets an exact result for `math.*`, except `cbrt`, `erf` and `erfc`, and the ulp band for NumPy. `--python-math-ulps 0` assumes a correctly rounded C library, which is unsound where NumPy uses SVML. `from math import exp` dispatches like `math.exp`; `cmath` keeps the C models
([#9198](https://github.com/esbmc/esbmc/pull/9198), [#10117](https://github.com/esbmc/esbmc/pull/10117)). `hypot` and `atan2` (`np.arctan2`) of run-time arguments are bounded by relations between the arguments rather than by the ulp band. `math.pow` and `np.power` keep the C99 special values and CPython's `ValueError`/`OverflowError` and bound the rest of the result by monotonicity, and `math.gamma` and `math.lgamma` follow CPython's own implementation within 64 ulps, exact at the integers 1 to 23 for `gamma` and at 1 and 2 for `lgamma`, with `math domain error` at the poles ([#10403](https://github.com/esbmc/esbmc/pull/10403))

## Regular Expression Module (`re`)

**Functions**: `re.match(pattern, string)`, `re.search(pattern, string)`, `re.fullmatch(pattern, string)`

**Substitution**: `re.sub(pattern, repl, string, count=0, flags=0)` when `pattern` has no regex metacharacter, `repl` has no backslash, `flags` is 0 and `count` is not negative; it then replaces the same occurrences as `str.replace`. Any other call fails a check `re.sub with a regex pattern, an escape in repl, flags or a negative count is not modelled` ([#10854](https://github.com/esbmc/esbmc/pull/10854))

**Compiled patterns**: `re.compile(pattern[, flags])` returns a `Pattern` whose `match()`, `search()` and `fullmatch()` behave as the module functions with the stored pattern and flags

**Supported pattern features**:
- Universal match: `.*`
- Empty patterns and literal strings (no metacharacters)
- Character class ranges with quantifiers: `[a-z]+`, `[A-Z]+`, `[0-9]*`
- Digit sequences: `\d+`, `\d*`
- Alternation: `(x|y)z*`
- Prefix-with-wildcard: patterns ending with `.*`

**Flags**: the flag constants (`re.IGNORECASE`, `re.I`, …) exist and may be passed positionally or as `flags=`. `IGNORECASE` lower-cases pattern and string (a pattern with a backslash escape gives a nondeterministic result), `ASCII` and `UNICODE` change nothing, and `MULTILINE`, `DOTALL` and `VERBOSE` give a nondeterministic result.

**Match results**: Usable for Boolean/`None` testing (`if re.match(...)`, `re.search(...) is not None`). Group-capture methods (`.group()`, `.groups()`, `.span()`) are not supported.

**Type validation**: Both arguments must be string or bytes-like; invalid types raise `TypeError`.

**Verification approach**: Uses operational models combining direct pattern recognition, literal string matching, and nondeterministic behavior for complex patterns.

## Random Module (`random`)

All functions are modelled using nondeterministic values with appropriate constraints via `__ESBMC_assume`, allowing ESBMC to explore all possible values within the specified ranges.

- `random.random()` → nondeterministic `float` in `[0.0, 1.0)`
- `random.uniform(a, b)` → nondeterministic `float` N where `min(a,b) ≤ N ≤ max(a,b)`
- `random.randint(a, b)` → nondeterministic `int` N where `a ≤ N ≤ b`; raises `ValueError` if `b < a` ([#13821](https://github.com/esbmc/esbmc/pull/13821))
- `random.getrandbits(k)` → nondeterministic non-negative `int` in `[0, 2**k − 1]`; raises `ValueError` if `k < 0`; returns `0` when `k == 0`
- `random.randrange(start[, stop[, step]])` → randomly selected integer from the specified range; single-argument form (`randrange(stop)`) is also supported
- `random.choice(seq)` → nondeterministic element `seq[i]` for a constrained index; raises `IndexError` on an empty sequence
- `random.sample(population, k)` → under-approximation that returns the first `k` elements of `population`; raises `ValueError` if `k < 0` or `k > len(population)`
- `random.shuffle(lst)` → under-approximation; leaves the list untouched
- `random.seed(a=0)` → no-op; nondet outputs already cover any seed-dependent outcome

See also: [Random Operational Model](/docs/python/random-operational-model)

## Collections Module (`collections`)

- **`defaultdict(default_factory)`**: Dict subclass that returns a default value for missing keys; modelled as a plain `dict` with a nondeterministic default. When the dict has no value annotation, the value type is inferred from the factory or from a subscript assignment in the enclosing function: built-in type factories (`defaultdict(int)`, `float`, `bool`, `str`), nullary `lambda` factories whose body is a constant or a built-in constructor call (`defaultdict(lambda: float('inf'))`), and constant literal assignments (`d[k] = 5`, `0.0`, `True`, `"x"`) all map to the matching value type, so `min`/`max`/comparisons over `d[k]` no longer fall back to `char *`
- **`Counter`**: Mapping of elements to integer counts, constructed empty (`Counter()` or `Counter([])`; a non-empty argument fails a check, see [Limitations](/docs/python/limitations#collections-module)); supports `__getitem__` and `__setitem__` with `int`, `str` or `(int, int)` keys (a missing key reads 0), `values()`, `items()`, `keys()` ([#11533](https://github.com/esbmc/esbmc/pull/11533)), `clear()`, `update()` with no argument, and boolean truthiness ([#10551](https://github.com/esbmc/esbmc/pull/10551), [#10697](https://github.com/esbmc/esbmc/pull/10697))
- **`deque`**: List-backed double-ended queue; supports construction, indexing, `__setitem__`, `append()`, and the FIFO-front methods `popleft()` (front pop) and `appendleft()` (front insert), enabling FIFO/BFS patterns. Aliased imports such as `from collections import deque as Queue` resolve correctly
- **`OrderedDict`**: Supports construction and basic indexing / `append` / `__setitem__`
- **`namedtuple`**: a module-level `namedtuple` class is lowered to plain tuples: each constructor call becomes the tuple of its arguments in field order (keywords and constant `defaults=` included), and a field read on a name bound only by that constructor becomes a subscript. Other uses of the class, and field reads on values whose class is unknown, are refused

`defaultdict`, `deque` and `OrderedDict` are classes in CPython but functions returning a dict or list in the operational model, so a variable *annotated* with one (`d: deque = deque()`, in either the dotted or the `from collections import …` spelling) resolves to the model function's return type rather than raising `NameError`.

## Queue Module (`queue`)

A single-threaded verification model: `queue.Queue` is backed by a plain list (FIFO) and `queue.LifoQueue` by a list-backed stack (LIFO). Both the qualified form (`queue.Queue()`) and `from queue import LifoQueue` work.

- **`Queue`** (FIFO): `put(item)` → append, `get()` → pop front, in insertion order
- **`LifoQueue`** (LIFO / stack): `put(item)` → append, `get()` → pop back
- **Shared methods**: `qsize()`, `empty()`, `full()`, `put_nowait()`, `get_nowait()`; `task_done()` and `join()` are accepted no-ops
- **`maxsize`**: tracked by `full()` (`Queue(2)`); `put()` does not block on it

The blocking semantics of `put()`/`get()` (the `block`/`timeout` arguments) are not modelled — there is nothing to block on under sequential symbolic execution. An unguarded `get()` on an empty queue pops from an empty list, reported as an `IndexError`; guard with `empty()`/`qsize()` first.

A queue held in an instance field (`self.q = queue.Queue()`, then `self.q.get()`) dispatches correctly, as does any other imported class held in a field.

## Unittest Module (`unittest`)

A `unittest.TestCase` subclass is verified rather than merely parsed: each
assertion method lowers to an ESBMC claim, so a test that can fail is a violated
property with a counterexample rather than a red test run on one input.

**Assertions**: `assertEqual`, `assertNotEqual`, `assertTrue`, `assertFalse`,
`assertIs`, `assertIsNot`, `assertIsNone`, `assertIsNotNone`, `assertIn`,
`assertNotIn`, `assertLess`, `assertLessEqual`, `assertGreater`,
`assertGreaterEqual`, and `fail()`. A `msg=` argument is accepted and ignored —
the claim carries the location.

**`unittest.main()`** runs the tests it discovers, following CPython's discovery
order: test methods in alphabetical order, a fresh instance per test, `setUp`
before and `tearDown` after each one, and a test method inherited from a base
class re-run under the subclass's own `setUp`. A method is discovered when its
name starts with `test`, it takes only `self`, and it carries no decorator —
`@unittest.skip` and `@unittest.expectedFailure` therefore exclude it, since
under the real runner neither counts a failure from that method.

```python
import unittest


class T(unittest.TestCase):

    def setUp(self) -> None:
        self.base = 2

    def test_add(self) -> None:
        self.assertEqual(self.base + 1, 3)


unittest.main()
```

The base class may be spelled either way: `class T(unittest.TestCase)`, or
`from unittest import TestCase` followed by `class T(TestCase)`.

## Typing Module (`typing`)

`get_origin(cls)` and `get_args(cls)` on a builtin or user class return `None`
and `()`; any other argument raises `NotImplementedError`
([#12634](https://github.com/esbmc/esbmc/pull/12634)). They must be imported by
name (`from typing import get_origin, get_args`): the qualified spelling
`typing.get_origin(...)` is reported as an unsupported function.

## Datetime Module (`datetime`)

- **`datetime.datetime(year, month, day[, hour[, minute[, second[, microsecond]]]])`**: Constructs a naive datetime object with fields `year`, `month`, `day`, `hour`, `minute`, `second` and `microsecond`; the time fields default to 0. A field out of its range raises `ValueError`
- **`replace(...)`**: returns a copy with the given fields replaced, positionally or by keyword. Only naive datetimes are modelled, so `tzinfo` may only be `None` ([#10842](https://github.com/esbmc/esbmc/pull/10842))

## Decimal Module (`decimal`)

- **`Decimal`** class with full arithmetic:
  - **Comparison**: `==`, `!=`, `<`, `<=`, `>`, `>=`
  - **Arithmetic**: `+`, `-`, `*`, `/`, `//`, `%`
  - **Unary**: `-d` (negation), `+d` (unary plus), `abs(d)`
  - **Query methods**: `is_nan()`, `is_snan()`, `is_qnan()`, `is_infinite()`, `is_finite()`, `is_zero()`, `is_signed()`, `is_normal()`, `is_subnormal()`
  - **Copy methods**: `copy_abs()`, `copy_negate()`, `copy_sign(other)`
  - **Comparison / selection methods**: `compare(other)` (returns a `Decimal` `-1`/`0`/`1`), `max(other)`, `min(other)`, `adjusted()` (adjusted exponent)
  - Special values: infinity and NaN (via `is_special` flag; propagated through all operations)

## Heapq Module (`heapq`)

All functions operate on plain Python lists used as min-heaps.

The model is ported from CPython's `Lib/heapq.py`, so for `int` and tuple elements the list layout, `heap[0]`, the pop order and ties match CPython for any input list, including one that is not yet a heap. Other element types and mixed heaps are limited (see [Limitations — Heapq](/docs/python/limitations#heapq-module)).

- `heapify(heap)`: Transforms the list into a heap in place
- `heappush(heap, item)`: Appends item and sifts it into place
- `heappop(heap)`: Removes and returns the minimum element; on a heap of tuples the result unpacks (`d, n = heappop(h)`)
- `heapreplace(heap, item)`: Pops the minimum, then pushes item
- `heappushpop(heap, item)`: Pushes then pops the minimum

## Time Module (`time`)

Functions use a monotonic counter model.

- `time.time()`: Returns a monotonically increasing `float` (increments by 1.0 each call)
- `time.sleep(seconds)`: Validates `seconds >= 0`; no actual delay

## OS Module (`os`)

All `os` functions use nondeterministic modelling to verify both success and failure paths.

**Path**: `os.path.exists(path)` (nondeterministic, so both outcomes are checked) and `os.path.basename(path)` ([#13922](https://github.com/esbmc/esbmc/pull/13922)), `os.path.join(a, *parts)` (exact) ([#13911](https://github.com/esbmc/esbmc/pull/13911)), `os.path.realpath`, `os.path.relpath` and `os.path.commonpath` (raise CPython's `ValueError`s, otherwise return an unknown string), `os.path.islink` (nondeterministic)

**`os.walk(top)`**: yields either nothing or `top` as an empty directory; iterating the result needs `--unwind`, as for any list of nondeterministic length

**Directory operations**:
- `os.makedirs(path, exist_ok=False)`: Creates directory tree; supports `exist_ok`
- `os.mkdir(path)`: Creates single directory; may raise `FileExistsError`
- `os.rmdir(path)`: Removes empty directory; may raise `OSError`
- `os.listdir(path)`: Lists directory contents

**File operations**:
- `os.remove(path)`, `os.unlink(path)`: Removes file; may raise `FileNotFoundError`
- `os.popen(cmd)`: Opens a pipe (modelled for verification)

## Subprocess Module (`subprocess`)

`subprocess.run(...)` returns a `CompletedProcess` whose exit status and piped
output are nondeterministic. Output that is not piped (no `capture_output`, no
`PIPE`) is `None`, as in CPython, and `check=True` or `check_returncode()` raises
`CalledProcessError` on a nonzero status.

## IO Module (`io`)

`io.StringIO` supports `write()`, `read()` and `getvalue()`; `write()` overwrites
from the stream position, as in CPython. `print(..., file=s)` to anything other
than `sys.stdout`/`sys.stderr` is refused, since dropping the output would prove
programs that read it back.

**Text files from `open()`**: `open(path)` or `open(path, mode)` with a literal text mode and a `str` path returns a file model. Opening may raise `OSError`, as it does for a missing file, so a program verifies only if it handles that. `read()` and `readline()` return a nondeterministic `str` bounded by `--nondet-str-length`, and `write()` returns the length of its argument; the file's contents are not tracked. A read or write that the mode does not allow raises `OSError`, an operation on a closed file raises `ValueError`, and a `None` path raises `TypeError`. The file supports `.name`, `.closed`, `close()`, a `with` statement and a `for` loop over its lines. Any other use of the file object, such as `len(f)` or passing it to a function, is refused, and so is a binary mode

## Array Module (`array`)

`array.array(typecode[, initializer])` is modelled as a list for the integer typecodes and for `'d'`. Each store into an integer array is range-checked against the typecode and raises `OverflowError`, and an unknown typecode raises `ValueError`. Indexing, element assignment, slicing without a step (`v[1:]`, `w[:] = v[:]`, [#11535](https://github.com/esbmc/esbmc/pull/11535)), `append()`, `len()`, `tolist()`, iteration, truthiness and repetition bound to a name (`c = a * n`) are supported. A slice with a step (`v[::2]`) stops conversion with an argument type mismatch. The `'f'`, `'u'` and `'w'` typecodes, a typecode that is not a literal, an aliased import such as `from array import array as A`, and `array.array` used as a value next to a `'d'` array (in `isinstance` or `type`) are refused

## Functools and Itertools

- `functools.reduce(f, iterable[, initial])`, with a named function or a
  two-parameter lambda, is lowered to a left fold over `list(iterable)`; an
  empty iterable with no initial value raises `TypeError`. A call in a
  conditionally evaluated expression is not lowered
- `itertools.chain(...)` and `itertools.repeat(x, n)` are lowered to a list
  when `list`, `tuple`, `sorted`, `set`, `sum`, `min` or `max` drains them at
  once, directly or through a name drained by the next statement. Any other use,
  such as a `for` loop or a second drain, is refused

## NumPy Module (`numpy`)

Partial executable support for list-backed arrays, element-wise arithmetic, selected math functions, and small determinants, now covering 1-D, 2-D, and 3-D (n-D) shapes. Some APIs remain stubs for type inference only.

**Array construction**: `np.array(l)`, `np.zeros(shape)`, `np.ones(shape)` for 1-D, 2-D, and 3-D shapes, including explicit constructor `dtype` coercion for literal `bool`, `int`, and `float` inputs (a `dtype=` keyword is carried through to later `transpose`, `flatten`, `sort` and reducer calls, and the `*_like` constructors accept a `dtype=` override); `np.arange([start, ]stop[, step])`, `np.full(shape, value)`, `np.eye(N[, M])`, `np.identity(n)`, and `np.linspace(start, stop, num)`. **Symbolic shapes** are handled: a nondeterministic dimension such as `np.zeros(n)` with a constrained `n` yields an array of the corresponding length (`len(a) == 0` when `n == 0`)

**dtypes**: `dtype=` is normalised the same way for `array`, `zeros`, `ones`, `full`, `eye`, `identity`, `arange` and `linspace`, and accepts builtin, `np.*` and string names (`"int32"`, `np.int_`, `np.str_`). Constructor casts follow NumPy: floats truncate to integers, and an out-of-range integer raises `OverflowError`. Integer and float arrays are stored at the dtype's width (`complex64` as two `float32` components), and views, copies and function calls keep the dtype. String arrays are fixed-width (`<U{n}`) and support element reads and writes (truncated to the width), comparison, `in`, `len`, slices, copies, iteration, and passing to and returning from functions; `astype(str)` and `astype("U<n>")` convert integer, bool and string arrays. A bytes array needs an explicit `S<n>` dtype. Complex arrays support element access, `.real`/`.imag`, `+ - * /`, unary `+`/`-`, `sum`, `prod`, `mean`, copies, slices, iteration, and passing to and returning from functions. `np.arange` takes `start=`/`stop=`/`step=`/`dtype=` and computes its elements in the dtype, and `np.linspace` honours `endpoint=False` and `retstep=True`. The `object` dtype, structured dtypes, `np.dtype(...)` objects and a dtype held in a variable are rejected

**`numpy.random`**: the module functions `random` (and `rand`, `random_sample`, `ranf`, `sample`), `standard_normal` (and `randn`), `normal`, `uniform`, `exponential`, `poisson`, `binomial`, `geometric`, `lognormal`, `beta`, `gamma`, `weibull`, `chisquare`, `randint` (with `dtype=`) and `choice`, and on a generator from `np.random.default_rng()` or `default_rng(seed)` the same distributions plus `integers`. Each sample is a fresh nondeterministic value assumed into the distribution's support, and invalid parameters raise NumPy's `ValueError`/`TypeError`. A literal `size` of up to 1024 samples is supported. `integers` validates `endpoint=`, an integer `dtype=` and its bounds. `choice` takes a literal sequence, an array or a view, with `size=`, `replace=False` and a literal probability vector `p=`; the drawn element is one of the population, and the weights are not modelled. A seed is validated but does not fix the draws: they stay nondeterministic after `np.random.seed()` or `default_rng(seed)`. `RandomState`, `permutation`, `shuffle`, `get_state`/`set_state`, and a method called directly on `default_rng(...)` raise `TypeError`

**Indexing**: n-D tuple indexing `a[i, j, k]` on 2-D and 3-D arrays (`a[0, 0, 0]`, `a[1, 1, 1]`); supplying more indices than the array has dimensions is rejected. **Boolean-mask selection** `a[mask]` returns the elements where a same-length boolean array is `True` (an all-`False` mask yields an empty array); a non-boolean or symbolic mask is rejected

**Slicing**: bounded 1-D slicing `a[i:j]` on a list-backed array returns a new `list[T]` (bounded, open-ended `a[i:]`/`a[:j]`, and full-copy `a[:]` forms), with the slice typed as the element type rather than collapsing to a scalar. **2-D slicing** selects whole rows (`a[i, :]`) and whole columns (`a[:, j]`)

**Views**: a slice or selection assigned to a bare name is a real **view** onto `a`'s own buffer, so writes through either side are observed by the other, and `len(v)`, `v.shape` and `v.ndim` report the view's own extent: 1-D slices with any step (`a[1:3]`, `a[::2]`, `a[::-1]`), row views (`a[0]`, `a[-1]`) and column views (`a[:, j]`), `np.ravel(a)` / `a.ravel()` / `a.flat[i]` (writable, contiguous), and `np.diagonal(a, offset=k)` / `a.diagonal()` (read-only). Each view is a pointer into its source's storage with a per-axis shape and stride, so views of arrays of rank 3 or higher, and views whose bounds, steps or indices are run-time values, alias too. Reads and writes through a view apply Python's negative-index and slice-clamping rules and raise a catchable `IndexError`. `np.trace(a)` and `np.fill_diagonal(a, v)` reuse the same offset arithmetic as a reduction and an in-place write. Rebinding the base array leaves its live views sharing one snapshot of the old storage, as NumPy does; rebinding it inside a branch or loop while views of it are alive raises `TypeError`

**Views across calls and containers**: a view passed to or returned from a user function — single-expression or multi-statement, nested or recursive, called with different layouts — keeps aliasing the caller's array. A 1-D view passed to `sum`, `any`, `all`, `min`, `max`, `tuple`, `reversed`, `print`, `list` or `sorted` is read as `view.tolist()`, and views may be passed to methods, class constructors and lambdas. A literal list, tuple or dict holding views binds each element to its own view, read back by literal index, and `alias = view` keeps the shape, strides and read-only state. Other escapes are refused with a `TypeError` naming them

**Shape/stride descriptors**: a fixed-shape view carries its own shape and strides, so 2-D `np.transpose(a)` / `a.T`, `np.swapaxes` and `np.moveaxis`, a contiguous `np.reshape`, `np.squeeze` / `np.expand_dims` and a read-only `np.broadcast_to` are views over the base buffer rather than copies. A descriptor iterates with `np.nditer`, materialises through `np.copy(v)` / `v.copy()` / `np.array(v)` / `v.tolist()`, and answers the flattened reducers `sum`, `mean`, `min`, `max` plus `v.any()` / `v.all()`. Shapes outside that set, such as advanced indexing, are rejected explicitly rather than silently copied

**Shape manipulation**: `np.reshape(a, shape)` (2-D and 3-D targets; an incompatible element count is rejected), `np.flatten(a)` / `np.ravel(a)` (row-major 1-D view), `np.squeeze(a)` (drop unit-length axes; a non-unit axis is rejected), `np.stack([a, b, ...])` (join arrays along a new leading axis, e.g. 1-D → 2-D), `np.concatenate([a, b, ...])` (join along the existing axis), and `a.astype(dtype)` (dtype conversion; `astype` to a complex dtype is rejected)

**Reductions**: `np.sum(a)`, `np.prod(a)`, `np.min(a)`, `np.max(a)`, `np.mean(a)`, `np.std(a)`, `np.var(a)`, `np.argmin(a)`, `np.argmax(a)` over list-backed arrays. The reductions, `transpose` and `flatten` accept arrays built by any constructor (`zeros`, `ones`, `full`, `eye`, `identity`, `linspace`, `arange`), not only `np.array(<literal>)`. The method spellings (`a.sum()`, `a.min()`, `a.prod()`, `a.transpose()`, `a.flatten()`, …) are rewritten to the module form in any expression context — e.g. `assert a.min() == 0` — not just on the right-hand side of an assignment

**Arrays returned from user functions**: a function may return a concrete `np.array` / `np.zeros` / `np.ones` / `np.full`, a bare array parameter, a subarray or view, or a supported descriptor call over a parameter (`np.transpose(a)`), and the result keeps its metadata — reducers, `argmin`/`argmax` and the method forms below all work on it. Statements before the `return` and calls in its arguments execute exactly once; an incompatible-type branch, and a view that escapes other than in the ways listed under *Views across calls and containers*, are rejected explicitly

**`ndarray` methods on a concrete variable**: `a.tolist()`, `a.any()` / `a.all()`, `a.sum()` / `a.mean()` / `a.min()` / `a.max()`, `a.argmin()` / `a.argmax()` (flattened and `axis=0`/`axis=1`), the in-place `a.sort()` and `a.argsort()`, and `np.sort` / `np.argsort` / `np.searchsorted` / `a.searchsorted()` accept an array *variable* — including one returned by a pure user function — not only an inline literal. `sort`/`argsort` accept `kind='stable'`/`'mergesort'`/`None`, and `searchsorted` a vector or symbolic value and a `sorter=` argument. `.T`, `.transpose()`, `.flatten()`, `.ravel()`, `.reshape()`, `.diagonal()`, the reducers `.sum()`/`.mean()`/`.min()`/`.max()`/`.prod()`/`.std()`/`.var()`/`.argmin()`/`.argmax()`, `.argsort()`, `.searchsorted()` and `.size` may also be chained directly on a constructor call (`np.eye(3).transpose()`, `np.full((2, 4), 7).size`)

**Comparison and logical ufuncs**: `np.greater`, `np.greater_equal`, `np.less`, `np.less_equal`, `np.equal`, `np.not_equal`, `np.logical_and`, `np.logical_or`, `np.logical_not`, and `np.where(cond, a, b)` (element-wise select; also the scalar-condition form `np.where(False, 1, 2)`). One of these may be **chained** as another numpy call's argument, nested directly or through an intermediate variable, instead of the inner result being silently substituted

**Element-wise arithmetic**: `np.add(a, b)`, `np.subtract(a, b)`, `np.multiply(a, b)`, `np.divide(a, b)`, `np.power(a, b)` on literal list-backed inputs, with NumPy-style broadcasting for 1D/2D shapes. The operators `+ - * / // ** & | ^ << >>` work between a numeric array and a number on either side, or between arrays of the same shape (N-D included). The result dtype follows NumPy (float64 for `/` and for any float operand), integer `//` and `%` by zero give 0, a bitwise operator with a float operand raises `TypeError`, and an in-place `int_array += 0.5` raises NumPy's `same_kind` `TypeError`. `np.floor_divide`, `np.remainder`/`np.mod`, `np.fmod`, `np.float_power`, `np.reciprocal` and `np.fabs` take numbers, literal lists, named arrays and views: `floor_divide` and `remainder` follow `//` and `%`, `fmod` keeps the dividend's sign, `float_power` always gives float64, and an integer `reciprocal` of 0 gives an unconstrained value, as NumPy leaves it to the platform. A `str` operand, and a complex one except for `float_power` and `reciprocal`, raises NumPy's `TypeError` ([#10742](https://github.com/esbmc/esbmc/pull/10742))

**Complex elements**: element-wise complex arithmetic (`add`/`subtract`/`multiply`/`divide`) on complex scalars and arrays, plus `np.conjugate(z)` and `.real`/`.imag` on complex results; division by zero is reported. Complex determinants are rejected (see [Limitations](/docs/python/limitations#numpy-module))

**Math**: `np.ceil(x)`, `np.floor(x)`, `np.fabs(x)`, `np.sqrt(x)`, `np.trunc(x)`, `np.round(x)`, `np.rint(x)`, `np.copysign(x, y)`, `np.fmin(x, y)`, `np.fmax(x, y)`, `np.remainder(x, y)`, `np.nextafter(x, y)`, `np.sin(x)`, `np.cos(x)`, `np.tan(x)`, `np.arcsin(x)`, `np.arctan(x)`, `np.arccos(x)`, `np.sinh(x)`, `np.cosh(x)`, `np.tanh(x)`, `np.exp(x)`, `np.log(x)`, `np.log2(x)`, `np.log10(x)`, `np.isclose(a, b)` on scalar or literal list-backed 1D/2D inputs. The transcendental functions also take run-time scalars and arrays or views of constant shape, element by element, with results bounded as described under [Math Module](#math-module-math). The two-output helpers `np.modf(x)` → `(frac, int)` and `np.frexp(x)` → `(mantissa, exponent)` are also supported. `np.expm1`, `np.log1p`, `np.exp2`, `np.cbrt`, `np.arcsinh`, `np.arccosh` and `np.arctanh` are bounded the same way, `np.hypot` and `np.arctan2` broadcast as NumPy does, and `np.isnan`, `np.isinf`, `np.isfinite`, `np.inf` and `np.nan` work on numbers, arrays and views. `np.erf` and `np.erfc` are rejected with NumPy's `AttributeError` message, since NumPy has neither.

**`where=` and `out=`**: the transcendental ufuncs above, and the arithmetic ufuncs `add`, `subtract`, `multiply`, `divide`, `true_divide`, `power`, `square`, `negative`, `positive`, `absolute`, `floor_divide`, `remainder`/`mod`, `fmod`, `float_power`, `reciprocal` and `fabs` ([#10403](https://github.com/esbmc/esbmc/pull/10403), [#10742](https://github.com/esbmc/esbmc/pull/10742)), take `where=` (a bool, a list, an array, a view, a comparison or `~`, `&`, `|`, `^` of these, or a symbolic mask, broadcast with the inputs) and `out=` (an array or a view, by keyword, as a one-element tuple or as the positional argument after the inputs). An element the mask leaves out keeps the value in `out=`, and without `out=` it is nondeterministic, since NumPy leaves it uninitialised. Shape, casting and arity errors follow NumPy's messages, and a ufunc that is not lowered, such as `np.maximum`, is rejected with `TypeError: numpy.maximum() keyword 'where' is not supported` when given `where=` or `out=`

**Modulo**: `np.fmod(x, y)` on scalars, literal lists, named arrays and views, with NumPy-style broadcasting (see *Element-wise arithmetic* above). A Python list held in a variable is rejected with `TypeError: numpy.fmod() of this operand is not supported` rather than mis-folded to a scalar.

**Element-wise float ufuncs**: `np.add`/`np.subtract`/`np.multiply`/`np.divide` on float arrays dispatch to a typed `*_double` operational model instead of reinterpreting IEEE-754 payloads as `int64`. The `--python-no-fold` flag suppresses the frontend's constant-folding paths and forces SMT encoding (useful for differential testing of the folder against the encoder).

**Linear algebra**:

- `np.dot(a, b)`, `np.matmul(a, b)`: 1D/2D inputs with both integer and float backends (via `linalg.c`), including symbolic elements. The integer path carries the operand dtype width and asserts each result element fits the dtype range, so narrow dtypes (`int16`/`int32`) flag accumulation overflow (trivially satisfied for the default 64-bit `int`; combine with `--overflow-check` for int64-level overflow)
- `np.transpose(a)`: 2D arrays, including runtime array variables (1D is the identity); higher-rank transpose is rejected
- `np.linalg.det(a)`, `np.linalg.inv(a)`, `np.linalg.solve(a, b)`: constant numeric matrices up to 6x6, and matrices with run-time entries up to 3x3 (complex-valued matrices are rejected)
- `np.linalg.eigvals(a)`, `np.linalg.eig(a)`: constant real matrices up to 6x6 (diagonal and triangular ones exactly), including complex conjugate pairs, and complex matrices up to 3x3; `eigvals` also takes the repeated eigenvalues of a symmetric matrix. With run-time entries, 2x2 and 3x3 matrices. As in NumPy 2.x, both results are complex (`complex128`, or `complex64` for a `float32` input) even when every eigenvalue is real. Eigenvalues may come in any order, and an eigenvector is determined up to its sign, or its phase for a complex matrix ([#10782](https://github.com/esbmc/esbmc/pull/10782), [#10815](https://github.com/esbmc/esbmc/pull/10815))
- `np.linalg.svd(a)`: singular values and the `U`, `S`, `Vh` factors of constant square and rectangular matrices up to 6x6, with `full_matrices=` and `compute_uv=`, including rank-deficient matrices and repeated singular values; with run-time entries, the singular values and factors of matrices up to 3x3. Unpacked results keep their shapes. Factors that LAPACK may choose freely are rejected: singular vectors past the rank that span three or more dimensions, and a singular value repeated three or more times. `hermitian=True` reads the lower triangle of a real square matrix; its factors need a constant matrix, and those of a run-time one raise `TypeError` ([#10782](https://github.com/esbmc/esbmc/pull/10782), [#10815](https://github.com/esbmc/esbmc/pull/10815))
- `np.linalg.norm(a)`: vector orders 1, 2, `inf` and `-inf`, matrix orders `'fro'`, 1, -1, `inf`, `-inf` and 2 (2x2), with `axis` and `keepdims`

These results are bounded around the extended-precision value, or by the relations LAPACK's backward stability guarantees (residual, trace and determinant, reconstruction), rather than exact, so assert a tolerance rather than equality. A singular matrix raises `np.linalg.LinAlgError`, and so does a 0-d or 1-d operand, and a non-square one except for `svd`; with run-time entries, `inv` and `solve` of a matrix within rounding of singular may raise `LinAlgError` or return an unconstrained result; ragged rows and a `solve` right-hand side of the wrong size raise `ValueError`. The program can catch each of these. Other repeated, close or ill-conditioned spectra, such as a repeated eigenvalue in `eig` of a non-diagonal matrix, are rejected with a diagnostic

**Iteration with `np.nditer`**: the flags `multi_index`, `c_index`, `f_index`, `external_loop`, `buffered`, `grow_inner`, `zerosize_ok` and `refs_ok`; several operands with broadcasting and per-operand `op_flags`; `op_dtypes` with `casting`, `op_axes` and orders C/F/A/K; and the protocol (`next`, `iternext()`, `iter(it)`, `value`, `finished`, `iterindex`, `index`, `multi_index`, `shape`, `ndim`, `itersize`, `nop`, `operands`, `reset`, `close`, `with`). A buffered write-back through a cast becomes visible at exhaustion or close, as in NumPy

## scikit-learn (`sklearn.linear_model`)

An inference-only model of scikit-learn 1.7.2's `LinearRegression` and binary
`LogisticRegression` ([#12008](https://github.com/esbmc/esbmc/pull/12008)). The
program sets `coef_`, `intercept_` and, for `LogisticRegression`, `classes_`,
and then calls `predict` (or, on a `LogisticRegression`, `decision_function`):

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.5, -2.0]])
clf.intercept_ = np.array([0.25])
clf.classes_ = np.array([0, 1])

x0: float = nondet_float()
x1: float = nondet_float()
__ESBMC_assume(x0 >= 1.0 and x0 <= 2.0)
__ESBMC_assume(x1 >= 0.0 and x1 <= 0.5)
assert clf.predict([[x0, x1]])[0] == 1
```

- A score `X @ coef_ + intercept_` is any double within the rounding-error
  bound of a dot product summed in any order, so a verdict holds whatever
  summation order or FMA use the BLAS library chooses. The score is
  unconstrained when a sum could overflow.
- An empty `X`, a row with the wrong number of features, and NaN or infinity in
  `X` raise `ValueError`, as scikit-learn's input validation does.
- The result of `predict` and `decision_function` supports `len()`, indexing
  and a `for` loop.
- The import must have the form `from sklearn.<module> import <estimator>`.
- Refused, either at conversion or by a failed assertion that no `except`
  clause catches: `fit`, multiclass models, float `classes_`, an integer
  `coef_`, a 2-D `coef_` or an array intercept for `LinearRegression`, more
  than one `LogisticRegression` intercept, `==`, `!=` and the truth value of a
  `predict` result, and a read of a private name such as `clf._scores`.
