"""Count the elements of `name = Counter(iterable)` with a loop (#10879).

    c = Counter([1, 1, 2])          c = Counter()
                                    for _esbmc_counted_0 in [1, 1, 2]:
                                        c[_esbmc_counted_0] += 1

The Counter model has one key type and cannot iterate an argument whose
element type it does not know, so it refuses a non-empty one; at the call
the converter knows it. Only a list display, a str constant or a name is
taken. CPython copies the counts of a mapping, so a name is first checked to
be no dict. A comprehension that iterates `Counter(iterable)`, or its
items(), keys() or values(), in its first loop gets a counter built before
the statement it is the value of, since that iterable is evaluated once,
before the comprehension runs. `Counter` must be imported from
`collections` once, and the name it is bound to bound nowhere else. Each loop gets its own
variable, as a variable bound to an int and then to a str loses its type.
"""

import ast

from preprocessor.binding_sites import binding_sites

_LOOP_VARIABLE = "_esbmc_counted"


def _counter_name(module, sites):
    """The name `Counter` is imported as, when that import alone binds it, else None."""
    names = [
        a.asname or a.name for n in ast.walk(module)
        if isinstance(n, ast.ImportFrom) and n.module == "collections" for a in n.names
        if a.name == "Counter"
    ]
    return names[0] if len(names) == 1 and sites[names[0]] == 1 else None


_COUNTER_VIEWS = ("items", "keys", "values")


def _counted_argument(call, counter):
    """The argument of `counter(iterable)` when it is a list display, a str
    constant or a name, else None."""
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == counter and len(call.args) == 1 and not call.keywords):
        return None
    arg = call.args[0]
    is_str = isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    return arg if is_str or isinstance(arg, (ast.List, ast.Name)) else None


def _counted_iterable(stmt, counter):
    """The argument of `name = counter(iterable)` (see _counted_argument), else None."""
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)):
        return _counted_argument(stmt.value, counter)
    return None


def _counted_comprehension(stmt, counter):
    """The first loop of the comprehension that *stmt* returns, binds or
    evaluates, when it iterates `counter(iterable)` or one of its views, else
    None."""
    if not isinstance(stmt, (ast.Return, ast.Assign, ast.Expr)) or not isinstance(
            stmt.value, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return None
    generator = stmt.value.generators[0]
    call = generator.iter
    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr in _COUNTER_VIEWS and not call.args and not call.keywords):
        call = call.func.value
    return generator if _counted_argument(call, counter) is not None else None


def _counting_statements(target, iterable, variable, stmt):
    """`for variable in iterable: target[variable] += 1`, after a check that a
    name is no dict."""
    item = ast.Subscript(value=ast.Name(id=target, ctx=ast.Load()),
                         slice=ast.Name(id=variable, ctx=ast.Load()),
                         ctx=ast.Store())
    statements = [
        ast.For(target=ast.Name(id=variable, ctx=ast.Store()),
                iter=iterable,
                body=[ast.AugAssign(target=item, op=ast.Add(), value=ast.Constant(value=1))],
                orelse=[])
    ]
    if isinstance(iterable, ast.Name):
        is_dict = ast.Call(
            func=ast.Name(id="isinstance", ctx=ast.Load()),
            args=[ast.Name(id=iterable.id, ctx=ast.Load()),
                  ast.Name(id="dict", ctx=ast.Load())],
            keywords=[])
        statements.insert(
            0,
            ast.Assert(test=ast.UnaryOp(op=ast.Not(), operand=is_dict),
                       msg=ast.Constant(value="Counter of a mapping is not modelled")))
    return [ast.fix_missing_locations(ast.copy_location(s, stmt)) for s in statements]


def _build_counter(generator, counter, name, variable, stmt):
    """Bind *name* to the counter that *generator* iterates, and iterate it by
    *name* instead."""
    call = generator.iter
    if isinstance(call.func, ast.Attribute):
        view = call.func
        call = view.value
        view.value = ast.Name(id=name, ctx=ast.Load())
    else:
        generator.iter = ast.Name(id=name, ctx=ast.Load())
    bound = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())],
                       value=ast.Call(func=ast.Name(id=counter, ctx=ast.Load()),
                                      args=[],
                                      keywords=[]))
    bound = ast.fix_missing_locations(ast.copy_location(bound, stmt))
    return [bound] + _counting_statements(name, call.args[0], variable, stmt)


def lower_counter_iterables(module):
    """Rewrite each such `Counter(iterable)` (see above)."""
    sites = binding_sites(module)
    counter = _counter_name(module, sites)
    if counter is None or any(name.startswith(_LOOP_VARIABLE) for name in sites):
        return
    loops = 0
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef):
            continue
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            i = 0
            while i < len(block):
                stmt = block[i]
                variable = f"{_LOOP_VARIABLE}_{loops}"
                iterable = _counted_iterable(stmt, counter)
                generator = _counted_comprehension(stmt, counter)
                if iterable is not None:
                    stmt.value.args = []
                    block[i + 1:i + 1] = _counting_statements(stmt.targets[0].id, iterable,
                                                              variable, stmt)
                    loops += 1
                elif generator is not None:
                    built = _build_counter(generator, counter, f"{variable}_counter", variable,
                                           stmt)
                    block[i:i] = built
                    i += len(built)
                    loops += 1
                i += 1
