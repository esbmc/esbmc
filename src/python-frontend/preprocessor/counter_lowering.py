"""Count the elements of `name = Counter(iterable)` with a loop (#10879).

    c = Counter([1, 1, 2])          c = Counter()
                                    for _esbmc_counted_0 in [1, 1, 2]:
                                        c[_esbmc_counted_0] += 1

The Counter model has one key type and cannot iterate an argument whose
element type it does not know, so it refuses a non-empty one; at the call
the converter knows it. Only an argument that is no mapping is taken: a list
display or a str constant. `Counter` must be imported from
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


def _counted_iterable(stmt, counter):
    """The argument of `name = counter(iterable)`, when it is no mapping, else None."""
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == counter
            and len(stmt.value.args) == 1 and not stmt.value.keywords):
        return None
    arg = stmt.value.args[0]
    if isinstance(arg, ast.List) or isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg
    return None


def _counting_loop(stmt, iterable, variable):
    target = stmt.targets[0].id
    item = ast.Subscript(value=ast.Name(id=target, ctx=ast.Load()),
                         slice=ast.Name(id=variable, ctx=ast.Load()),
                         ctx=ast.Store())
    loop = ast.For(target=ast.Name(id=variable, ctx=ast.Store()),
                   iter=iterable,
                   body=[ast.AugAssign(target=item, op=ast.Add(), value=ast.Constant(value=1))],
                   orelse=[])
    return ast.fix_missing_locations(ast.copy_location(loop, stmt))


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
                iterable = _counted_iterable(block[i], counter)
                if iterable is not None:
                    block[i].value.args = []
                    variable = f"{_LOOP_VARIABLE}_{loops}"
                    loops += 1
                    block.insert(i + 1, _counting_loop(block[i], iterable, variable))
                i += 1
