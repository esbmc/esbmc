"""Build a `[None] * n` or `n * [None]` list filled by a following loop as a comprehension (#10355).

    points = [None] * n                 points = [Point(i) for i in range(n)]
    for i in range(n):
        points[i] = Point(i)

The converter types a list from its creation, so the elements of `[None] * n`
stay None and a method call on one is refused. The comprehension types them
by the stored value. The loop must directly follow the creation, iterate
`range` of the same name or constant, have no `else`, and only store its
value at the loop variable, and the value must not read the list or bind a
name. The loop variable must be read nowhere else in its scope, which must
have no `try` (a store that raises would leave the list partly filled) and
declare neither name global or nonlocal.
"""

import ast

from preprocessor.binding_sites import binding_sites

_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)
_BINDING = (ast.NamedExpr, ast.Lambda, ast.Yield, ast.YieldFrom, ast.Await)


def _none_list(stmt):
    """The name and length of `name = [None] * length` or `name = length * [None]`, else
    None."""
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.BinOp)
            and isinstance(stmt.value.op, ast.Mult)):
        return None
    left, right = stmt.value.left, stmt.value.right
    if isinstance(right, ast.List):
        left, right = right, left
    if not (isinstance(left, ast.List) and len(left.elts) == 1
            and isinstance(left.elts[0], ast.Constant) and left.elts[0].value is None
            and isinstance(right, (ast.Name, ast.Constant))):
        return None
    return stmt.targets[0].id, right


def _same(a, b):
    return ast.dump(a) == ast.dump(b)


def _filled_value(loop, name, length):
    """The value `loop` stores at its variable into `name`, else None."""
    if not (isinstance(loop, ast.For) and not loop.orelse and isinstance(loop.target, ast.Name)
            and isinstance(loop.iter, ast.Call) and isinstance(loop.iter.func, ast.Name)
            and loop.iter.func.id == "range" and len(loop.iter.args) == 1 and not loop.iter.keywords
            and _same(loop.iter.args[0], length) and len(loop.body) == 1
            and isinstance(loop.body[0], ast.Assign)):
        return None
    store = loop.body[0]
    target = store.targets[0] if len(store.targets) == 1 else None
    if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
            and target.value.id == name and isinstance(target.slice, ast.Name)
            and target.slice.id == loop.target.id):
        return None
    if any(
            isinstance(n, _BINDING) or isinstance(n, ast.Name) and n.id == name
            for n in ast.walk(store.value)):
        return None
    return store.value


def _read_elsewhere(scope, loop, variable):
    inside = {id(n) for n in ast.walk(loop)}
    return any(
        isinstance(n, ast.Name) and n.id == variable and id(n) not in inside
        for n in ast.walk(scope))


def _declares(scope, names):
    return any(
        isinstance(n, (ast.Global, ast.Nonlocal)) and names & set(n.names) for n in ast.walk(scope))


def _rewrite_block(scope, block):
    i = 0
    while i + 1 < len(block):
        created = _none_list(block[i])
        loop = block[i + 1]
        value = created and _filled_value(loop, *created)
        if value is not None and not _read_elsewhere(scope, loop, loop.target.id) \
                and not _declares(scope, {created[0], loop.target.id}):
            generator = ast.comprehension(target=loop.target, iter=loop.iter, ifs=[], is_async=0)
            block[i].value = ast.copy_location(ast.ListComp(elt=value, generators=[generator]),
                                               block[i].value)
            del block[i + 1]
        i += 1


def _blocks(node):
    """The statement lists of `node`'s own scope, outside nested functions and classes."""
    for field in ("body", "orelse", "finalbody"):
        block = getattr(node, field, None)
        if isinstance(block, list):
            yield block
            for stmt in block:
                if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    yield from _blocks(stmt)


def fill_none_lists_by_comprehension(module):
    """Rewrite each such creation and loop (see above)."""
    if binding_sites(module)["range"]:
        return
    for scope in ast.walk(module):
        if isinstance(scope, _SCOPES) and not any(isinstance(n, ast.Try) for n in ast.walk(scope)):
            for block in list(_blocks(scope)):
                _rewrite_block(scope, block)
