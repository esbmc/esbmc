"""Name a variable per arm of an `if` when each arm gives it a value of another type.

A variable has one C type. An imported class whose constructor is passed a str by one call and an
int by another is copied per type, so one variable cannot hold instances of both (#14334), and a
value that is a str or an int by path cannot be passed to every function (#14336). So where both
arms assign one name such values, and only the arms use the name, the second arm gets a name of
its own.
"""

import ast
import itertools

from preprocessor.binding_sites import binding_sites, is_name
from preprocessor.function_value_types import _reflective

_PREFIX = "ESBMC_arm"


def _mentions(node, name):
    return sum(is_name(n, name) for n in ast.walk(node))


def _binds_first(arm, name):
    """Whether every path through `arm` assigns `name` before anything else in it uses `name`."""
    stmt = next((s for s in arm if _mentions(s, name)), None)
    if isinstance(stmt, ast.If):
        return not _mentions(stmt.test, name) and _binds_first(stmt.body, name) and _binds_first(
            stmt.orelse, name)
    return (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and is_name(stmt.targets[0], name) and not _mentions(stmt.value, name))


def _imported_names(module):
    """The names that only a top-level import binds."""
    sites = binding_sites(module)
    names = {
        a.asname or a.name.split(".")[0]
        for s in module.body if isinstance(s, (ast.Import, ast.ImportFrom)) for a in s.names
    }
    return {name for name in names if sites[name] == 1}


def _typed_call(value, imported):
    """What `value` calls and a type: a nondet function and whether it gives a str, or an imported
    callee and the types of its literal arguments. None for any other value."""
    if not isinstance(value, ast.Call):
        return None
    root = value.func.value if isinstance(value.func, ast.Attribute) else value.func
    if not isinstance(root, ast.Name):
        return None
    called = getattr(value.func, "attr", root.id)
    if called.startswith("nondet_"):
        return "nondet", called == "nondet_str"
    if root.id not in imported:
        return None
    arguments = value.args + [k.value for k in value.keywords]
    kinds = tuple(type(getattr(a, "value", None)).__name__ for a in arguments)
    return ast.dump(value.func), kinds


def _assigned_calls(arm, name, imported):
    """The _typed_call of each value that `arm` assigns to `name`."""
    nodes = [n for stmt in arm for n in ast.walk(stmt)]
    values = {
        id(s.targets[0]): s.value
        for s in nodes if isinstance(s, ast.Assign) and len(s.targets) == 1
    }
    return {
        _typed_call(values.get(id(n)), imported)
        for n in nodes if is_name(n, name) and not isinstance(n.ctx, ast.Load)
    }


def _differs(stmt, name, imported):
    """Whether the arms of `stmt` give `name` values of different types."""
    first, second = (_assigned_calls(arm, name, imported) for arm in (stmt.body, stmt.orelse))
    return first != second and None not in first | second and len(
        {callee
         for callee, _ in first | second}) == 1


def _scopes(module):
    """Each scope to rename in, with the tree that may use its names."""
    yield module
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef):
            yield node


def _own_ifs(scope):
    """The `if` statements of `scope` outside nested scopes, outermost first."""
    pending = list(scope.body)
    while pending:
        node = pending.pop(0)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.If) and node.orelse:
            yield node
        pending.extend(ast.iter_child_nodes(node))


def _nested_uses(scope, name):
    """Whether a function, lambda or class in `scope` mentions `name`."""
    return any(
        _mentions(n, name) for n in ast.walk(scope)
        if n is not scope and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                             ast.Lambda)))


def _names_to_split(scope, stmt, imported):
    """The names to rename in the second arm of `stmt`, an `if` of `scope`."""
    arms = (stmt.body, stmt.orelse)
    stored = {
        n.id
        for s in stmt.orelse
        for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    return [
        name for name in sorted(stored)
        if sum(_mentions(s, name) for arm in arms
               for s in arm) == _mentions(scope, name) and not _nested_uses(scope, name) and all(
                   _binds_first(arm, name) for arm in arms) and _differs(stmt, name, imported)
    ]


def _rename(arm, name, renamed):
    for node in (n for stmt in arm for n in ast.walk(stmt)):
        if is_name(node, name):
            node.id = renamed


def name_variables_per_arm(module):
    """Rename in the second arm of an `if` each name that the arms give values of other types."""
    imported = _imported_names(module)
    if _reflective(module):
        return
    declared = {
        name
        for n in ast.walk(module) if isinstance(n, (ast.Global, ast.Nonlocal)) for name in n.names
    }
    numbers = itertools.count(1)
    for scope in _scopes(module):
        for stmt in _own_ifs(scope):
            for name in _names_to_split(scope, stmt, imported):
                if name not in declared:
                    _rename(stmt.orelse, name, f"{_PREFIX}{next(numbers)}_{name}")
