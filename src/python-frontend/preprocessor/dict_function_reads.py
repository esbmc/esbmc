"""Read a dict whose values are functions and other values by its keys (#11147).

The converter gives the values of a dict one type, so it refuses to read a
dict that holds a function beside a value that is not one. A name bound on
each path to one of them is supported, so a read `v = d[k]` of such a dict is
rewritten to

    _esbmc_dict_key_0 = k
    if _esbmc_dict_key_0 == key1:
        v = value1
    elif ...
    else:
        raise KeyError(_esbmc_dict_key_0)

Only for a module-level `d = {...}` that nothing else binds, whose keys are
distinct int or str constants of one type and whose values are constants or
module functions bound only by their `def`, and only when every other use of
`d` is a subscript read. A read is rewritten when it is the whole value of a
module-level assignment to a name after the dict's binding.
"""

import ast

from preprocessor.binding_sites import binding_sites
from preprocessor.function_value_types import _REFLECTIVE, _REFLECTIVE_ATTRS

_PREFIX = "_esbmc_dict_key_"
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _key_type(dict_node):
    """The one type of the dict's distinct int or str constant keys, else None."""
    keys = dict_node.keys
    if not keys or not all(isinstance(k, ast.Constant) for k in keys):
        return None
    types = {type(k.value) for k in keys}
    if len(types) != 1 or types.isdisjoint({int, str}):
        return None
    values = [k.value for k in keys]
    return types.pop() if len(set(values)) == len(values) else None


def _mixed_values(dict_node, functions):
    """Whether the values are constants and functions, with at least one of each."""
    called = [isinstance(v, ast.Name) and v.id in functions for v in dict_node.values]
    plain = [isinstance(v, ast.Constant) for v in dict_node.values]
    return any(called) and any(plain) and all(c or p for c, p in zip(called, plain))


def _module_level_statements(body):
    """Statements of `body` outside any function or class, with their blocks."""
    for stmt in body:
        yield body, stmt
        if isinstance(stmt, _SCOPES):
            continue
        for field in ("body", "orelse", "finalbody"):
            block = getattr(stmt, field, None)
            if isinstance(block, list):
                yield from _module_level_statements(block)
        for handler in getattr(stmt, "handlers", []):
            yield from _module_level_statements(handler.body)


def _candidates(module, sites):
    """Each module-level dict binding the rewrite may use, by name."""
    functions = {
        s.name
        for s in module.body
        if isinstance(s, (ast.FunctionDef,
                          ast.AsyncFunctionDef)) and sites[s.name] == 1 and not s.decorator_list
    }
    return {
        _assigned_name(stmt): stmt
        for stmt in module.body
        if isinstance(_assigned_value(stmt), ast.Dict) and sites[_assigned_name(stmt)] == 1
        and _key_type(stmt.value) and _mixed_values(stmt.value, functions)
    }


def _assigned_name(stmt):
    return stmt.targets[0].id


def _assigned_value(stmt):
    """The value of a statement `name = value`, else None."""
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)):
        return stmt.value
    return None


def _only_subscripted(module, name):
    """Whether every read of `name` is the value of a subscript read."""
    subscripted = {
        id(n.value)
        for n in ast.walk(module) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)
    }
    return all(
        id(n) in subscripted for n in ast.walk(module)
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load))


def _reflective(module):
    return any(
        isinstance(n, ast.Name) and n.id in _REFLECTIVE
        or isinstance(n, ast.Attribute) and n.attr in _REFLECTIVE_ATTRS for n in ast.walk(module))


def _dispatch(stmt, binding, fresh):
    """The statements reading `binding`'s dict at the key `stmt` subscripts it by."""
    key = ast.Name(id=fresh, ctx=ast.Load())
    chain = [
        ast.Raise(exc=ast.Call(func=ast.Name(id="KeyError", ctx=ast.Load()),
                               args=[key],
                               keywords=[]),
                  cause=None)
    ]
    for k, v in reversed(list(zip(binding.value.keys, binding.value.values))):
        test = ast.Compare(left=key, ops=[ast.Eq()], comparators=[ast.Constant(value=k.value)])
        store = ast.Assign(
            targets=[ast.Name(id=stmt.targets[0].id, ctx=ast.Store())],
            value=ast.Name(id=v.id, ctx=ast.Load()) if isinstance(v, ast.Name) else ast.Constant(
                value=v.value))
        chain = [ast.If(test=test, body=[store], orelse=chain)]
    save = ast.Assign(targets=[ast.Name(id=fresh, ctx=ast.Store())], value=stmt.value.slice)
    return [ast.fix_missing_locations(ast.copy_location(s, stmt)) for s in [save] + chain]


def _subscripted_dict(stmt):
    """The name of the dict `stmt`, a `name = d[k]`, reads, else None."""
    value = _assigned_value(stmt)
    if (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name)
            and not isinstance(value.slice, ast.Slice)):
        return value.value.id
    return None


def lower_dict_function_reads(module):
    """Rewrite each read of a dict holding functions and other values (see above)."""
    sites = binding_sites(module)
    candidates = _candidates(module, sites)
    if not candidates or _reflective(module):
        return
    candidates = {
        name: binding
        for name, binding in candidates.items() if _only_subscripted(module, name)
    }
    taken = set(sites)
    count = 0
    for block, stmt in list(_module_level_statements(module.body)):
        binding = candidates.get(_subscripted_dict(stmt))
        if binding is None or stmt.lineno <= binding.lineno:
            continue
        while f"{_PREFIX}{count}" in taken:
            count += 1
        fresh = f"{_PREFIX}{count}"
        count += 1
        index = next(i for i, s in enumerate(block) if s is stmt)
        block[index:index + 1] = _dispatch(stmt, binding, fresh)
