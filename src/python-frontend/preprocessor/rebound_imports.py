"""Give a value that a `from` import binds a variable of its own when the
program may rebind it in its module later (#13061).

The converter reads a name so imported as the variable of the module, and would
see that rebinding.
"""

import ast
from types import FunctionType, ModuleType

from preprocessor.binding_sites import binding_sites
from preprocessor.rebound_defs import _FUNCTIONS, _RAISES, _imported_object, _is_star, _star_names
from preprocessor.unbound_locals import _own_scope_nodes

# The converter looks these up by name, and holds none in a variable it assigns.
_NAMED_TYPES = (type, FunctionType, ModuleType)


def _is_value(value):
    return value is not _RAISES and not isinstance(value, _NAMED_TYPES)


def _rebound_by_functions(module):
    """The globals that the functions of `module` bind."""
    names = set()
    for scope in ast.walk(module):
        if isinstance(scope, _FUNCTIONS):
            nodes = list(_own_scope_nodes(scope))
            declared = {name for n in nodes if isinstance(n, ast.Global) for name in n.names}
            names |= declared & set(
                binding_sites(scope, [n for n in nodes if not isinstance(n, ast.Global)]))
    return names


def _rebound_through_module(tree, module_name):
    """The attributes that `tree` assigns to the module `module_name`."""
    aliases = {
        a.asname or a.name
        for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names
        if module_name == (a.name if isinstance(n, ast.Import) else f"{n.module}.{a.name}")
    }
    return {
        n.attr
        for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
        and ast.unparse(n.value) in aliases
    }


def _hold(stmt, rebound):
    """What runs in place of `stmt`: an import that binds a value of `rebound`,
    names by module, assigns it."""
    if not isinstance(stmt, ast.ImportFrom) or stmt.level:
        return [stmt]
    aliases = [ast.alias(n) for n in _star_names(stmt)] if _is_star(stmt) else stmt.names
    held = {(a.asname or a.name): a for a in aliases if a.name in rebound.get(stmt.module, ())}
    held = {name: a for name, a in held.items() if _is_value(_imported_object(stmt, name))}
    if not held:
        return [stmt]
    # `a.b` and `a_b` need aliases of their own.
    module = "__esbmc_" + stmt.module.replace("_", "_u").replace(".", "_d")
    source = [f"import {stmt.module} as {module}"]
    # The converter cannot type a global that a function assigns from a module.
    source += [
        f"{module}_{a.name} = {module}.{a.name}; {name} = {module}_{a.name}"
        for name, a in held.items()
    ]
    added = ast.increment_lineno(ast.parse("; ".join(source)), stmt.lineno - 1).body
    stmt.names = [a for a in stmt.names if a not in held.values()]
    return [stmt, *added] if stmt.names else added


def hold_rebound_values(modules, trees):
    """Have `trees` hold each value they import by name from one of `modules`,
    trees by name, that the program may rebind there. Return whether each does."""
    rebound = {}
    for name, module in modules.items():
        names = [_rebound_through_module(tree, name) for tree in trees]
        rebound[name] = _rebound_by_functions(module).union(*names)
    holds = []
    for tree in trees:
        # The converter converts no import nested deeper.
        scopes = [tree, *(s for s in tree.body if isinstance(s, ast.FunctionDef))]
        bodies = [[new for stmt in s.body for new in _hold(stmt, rebound)] for s in scopes]
        holds.append(any(len(body) > len(s.body) for s, body in zip(scopes, bodies)))
        for scope, body in zip(scopes, bodies):
            scope.body = body
    return holds
