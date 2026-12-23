"""Rename the defs named like a builtin, such as `def abs(v)`, that a program
or a module it imports holds.

The preprocessor and the converter take a call by such a name for a call of the
builtin (#10159), also when the def is imported (#12900) or read through its
module (#13060).
"""

import ast
import builtins
import types

from preprocessor.binding_sites import binding_sites, has_star_import
from preprocessor.rebound_defs import (_FUNCTIONS, _imported_module, _is_star, _reads_in,
                                       _ReplaceReads, _split_reads, _star_names)
from preprocessor.unbound_locals import _own_scope_nodes

_BUILTIN_FUNCTIONS = {
    name
    for name, value in vars(builtins).items() if isinstance(value, types.BuiltinFunctionType)
}


def _read_before_def(module, i):
    """Whether `module.body[i]`'s name occurs in an earlier top-level
    statement or in the def's own header, which runs before it binds."""
    stmt = module.body[i]
    header = [stmt.args, *stmt.decorator_list] + ([stmt.returns] if stmt.returns else [])
    return any(
        isinstance(n, ast.Name) and n.id == stmt.name for part in module.body[:i] + header
        for n in ast.walk(part))


def rename_builtin_defs(module, suffix="__esbmc_user"):
    """Rename a module-level `def len(...)` and every read of `len`, so that
    the converter calls it instead of the builtin (#10159). Only when the def
    binds the name nowhere else and nothing reads the name before the def
    runs: every read then means the def. Return the new name of each."""
    renames = {}
    if has_star_import(module):
        return renames  # a star import binds names that binding_sites cannot see
    sites = binding_sites(module)
    taken = set(sites) | {n.id for n in ast.walk(module) if isinstance(n, ast.Name)}
    for i, stmt in enumerate(module.body):
        if (not isinstance(stmt, ast.FunctionDef) or stmt.name not in _BUILTIN_FUNCTIONS
                or sites[stmt.name] != 1 or _read_before_def(module, i)):
            continue
        name = stmt.name
        renamed = name + suffix
        while renamed in taken:
            renamed += "_"
        taken.add(renamed)
        renames[name] = stmt.name = renamed
        for n in ast.walk(module):
            if isinstance(n, ast.Name) and n.id == name:
                n.id = renamed
    return renames


def _binds_once(scope, name, imports):
    """Whether `imports` statements of `scope` alone bind `name` in it."""
    nodes = list(_own_scope_nodes(scope))
    if isinstance(scope, ast.Module):
        # These bind a module-level name from inside a nested scope.
        nodes += [
            getattr(n, "target", n) for n in ast.walk(scope)
            if isinstance(n, (ast.Global, ast.NamedExpr))
        ]
    else:
        nodes += ast.walk(scope.args)
    return binding_sites(scope, nodes)[name] == imports


def _star_may_bind(stmt, name):
    return _is_star(stmt) and (_imported_module(stmt) is None or name in _star_names(stmt))


def _read_through_import(scope, stmt, name, renamed):
    """Have what reads `name` after the import `stmt` in `scope` read `renamed`.
    Return whether each read there that may mean the import now does."""
    star = _is_star(stmt)
    if (stmt not in scope.body or not _binds_once(scope, name, 0 if star else 1)
            or star and name not in _star_names(stmt)):
        return False
    index = scope.body.index(stmt)
    now, later = zip(*[_split_reads(s, name) for s in scope.body[:index]]) if index else ((), ())
    # What a module reads before the import is the builtin; a local is unbound.
    if any(later) or (any(now) and not isinstance(scope, ast.Module)):
        return False
    after = scope.body[index + 1:]
    if any(_star_may_bind(n, name) for s in after for n in ast.walk(s)):
        return False
    replace = _ReplaceReads(_reads_in(after, name), ast.Name(renamed, ast.Load()))
    for s in after:
        replace.visit(s)
    return True


def _rename_attribute(scope, alias, name, renamed):
    """Rename the attribute `name` of the module that `scope` imports as `alias`."""
    root = alias.split(".", maxsplit=1)[0]
    modules = set(map(id, _reads_in(scope.body, root)))
    for node in ast.walk(scope):
        if isinstance(node, ast.Attribute) and node.attr == name:
            base = node.value
            while isinstance(base, ast.Attribute):
                base = base.value
            if id(base) in modules and ast.unparse(node.value) == alias:
                node.attr = renamed


def follow_renamed_def(tree, module_name, name, renamed):
    """Have `tree` import and read the def `name` of `module_name` as `renamed`.
    Return whether `tree` holds it as a module-level name that is renamed too."""
    exported = False
    scopes = [n for n in ast.walk(tree) if isinstance(n, (ast.Module, *_FUNCTIONS))]
    for scope in scopes:
        for stmt in list(_own_scope_nodes(scope)):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name == module_name:
                        _rename_attribute(scope, alias.asname or alias.name, name, renamed)
            elif isinstance(stmt, ast.ImportFrom) and stmt.module == module_name and not stmt.level:
                for alias in stmt.names:
                    if alias.name not in (name, "*"):
                        continue
                    plain = not alias.asname and _read_through_import(scope, stmt, name, renamed)
                    exported |= plain and scope is tree
                    if alias.name == name:
                        alias.name = renamed
                        alias.asname = alias.asname or (None if plain else name)
    return exported
