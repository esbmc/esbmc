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
from preprocessor.rebound_defs import (_FUNCTIONS, _RAISES, _imported_object, _is_star,
                                       _may_reach_read, _reads_in, _ReplaceReads, _runs_no_function,
                                       _split_reads, _star_names)
from preprocessor.rejection import attach_location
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


def _star_binds(stmt, name):
    return _is_star(stmt) and _imported_object(stmt, name) is not _RAISES


def _reads_of_import(scope, stmt, name):
    """What reads `name` in `scope` as the import `stmt` of its body binds it, or
    None when a read may mean something else."""
    if stmt not in scope.body or not _binds_once(scope, name, 0 if _is_star(stmt) else 1):
        return None
    index = scope.body.index(stmt)
    reads = _reads_in(scope.body[index + 1:], name)
    for i, early in enumerate(scope.body[:index]):
        now, later = _split_reads(early, name)
        # What a module reads before the import is the builtin; a local is unbound.
        if (now and not isinstance(scope, ast.Module)) or (
                later and not all(map(_runs_no_function, scope.body[i:index]))):
            return None
        reads += later
    return reads


def _read_through_import(tree, filename, scope, stmt, rename):
    """Have what reads `name` as the import `stmt` in `scope` binds it read
    `renamed`, given both as `rename`. Return whether `stmt` binds it for the
    rest of `scope`."""
    name, renamed = rename
    after = scope.body[scope.body.index(stmt) + 1:] if stmt in scope.body else []
    if (_is_star(stmt) and name not in _star_names(stmt)) or any(
            _star_binds(s, name) for s in after):
        return False
    reads = _reads_of_import(scope, stmt, name)
    if reads is None:
        if not _may_reach_read(tree, scope, stmt, name):
            return False
        exc = NotImplementedError(
            f"importing '{name}' here, over the builtin of that name, is not supported")
        attach_location(exc, stmt, filename)
        raise exc
    replace = _ReplaceReads(reads, ast.Name(renamed, ast.Load()))
    for s in scope.body:
        replace.visit(s)
    return True


def _rename_attribute(scope, alias, name, renamed):
    """Rename the attribute `name` of the module that `scope` imports as `alias`."""
    root = alias.split(".", maxsplit=1)[0]
    modules = set(map(id, _reads_in(scope.body, root)))
    for node in ast.walk(scope):
        if isinstance(node, ast.Attribute) and node.attr == name:
            if ast.unparse(node.value) == alias and any(
                    id(n) in modules for n in ast.walk(node.value)):
                node.attr = renamed


def _imported_names(tree, module_name):
    """Each name that `tree` imports from `module_name`, or that module itself,
    after the scope and the statement that import it."""
    for scope in list(ast.walk(tree)):
        if not isinstance(scope, (ast.Module, *_FUNCTIONS)):
            continue
        for stmt in list(_own_scope_nodes(scope)):
            whole = isinstance(stmt, ast.Import)
            if whole or (isinstance(stmt, ast.ImportFrom) and stmt.module == module_name):
                yield from ((scope, stmt, a) for a in stmt.names
                            if not whole or a.name == module_name)


def follow_renamed_def(tree, filename, module_name, name, renamed):
    """Have `tree`, parsed from `filename`, import and read the def `name` of
    `module_name` as `renamed`. Return whether `tree` holds it as a module-level
    name that is renamed too."""
    exported = False
    for scope, stmt, alias in _imported_names(tree, module_name):
        if isinstance(stmt, ast.Import):
            _rename_attribute(scope, alias.asname or alias.name, name, renamed)
        elif alias.name in (name, "*"):
            plain = not alias.asname and _read_through_import(tree, filename, scope, stmt,
                                                              (name, renamed))
            exported |= plain and scope is tree
            if alias.name == name:
                alias.name = renamed
                alias.asname = alias.asname or (None if plain else name)
    return exported
