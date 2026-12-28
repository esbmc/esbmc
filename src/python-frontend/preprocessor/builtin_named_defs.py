"""Rename the defs named like a builtin, such as `def abs(v)`, that a program
or a module it imports holds.

The preprocessor and the converter take a call by such a name for a call of the
builtin (#10159), also when the def is imported (#12900) or read through its
module (#13060), or when a function is imported under such a name (#13083).
"""

import ast
import builtins
import types

from preprocessor.binding_sites import binding_sites, has_star_import
from preprocessor.rebound_defs import (_FUNCTIONS, _RAISES, _imported_module, _imported_object,
                                       _is_star, _module_bindings, _reads_in, _ReplaceReads,
                                       _runs_no_function, _split_reads, _star_names)
from preprocessor.rejection import attach_location
from preprocessor.unbound_locals import _own_scope_nodes

_BUILTIN_FUNCTIONS = {
    name
    for name, value in vars(builtins).items() if isinstance(value, types.BuiltinFunctionType)
}


def _defined_name(stmt):
    """The name that a def, or an assignment of a lambda, binds."""
    if isinstance(stmt, ast.FunctionDef):
        return stmt.name
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Lambda)):
        return stmt.targets[0].id
    return None


def _read_before_def(module, i):
    """Whether `module.body[i]`'s name occurs in an earlier top-level
    statement or in the def's own header, which runs before it binds."""
    stmt = module.body[i]
    if isinstance(stmt, ast.Assign):
        header = [stmt.value.args]
    else:
        header = [stmt.args, *stmt.decorator_list] + ([stmt.returns] if stmt.returns else [])
    return any(
        isinstance(n, ast.Name) and n.id == _defined_name(stmt) for part in module.body[:i] + header
        for n in ast.walk(part))


def _unused(name, taken):
    while name in taken:
        name += "_"
    taken.add(name)
    return name


def _taken_names(tree):
    return set(binding_sites(tree)) | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def _refuse_nested_defs(module, filename):
    """Refuse a def, or an assignment of a lambda, that a statement such as an
    `if` holds and that binds a name like a builtin's which the module reads:
    the converter would run the builtin."""
    for stmt in _own_scope_nodes(module):
        name = _defined_name(stmt)
        if (name in _BUILTIN_FUNCTIONS and stmt not in module.body
                and any(isinstance(n.ctx, ast.Load) for n in _reads_in(module.body, name))):
            exc = NotImplementedError(
                f"defining '{name}' here, over the builtin of that name, is not supported")
            attach_location(exc, stmt, filename)
            raise exc


def rename_builtin_defs(module, filename, suffix="__esbmc_user"):
    """Rename a module-level `def len(...)`, or `len = lambda ...`, and every
    read of `len`, so that the converter calls it instead of the builtin
    (#10159). Only when the def binds the name nowhere else in the module and
    nothing reads the name before the def runs: every read then means the def.
    Return the new name of each."""
    _refuse_nested_defs(module, filename)
    renames = {}
    if has_star_import(module):
        return renames  # a star import binds names that binding_sites cannot see
    sites = _module_bindings(module)
    taken = _taken_names(module)
    for i, stmt in enumerate(module.body):
        name = _defined_name(stmt)
        if name not in _BUILTIN_FUNCTIONS or sites[name] != 1 or _read_before_def(module, i):
            continue
        renames[name] = renamed = _unused(name + suffix, taken)
        if isinstance(stmt, ast.FunctionDef):
            stmt.name = renamed
        # This renames the target of an assignment too.
        for read in _reads_in(module.body, name):
            read.id = renamed
    return renames


def _bindings(scope):
    """How many places bind each name in `scope`."""
    if isinstance(scope, ast.Module):
        return _module_bindings(scope)
    return binding_sites(scope, [*ast.walk(scope.args), *_own_scope_nodes(scope)])


def _star_binds(stmt, name):
    # A module with no Python source has no `__all__` to read here.
    return _is_star(stmt) and (name in _star_names(stmt) or
                               (_imported_module(stmt) is None
                                and _imported_object(stmt, name) is not _RAISES))


def _binds_alone(scope, stmt, name):
    """Whether imports from the module of `stmt` of what it binds `name` to,
    and star imports, alone bind `name` in `scope`."""
    source = next((a.name for a in stmt.names if (a.asname or a.name) == name), name)
    same = [
        a for n in _own_scope_nodes(scope)
        if isinstance(n, ast.ImportFrom) and n.module == stmt.module for a in n.names
        if a.name == source and (a.asname or a.name) == name
    ]
    return _bindings(scope)[name] == len(same)


def _early_reads(scope, index, name):
    """The reads of `name` in a function above the import at `index` of `scope`,
    or None when one may have run by then, or when a local is still unbound."""
    reads = []
    for i, stmt in enumerate(scope.body[:index]):
        now, later = _split_reads(stmt, name)
        # What a module reads before the import is the builtin.
        if (now and not isinstance(scope, ast.Module)) or (
                later and not all(map(_runs_no_function, scope.body[i:index]))):
            return None
        reads += later
    return reads


def _reads_of_import(scope, stmt, name):
    """What reads `name` in `scope` as the import `stmt` binds it, or None when
    a read may mean something else."""
    if stmt not in scope.body or not _binds_alone(scope, stmt, name):
        return None if _reads_in(scope.body, name) else []
    index = scope.body.index(stmt)
    after = scope.body[index + 1:]
    star = next(
        (i for i, s in enumerate(after) if _star_binds(s, name) and s.module != stmt.module),
        len(after))
    early, reads = _early_reads(scope, index, name), _reads_in(after[:star], name)
    now = [n for s in after[:star] for n in _split_reads(s, name)[0]]
    # A function body may run on either side of the star import.
    if early is None or (star < len(after) and (early or len(now) < len(reads))):
        return None
    return early + reads


def _read_through_import(filename, scope, stmt, name, renamed):
    """Have what reads `name` as the import `stmt` in `scope` binds it read
    `renamed`."""
    reads = _reads_of_import(scope, stmt, name)
    if reads is None:
        exc = NotImplementedError(
            f"importing '{name}' here, over the builtin of that name, is not supported")
        attach_location(exc, stmt, filename)
        raise exc
    replace = _ReplaceReads(reads, ast.Name(renamed, ast.Load()))
    for s in scope.body:
        replace.visit(s)


def _reads_attribute(node, name):
    """The module that `node` reads the attribute `name` of, if it does."""
    if isinstance(node, ast.Attribute) and node.attr == name:
        return node.value
    if (isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("getattr", "hasattr")
            and len(node.args) > 1 and getattr(node.args[1], "value", None) == name):
        return node.args[0]
    return None


def _rename_attribute(scope, alias, name, renamed):
    """Rename the attribute `name` of the module that `scope` imports as `alias`."""
    root = alias.split(".", maxsplit=1)[0]
    imports = binding_sites(
        scope, [a for n in _own_scope_nodes(scope) if isinstance(n, ast.Import) for a in n.names])
    if _bindings(scope)[root] != imports[root]:
        return
    modules = set(map(id, _reads_in(scope.body, root)))
    for node in ast.walk(scope):
        base = _reads_attribute(node, name)
        if (base is None or ast.unparse(base) != alias
                or not any(id(n) in modules for n in ast.walk(base))):
            continue
        if isinstance(node, ast.Attribute):
            node.attr = renamed
        else:
            node.args[1].value = renamed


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
    `module_name` as `renamed`. Return whether it held any of them."""
    before = ast.dump(tree)
    for scope, stmt, alias in list(_imported_names(tree, module_name)):
        if isinstance(stmt, ast.Import):
            _rename_attribute(scope, alias.asname or alias.name, name, renamed)
        elif alias.name == name or (_is_star(stmt) and name in _star_names(stmt)):
            if alias.asname in (None, name):
                alias.asname = None
                _read_through_import(filename, scope, stmt, name, renamed)
            if alias.name == name:
                alias.name = renamed
    return ast.dump(tree) != before


def bind_builtin_imports(tree, filename, modules, suffix):
    """Import under a name of its own each function that `tree` imports from
    one of `modules` under the name of a builtin, such as `abs` in `from lib
    import abs_ as abs`, and have what reads it read that name: the converter
    would run the builtin (#13083). Return the scope, the name and the new name
    of each."""
    renames = []
    taken = _taken_names(tree)
    for scope in [n for n in ast.walk(tree) if isinstance(n, (ast.Module, *_FUNCTIONS))]:
        for stmt in list(_own_scope_nodes(scope)):
            if not isinstance(stmt, ast.ImportFrom) or stmt.module not in modules:
                continue
            for alias in stmt.names:
                name = alias.asname or alias.name
                # A class or a value keeps its meaning under the name of a builtin.
                if (name not in _BUILTIN_FUNCTIONS
                        or not isinstance(_imported_object(stmt, name), types.FunctionType)):
                    continue
                renamed = _unused(name + suffix, taken)
                _read_through_import(filename, scope, stmt, name, renamed)
                alias.asname = renamed
                renames.append((scope, name, renamed))
    return renames
