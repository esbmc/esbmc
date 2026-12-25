"""Give a def or import that a later import or def rebinds a name of its own
(#12870, #12895, #12897), or a def that a later assignment of a function
rebinds (#12948), or that an import nested below module level hides (#12896).

The converter holds one meaning per module-level name: the first def, which
also hides an import of that name wherever the import stands, or else the first
import. A binding that is rebound is renamed here, with the reads that run
before the statement that rebinds it. The body of a function runs later, so a
read there means the last binding.
"""

# pylint: disable=missing-function-docstring

import ast
import builtins
import copy
import importlib
import sys
from collections import defaultdict
from types import FunctionType

from preprocessor.binding_sites import binding_sites
from preprocessor.rejection import attach_location
from preprocessor.unbound_locals import _own_scope_nodes

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

_RAISES = object()

# Statements built from these alone run no function of the program.
_QUIET = (ast.Import, ast.ImportFrom, ast.alias, ast.Pass, ast.Expr, ast.Assign, ast.Constant,
          ast.Name, ast.expr_context)

# Nor do annotations built from these, such as `dict[str, a.B] | None`.
_QUIET_ANNOTATION = _QUIET + (ast.Attribute, ast.Subscript, ast.Tuple, ast.List, ast.BinOp,
                              ast.BitOr)


def _imported_module(node):
    """The module `node` imports from, or None when it has no Python source."""
    if node.level or not node.module:
        return None
    try:
        module = importlib.import_module(node.module)
    except (Exception, SystemExit):  # pylint: disable=broad-except
        return None
    return module if str(getattr(module, "__file__", None)).endswith(".py") else None


def _star_names(stmt):
    """The names that the star import `stmt` binds, as far as they are known."""
    module = _imported_module(stmt)
    if module is None:
        return []
    return dict.fromkeys(getattr(module, "__all__", [n for n in vars(module) if n[0] != "_"]))


def _def_names(stmts):
    return {name for s in stmts if isinstance(s, _FUNCTIONS) for name in _statement_binds(s)}


def _from_stdlib(stmt):
    """Whether `stmt` imports names of a standard module. A def on another path
    is a fallback that does what such a name does, so it stands in for it."""
    return (stmt.module or "").split(".")[0] in sys.stdlib_module_names


def _unwrap_guarded_import(stmt, defs):
    """The `from` import a `try` holds alone, when it binds a name of `defs` or
    of a def in a handler and succeeds, so that no handler runs; else `stmt`."""
    if not isinstance(stmt, ast.Try) or len(stmt.body) > 1 or stmt.orelse or stmt.finalbody:
        return stmt
    node = stmt.body[0]
    if not isinstance(node, ast.ImportFrom):
        return stmt
    if not _from_stdlib(node):
        defs = defs | _def_names(ast.walk(stmt))
    if defs.isdisjoint(a.asname or a.name for a in node.names):
        return stmt
    module = _imported_module(node)
    return node if module and all(hasattr(module, a.name) for a in node.names) else stmt


def _is_star(stmt):
    return isinstance(stmt, ast.ImportFrom) and stmt.names[0].name == "*"


def _statement_binds(stmt):
    """The names a def or an import binds, when the converter can hold them
    under another name."""
    if isinstance(stmt, _FUNCTIONS):
        return [] if _keeps_its_name(stmt) else [stmt.name]
    if _is_star(stmt):
        return _star_names(stmt)
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return [a.asname or a.name for a in stmt.names if a.asname or "." not in a.name]
    return []


def _assigned_function(stmt, defs):
    """The name of `defs` that `stmt` binds again to a lambda or to a function
    of `defs` by an assignment, as `f = lambda: 5` or `f = g` (#12948)."""
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and getattr(stmt.targets[0], "id", None) in defs
            and (isinstance(stmt.value, ast.Lambda) or getattr(stmt.value, "id", None) in defs)):
        return [stmt.targets[0].id]
    return []


def _spell_out_stars(body):
    """List the names of a star import that binds one bound again later."""
    later = set()
    for stmt in reversed(body):
        names = _statement_binds(stmt)
        if _is_star(stmt) and not later.isdisjoint(names):
            stmt.names = [ast.copy_location(ast.alias(n), stmt.names[0]) for n in names]
        later.update(names)


def _imported_object(stmt, name):
    """What the import `stmt` binds `name` to, or `_RAISES` when it fails and so
    rebinds nothing."""
    source = next((a.name for a in stmt.names if (a.asname or a.name) == name), name)
    try:
        if isinstance(stmt, ast.Import):
            return importlib.import_module(source)
        return getattr(importlib.import_module("." * stmt.level + stmt.module), source)
    except (Exception, SystemExit):  # pylint: disable=broad-except
        return _RAISES


def _imports_rebind(imports, name):
    """Whether `imports` all succeed and bind `name` to different objects."""
    objects = {id(_imported_object(stmt, name)) for stmt in imports}
    return len(objects) > 1 and id(_RAISES) not in objects


def _shadow(stmt, name, renamed):
    """Have the def or import `stmt` no longer bind `name`. Return what a read
    of `name` becomes, and the import of the module itself that it goes through:
    the converter tells apart what two modules call `name` by the module read."""
    value = ast.Name(renamed, ast.Load())
    if isinstance(stmt, _FUNCTIONS):
        stmt.name = renamed
        return value, []
    alias = next(a for a in stmt.names if (a.asname or a.name) == name)
    if isinstance(stmt, ast.Import):
        alias.asname = renamed
        return value, []
    stmt.names.remove(alias)
    module = ast.copy_location(ast.Import([ast.alias(stmt.module, renamed)]), stmt)
    ast.fix_missing_locations(module)
    return ast.Attribute(value, alias.name, ast.Load()), [module]


def _scope_binds(node, name):
    """Whether `name` is local to the scope `node` opens, nested scopes aside."""
    if isinstance(node, _COMPREHENSIONS):
        nodes = [n for generator in node.generators for n in ast.walk(generator.target)]
    elif isinstance(node, ast.ClassDef):
        nodes = _own_scope_nodes(node)
    else:
        nodes = list(ast.iter_child_nodes(node.args))
        if not isinstance(node, ast.Lambda):
            nodes += _own_scope_nodes(node)
    return binding_sites(node, nodes)[name] > 0


def _split_reads(root, name):
    """The reads of `name` in `root` that run with it, and those in a function
    body, a generator or a class with its own `name`, which may not."""
    now, later = [], []

    def visit(node, reads):
        if isinstance(node, ast.Name) and node.id == name:
            reads.append(node)
        body = []
        if isinstance(node, _COMPREHENSIONS) and _scope_binds(node, name):
            visit(node.generators[0].iter, reads)
            return
        if isinstance(node, _FUNCTIONS + (ast.Lambda, )):
            body = node.body if isinstance(node.body, list) else [node.body]
            for child in [] if _scope_binds(node, name) else body:
                visit(child, later)
        elif isinstance(node, ast.GeneratorExp) or (isinstance(node, ast.ClassDef)
                                                    and _scope_binds(node, name)):
            reads = later
        for child in ast.iter_child_nodes(node):
            if child not in body:
                visit(child, reads)

    visit(root, now)
    return now, later


def _runs_no_function(stmt):
    if not isinstance(stmt, _FUNCTIONS):
        return all(isinstance(n, _QUIET) for n in ast.walk(stmt))
    defaults = [*stmt.args.defaults, *stmt.args.kw_defaults]
    annotations = [
        stmt.returns, *(a.annotation for a in ast.walk(stmt.args) if isinstance(a, ast.arg))
    ]
    return not stmt.decorator_list and all(
        isinstance(n, quiet)
        for exprs, quiet in ((defaults, _QUIET), (annotations, _QUIET_ANNOTATION))
        for e in exprs if e for n in ast.walk(e))


def _keeps_its_name(function):
    """Whether the converter gives a meaning to the name of `function`: that of
    an overload stub, or a prefix that makes any call of it a nondet value."""
    names = [getattr(d, "id", getattr(d, "attr", None)) for d in function.decorator_list]
    return "overload" in names or function.name.startswith("nondet_")


def _recursive_calls(function, name):
    """The calls `function`, the def of `name`, makes to itself, when `name` is
    read in no other way there and the body runs within the call."""
    reads = _split_reads(function, name)[1]
    direct = [n for stmt in function.body for n in _split_reads(stmt, name)[0]]
    runs_later = isinstance(function, ast.AsyncFunctionDef) or any(
        isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _own_scope_nodes(function))
    within = not runs_later and len(direct) == len(reads) and _all_called(function, reads)
    return reads if within else []


def _all_called(root, reads):
    called = {id(n.func) for n in ast.walk(root) if isinstance(n, ast.Call)}
    return all(id(read) in called for read in reads)


def _refuse_early_reads(body, name, sites, module_name):
    """Raise when a function that reads `name` may run before the last of
    `sites` binds it. The defaults and decorators of a def run first, its body
    does not."""
    rebinding = body[sites[-1]]
    header = copy.copy(rebinding)
    header.body = []
    stmts = [*body[:sites[-1]], header]
    if not any(
            _split_reads(stmt, name)[1] and not all(map(_runs_no_function, stmts[index:]))
            for index, stmt in enumerate(stmts)):
        return
    verb = ("defining" if isinstance(rebinding, _FUNCTIONS) else
            "assigning" if isinstance(rebinding, ast.Assign) else "importing")
    over = "a def" if isinstance(body[sites[-2]], _FUNCTIONS) else "an import"
    exc = NotImplementedError(f"{verb} '{name}' over {over} of that name, which a function that "
                              "may already have run reads, is not supported")
    attach_location(exc, rebinding, module_name)
    raise exc


class _ReplaceReads(ast.NodeTransformer):
    """Put a copy of `value` in place of each node of `reads`."""

    def __init__(self, reads, value):
        self.reads = set(map(id, reads))
        self.value = value

    def visit_Name(self, node):  # pylint: disable=invalid-name
        if id(node) not in self.reads:
            return node
        value = ast.copy_location(copy.deepcopy(self.value), node)
        return ast.fix_missing_locations(value)


def _plainly_called(body, reads):
    """Whether each of `reads` is the callee of a call that is neither called
    in turn nor a decorator."""
    nodes = [n for stmt in body for n in ast.walk(stmt)]
    chained = [n.func for n in nodes if isinstance(n, ast.Call)]
    chained += [d for n in nodes for d in getattr(n, "decorator_list", [])]
    chained = set(map(id, chained))
    callees = {id(n.func) for n in nodes if isinstance(n, ast.Call) and id(n) not in chained}
    return all(id(read) in callees for read in reads)


def _reads_through_module(stmt, name, only_called):
    """Whether the converter gives a read of the import `stmt` through its
    module the meaning of `name`. It does so for a module, a number and a
    called function of the program, but not for a class, a decorator, a
    function used as a value or a name of a modelled module."""
    value = _imported_object(stmt, name)
    if isinstance(stmt, ast.Import):
        origins = [getattr(value, "__name__", "")]
    else:
        origins = [stmt.module or "", getattr(value, "__module__", None) or ""]
    if any(origin.split(".")[0] in sys.stdlib_module_names for origin in origins):
        return False
    return (isinstance(stmt, ast.Import) or isinstance(value, (int, float))
            or (only_called and isinstance(value, FunctionType)))


def _can_shadow(body, name, sites):
    """Whether what the imports at `sites` but the last bind `name` to keeps its
    meaning under another name. An assignment rebinds only defs."""
    imports = [body[i] for i in sites[:-1] if not isinstance(body[i], _FUNCTIONS)]
    if imports and any(isinstance(body[i], ast.Assign) for i in sites):
        return False
    before = body[:sites[-1]]
    reads = [n for stmt in before for part in _split_reads(stmt, name) for n in part]
    reads += _split_reads(body[sites[-1]], name)[0]
    only_called = _plainly_called(body[:sites[-1] + 1], reads)
    return not reads or all(_reads_through_module(stmt, name, only_called) for stmt in imports)


def _unused_name(name, taken):
    renamed = f"{name}__esbmc_shadowed"
    while renamed in taken:
        renamed += "_"
    return renamed


def _rename_rebound(module, name, sites):
    """Rename what binds `name` at each index of `sites` but the last, which is
    that of the import or def that rebinds it. Return the imports this adds
    after the statement at an index."""
    body = module.body
    taken = binding_sites(module)
    added = {}
    for index, following in zip(sites, sites[1:]):
        renamed = _unused_name(name, taken)
        taken[renamed] += 1
        stmt = body[index]
        reads = [
            n for s in body[index + 1:following + 1] for n in _split_reads(s, name)[0]
            if not isinstance(n.ctx, ast.Store)
        ]
        # A def that is only called has returned by the time its name is rebound.
        if not getattr(stmt, "decorator_list", True) and _all_called(module, reads):
            reads += _recursive_calls(stmt, name)
        value, added[index] = _shadow(stmt, name, renamed)
        replace = _ReplaceReads(reads, value)
        for s in body[index:following + 1]:
            replace.visit(s)
    return added


def _module_bindings(module):
    """How many places bind each module-level name."""
    # These bind one from inside a nested scope.
    declarations = [
        getattr(n, "target", n) for n in ast.walk(module)
        if isinstance(n, (ast.Global, ast.NamedExpr))
    ]
    return binding_sites(module, [*_own_scope_nodes(module), *declarations])


def _rebound_names(module):
    """The indices of the statements that bind each name that defs and imports
    alone bind, more than once and to more than one object. The last may be an
    assignment of a function after defs."""
    body = module.body
    sites = defaultdict(list)
    defs = _def_names(body)
    for index, stmt in enumerate(body):
        for name in [*_statement_binds(stmt), *_assigned_function(stmt, defs)]:
            sites[name].append(index)
    bound = _module_bindings(module)
    for name, indices in sites.items():
        if len(indices) < 2 or bound[name] != sum(not _is_star(body[i]) for i in indices):
            continue
        imports = [body[i] for i in indices if not isinstance(body[i], _FUNCTIONS)]
        if len(imports) == len(indices) and not _imports_rebind(imports, name):
            continue
        # The converter runs a builtin class for an import of its name, def or not.
        if not (imports and isinstance(getattr(builtins, name, None), type)):
            yield name, indices


def _nested_imports(module):
    """Each `from` import below module level, after the function or module whose
    names it binds. The converter tells the module `import m` binds from a def."""
    for scope in ast.walk(module):
        if isinstance(scope, (ast.Module, *_FUNCTIONS)):
            for node in _own_scope_nodes(scope):
                if isinstance(node, ast.ImportFrom) and node not in module.body:
                    yield scope, node


def _reads_in(stmts, name):
    return [n for stmt in stmts for part in _split_reads(stmt, name) for n in part]


def _may_reach_read(module, scope, stmt, name):
    """Whether a read of `name` may mean what the import `stmt` in `scope` binds."""
    if any(isinstance(n, ast.Global) and name in n.names for n in _own_scope_nodes(scope)):
        scope = module
    start = 0
    if isinstance(scope, ast.Module):
        # What runs ahead of the import reads the def.
        start = next(i for i, s in enumerate(scope.body) if any(n is stmt for n in ast.walk(s)))
    return bool(
        _reads_in(scope.body[start:], name)
        or any(_split_reads(s, name)[1] for s in scope.body[:start]))


def _is_assigned(stmt, name):
    """Whether a module binds the function `stmt` imports as `name` by an
    assignment. The converter holds a variable apart from a def."""
    value = _imported_object(stmt, name)
    source = next(a.name for a in stmt.names if (a.asname or a.name) == name)
    return isinstance(value, FunctionType) and value.__name__ != source


def _shadow_nested_import(module, function, stmt, name):
    """Import what `stmt` binds `name` to in `function` under a name of its own.
    Return whether the converter then gives each read its meaning."""
    # It converts no import nested deeper.
    if (function not in module.body or not isinstance(function, ast.FunctionDef)
            or stmt not in function.body or stmt.level):
        return False
    nodes = [*ast.walk(function.args), *_own_scope_nodes(function)]
    index = function.body.index(stmt)
    after = function.body[index + 1:]
    reads = _reads_in(after, name)
    if binding_sites(function, nodes)[name] == 1 and _is_assigned(stmt, name):
        return True
    if (binding_sites(function, nodes)[name] != 1 or hasattr(builtins, name)
            or len(reads) != len(_reads_in(function.body, name))
            or not _reads_through_module(stmt, name, _plainly_called(after, reads))):
        return False
    value, added = _shadow(stmt, name, _unused_name(name, binding_sites(module)))
    replace = _ReplaceReads(reads, value)
    for s in after:
        replace.visit(s)
    function.body[index:index + 1] = [s for s in (stmt, *added) if s.names]
    return True


def _shadow_nested_imports(module, module_name):
    """Keep an import below module level apart from a def of the module, which
    the converter would run in its place."""
    top, every = _def_names(module.body), _def_names(_own_scope_nodes(module))
    for scope, stmt in list(_nested_imports(module)):
        # A relative import may fail for want of a package, and so run a fallback.
        defs = top if _from_stdlib(stmt) or stmt.level else every | _def_names(
            _own_scope_nodes(scope))
        for name in [n for n in _statement_binds(stmt) if n in defs]:
            fails = not stmt.level and _imported_object(stmt, name) is _RAISES
            if (fails or not _may_reach_read(module, scope, stmt, name)
                    or _shadow_nested_import(module, scope, stmt, name)):
                continue
            exc = NotImplementedError(
                f"importing '{name}' here, over a def of that name in the module, is not supported")
            attach_location(exc, stmt, module_name)
            raise exc


def rename_rebound_defs(module, module_name):
    """Keep a def or an import apart from those that rebind its name."""
    defs = _def_names(module.body)
    for scope in ast.walk(module):
        if isinstance(scope, (ast.Module, *_FUNCTIONS)):
            scope.body = [_unwrap_guarded_import(stmt, defs) for stmt in scope.body]
    _spell_out_stars(module.body)
    added = defaultdict(list)
    for name, indices in list(_rebound_names(module)):
        if any(getattr(module.body[i], "level", 0) for i in indices[:-1]):
            continue
        if not _can_shadow(module.body, name, indices):
            continue
        for index, imports in _rename_rebound(module, name, indices).items():
            added[index] += imports
        _refuse_early_reads(module.body, name, indices, module_name)
    module.body = [
        s for index, stmt in enumerate(module.body) for s in (stmt, *added[index])
        if getattr(s, "names", True)
    ]
    _shadow_nested_imports(module, module_name)
