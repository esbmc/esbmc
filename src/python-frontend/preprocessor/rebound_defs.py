"""Give a def that a later import or def rebinds a name of its own (#12870,
#12895).

The converter holds one function per module-level name: the first def, which
also hides an import of that name wherever the import stands. A def that is
rebound is renamed here, with the reads that run before the statement that
rebinds it. The body of a function runs later, so a read there means the last
binding.
"""

# pylint: disable=missing-function-docstring

import ast
import builtins
import copy
import importlib

from preprocessor.binding_sites import binding_sites
from preprocessor.rejection import attach_location
from preprocessor.unbound_locals import _own_scope_nodes

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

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


def _star_binds(module, name):
    public = getattr(module, "__all__", None)
    return hasattr(module, name) and (name in public if public is not None else name[0] != "_")


def _unwrap_guarded_import(stmt, defs):
    """The `from` import a `try` holds alone, when it binds a name of `defs`
    and succeeds, so that no handler runs; else `stmt`."""
    if not isinstance(stmt, ast.Try) or len(stmt.body) > 1 or stmt.orelse or stmt.finalbody:
        return stmt
    node = stmt.body[0]
    if not isinstance(node, ast.ImportFrom) or not any(
        (a.asname or a.name) in defs for a in node.names):
        return stmt
    module = _imported_module(node)
    return node if module and all(hasattr(module, a.name) for a in node.names) else stmt


def _import_binds(stmt, name):
    if not isinstance(stmt, ast.ImportFrom):
        return False
    if stmt.names[0].name == "*":
        module = _imported_module(stmt)
        return module is not None and _star_binds(module, name)
    return any((a.asname or a.name) == name for a in stmt.names)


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


def _may_read_early(body, name, last):
    """Whether a function that reads `name` may run before `body[last]` binds
    it. The defaults and decorators of a def run first, its body does not."""
    header = copy.copy(body[last])
    header.body = []
    stmts = [*body[:last], header]
    return any(
        _split_reads(stmt, name)[1] and not all(map(_runs_no_function, stmts[index:]))
        for index, stmt in enumerate(stmts))


def _rename_defs(module, name, sites, module_name):
    """Rename the defs of `name`, at each index of `sites` but the last, which
    is that of the import or def that rebinds them."""
    body = module.body
    last = sites[-1]
    taken = binding_sites(module)
    for index, following in zip(sites, sites[1:]):
        renamed = f"{name}__esbmc_shadowed"
        while renamed in taken:
            renamed += "_"
        taken[renamed] += 1
        function = body[index]
        reads = [n for stmt in body[index + 1:following + 1] for n in _split_reads(stmt, name)[0]]
        # A def that is only called has returned by the time its name is rebound.
        if not function.decorator_list and _all_called(module, reads):
            reads += _recursive_calls(function, name)
        for read in reads:
            read.id = renamed
        function.name = renamed
    if _may_read_early(body, name, last):
        verb = "defining" if isinstance(body[last], _FUNCTIONS) else "importing"
        exc = NotImplementedError(
            f"{verb} '{name}' over a def of that name, which a function that may "
            "already have run reads, is not supported")
        attach_location(exc, body[last], module_name)
        raise exc


def rename_rebound_defs(module, module_name):
    """Keep a def apart from the one `from` import, or the defs, that rebind
    its name."""
    defs = {}
    for index, stmt in enumerate(module.body):
        if isinstance(stmt, _FUNCTIONS) and not _keeps_its_name(stmt):
            defs.setdefault(stmt.name, []).append(index)
    module.body = [_unwrap_guarded_import(stmt, defs) for stmt in module.body]
    # These bind a module-level name from inside a nested scope.
    declarations = [
        getattr(n, "target", n) for n in ast.walk(module)
        if isinstance(n, (ast.Global, ast.NamedExpr))
    ]
    bound = binding_sites(module, [*_own_scope_nodes(module), *declarations])
    for name, sites in defs.items():
        imports = [i for i, stmt in enumerate(module.body) if _import_binds(stmt, name)]
        # The converter runs the builtin for an import of its name, def or not.
        supported_imports = int(not hasattr(builtins, name))
        if len(imports) > supported_imports or min(imports, default=sites[-1]) < sites[-1]:
            continue
        named = sum(module.body[i].names[0].name != "*" for i in imports)
        sites += imports
        if len(sites) > 1 and bound[name] == len(sites) - len(imports) + named:
            _rename_defs(module, name, sites, module_name)
