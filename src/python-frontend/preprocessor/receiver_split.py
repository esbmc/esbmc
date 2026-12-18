"""Split the module where a name is bound to instances of different classes (#10351).

A name holds one C type, so receiver_classes refuses a method call, an
attribute read, a store or a pass of a name that holds instances of different
classes on different paths. When the entry module binds such a name in the
branches of a module-level `if`, or by a conditional expression assigned to
it at module level, this pass copies the rest of the module into each branch,
as function_value_dispatch does for a call through a function value. Each
branch renames the names it binds, so each copy of the name holds instances of
one class and each value computed from it has that branch's type.

The module is left as it was, and the refusal stands, in these cases:

- the split does not clear the refusal
- a copy of the name is stored or read other than as the receiver of an
  attribute, by isinstance, type or hasattr, in an identity test, to copy it
  to another name or as a positional argument of a receiver function, a
  module-level function that reads each parameter only in those ways but the
  copy
- the branches call anything but a builtin, a class, a method with no
  arguments or a function that calls only builtins, since a lambda or a
  decorated function would see values of each branch's type
- a branch would rename a name that code before the branch reads or binds
- a branch defines a function, class or lambda, imports, declares a name
  global or reads names by reflection
- the module would need more than 32 copies
"""

import ast
import builtins
import copy
import itertools
import re

from preprocessor.binding_sites import binding_sites
from preprocessor.function_value_dispatch import _NESTED, _UNCOPYABLE, _visible_names
from preprocessor.function_value_types import _REFLECTIVE
from preprocessor.receiver_classes import (_module_classes, _own_nodes, _scope_blocks,
                                           _scope_receivers, refuse_path_dependent_receivers)
from preprocessor.unbound_locals import _located

_CAP = 32
_PREFIX = "_esbmc_rs"
_INSPECTORS = {"isinstance", "type", "hasattr"}


class _Refused(Exception):
    pass


def _refused(module, module_name):
    try:
        refuse_path_dependent_receivers(copy.deepcopy(module), module_name)
    except NotImplementedError:
        return True
    return False


def _as_if(target, value):
    """`target = value` with each conditional expression of `value` spelt as an `if`."""
    if not isinstance(value, ast.IfExp):
        return [ast.Assign(targets=[copy.deepcopy(target)], value=value)]
    return [
        ast.If(test=value.test,
               body=_as_if(target, value.body),
               orelse=_as_if(target, value.orelse))
    ]


def _base(name):
    """`name` without the prefix a branch gave it."""
    return re.sub(rf"^{_PREFIX}\d+_", "", name)


def _conditional_binding(stmt, receivers):
    """The `if` spelling of `stmt` when it assigns a conditional expression to a receiver."""
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name) and _base(stmt.targets[0].id) in receivers
            and isinstance(stmt.value, ast.IfExp)):
        return _located(_as_if(stmt.targets[0], stmt.value), stmt)[0]
    return stmt


def _rebind_targets(stmt):
    """The ids of the names `stmt` rebinds by `_str_rebind`, which need no split
    of their own."""
    return {
        id(n.targets[0])
        for n in _own_nodes([stmt]) if isinstance(n, ast.Assign) and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name) and _str_rebind(n.targets[0].id, n.value)
    }


def _binds(stmt, names):
    rebinds = _rebind_targets(stmt)
    return any(
        isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load) and _base(n.id) in names
        and id(n) not in rebinds for n in _own_nodes([stmt]))


def _stored(arm):
    """The names `arm` binds, or _Refused when it binds one other than by a plain name."""
    stored = set()
    for node in (n for s in arm for n in ast.walk(s)):
        if isinstance(node, _UNCOPYABLE):
            raise _Refused
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _REFLECTIVE | {"dir"}):
            raise _Refused
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            stored.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            stored.add(node.name)
    return stored


def _bound_first(arm, name):
    """Whether `arm` assigns `name` before it reads it."""
    for stmt in arm:
        if not any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(stmt)):
            continue
        target = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else (
            stmt.target if isinstance(stmt, ast.AnnAssign) else None)
        return (isinstance(target, ast.Name) and target.id == name and stmt.value is not None
                and not any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(stmt.value)))
    return True


def _nested_reads(root):
    """The names the functions, lambdas and classes of `root` read from outside."""
    reads = set()
    for scope in ast.walk(root):
        if scope is root or not isinstance(
                scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        names = {n.id for n in ast.walk(scope) if isinstance(n, ast.Name)}
        if not isinstance(scope, ast.ClassDef):
            declared = {
                n
                for g in ast.walk(scope) if isinstance(g, (ast.Global, ast.Nonlocal))
                for n in g.names
            }
            names -= (_stored(scope.body if isinstance(scope.body, list) else [])
                      | {a.arg
                         for a in ast.walk(scope.args) if isinstance(a, ast.arg)}) - declared
        reads |= names
    return reads


class _Splitter:

    def __init__(self, receivers, nested=frozenset()):
        self.receivers = receivers
        self.nested = nested
        self.arms = itertools.count(1)

    def block(self, stmts, before):
        """`stmts` split at its first `if` that binds a receiver.

        `before` holds the names that the code before `stmts` reads or binds.
        """
        for i, stmt in enumerate(stmts):
            stmt = _conditional_binding(stmt, self.receivers)
            if isinstance(stmt, ast.If) and _binds(stmt, self.receivers):
                before = before | _visible_names(stmts[:i] + [stmt.test])
                return stmts[:i] + [self._split(stmt, stmts[i + 1:], before)]
        return stmts

    def _split(self, stmt, rest, before):
        branches = []
        for branch in (stmt.body, stmt.orelse):
            arm = branch + copy.deepcopy(rest)
            self._rename(arm, before)
            branches.append(self.block(arm, before))
        return ast.copy_location(ast.If(test=stmt.test, body=branches[0], orelse=branches[1]), stmt)

    def _rename(self, arm, before):
        stored = _stored(arm)
        number = next(self.arms)
        # A name bound before the `if` can take a copy in an arm that binds it
        # before reading it, when no function reads it as a global.
        if number > _CAP or any(n in self.nested or not _bound_first(arm, n)
                                for n in stored & before):
            raise _Refused
        for node in (n for s in arm for n in ast.walk(s)):
            if isinstance(node, ast.Name) and node.id in stored:
                node.id = self._renamed(node.id, number)
            elif isinstance(node, ast.ExceptHandler) and node.name in stored:
                node.name = self._renamed(node.name, number)

    @staticmethod
    def _renamed(name, number):
        return f"{_PREFIX}{number}_{_base(name)}"


def _inspected(node, parent):
    """Whether `parent` reads `node` as the receiver of an attribute, by
    isinstance, type or hasattr, in an identity test, or to copy it to a name."""
    if isinstance(parent, ast.Attribute):
        return True
    if isinstance(parent, ast.Call):
        return (isinstance(parent.func, ast.Name) and parent.func.id in _INSPECTORS
                and node in parent.args)
    if isinstance(parent, ast.Compare):
        return all(isinstance(op, (ast.Is, ast.IsNot)) for op in parent.ops)
    return (isinstance(parent, ast.Assign) and len(parent.targets) == 1
            and isinstance(parent.targets[0], ast.Name))


def _copies(module, receivers):
    """The names of the split module that hold a copy of a receiver, directly
    or through a copy to another name."""
    copies = {
        n.id
        for n in ast.walk(module)
        if isinstance(n, ast.Name) and n.id.startswith(_PREFIX) and _base(n.id) in receivers
    }
    pairs = [(n.targets[0].id, n.value.id) for n in ast.walk(module)
             if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Name)]
    changed = True
    while changed:
        found = {target for target, value in pairs if value in copies}
        changed = not found <= copies
        copies |= found
    return copies


def _receiver_functions(module, bound):
    """The module-level functions that are undecorated, define nothing and
    read each parameter only as `_inspected` allows but a copy. The annotator
    converts such a function again for each class its call sites pass."""
    found = set()
    for fn in module.body:
        if (not isinstance(fn, ast.FunctionDef) or fn.decorator_list or bound[fn.name] != 1 or any(
                isinstance(n, _NESTED + (ast.Global, ast.Nonlocal))
                for n in ast.walk(fn) if n is not fn)):
            continue
        params = {a.arg for a in fn.args.posonlyargs + fn.args.args}
        if all(
                _inspected(node, parent) and not isinstance(parent, ast.Assign)
                for parent in ast.walk(fn) for node in ast.iter_child_nodes(parent)
                if isinstance(node, ast.Name) and node.id in params):
            found.add(fn.name)
    return found


def _passes_receiver(module, receivers):
    """Whether the split module reads a copy of a receiver other than as
    `_inspected` allows or as a positional argument of a receiver function
    for an unannotated parameter. A parameter or an attribute would then hold
    instances of different classes, which the split does not separate; the
    annotator keeps an annotation instead of copying the function per class."""
    copies = _copies(module, receivers)
    functions = _receiver_functions(module, binding_sites(module))
    open_params = {
        (fn.name, i): a.annotation is None
        for fn in module.body if isinstance(fn, ast.FunctionDef)
        for i, a in enumerate(fn.args.posonlyargs + fn.args.args)
    }
    return any(
        isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in copies
        and not _inspected(node, parent)
        and not (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name)
                 and parent.func.id in functions and node in parent.args and open_params.get(
                     (parent.func.id, parent.args.index(node)))) for parent in ast.walk(module)
        for node in ast.iter_child_nodes(parent))


def _is_builtin_call(call, bound):
    """Whether `call` calls a builtin or a `nondet_` intrinsic the module does
    not rebind, or a function of `_sv_verifier`."""
    func = call.func
    if isinstance(func, ast.Name):
        return func.id not in bound and (hasattr(builtins, func.id)
                                         or func.id.startswith("nondet_"))
    return isinstance(func, ast.Attribute) and isinstance(
        func.value, ast.Name) and func.value.id == "_sv_verifier"


def _plain_functions(module, bound):
    """The module-level functions that are undecorated, define nothing and
    call only builtins and `_sv_verifier`. The converter converts such a
    function again for arguments of other types."""
    return {
        fn.name
        for fn in module.body if isinstance(fn, ast.FunctionDef) and not fn.decorator_list
        and bound[fn.name] == 1 and not any(
            isinstance(n, _NESTED + (ast.Yield, ast.YieldFrom))
            for n in ast.walk(fn) if n is not fn) and all(
                _is_builtin_call(n, bound) for n in ast.walk(fn) if isinstance(n, ast.Call))
    }


def _bound_methods(module, copies):
    """The names bound to a method of a copy of a receiver."""
    return {
        n.targets[0].id
        for n in ast.walk(module) if isinstance(n, ast.Assign) and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Attribute)
        and isinstance(n.value.value, ast.Name) and n.value.value.id in copies
    }


def _calls_known(module, classes, receivers, split=None):
    """Whether every call in `split`, by default the split statement of
    `module`, is of a builtin,
    `_sv_verifier`, a plain or receiver function, a class of `classes` or a
    method with no arguments. A lambda, a decorated function or a function value has one body
    for every call, so the split must not call one with values of each
    branch's type."""
    bound = binding_sites(module)
    plain = _plain_functions(module, bound) | _receiver_functions(module, bound) | set(classes)
    methods = _bound_methods(module, _copies(module, receivers))
    return all(
        _is_builtin_call(n, bound) or isinstance(n.func, ast.Name) and n.func.id in plain
        or not (n.args or n.keywords) and
        (isinstance(n.func, ast.Attribute) or isinstance(n.func, ast.Name) and n.func.id in methods)
        for n in _own_nodes(module.body[-1:] if split is None else split)
        if isinstance(n, ast.Call))


def _from_imported(module):
    """The dotted names a top-level `from m import x` may bind as modules."""
    return [
        f"{s.module}.{a.name}" for s in module.body
        if isinstance(s, ast.ImportFrom) and s.module and not s.level for a in s.names
    ]


def _distinct_imports(module):
    """Per name a top-level `import` binds and nothing else does, the module
    it binds; empty unless every import of `module` binds a module no other
    binds, so that two such names are one module only when they are one name.
    `from pkg import sub` may bind the module `pkg.sub`."""
    sites = binding_sites(module)
    imports = [a for s in module.body if isinstance(s, ast.Import) for a in s.names]
    names = {
        a.asname or a.name.split(".")[0]: a.name if a.asname else a.name.split(".")[0]
        for a in imports
    }
    bound = list(names.values()) + _from_imported(module)
    if len(set(bound)) != len(bound) or any(sites[name] != 1 for name in names):
        return {}
    return names


def _module_leaves(value, modules):
    """The names of `modules` that `value`, a name or a conditional of names,
    may evaluate to; None for anything else."""
    if isinstance(value, ast.Name):
        return {value.id} if value.id in modules else None
    if isinstance(value, ast.IfExp):
        body, orelse = _module_leaves(value.body, modules), _module_leaves(value.orelse, modules)
        return None if body is None or orelse is None else body | orelse
    return None


def _module_holders(module, modules):
    """The module-level names bound only to one of several `modules`."""
    sites = binding_sites(module)
    found = {}
    for node in _own_nodes(module.body):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            leaves = _module_leaves(node.value, modules)
            found.setdefault(node.targets[0].id, []).append(leaves)
    return {
        name
        for name, leaves in found.items()
        if None not in leaves and len(set().union(*leaves)) > 1 and sites[name] == len(leaves)
    }


def _held_modules(candidate, modules):
    """Per copy of a holder in the split `candidate`, the module its one
    binding assigns, when that binding opens its block and so runs before
    every read of the copy; each such binding becomes `pass`."""
    sites = binding_sites(candidate)
    held = {}
    for block in _scope_blocks(candidate.body):
        first = block[0] if block else None
        if (isinstance(first, ast.Assign) and len(first.targets) == 1
                and isinstance(first.targets[0], ast.Name)
                and first.targets[0].id.startswith(_PREFIX) and isinstance(first.value, ast.Name)
                and first.value.id in modules and sites[first.targets[0].id] == 1):
            held[first.targets[0].id] = first.value.id
            block[0] = ast.copy_location(ast.Pass(), first)
    return held


class _ModuleReads(ast.NodeTransformer):
    """Read each held copy as its module, and decide identity tests between
    modules, which are the same module only when they are the same name."""

    def __init__(self, held, modules):
        self.held = held
        self.modules = modules

    def visit_Name(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if isinstance(node.ctx, ast.Load) and node.id in self.held:
            return ast.copy_location(ast.Name(id=self.held[node.id], ctx=ast.Load()), node)
        return node

    def visit_Compare(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        self.generic_visit(node)
        sides = [node.left] + node.comparators
        if not (len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot))
                and all(isinstance(s, ast.Name) and s.id in self.modules for s in sides)):
            return node
        same = sides[0].id == sides[1].id
        return ast.copy_location(ast.Constant(same == isinstance(node.ops[0], ast.Is)), node)


def _module_reads_only(module, holders, modules):
    """Whether every read of a holder is the object of an attribute read or a
    side of an `is` or `is not` test with one of `modules`."""
    for parent in ast.walk(module):
        for node in ast.iter_child_nodes(parent):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                    and node.id in holders):
                continue
            if isinstance(parent, ast.Attribute):
                continue
            sides = [parent.left] + parent.comparators if isinstance(parent, ast.Compare) else []
            if not (len(sides) == 2 and isinstance(parent.ops[0], (ast.Is, ast.IsNot)) and all(
                    isinstance(s, ast.Name) and (s.id in modules or s.id in holders)
                    for s in sides)):
                return False
    return True


def _split_module_holders(module, module_name, classes):
    """Split the entry module where it binds a name to one of several
    imported modules, and read each copy as its module (#10379). The
    converter holds no module in a variable."""
    modules = _distinct_imports(module)
    holders = _module_holders(module, modules)
    if not holders or not _module_reads_only(module, holders, modules):
        return
    candidate = copy.deepcopy(module)
    try:
        candidate.body = _Splitter(holders).block(candidate.body, frozenset())
    except _Refused:
        return
    held = _held_modules(candidate, modules)
    _ModuleReads(held, modules).visit(candidate)
    ast.fix_missing_locations(candidate)
    if (any(
            isinstance(n, ast.Name) and n.id.startswith(_PREFIX) and _base(n.id) in holders
            for n in ast.walk(candidate)) or not _calls_known(candidate, classes, set())
            or _refused(candidate, module_name)):
        return
    module.body = candidate.body


def _binop_kinds(value, left, right):
    """The kinds of `left op right` on single int or float kinds, or None.
    `**` keeps an int only for a non-negative constant exponent."""
    if not (left and right and len(left) == len(right) == 1 and left | right <= {"int", "float"}):
        return None
    op = value.op
    if isinstance(op, ast.Div):
        return {"float"}
    if isinstance(op, ast.Pow) and not (isinstance(value.right, ast.Constant) and isinstance(
            value.right.value, int) and value.right.value >= 0):
        return None
    if not isinstance(op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow)):
        return None
    return {"float"} if "float" in left | right else {"int"}


def _kinds(value, known, returns):
    """The builtin types `value` may evaluate to, or None when not known here.
    `known` holds the types of names bound only to values of known types, and
    `returns` the types of what functions return."""
    if isinstance(value, ast.Constant):
        return {type(value.value).__name__}
    if isinstance(value, ast.Name):
        return known.get(value.id)
    if isinstance(value, ast.IfExp):
        body, orelse = _kinds(value.body, known, returns), _kinds(value.orelse, known, returns)
        return None if body is None or orelse is None else body | orelse
    if isinstance(value, ast.BinOp):
        return _binop_kinds(value, _kinds(value.left, known, returns),
                            _kinds(value.right, known, returns))
    return _call_kinds(value, returns) if isinstance(value, ast.Call) else None


def _call_kinds(value, returns):
    """The builtin types the call `value` returns, or None when not known."""
    name = getattr(value.func, "id", None) or getattr(value.func, "attr", "")
    if isinstance(value.func, ast.Name) and name in returns:
        return returns[name]
    if isinstance(value.func, ast.Attribute) and isinstance(value.func.value, ast.Name):
        qualified = f"{value.func.value.id}.{name}"
        if qualified in returns:
            return returns[qualified]
    if isinstance(value.func, ast.Name) and name in ("int", "float"):
        return {name}
    if name in ("nondet_int", "nondet_float"):
        return {name[len("nondet_"):]}
    return None


def _param_kinds(fn):
    """The kinds of the parameters of `fn` annotated `int` or `float` that its
    body never rebinds, when it defines no function whose returns `ast.walk`
    would mix with its own. The frontend refuses a float passed to an int
    parameter (#8417)."""
    nodes = list(ast.walk(fn))[1:]
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) for n in nodes):
        return {}
    stored = {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    return {
        a.arg: {a.annotation.id}
        for a in fn.args.args if isinstance(a.annotation, ast.Name) and a.annotation.id in (
            "int", "float") and a.arg not in stored
    }


def _return_kinds(module):
    """The builtin types each plain function returns, when it ends in a
    `return` and every `return` in it gives a value of known type."""
    plain = _plain_functions(module, binding_sites(module))
    returns = {}
    for fn in module.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in plain and isinstance(
                fn.body[-1], ast.Return):
            params = _param_kinds(fn)
            kinds = [
                _kinds(r.value, params, {}) if r.value else None for r in ast.walk(fn)
                if isinstance(r, ast.Return)
            ]
            if None not in kinds:
                returns[fn.name] = set().union(*kinds)
    return returns


# What the `random` functions that the operational model types return.
_RANDOM_KINDS = {
    "randint": {"int"},
    "randrange": {"int"},
    "getrandbits": {"int"},
    "random": {"float"},
    "uniform": {"float"},
}


def _random_kinds(module):
    """The kinds `random.f()` returns, by qualified name, when only an
    `import random` binds `random`."""
    imported = any(
        isinstance(s, ast.Import) and any(a.name == "random" and a.asname is None for a in s.names)
        for s in module.body)
    if not imported or binding_sites(module)["random"] != 1:
        return {}
    return {f"random.{name}": kinds for name, kinds in _RANDOM_KINDS.items()}


# The str methods that return a str.
_STR_TO_STR = {
    "capitalize", "casefold", "center", "expandtabs", "ljust", "lower", "lstrip", "replace",
    "rjust", "rstrip", "strip", "swapcase", "title", "upper", "zfill"
}


def _str_rebind(name, value):
    """Whether `value` is `name.m(...)` for a str method `m` that returns a str.
    It keeps `name` a str, and raises AttributeError where it holds an int."""
    return (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name) and value.func.value.id == name
            and value.func.attr in _STR_TO_STR)


def _number_kinds(module):
    """The builtin types of each module-level name bound only to values of
    known types, through at most one copy to another name. A str method that
    rebinds a name that may hold a str adds no type (#10344)."""
    bindings, rebound = {}, set()
    for node in _own_nodes(module.body):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bindings.setdefault(node.id, [])
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            if _str_rebind(node.targets[0].id, node.value):
                rebound.add(node.targets[0].id)
            else:
                bindings.setdefault(node.targets[0].id, []).append(node.value)
    returns = _return_kinds(module) | _random_kinds(module)
    known = {}
    for _ in range(2):
        known = {
            name: set().union(*kinds)
            for name, values in bindings.items()
            for kinds in [[_kinds(v, known, returns) for v in values]]
            if values and None not in kinds and (name not in rebound or {"str"} in kinds)
        }
    return known


def _names_of_kinds(module, kinds):
    """The module-level names bound to values of each of `kinds` on some
    paths, all by one top-level statement. A binding outside it would stay on
    the module's own path, where the converter gives each binding its own
    symbol. A later str method rebinding is copied into the arms with the rest
    of the module, so it does not count."""
    statements = {}
    for stmt in module.body:
        rebinds = _rebind_targets(stmt)
        for node in _own_nodes([stmt]):
            if (isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
                    and id(node) not in rebinds):
                statements.setdefault(node.id, set()).add(id(stmt))
    return {
        name
        for name, found in _number_kinds(module).items()
        if found == kinds and len(statements[name]) == 1
    }


def _int_or_str_receivers(module):
    """The names of `_names_of_kinds` bound to an int or a str that a method
    is called on. The str model a method runs on the tagged payload cannot
    tell the paths apart after the join, so it is not bounded (#10344)."""
    called = {
        n.func.value.id
        for n in ast.walk(module) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
    }
    return _names_of_kinds(module, {"int", "str"}) & called


def _reads_only_own_names(fn):
    """Whether `fn` reads no name but its own parameters and locals and the
    builtins, so that it cannot see a copy of a split name."""
    own = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
    own |= {
        n.id
        for n in ast.walk(fn) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
    }
    return all(n.id in own or hasattr(builtins, n.id) for n in ast.walk(fn)
               if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))


def _closed_functions(module, bound):
    """The plain functions of `module` that read only their own names."""
    plain = _plain_functions(module, bound)
    return {
        fn.name
        for fn in module.body
        if isinstance(fn, ast.FunctionDef) and fn.name in plain and _reads_only_own_names(fn)
    }


# The nodes of a lambda body whose result type follows from its parameter types alone. A
# conditional, a call or `**` may give an int or a float for the same parameter types.
_NUMERIC_NODES = (ast.Name, ast.Load, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Add,
                  ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd, ast.Eq,
                  ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _numeric_lambda(lam):
    """Whether `lam` computes only arithmetic and comparisons of its own
    parameters and of number literals."""
    params = {a.arg for a in ast.walk(lam.args) if isinstance(a, ast.arg)}
    return not lam.args.defaults and all(
        isinstance(n, _NUMERIC_NODES) and (not isinstance(n, ast.Name) or n.id in params) and
        (not isinstance(n, ast.Constant) or type(n.value) in (int, float))
        for n in ast.walk(lam.body))


def _numeric_lambdas(module, bound):
    """The module-level names bound only to one lambda that `_numeric_lambda`
    accepts. The converter converts such a lambda again for each call that
    passes an int where it takes a float, so each copy of a split name gets
    a result of its own type. A parameter named like the lambda binds only
    inside it."""
    found = set()
    for stmt in module.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Lambda)
                and _numeric_lambda(stmt.value)):
            continue
        name = stmt.targets[0].id
        own = sum(isinstance(a, ast.arg) and a.arg == name for a in ast.walk(stmt.value.args))
        if bound[name] == 1 + own:
            found.add(name)
    return found


def _calls_nothing_split(call, bound, closed, lambdas, randoms):
    """Whether `call` calls a builtin, `_sv_verifier`, a `random` function of
    `randoms`, a function of `closed` with arguments that name no copy, or a
    lambda of `lambdas` with positional arguments, so that it sees no copy of
    a split name but those it is passed. The converter converts a function
    once, so it would take two copies as one parameter."""
    if _is_builtin_call(call, bound):
        return True
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        return f"{call.func.value.id}.{call.func.attr}" in randoms
    if not isinstance(call.func, ast.Name) or call.keywords:
        return False
    if call.func.id in lambdas:
        return not any(isinstance(a, ast.Starred) for a in call.args)
    return call.func.id in closed and not any(
        isinstance(n, ast.Starred) or isinstance(n, ast.Name) and n.id.startswith(_PREFIX)
        for a in call.args for n in ast.walk(a))


def _numbers_only(module, receivers):
    """Whether the split statement of `module` calls only builtins,
    `_sv_verifier`, the typed `random` functions, lambdas of
    `_numeric_lambdas` and, with no arguments, plain functions that read only
    their own names, besides methods of the copies of `receivers`, stores
    only into names and tests identity only between `type()` results.
    Anything else may see the copies as one value or one parameter."""
    bound = binding_sites(module)
    closed = _closed_functions(module, bound)
    lambdas = _numeric_lambdas(module, bound)
    randoms = _random_kinds(module)
    for node in _own_nodes(module.body[-1:]):
        receiver = getattr(getattr(node, "func", None), "value", None)
        if isinstance(receiver, ast.Name) and _base(receiver.id) in receivers:
            continue
        if isinstance(node,
                      ast.Call) and not _calls_nothing_split(node, bound, closed, lambdas, randoms):
            return False
        if isinstance(node, (ast.Attribute, ast.Subscript)) and not isinstance(node.ctx, ast.Load):
            return False
        if isinstance(node, ast.Compare) and any(
                isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops) and not all(
                    isinstance(e, ast.Call) and getattr(e.func, "id", None) == "type"
                    for e in [node.left] + node.comparators):
            return False
    return True


def _split(module, names):
    """`module` split at the first `if` that binds one of `names`, or None."""
    candidate = copy.deepcopy(module)
    try:
        candidate.body = _Splitter(names,
                                   _nested_reads(candidate)).block(candidate.body, frozenset())
    except _Refused:
        return None
    return ast.fix_missing_locations(candidate)


def _is_float(value):
    return _kinds(value, {}, {}) == {"float"} or (isinstance(value, ast.BinOp)
                                                  and isinstance(value.op, ast.Div))


def _float_or_other_names(stmt):
    """The names both arms of the `if` `stmt` assign directly, one a float and
    the other a value not known to be one."""
    if not isinstance(stmt, ast.If):
        return set()
    arms = [{
        s.targets[0].id: s.value
        for s in arm
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
    } for arm in (stmt.body, stmt.orelse)]
    return {
        n
        for n in arms[0].keys() & arms[1].keys() if _is_float(arms[0][n]) != _is_float(arms[1][n])
    }


def _split_function_locals(module):
    """Copy the rest of a module-level function's body into each arm of an
    `if` whose arms bind a local to a float on one path and to another value
    on the other, renaming what each arm binds, so each copy of the local holds
    one type (#8973)."""
    for fn in module.body:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list or any(
                isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(fn)):
            continue
        names = set().union(*(_float_or_other_names(s) for s in fn.body))
        if not names:
            continue
        args = fn.args
        params = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        params |= {a.arg for a in (args.vararg, args.kwarg) if a}
        try:
            fn.body = _Splitter(names, _nested_reads(fn)).block(copy.deepcopy(fn.body),
                                                                frozenset(params))
        except _Refused:
            continue
        ast.fix_missing_locations(fn)


def _class_union_members(annotation):
    """The names `Union[A, B]` or `A | B` lists, else an empty list."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        left, right = (_class_union_members(side) for side in (annotation.left, annotation.right))
        return left + right if left and right else []
    if isinstance(annotation, ast.Name):
        return [annotation.id]
    if (isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name)
            and annotation.value.id == "Union" and isinstance(annotation.slice, ast.Tuple)):
        members = [_class_union_members(e) for e in annotation.slice.elts]
        return sum(members, []) if all(len(m) == 1 for m in members) else []
    return []


def _unannotate_class_unions(module, classes):
    """Drop each annotation of a parameter or an assigned name that is a union
    of classes of `classes`, which the annotator would keep for every class a
    split passes."""

    def is_union(annotation):
        members = _class_union_members(annotation)
        return len(members) > 1 and set(members) <= set(classes)

    for node in ast.walk(module):
        if isinstance(node, ast.arg) and is_union(node.annotation):
            node.annotation = None
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if isinstance(stmts, list):
                stmts[:] = [
                    ast.copy_location(ast.Assign(targets=[s.target], value=s.value), s)
                    if isinstance(s, ast.AnnAssign) and s.value is not None
                    and is_union(s.annotation) else s for s in stmts
                ]


def _split_function_receivers(module, module_name, classes, returns):
    """Split each module-level function where it binds a local to instances of
    different classes, as the module is split, when that clears the refusal."""
    candidate = copy.deepcopy(module)
    receivers, splits = set(), []
    for fn in candidate.body:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
            continue
        names = set(_scope_receivers(fn, candidate, classes, returns))
        args = fn.args
        params = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        try:
            body = _Splitter(names, _nested_reads(fn)).block(copy.deepcopy(fn.body),
                                                             frozenset(params))
        except _Refused:
            continue
        if ast.dump(ast.Module(body=body, type_ignores=[])) != ast.dump(
                ast.Module(body=fn.body, type_ignores=[])):
            fn.body = body
            receivers |= names
            splits.append(body[-1])
    if not splits:
        return
    ast.fix_missing_locations(candidate)
    _unannotate_class_unions(candidate, classes)
    if (not _refused(candidate, module_name) and _calls_known(candidate, classes, receivers, splits)
            and not _passes_receiver(candidate, receivers)):
        module.body = candidate.body


def split_path_dependent_receivers(module, module_name):
    """Split the entry module where it binds a receiver, when that clears the
    refusal, or else where it binds a name to an int or a float by path
    (#8973)."""
    _split_function_locals(module)
    classes, returns = _module_classes(module)
    receivers = set()
    if len(classes) >= 2 and _refused(module, module_name):
        _split_function_receivers(module, module_name, classes, returns)
        receivers = set(_scope_receivers(module, module, classes, returns))
    if not receivers:
        _split_module_holders(module, module_name, classes)
    methods = set() if receivers else _int_or_str_receivers(module)
    names = receivers or _names_of_kinds(module, {"int", "float"}) | methods
    candidate = names and _split(module, names)
    if not candidate or _refused(candidate, module_name):
        return
    if receivers:
        _unannotate_class_unions(candidate, classes)
    if (_calls_known(candidate, classes, receivers) and not _passes_receiver(candidate, receivers)
            if receivers else _numbers_only(candidate, methods)):
        module.body = candidate.body
