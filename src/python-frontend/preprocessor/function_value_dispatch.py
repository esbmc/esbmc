"""Dispatch a call through a function value whose functions return different types (#8970).

The converter gives a call through a function value one return type, so
function_value_types refuses such a call when its functions disagree. For a
group of module-level functions, or functions that a top-level `from m import f`
binds, whose values only flow through module-level names, lists and tuples,
this pass rewrites the program so that no function value is left:

- each reference to a function of the group becomes its index in the group,
  so `h = f if c else g` becomes `h = 0 if c else 1`
- `h is f` becomes `h == 0` and `callable(h)` becomes `True`
- a statement calling `h()` becomes `if h == 0: ... elif ...: ... else: ...`,
  and each arm holds that statement and the rest of the module, with `h()`
  replaced by a direct call to that arm's function. A call in the body of an
  `if` first copies the rest of the module into both branches of that `if`.
- a module-level function that only returns the call `h()` of its parameter,
  as in `def call(h): return h()`, returns a direct call in each arm of such a
  chain instead, so nothing is copied.

Each arm then sees the precise type of its call's result. A name bound in an
arm is renamed per arm, so that it does not join values of different types.
When any condition does not hold, the module is left as it was and
function_value_types refuses the call as before.
"""

import ast
import copy
import functools
import itertools
import re

from preprocessor.function_value_lift import lift_nested_defs
from preprocessor.function_value_methods import lift_bound_methods
from preprocessor.function_value_imports import copy_imported_functions
from preprocessor.function_value_modules import DEFINED_NAME, lift_module_functions
from preprocessor.function_value_params import (specialise_function_parameters,
                                                specialise_function_parameters_in_order)
from preprocessor.function_value_types import (_REFLECTIVE, _REFLECTIVE_ATTRS, _Analysis,
                                               _bound_names, _differ, _own_nodes, _unpacked)

# The most copies of the rest of the module that one module may need.
_CAP = 32
_PREFIX = "_esbmc_fv"
_HOISTED = "_esbmc_hc"
_INLINED = "_esbmc_in"
_LAMBDA_PARAM = "_esbmc_lp_"
_LAMBDA_ARG = "_esbmc_lambda_"
# Marks left on nodes between checking a use and rewriting it.
_SITE = "esbmc_fv_site"
_CODE = "esbmc_fv_code"
_IDENTITY = "esbmc_fv_identity"
_CALLABLE = "esbmc_fv_callable"
_CHOSEN = "esbmc_fv_chosen"
_DIRECT = "esbmc_fv_direct"
_RETURN = "esbmc_fv_return"
_NAMES = "esbmc_fv_names"
_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp,
           ast.SetComp, ast.DictComp, ast.GeneratorExp)
# Statements that cannot be copied into an arm: their bindings are not plain names.
_UNCOPYABLE = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.Import,
               ast.ImportFrom, ast.Global, ast.Nonlocal)
# Statements whose body may run other than once, or not as a plain sequence.
_COMPOUND = tuple(
    getattr(ast, n)
    for n in ("For", "AsyncFor", "While", "With", "AsyncWith", "Try", "TryStar", "Match")
    if hasattr(ast, n))


class _Refused(Exception):
    """A condition for the rewrite does not hold."""


def _simple_callee(func):
    """A callee that is a module-level name, a call of one, or a conditional of names."""
    if isinstance(func, ast.Name):
        return True
    if isinstance(func, ast.Call):
        return _simple_callee(func.func)
    return isinstance(func, ast.IfExp) and all(
        isinstance(arm, ast.Name) for arm in (func.body, func.orelse))


def _whole_call(stmt):
    """The call that is all of `stmt`, an expression or an assignment to names; else None."""
    if isinstance(stmt, ast.Expr):
        value = stmt.value
    elif isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
        value = stmt.value
    else:
        return None
    return value if isinstance(value, ast.Call) and _simple_callee(value.func) else None


def _hoist_callee(call, names):
    """Bind the callee of `call`, when it is not a name, to a temporary; the statements, in order.

    Python evaluates a callee, arguments included, before the arguments of the call it
    is the callee of, so the temporaries keep the order when `call` is a whole statement.
    """
    before = _hoist_callee(call.func, names) if isinstance(call.func, ast.Call) else []
    if isinstance(call.func, ast.Name):
        return before
    temp = ast.Name(f"{_HOISTED}{next(names)}", ast.Store())
    ast.copy_location(temp, call)
    bind = ast.copy_location(ast.Assign([temp], call.func, None), call)
    call.func = ast.copy_location(ast.Name(temp.id, ast.Load()), call)
    return before + [bind]


def _has_no_params(fn):
    """Whether `fn` takes no argument of any kind."""
    args = fn.args
    return not (args.args or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg)


def _returns_name(fn):
    """The name `fn` returns when its body is just `return name`, else None."""
    if len(fn.body) == 1 and isinstance(fn.body[0], ast.Return) and isinstance(
            fn.body[0].value, ast.Name):
        return fn.body[0].value.id
    return None


def _constant_returners(module):
    """The module-level defs `def r(): return t` that only return another such def `t`."""
    defs = {s.name: s for s in module.body if isinstance(s, ast.FunctionDef)}

    def sole(name):
        return name in defs and not defs[name].decorator_list and sum(
            _binds_name(s, name) for s in module.body) == 1

    found = {}
    for name, fn in defs.items():
        target = _returns_name(fn)
        if target is not None and _has_no_params(fn) and sole(name) and sole(target):
            found[name] = target
    return found


def _resolve_constant(call, constants):
    """Replace a callee `r()` by `t` where `def r(): return t`, which has no effect to keep."""
    inner = call.func
    if not isinstance(inner, ast.Call):
        return
    _resolve_constant(inner, constants)
    inner = call.func
    if isinstance(inner.func, ast.Name) and inner.func.id in constants and not inner.args \
            and not inner.keywords:
        call.func = ast.copy_location(ast.Name(constants[inner.func.id], ast.Load()), inner)


def _hoist_callees(module, wanted=None):
    """Give every callee that is a call or a conditional its own statement, at module level.

    With `wanted`, only a statement one of whose temporaries is in it is changed; the
    temporaries are numbered the same either way.
    """
    if any(name.startswith(_HOISTED) for name in _bound_names(module.body)):
        raise _Refused
    names = itertools.count()
    constants = _constant_returners(module)
    body = []
    for stmt in module.body:
        call = _whole_call(stmt)
        if call is not None:
            _resolve_constant(call, constants)
        if call is not None and not isinstance(call.func, ast.Name):
            trial = copy.deepcopy(stmt)
            hoisted = _hoist_callee(_whole_call(trial), names)
            if wanted is None or {h.targets[0].id for h in hoisted} & wanted:
                body.extend(hoisted)
                stmt = trial
        body.append(stmt)
    module.body = [
        stmt for stmt in body if not (isinstance(stmt, ast.FunctionDef) and stmt.name in constants
                                      and not _reads_outside(body, stmt))
    ]


def _reads_outside(body, fn):
    """Whether a statement of `body` other than `fn` mentions the name of `fn`."""
    return any(
        isinstance(n, ast.Name) and n.id == fn.name for stmt in body if stmt is not fn
        for n in ast.walk(stmt))


def _may_lift_methods(module):
    """Whether a method returns `self.name` or a call is passed an attribute, which the method lift may turn into a function."""
    return any(
        (isinstance(n, ast.Return) and isinstance(n.value, ast.Attribute)
         and isinstance(n.value.value, ast.Name) and n.value.value.id == "self") or
        (isinstance(n, ast.Call) and any(isinstance(a, (ast.Attribute, ast.IfExp)) for a in n.args))
        for n in ast.walk(module))


def _is_straight_line(fn):
    """A no-argument def of plain assignments to names and a final `return value`."""
    args = fn.args
    if args.args or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
        return False
    if fn.decorator_list or len(fn.body) < 2:
        return False
    *steps, last = fn.body
    if not (isinstance(last, ast.Return) and last.value is not None):
        return False
    return all(
        isinstance(st, ast.Assign) and all(isinstance(t, ast.Name) for t in st.targets)
        for st in steps)


def _has_own_scope(fn):
    """Whether the body of `fn` has a nested scope, a scope declaration or a suspension point."""
    kinds = _NESTED + (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)
    return any(isinstance(n, kinds) for st in fn.body for n in ast.walk(st))


def _whole_call_of(module, name):
    """The module-level statements `name()` and `x = name()`."""
    return [
        st for st in module.body
        if isinstance(st, (ast.Assign, ast.Expr)) and isinstance(st.value, ast.Call)
        and isinstance(st.value.func, ast.Name) and st.value.func.id == name and not st.value.args
        and not st.value.keywords and (isinstance(st, ast.Expr) or all(
            isinstance(t, ast.Name) for t in st.targets))
    ]


def _inline_candidate(fn, module):
    """The one top-level call of the no-argument def `fn` when it can be inlined there, else None.

    `fn` is straight-line code ending in a `return`, is never rebound or read except for that
    call, and has no scope of its own inside it.
    """
    if not _is_straight_line(fn) or _has_own_scope(fn):
        return None
    if sum(_binds_name(s, fn.name) for s in module.body) != 1:
        return None
    uses = [n for n in ast.walk(module) if isinstance(n, ast.Name) and n.id == fn.name]
    calls = _whole_call_of(module, fn.name)
    return calls[0] if len(uses) == 1 and len(calls) == 1 else None


def _reads_before_store(steps, last, local):
    """Whether some statement reads a local before an earlier statement stores it."""
    stored = set()
    for st in steps + [last]:
        value = st.value
        if any(
                isinstance(n, ast.Name) and n.id in local and n.id not in stored
                for n in ast.walk(value)):
            return True
        if isinstance(st, ast.Assign):
            stored |= {t.id for t in st.targets}
    return False


def _lambdas_as_defs(module):
    """Rewrite each module-level `f = lambda ...: body` to `def f(...): return body`, so that a
    lambda calling its parameter dispatches like such a def. Only when the assignment is the
    one binding of `f` and every read of `f` calls it, so nothing sees the function's name."""
    for i, stmt in enumerate(module.body):
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Lambda)):
            continue
        name = stmt.targets[0].id
        if _binds_elsewhere(module, name, stmt.targets[0]) or not _only_called(module, name):
            continue
        lam = _unshadowed(stmt.value, name, module)
        if lam is None:
            continue
        fn = ast.FunctionDef(name=name,
                             args=lam.args,
                             body=[ast.Return(lam.body)],
                             decorator_list=[],
                             returns=None,
                             type_params=[])
        module.body[i] = ast.fix_missing_locations(ast.copy_location(fn, stmt))


def _lambda_args_as_defs(module, analysis, roots):
    """Rewrite each lambda of `roots`' groups passed directly as an argument at module scope to
    a module-level def of a fresh name (#10336). The defs bind only their own names, so all go
    before the first statement holding such a call, ahead of every call site.
    A lambda nested in another scope may capture its locals, so it is left alone."""
    lambdas = {
        id(member[0])
        for root in roots
        for member in analysis.members[root].values() if isinstance(member[0], ast.Lambda)
    }
    parents, taken = _parents(module), _bound_names([module])
    defs, first = [], None
    for i, stmt in enumerate(module.body):
        if isinstance(stmt, _NESTED):
            continue
        for node in ast.walk(stmt):
            if not (isinstance(node, ast.Call) and _module_scope(node, stmt, parents)):
                continue
            for index, lam in enumerate(node.args + [k.value for k in node.keywords]):
                if id(lam) not in lambdas or not _liftable_lambda(lam):
                    continue
                name = f"{_LAMBDA_ARG}{lam.lineno}_{lam.col_offset}"
                if name not in taken:
                    defs.append(_lambda_to_def(node, index, name))
                    first = i if first is None else first
    if defs:
        module.body[first:first] = defs


def _lambda_to_def(call, index, name):
    """The def `name` of the lambda that is argument `index` of `call`, which now reads `name`."""
    lam = (call.args + [k.value for k in call.keywords])[index]
    fn = ast.FunctionDef(name=name,
                         args=lam.args,
                         body=[ast.Return(lam.body)],
                         decorator_list=[],
                         returns=None,
                         type_params=[])
    ref = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), lam)
    if index < len(call.args):
        call.args[index] = ref
    else:
        call.keywords[index - len(call.args)].value = ref
    return ast.fix_missing_locations(ast.copy_location(fn, lam))


def _module_scope(node, stmt, parents):
    """Whether `node`, within the module-level statement `stmt`, is in the module's scope."""
    while node is not stmt:
        node = parents[id(node)]
        if isinstance(node, _NESTED):
            return False
    return True


def _liftable_lambda(lam):
    """A lambda without defaults whose body binds nothing and does not suspend."""
    args = lam.args
    return not (args.defaults or any(d is not None for d in args.kw_defaults)) and not any(
        isinstance(n, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, *_NESTED))
        for n in ast.walk(lam.body))


def _unshadowed(lam, name, module):
    """`lam` with a parameter named `name` renamed, so the def `name` does not shadow itself.
    None when the parameter cannot be renamed."""
    params = lam.args.posonlyargs + lam.args.args
    if all(p.arg != name for p in params + lam.args.kwonlyargs):
        return lam
    fresh = _LAMBDA_PARAM + name
    if not _renamable(lam, name, fresh, module):
        return None
    for node in [p for p in params if p.arg == name]:
        node.arg = fresh
    for node in ast.walk(lam.body):
        if isinstance(node, ast.Name) and node.id == name:
            node.id = fresh
    return lam


def _renamable(lam, name, fresh, module):
    """Whether the positional parameter `name` of `lam` can become `fresh`: the body has no
    scope of its own, `fresh` is unused and no call passes `name` by keyword."""
    keywords = {k.arg for n in ast.walk(module) if isinstance(n, ast.Call) for k in n.keywords}
    return name in [p.arg for p in lam.args.posonlyargs + lam.args.args] and \
        not any(isinstance(n, _NESTED) for n in ast.walk(lam.body)) and \
        fresh not in _bound_names([module]) and name not in keywords


def _binds_elsewhere(module, name, target):
    """Whether `module` binds `name` other than at `target`. A parameter of that name is a
    local of its own scope, so it does not count."""
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and node.id == name and not isinstance(
                node.ctx, ast.Load) and node is not target:
            return True
        if name in (getattr(node, "name", None), getattr(node, "asname", None)) or isinstance(
                node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return True
    return False


def _only_called(module, name):
    """Every read of `name` in `module` is the callee of a call."""
    parents = _parents(module)
    return all(
        isinstance(parents[id(n)], ast.Call) and parents[id(n)].func is n for n in ast.walk(module)
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load))


def _inline_once_defs(module):
    """Replace the single call of a straight-line no-argument def by its body, locals renamed."""
    counter = itertools.count()
    for fn in [s for s in module.body if isinstance(s, ast.FunctionDef)]:
        call = _inline_candidate(fn, module)
        if call is None:
            continue
        *steps, last = fn.body
        local = {t.id for st in steps for t in st.targets}
        if _reads_before_store(steps, last, local):
            continue
        index = next(counter)
        body = copy.deepcopy(fn.body)
        for st in body:
            for n in ast.walk(st):
                if isinstance(n, ast.Name) and n.id in local:
                    n.id = f"{_INLINED}{index}_{n.id}"
        *new_steps, new_last = body
        call.value = new_last.value
        position = module.body.index(call)
        module.body[position:position] = new_steps
        module.body.remove(fn)
        for node in new_steps + [call]:
            ast.copy_location(node, call)


def _mixed_groups(analysis):
    """The groups that a call goes through and whose functions disagree on return type."""
    roots = []
    for entry in analysis.calls:
        root = analysis.find(entry[1])
        if entry[-1] is None or root in roots:
            continue
        kinds = [kind for _, _, kind in analysis.members.get(root, {}).values() if kind]
        if any(_differ(a, b) for a in kinds for b in kinds):
            roots.append(root)
    return roots


def _dispatch_groups(analysis):
    """The mixed groups, and the groups of the defs that return into them.

    `func()()` goes through two groups: the defs `func` may return, which return the functions
    of a mixed group, and those functions. The first group needs codes too, for a call through
    one of its values to be a value of the second.
    """
    roots = _mixed_groups(analysis)
    for root in list(roots):
        returners = {
            key[1]
            for key in analysis.parent if key[0] == "result" and analysis.find(key) == root
        }
        for other, members in analysis.members.items():
            if other not in roots and any(id(m[0]) in returners for m in members.values()):
                roots.append(other)
    return roots


def _nested_members(module, analysis, roots):
    """The `(outer, inner)` names of the functions in `roots`' groups that a def nests."""
    return {(outer.name, member[0].name)
            for root in roots
            for member in analysis.members[root].values()
            for outer in module.body
            if isinstance(outer, ast.FunctionDef) and any(member[0] is s for s in outer.body)}


def _parents(module):
    parents = {}
    for node in ast.walk(module):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    return parents


def _rebinds(module, name):
    """Whether `module` binds `name` anywhere."""
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load):
            return True
        if name in (getattr(node, "arg", None), getattr(node, "name",
                                                        None), getattr(node, "asname", None)):
            return True
    return False


def _binds_by_string(node, names):
    """Whether `node` itself binds one of `names` other than through an `ast.Name`."""
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return bool(set(node.names) & names)
    if isinstance(node, ast.alias):
        return (node.asname or node.name.split(".")[0]) in names
    bound = getattr(node, "name", None)
    if isinstance(node, ast.arg):
        bound = node.arg
    return isinstance(bound, str) and bound in names


def _scope_locals(scope):
    """The names a def, lambda or class binds for itself: parameters and its own bindings."""
    args = getattr(scope, "args", None)
    names = set()
    if args is not None:
        names.update(a.arg for a in args.posonlyargs + args.args + args.kwonlyargs)
        names.update(a.arg for a in (args.vararg, args.kwarg) if a is not None)
    declared = set()
    for node in _own_nodes(scope):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.alias):
            names.add((node.asname or node.name).split(".")[0])
    return names - declared


_DEFINING = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


class _VisibleNames:
    """The names that nodes read or bind where the module can see them.

    A parameter or a local of a nested def is its own variable, so it does not count; a name
    that such a def declares `global` or `nonlocal`, or reads without binding, does.
    """

    def __init__(self):
        self.names = set()

    def visit(self, node, local):
        if isinstance(node, _DEFINING):
            self._definition(node, local)
            return
        self._own(node, local)
        for child in ast.iter_child_nodes(node):
            self.visit(child, local)

    def _definition(self, node, local):
        """A def, lambda or class: its decorators and defaults belong to the enclosing scope."""
        lam = isinstance(node, ast.Lambda)
        if not lam and node.name not in local:
            self.names.add(node.name)
        outside = [] if lam else list(node.decorator_list)
        if not isinstance(node, ast.ClassDef):
            outside += node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
        for child in outside:
            self.visit(child, local)
        for child in [node.body] if lam else node.body:
            self.visit(child, local | _scope_locals(node))

    def _own(self, node, local):
        if isinstance(node, ast.Name) and node.id not in local:
            self.names.add(node.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            self.names.update(node.names)
        elif isinstance(node, ast.alias):
            self.names.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name and node.name not in local:
            self.names.add(node.name)


def _visible_names(nodes):
    visible = _VisibleNames()
    for node in nodes:
        visible.visit(node, frozenset())
    return visible.names


def _sole_def(fn, defs, module, analysis):
    """Whether `fn` is the module's only, undecorated def of its name, or the one that a
    single top-level `from m import name` binds there, and is never rebound."""
    name = getattr(fn, "name", None)
    if name is None or fn.decorator_list or any(
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
            for n in _own_nodes(module)):
        return False
    if defs.get(name) is fn:
        return len(analysis.defs.get(
            (id(module), name), [])) == 1 and not _star_imports(name, module, analysis, fn.lineno)
    return _sole_import(fn, module, analysis)


def _star_imports(name, module, analysis, after=0):
    """The number of `from m import *` in `module` past line `after` that may bind `name`."""
    count = 0
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom) and node.lineno > after and any(a.name == "*"
                                                                            for a in node.names):
            names = analysis.star_imported_names(node)
            count += names is None or name in names
    return count


def _sole_import(fn, module, analysis):
    """Whether `fn` is what the only binding of its name in `module` imports."""
    if not (len(_from_import_aliases(ast.walk(module), fn.name)) +
            _star_imports(fn.name, module, analysis) == 1
            and analysis.from_imported_def(fn.name, analysis.scopes[id(module)]) is fn):
        return False
    source = next(tree for tree in analysis.loaded.values() if fn in tree.body)
    return sum(_binds_name(stmt, fn.name) for stmt in source.body) == 1


def _from_import_aliases(nodes, name):
    """The aliases of the `from m import` statements among `nodes` that bind `name`."""
    return [
        alias for node in nodes if isinstance(node, ast.ImportFrom) for alias in node.names
        if (alias.asname or alias.name) == name
    ]


def _binds_name(stmt, name):
    """Whether the top-level `stmt` binds `name`, anywhere inside it."""
    return any(
        _binds_by_string(node, {name}) or (
            isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store))
        for node in ast.walk(stmt))


def _takes_positional(fn, count):
    """Whether `fn` takes exactly `count` positional arguments and nothing else."""
    args = fn.args
    return not (args.vararg or args.kwarg or args.kwonlyargs or args.defaults
                or args.posonlyargs) and len(args.args) == count


_INDEX_OPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)


def _is_pure_index(index):
    """An index whose evaluation has no effect: names and ints combined by arithmetic.

    `abs(x)` and `len(x)` count too. Division by zero still raises, and the index is evaluated
    again in each test of a dispatch, which gives the same value or the same exception.
    """
    if isinstance(index, (ast.Name, ast.Constant)):
        return True
    if isinstance(index, ast.UnaryOp):
        return isinstance(index.op, (ast.USub, ast.UAdd)) and _is_pure_index(index.operand)
    if isinstance(index, ast.BinOp):
        return isinstance(index.op, _INDEX_OPS) and _is_pure_index(index.left) and _is_pure_index(
            index.right)
    return isinstance(index, ast.Call) and isinstance(index.func, ast.Name) \
        and index.func.id in ("abs", "len") and len(index.args) == 1 and not index.keywords \
        and _is_pure_index(index.args[0])


def _is_pure_slice(sl):
    return isinstance(sl, ast.Slice) and all(part is None or _is_pure_index(part)
                                             for part in (sl.lower, sl.upper, sl.step))


def _always_returns(block):
    """Whether every path through `block` ends in a `return` or a `raise`."""
    if not block:
        return False
    last = block[-1]
    if isinstance(last, (ast.Return, ast.Raise)):
        return True
    return isinstance(last, ast.If) and _always_returns(last.body) and _always_returns(last.orelse)


def _fixed_arity(fn):
    """Whether `fn` takes only plain positional parameters, so a wrong count is a TypeError."""
    args = fn.args
    return not (args.vararg or args.kwarg or args.kwonlyargs or args.defaults or args.posonlyargs
                or fn.decorator_list)


def _is_callee(parent, node):
    return isinstance(parent, ast.Call) and parent.func is node


def _is_builtin_call(parent, name, arg):
    """Whether `parent` is `name(arg)` with no other argument."""
    return isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and \
        parent.func.id == name and parent.args == [arg] and not parent.keywords


def _call_directly(stmt, group, callee, fn):
    """Call `fn` at the chosen site in `stmt`, and at every site through the same name."""
    same = ast.dump(callee) if isinstance(callee, ast.Name) else None
    for node in ast.walk(stmt):
        if getattr(node, _SITE, None) == group and (getattr(node, _CHOSEN, False)
                                                    or ast.dump(node.func) == same):
            node.func = ast.copy_location(ast.Name(fn.name, ast.Load()), node.func)
            setattr(node, _SITE, None)


def _bound_arguments(fn, call):
    """The expression `call` binds to each positional parameter of `fn`: an argument, a keyword
    or the default, or None for none of them."""
    params = fn.args.posonlyargs + fn.args.args
    keywords = {k.arg: k.value for k in call.keywords}
    defaults = dict(zip(reversed(params), reversed(fn.args.defaults)))
    bound = {}
    for i, param in enumerate(params):
        if i < len(call.args):
            bound[param.arg] = call.args[i]
        elif param in fn.args.args and param.arg in keywords:
            bound[param.arg] = keywords[param.arg]
        else:
            bound[param.arg] = defaults.get(param)
    return bound


def _parameter_of(fn, call, expr):
    """The parameter of `fn` that `call` binds `expr` to, or None."""
    return next((param for param, value in _bound_arguments(fn, call).items() if value is expr),
                None)


def _merge(a, b):
    """The shape of a value that has shape `a` or shape `b`; refuse when they disagree.

    A tuple lists the shapes of a list's elements by position. Lists of different lengths
    agree when their common positions do: reading past the end raises IndexError on both
    paths alike."""
    if a is None or b is None:
        raise _Refused
    if a == b:
        return a
    if isinstance(a, int) and isinstance(b, int):
        raise _Refused
    if isinstance(a, int):
        a, b = b, a
    if isinstance(b, int):
        if b == 0:
            raise _Refused
        for item in a:
            _merge(item, b - 1)
        return b
    return tuple(
        _merge(x, y) if y is not None else x
        for x, y in itertools.zip_longest(a, b[:len(a)])) + b[len(a):]


def _uniform(shape):
    """The shape that every element of `shape` has, or None."""
    if isinstance(shape, int):
        return shape - 1 if shape > 0 else None
    try:
        return functools.reduce(_merge, shape)
    except _Refused:
        return None


def _uniform_container(items):
    """The shape of a list or dict whose elements have the shapes `items`."""
    common = _uniform(items)
    if not isinstance(common, int):
        raise _Refused
    return common + 1


def _element_shape(shape, index):
    """The shape of the element `index` of a value of shape `shape`.

    A list whose elements differ is read only at a constant position."""
    common = _uniform(shape)
    if common is not None:
        return common
    position = index.value if isinstance(index, ast.Constant) else None
    if isinstance(shape, tuple) and isinstance(position, int) and 0 <= position < len(shape):
        return shape[position]
    raise _Refused


def _starred_unpacked(target, value):
    """Whether each starred name in `target` takes a list of the expressions of `value`."""
    if isinstance(target, ast.Starred):
        return isinstance(target.value, ast.Name)
    if not any(isinstance(n, ast.Starred) for n in ast.walk(target)):
        return True
    pairs = _unpacked(target, value) if isinstance(target, (ast.Tuple, ast.List)) else None
    return pairs is not None and all(_starred_unpacked(sub, elt) for sub, elt in pairs)


def _reads_off(chain, value, holders):
    """Whether `value` gives the name `chain[0]` of the target `chain[-1]` its own expression,
    or its own list of expressions; `chain` runs from the name to the target."""
    for target, sub in zip(reversed(chain), reversed(chain[:-1])):
        if isinstance(target, ast.Starred):
            continue
        pairs = _unpacked_or_elements(target, value, holders)
        if not pairs:
            return False
        value = next(elt for s, elt in pairs if s is sub)
    return True


def _is_element(expr):
    """`xs[i]`, possibly nested, with a name or literal index, whose evaluation has no effects."""
    if not isinstance(expr, ast.Subscript):
        return False
    if not (isinstance(expr.value, ast.Name) or _is_element(expr.value)):
        return False
    return _is_pure_index(expr.slice)


def _unpacked_or_elements(target, value, holders):
    """`_unpacked(target, value)`, or, when `value` is a holder in `holders` or an element of one,
    each element of `target` paired with the read of its position in `value` (#10337); the
    unpacking still checks the length. Empty when neither applies."""
    pairs = _unpacked(target, value)
    if pairs is not None:
        return pairs
    holder = isinstance(value, ast.Name) and value.id in holders
    if not (holder or _is_element(value)) or any(
            isinstance(sub, ast.Starred) for sub in target.elts):
        return []
    return [(sub, ast.Subscript(value, ast.Constant(index), ast.Load()))
            for index, sub in enumerate(target.elts)]


def _without_starred(target, value):
    """`target = value`, a display unpacked into a target with a starred name, with that name
    bound to a list display of the elements it takes instead."""
    pairs = _unpacked(target, value) if isinstance(target, (ast.Tuple, ast.List)) else None
    if pairs is None:
        return target, value
    targets, values = [], []
    for sub, elt in pairs:
        if isinstance(sub, ast.Starred):
            sub, elt = sub.value, ast.List(elt, ast.Load())
        elif any(isinstance(n, ast.Starred) for n in ast.walk(sub)):
            sub, elt = _without_starred(sub, elt)
        targets.append(sub)
        values.append(elt)
    return type(target)(targets, ast.Store()), ast.Tuple(values, ast.Load())


def _chain(arms, callee, origin):
    """`if callee == 0: arms[0] elif ...: ... else: arms[-1]`, located at `origin`."""
    chain = arms[-1]
    for code in range(len(arms) - 2, -1, -1):
        test = ast.Compare(copy.deepcopy(callee), [ast.Eq()], [ast.Constant(code)])
        chain = [ast.If(test, arms[code], chain)]
    for node in chain:
        ast.copy_location(node, origin)
    return chain


class _Plan:
    """Check that every use of the groups' names can be rewritten, and mark them."""

    def __init__(self, module, analysis, roots, lifted=frozenset()):
        self.module = module
        self.parents = _parents(module)
        self.functions = {}
        self.groups = []
        self.holders = {}
        self.param_holders = {}
        self.returners = {}
        self.returned_names = set()
        self.local_fns = set()
        self.imported = set()
        self.has_imported = False
        defs = {stmt.name: stmt for stmt in module.body if isinstance(stmt, ast.FunctionDef)}
        self.defs = defs
        for root in roots:
            group = len(self.groups)
            fns = sorted((m[0] for m in analysis.members[root].values()), key=lambda f: f.lineno)
            if not all(_sole_def(fn, defs, module, analysis) for fn in fns):
                raise _Refused
            self.groups.append(fns)
            self.has_imported |= any(defs.get(fn.name) is not fn for fn in fns)
            self.imported.update(
                id(alias) for fn in fns if defs.get(fn.name) is not fn
                for alias in _from_import_aliases(module.body, fn.name))
            for code, fn in enumerate(fns):
                self.functions[fn.name] = (group, code)
            self._add_holders(analysis, root, group, defs)
        self.lifted_groups = {self.functions[name][0] for name in lifted if name in self.functions}
        self.callable_names = set(self.functions) | set(self.param_holders)
        self.kinds = {}
        self.values = {}
        self._collect_bindings()
        for name in self.holders:
            self._kind(name, set())

    def _add_holders(self, analysis, root, group, defs):
        """Record the module names and parameters in `root`'s group; refuse any other value."""
        by_id = {id(fn): fn for fn in defs.values()}
        for key in [k for k in analysis.parent if analysis.find(k) == root]:
            if key[0] in ("elements", "call"):
                continue
            if key[0] == "result":
                self._add_returner(by_id.get(key[1]), group)
                continue
            if key[0] == "name" and key[1] in by_id:
                self._add_param_holder(analysis, by_id[key[1]], key[2], group)
                continue
            if key[0] != "name" or key[1] != id(self.module):
                raise _Refused
            if key[2] not in self.functions:
                self.holders[key[2]] = group

    def _add_returner(self, fn, group):
        """Record a module-level def whose every return is a function of `group`."""
        if fn is None or fn.name in self.returners:
            raise _Refused
        self.returners[fn.name] = group

    def _add_param_holder(self, analysis, fn, param, group):
        """Record a parameter or local of a module-level def, which the def may dispatch on."""
        scope = analysis.scopes[id(fn)]
        if param not in scope.names or not _sole_def(fn, self.defs, self.module, analysis):
            raise _Refused
        if param not in scope.params:
            self.local_fns.add(id(fn))
        self.param_holders.setdefault(fn.name, {})[param] = group

    # bindings of holders
    def _collect_bindings(self):
        self.values = {name: [] for name in self.holders}
        for stmt in ast.walk(self.module):
            if not isinstance(stmt, ast.Assign):
                continue
            for target in stmt.targets:
                self._bind(target, stmt.value)

    def _bind(self, target, value):
        if isinstance(target, ast.Name):
            if target.id in self.holders:
                self.values[target.id].append(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for sub, elt in _unpacked_or_elements(target, value, self.holders):
                if isinstance(sub, ast.Starred):
                    self._bind(sub.value, ast.List(elt, ast.Load()))
                else:
                    self._bind(sub, elt)

    def _kind(self, name, seen):
        """The shape of `name`: 0 for a function, n + 1 for a list or dict whose elements all
        have shape n, or a tuple of the shapes of a list's elements by position."""
        if name in self.kinds:
            return self.kinds[name]
        if name in seen or not self.values[name]:
            raise _Refused
        seen.add(name)
        self.kinds[name] = functools.reduce(_merge,
                                            (self._value_kind(v, seen) for v in self.values[name]))
        return self.kinds[name]

    def _value_kind(self, expr, seen):
        if isinstance(expr, ast.Name):
            if expr.id in self.functions:
                return 0
            if expr.id in self.holders:
                return self._kind(expr.id, seen)
        elif isinstance(expr, ast.IfExp):
            return _merge(self._value_kind(expr.body, seen), self._value_kind(expr.orelse, seen))
        elif isinstance(expr, (ast.List, ast.Tuple, ast.Dict)):
            return self._literal_kind(expr, seen)
        elif _is_element(expr):
            return _element_shape(self._value_kind(expr.value, seen), expr.slice)
        elif self._is_returner_call(expr):
            return 0
        elif self._is_holder_slice(expr):
            return _uniform_container(self._value_kind(expr.value, seen))
        raise _Refused

    def _literal_kind(self, literal, seen):
        items = literal.values if isinstance(literal, ast.Dict) else literal.elts
        if not items or None in getattr(literal, "keys", []):
            raise _Refused
        kinds = tuple(self._value_kind(item, seen) for item in items)
        if isinstance(literal, ast.Dict):
            return _uniform_container(kinds)
        return kinds

    def _call_result_group(self, expr):
        """The group of the functions that call `expr` returns, or None.

        `expr` calls a returner, or a holder all of whose functions are returners into one group.
        """
        if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)):
            return None
        name = expr.func.id
        if name in self.returners:
            return self.returners[name]
        if name not in self.holders or self.kinds.get(name, 0) != 0:
            return None
        groups = {self.returners.get(fn.name) for fn in self.groups[self.holders[name]]}
        return groups.pop() if len(groups) == 1 else None

    def _is_holder_slice(self, expr):
        """`xs[a:b]` of a list or dict-free holder: a copy that holds the same codes."""
        return isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) \
            and expr.value.id in self.holders and _is_pure_slice(expr.slice)

    def _is_returner_call(self, expr):
        return self._call_result_group(expr) is not None

    def _element_kind(self, expr):
        """The shape of the holder or element `expr`, or None."""
        if isinstance(expr, ast.Subscript):
            kind = self._element_kind(expr.value)
            return None if kind is None else _element_shape(kind, expr.slice)
        return self.kinds.get(expr.id)

    # uses
    def check_uses(self):
        names = set(self.functions) | set(self.holders) | set(self.param_holders)
        names |= set(self.returners)
        for name in self.returners:
            self._check_returner(self.defs[name], self.returners[name])
        bound = _bound_names([self.module])
        if _rebinds(self.module, "abs") or _rebinds(self.module, "len"):
            raise _Refused
        if bound & _REFLECTIVE or any(n.startswith(_PREFIX) for n in bound):
            raise _Refused
        for node in ast.walk(self.module):
            if isinstance(node, ast.Attribute) and node.attr in _REFLECTIVE_ATTRS:
                raise _Refused
            if isinstance(node, ast.Name):
                if node.id in names:
                    self._check_use(node)
            elif self._binds_group_name(node, names):
                raise _Refused
            elif isinstance(node, ast.FunctionDef) and node.name in self.holders:
                raise _Refused

    def _binds_group_name(self, node, names):
        """Whether `node` binds one of `names` other than through an `ast.Name`."""
        return node is not self.module and not isinstance(node, ast.FunctionDef) and \
            bool(_bound_names([node]) & names) and _binds_by_string(node, names) and \
            id(node) not in self.imported

    def _nested(self, node):
        parent = self.parents.get(id(node))
        while parent is not None:
            if isinstance(parent, _NESTED) and id(parent) not in self.local_fns:
                return True
            parent = self.parents.get(id(parent))
        return False

    def _is_dispatched_param(self, fn, expr, group):
        """Whether `expr` names a parameter or local of `fn` that `fn` dispatches on, in `group`."""
        return isinstance(expr, ast.Name) and self.param_holders.get(fn.name, {}).get(
            expr.id) == group

    def _check_returner(self, fn, group):
        """`fn` has no nested scope and returns a function of `group` on every path."""
        body = ast.Module(fn.body, [])
        if fn.decorator_list or not _always_returns(fn.body) or any(
                isinstance(
                    n, _NESTED + (ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal))
                for n in ast.walk(body)):
            raise _Refused
        for node in ast.walk(body):
            if isinstance(node, ast.Return):
                self._check_returned_function(node.value, group, fn)

    def _check_returned_function(self, expr, group, fn):
        if isinstance(expr, ast.IfExp):
            self._check_returned_function(expr.body, group, fn)
            self._check_returned_function(expr.orelse, group, fn)
        elif self._is_dispatched_param(fn, expr, group):
            self.returned_names.add(id(expr))
        elif isinstance(expr, ast.Name) and self.functions.get(expr.id, (None, ))[0] == group:
            setattr(expr, _CODE, self.functions[expr.id][1])
            self.returned_names.add(id(expr))
        else:
            raise _Refused

    def _check_returner_use(self, node, parent):
        """A returner is only called, at module level, for a value that a code can stand for."""
        if not (_is_callee(parent, node) and not self._nested(node)):
            raise _Refused
        self._check_value(parent)

    def _check_use(self, node):
        parent = self.parents[id(node)]
        if id(node) in self.returned_names:
            return
        if node.id in self.returners and (node.id not in self.functions
                                          or _is_callee(parent, node)):
            self._check_returner_use(node, parent)
            return
        if _is_callee(parent, node) and node.id in self.callable_names:
            return
        if self._nested(node) or self._takes_dispatched_parameter(node.id):
            if not self._is_nested_read(node, parent):
                raise _Refused
            return
        if isinstance(node.ctx, ast.Store):
            self._check_store(node)
        elif isinstance(node.ctx, ast.Del):
            raise _Refused
        elif node.id in self.functions:
            self._check_value(node)
            setattr(node, _CODE, self.functions[node.id][1])
        elif self.kinds[node.id] == 0:
            self._check_function_holder(node, parent)
        else:
            self._check_container_holder(node, parent)

    def _is_nested_read(self, node, parent):
        """Whether `node`, read inside a def, is a read that the rewrite handles: a returned call
        or a function as the default of a dispatched parameter, which then reads as its code."""
        if self._is_dispatched_default(node, parent):
            setattr(node, _CODE, self.functions[node.id][1])
            return True
        return self._is_returned_read(node)

    def _is_dispatched_default(self, node, parent):
        """Whether `node` names a function as the default of a parameter that a module-level def
        dispatches on."""
        fn = self.parents.get(id(parent))
        if not (isinstance(parent, ast.arguments) and isinstance(fn, ast.FunctionDef)
                and self.defs.get(fn.name) is fn and node.id in self.functions):
            return False
        params = fn.args.posonlyargs + fn.args.args
        defaults = dict(zip(reversed(fn.args.defaults), reversed(params)))
        param = defaults.get(node)
        return param is not None and param.arg in self.param_holders.get(fn.name, {})

    def _takes_dispatched_parameter(self, name):
        """Whether the def `name` dispatches on one of its parameters, not only on a local."""
        fn = self.defs.get(name)
        if fn is None or name not in self.param_holders:
            return False
        args = fn.args
        params = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        params |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
        return bool(params & set(self.param_holders[name]))

    def _is_returned_read(self, node):
        """A module holder read in a flat module-level def only as the callee of its `return`."""
        fn = self._enclosing_def(node)
        if fn is None or node.id not in self.holders or not isinstance(node.ctx, ast.Load):
            return False
        if not self._is_flat(fn, node.id):
            return False
        top = node
        while isinstance(self.parents[id(top)], ast.Subscript) and \
                self.parents[id(top)].value is top:
            top = self.parents[id(top)]
        call = self.parents[id(top)]
        if not self._is_returned_callee(top, call, node):
            return False
        self._check_arguments(call, self.holders[self._site_holder(call)], returned=True)
        setattr(self.parents[id(call)], _RETURN, self.holders[node.id])
        return True

    def _is_flat(self, fn, name):
        """Whether `fn` has no nested scope and does not bind `name`."""
        body = ast.Module(fn.body, [])
        args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        return not (any(isinstance(n, _NESTED) for n in ast.walk(body)) or _rebinds(body, name)
                    or name in {a.arg
                                for a in args})

    def _is_returned_callee(self, top, call, node):
        ret = self.parents[id(call)]
        return _is_callee(call, top) and isinstance(ret, ast.Return) and ret.value is call and \
            (top is node or _is_element(top)) and self._element_kind(top) == 0 and \
            isinstance(top.ctx, ast.Load)

    def _enclosing_def(self, node):
        """The module-level def that contains `node` with no scope in between, or None."""
        parent = self.parents.get(id(node))
        while parent is not None and not isinstance(parent, _NESTED):
            parent = self.parents.get(id(parent))
        return parent if isinstance(parent, ast.FunctionDef) and self.defs.get(
            parent.name) is parent else None

    def check_imported(self):
        """An imported function is dispatched at module level only, where its result keeps its type."""
        if self.has_imported and (self.param_holders
                                  or any(hasattr(n, _RETURN) for n in ast.walk(self.module))):
            raise _Refused

    def check_param_holders(self):
        """Each def with a dispatched parameter or local uses it only where it can be a code."""
        names = set(self.functions)
        for name, variables in self.param_holders.items():
            fn = self.defs[name]
            nodes = list(ast.walk(ast.Module(fn.body, [])))
            if set(variables) & names or any(isinstance(n, _NESTED) for n in nodes):
                raise _Refused
            params = {a.arg for a in fn.args.posonlyargs + fn.args.args}
            for var, group in variables.items():
                self._check_variable(var, var in params, group, nodes)
        for call in ast.walk(self.module):
            if isinstance(call, ast.Call) and getattr(call.func, "id", None) in self.param_holders:
                self._check_dispatched_arguments(call)

    def _check_variable(self, var, is_param, group, nodes):
        for node in nodes:
            if isinstance(node, (ast.Global, ast.Nonlocal)) and var in node.names:
                raise _Refused
            if var in (getattr(node, "name", None), getattr(node, "asname", None)):
                raise _Refused
            if isinstance(node, ast.Name) and node.id == var:
                self._check_variable_use(node, group, is_param)

    def _check_variable_use(self, use, group, is_param):
        """A load is a returned call or an argument to dispatch on; a store assigns a function."""
        if id(use) in self.returned_names:
            return
        parent = self.parents[id(use)]
        if isinstance(use.ctx, ast.Load):
            if not self._is_dispatched_argument(parent, use):
                self._check_returned_call(use, group)
        elif is_param or not (isinstance(parent, ast.Assign) and use in parent.targets
                              and self._is_function_value(parent.value, parent)):
            raise _Refused

    def _check_dispatched_arguments(self, call):
        """Every parameter of the callee that is dispatched on gets a function, by position, by
        keyword or from its default."""
        fn = self.defs[call.func.id]
        holders = self.param_holders[fn.name]
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None
                                                                     for k in call.keywords):
            raise _Refused
        for param, value in _bound_arguments(fn, call).items():
            if param in holders and not (value is not None
                                         and self._is_function_value(value, call)):
                raise _Refused

    def _is_function_value(self, expr, site):
        """Whether `expr`, evaluated at `site`, is a function or a dispatched variable of its def."""
        if isinstance(expr, ast.IfExp):
            return self._is_function_value(expr.body, site) and self._is_function_value(
                expr.orelse, site)
        return self._is_code(expr) or (isinstance(expr, ast.Name)
                                       and expr.id in self._variables_at(site))

    def _variables_at(self, node):
        """The dispatched variables of the module-level def that contains `node`."""
        parent = self.parents.get(id(node))
        while parent is not None:
            if isinstance(parent, ast.FunctionDef):
                return self.param_holders.get(parent.name, {}) if self.defs.get(
                    parent.name) is parent else {}
            parent = self.parents.get(id(parent))
        return {}

    def _check_returned_call(self, use, group):
        """`use` is the callee of a call that is a whole `return`; mark that return."""
        call = self.parents[id(use)]
        ret = self.parents[id(call)]
        if not (_is_callee(call, use) and isinstance(ret, ast.Return) and ret.value is call):
            raise _Refused
        self._check_arguments(call, group, returned=True)
        setattr(ret, _RETURN, group)

    def _check_store(self, node):
        if node.id in self.functions or not self._assign_target(node):
            raise _Refused

    def _check_function_holder(self, node, parent):
        if _is_callee(parent, node):
            self._check_site(parent)
            if self._is_returner_call(parent):
                self._check_value(parent)
        else:
            self._check_value(node)

    def _check_container_holder(self, node, parent):
        if self._is_holder_slice(parent) and parent.value is node:
            if not self._is_plain_value(self.parents[id(parent)], parent):
                raise _Refused
        elif isinstance(parent, ast.Subscript) and parent.value is node:
            self._check_element(parent)
        elif not (_is_builtin_call(parent, "len", node) or self._is_plain_value(parent, node)
                  or self._is_membership(parent, node) or self._is_update(parent, node)):
            raise _Refused

    def _check_element(self, element):
        """The outermost element `xs[i]...` is a store target, a callee or a value."""
        while isinstance(self.parents[id(element)], ast.Subscript) and \
                self.parents[id(element)].value is element:
            element = self.parents[id(element)]
        if not _is_element(element):
            raise _Refused
        outer = self.parents[id(element)]
        if isinstance(element.ctx, ast.Store):
            self._check_element_store(element, outer)
        elif isinstance(element.ctx, ast.Del):
            self._check_element_delete(element, outer)
        elif not isinstance(element.ctx, ast.Load):
            raise _Refused
        elif _is_callee(outer, element) and self._element_kind(element) == 0:
            self._check_element_call(outer)
        else:
            self._check_value(element)

    def _check_element_delete(self, element, delete):
        """`del xs[i]` shifts the elements after `i`, so they must all have one shape."""
        if not isinstance(delete, ast.Delete) or _uniform(self._element_kind(
                element.value)) is None:
            raise _Refused

    def _check_element_store(self, element, assign):
        """`xs[i] = value` stores a value as deep as the elements of `xs`."""
        if not (isinstance(assign, ast.Assign) and assign.targets == [element]):
            raise _Refused
        _merge(self._value_kind(assign.value, set()), self._element_kind(element))

    def _is_membership(self, parent, node):
        return isinstance(parent, ast.Compare) and len(parent.ops) == 1 and isinstance(
            parent.ops[0], (ast.In, ast.NotIn)) and parent.comparators[0] is node

    def _is_update(self, attribute, node):
        """`xs.update(literal)` or `xs.setdefault(key, value)` as a statement, deep as `xs`."""
        if not (isinstance(attribute, ast.Attribute) and attribute.value is node):
            return False
        call = self.parents[id(attribute)]
        if not (isinstance(call, ast.Call) and call.func is attribute and not call.keywords
                and isinstance(self.parents[id(call)], ast.Expr)):
            return False
        if attribute.attr == "update":
            return len(call.args) == 1 and isinstance(call.args[0], ast.Dict) and \
                self._value_kind(call.args[0], set()) == self.kinds[node.id]
        return attribute.attr == "setdefault" and len(call.args) == 2 and \
            self._value_kind(call.args[1], set()) == _uniform(self.kinds[node.id])

    def _assign_target(self, node):
        """Whether `node` is bound by an assignment whose value for it can be read off."""
        chain = [node]
        while isinstance(self.parents[id(chain[-1])], (ast.Tuple, ast.List, ast.Starred)):
            chain.append(self.parents[id(chain[-1])])
        assign = self.parents[id(chain[-1])]
        return isinstance(assign, ast.Assign) and _reads_off(
            chain, assign.value, self.holders) and (_starred_unpacked(
                assign.targets[0], assign.value) if len(assign.targets) == 1 else not any(
                    isinstance(n, ast.Starred) for t in assign.targets for n in ast.walk(t)))

    def _plain_targets(self, assign):
        """Whether every target of `assign` is a name, an element or a tuple of them."""
        return all(self._plain_target(t) for t in assign.targets)

    def _plain_target(self, target):
        if isinstance(target, (ast.Tuple, ast.List)):
            return all(self._plain_target(t) for t in target.elts)
        if isinstance(target, ast.Starred):
            return self._plain_target(target.value)
        return isinstance(target, ast.Name) or _is_element(target)

    def _check_value(self, expr):
        """`expr`, a function or an element, flows only where a code can stand for it."""
        parent = self.parents[id(expr)]
        if isinstance(parent, ast.IfExp) and expr is not parent.test:
            self._check_value(parent)
        elif isinstance(parent, (ast.List, ast.Tuple)) or self._is_dict_value(parent, expr):
            self._check_value_list(parent)
        elif self._is_plain_value(parent, expr) or self._is_dispatched_argument(parent, expr) \
                or self._is_update_value(parent, expr):
            pass
        elif isinstance(parent, ast.Compare):
            self._check_identity(parent)
        elif _is_builtin_call(parent, "callable", expr) and not _rebinds(self.module, "callable"):
            setattr(parent, _CALLABLE, True)
        elif isinstance(parent, ast.Attribute) and parent.attr == "__name__":
            setattr(parent, _NAMES, self._defined_names(expr))
        else:
            raise _Refused

    def _defined_names(self, expr):
        """The `__name__` of each function `expr` may be, in the order of their codes."""
        fns = self.groups[self._code_group(expr)]
        if any(fn.name.startswith("_esbmc") and not hasattr(fn, DEFINED_NAME) for fn in fns):
            raise _Refused
        return [getattr(fn, DEFINED_NAME, fn.name) for fn in fns]

    def _is_dispatched_argument(self, parent, expr):
        """Whether `expr` is passed, by position or keyword, to a parameter that the callee
        dispatches on."""
        if isinstance(parent, ast.keyword):
            parent = self.parents[id(parent)]
        if not (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name)
                and parent.func.id in self.param_holders
                and not any(isinstance(a, ast.Starred) for a in parent.args)):
            return False
        fn = self.defs[parent.func.id]
        return _parameter_of(fn, parent, expr) in self.param_holders[fn.name]

    def _is_plain_value(self, parent, expr):
        """Whether `expr` is the whole value of an assignment to names."""
        return isinstance(parent, ast.Assign) and parent.value is expr and \
            self._plain_targets(parent)

    def _check_identity(self, compare):
        """`compare` tests two codes for identity or equality."""
        if len(compare.ops) != 1 or not isinstance(compare.ops[0],
                                                   (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
            raise _Refused
        sides = (compare.left, compare.comparators[0])
        if not all(self._is_code(side) for side in sides):
            raise _Refused
        if any(self._code_group(side) in self.lifted_groups for side in sides):
            raise _Refused
        setattr(compare, _IDENTITY, True)

    def _code_group(self, expr):
        """The group of the functions `expr` may be, which a lifted function is one of."""
        if self._is_returner_call(expr):
            return self._call_result_group(expr)
        while isinstance(expr, ast.Subscript):
            expr = expr.value
        if expr.id in self.functions:
            return self.functions[expr.id][0]
        return self.holders.get(expr.id)

    @staticmethod
    def _is_dict_value(parent, expr):
        return isinstance(parent, ast.Dict) and any(expr is v for v in parent.values)

    def _check_value_list(self, literal):
        parent = self.parents[id(literal)]
        if isinstance(parent, (ast.List, ast.Tuple)) or self._is_dict_value(parent, literal):
            self._check_value_list(parent)
        elif not (self._is_plain_value(parent, literal) or self._is_update_value(parent, literal)):
            raise _Refused

    def _is_update_value(self, call, literal):
        """Whether `literal` is stored by a call that `_is_update` accepts."""
        return isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and \
            isinstance(call.func.value, ast.Name) and call.func.value.id in self.holders and \
            call.args[-1] is literal and self._is_update(call.func, call.func.value)

    def _is_code(self, expr):
        if isinstance(expr, ast.Name):
            return expr.id in self.functions or self.kinds.get(expr.id) == 0
        if self._is_returner_call(expr):
            return True
        return _is_element(expr) and self._element_kind(expr) == 0

    def _check_element_call(self, call):
        """A call through an element: of a fixed function when its position always holds one."""
        fn = self._fixed_function(call.func)
        if fn is not None and not call.keywords and _takes_positional(fn, len(call.args)):
            setattr(call, _DIRECT, fn.name)
        else:
            self._check_site(call)

    def _fixed_function(self, element):
        """The function at the constant position `element` of a holder that a module-level
        statement before the read binds once to a display, and that is only read by position."""
        name = getattr(element.value, "id", None)
        position = getattr(element.slice, "value", None)
        values = self.values.get(name, [])
        display = values[0] if len(values) == 1 else None
        if not (isinstance(position, int) and isinstance(display, (ast.List, ast.Tuple))
                and -len(display.elts) <= position < len(display.elts)
                and self._read_by_position(name, display, element)):
            return None
        item = display.elts[position]
        if not (isinstance(item, ast.Name) and item.id in self.functions):
            return None
        group, code = self.functions[item.id]
        return self.groups[group][code]

    def _read_by_position(self, name, display, element):
        """`name` is bound only by the module-level statement that holds `display`, which runs
        before the statement of `element`, and every other use of `name` reads it by position
        or measures it."""
        binding, read = self._top_statement(display), self._top_statement(element)
        if not isinstance(binding, ast.Assign) or binding.value is not display or read is None \
                or self._nested(element) \
                or self.module.body.index(binding) >= self.module.body.index(read):
            return False
        return all(
            self._binds_or_reads_by_position(node, binding) for node in ast.walk(self.module)
            if isinstance(node, ast.Name) and node.id == name)

    def _binds_or_reads_by_position(self, node, binding):
        """`node` is bound by `binding`, read by position, or measured by `len`."""
        parent = self.parents[id(node)]
        return isinstance(node.ctx, ast.Store) and self._top_statement(node) is binding or \
            isinstance(parent, ast.Subscript) and parent.value is node and \
            isinstance(parent.ctx, ast.Load) or _is_builtin_call(parent, "len", node)

    def _top_statement(self, node):
        """The statement of the module body that holds `node`, or None."""
        while node is not None and self.parents.get(id(node)) is not self.module:
            node = self.parents.get(id(node))
        return node

    def _check_site(self, call):
        """A call through a holder: every function of its group must take its arguments."""
        group = self.holders[self._site_holder(call)]
        self._check_arguments(call, group)
        self._check_always_evaluated(call)
        setattr(call, _SITE, group)

    def _check_arguments(self, call, group, returned=False):
        """Every function of `group` takes exactly the positional arguments of `call`.

        In a `return h(args)` a function that cannot take them, and takes no default, variadic
        or keyword-only parameter, makes CPython raise TypeError, which that arm raises too. Its
        arguments are constants, so skipping them changes nothing.
        """
        if call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
            raise _Refused
        for fn in self.groups[group]:
            if _takes_positional(fn, len(call.args)):
                continue
            if not (returned and _fixed_arity(fn)
                    and all(isinstance(a, ast.Constant) for a in call.args)):
                raise _Refused

    def _site_holder(self, call):
        """The holder `call` goes through, refusing an index another scope may rebind."""
        if isinstance(call.func, ast.Name):
            return call.func.id
        node = call.func
        while isinstance(node, ast.Subscript):
            shared = {
                n
                for g in ast.walk(self.module) if isinstance(g, (ast.Global, ast.Nonlocal))
                for n in g.names
            }
            if any(isinstance(n, ast.Name) and n.id in shared for n in ast.walk(node.slice)):
                raise _Refused
            node = node.value
        return node.id

    def _check_always_evaluated(self, call):
        """Only a call evaluated whenever its statement is may be dispatched before it."""
        node, parent = call, self.parents[id(call)]
        while not isinstance(parent, ast.stmt):
            if isinstance(parent, ast.IfExp) and node is not parent.test:
                raise _Refused
            if isinstance(parent, ast.BoolOp) and node is not parent.values[0]:
                raise _Refused
            if isinstance(parent, ast.NamedExpr):
                raise _Refused
            node, parent = parent, self.parents[id(parent)]


class _Codes(ast.NodeTransformer):
    """Replace each function of a group by its code, `is` by `==`, `callable` by True and
    `__name__` by the name of the function the code stands for."""

    def visit_Assign(self, node):
        """Also bind a starred name to a list display of the elements it takes."""
        self.generic_visit(node)
        if len(node.targets) == 1 and any(
                isinstance(n, ast.Starred) for n in ast.walk(node.targets[0])):
            node.targets[0], node.value = _without_starred(node.targets[0], node.value)
        return node

    def visit_Name(self, node):
        code = getattr(node, _CODE, None)
        if code is None:
            return node
        return ast.copy_location(ast.Constant(code), node)

    def visit_Compare(self, node):
        self.generic_visit(node)
        if getattr(node, _IDENTITY, False):
            node.ops = [
                ast.NotEq() if isinstance(node.ops[0], (ast.IsNot, ast.NotEq)) else ast.Eq()
            ]
        return node

    def visit_Attribute(self, node):
        names = getattr(node, _NAMES, None)
        self.generic_visit(node)
        if names is None:
            return node
        chain = ast.Constant(names[-1])
        for code in range(len(names) - 2, -1, -1):
            test = ast.Compare(copy.deepcopy(node.value), [ast.Eq()], [ast.Constant(code)])
            chain = ast.IfExp(test, ast.Constant(names[code]), chain)
        return ast.copy_location(chain, node)

    def visit_Call(self, node):
        if getattr(node, _CALLABLE, False):
            return ast.copy_location(ast.Constant(True), node)
        self.generic_visit(node)
        return node


class _Direct(ast.NodeTransformer):
    """Call the fixed function of a call through a constant position directly."""

    def visit_Call(self, node):
        self.generic_visit(node)
        name = getattr(node, _DIRECT, None)
        if name is not None:
            node.func = ast.copy_location(ast.Name(name, ast.Load()), node.func)
        return node


class _Returns(ast.NodeTransformer):
    """Replace `return h(args)` by one `return f(args)` per function of h's group."""

    def __init__(self, groups):
        self.groups = groups

    def visit_Return(self, node):
        group = getattr(node, _RETURN, None)
        if group is None:
            return node
        call = node.value
        arms = [self._arm(fn, call) for fn in self.groups[group]]
        return _chain(arms, call.func, node)

    @staticmethod
    def _arm(fn, call):
        """`return fn(args)`, or the TypeError CPython raises when `fn` takes another count."""
        if _takes_positional(fn, len(call.args)):
            return [
                ast.Return(ast.Call(ast.Name(fn.name, ast.Load()), copy.deepcopy(call.args), []))
            ]
        message = f"{fn.name}() takes {len(fn.args.args)} positional arguments but {len(call.args)} were given"
        return [ast.Raise(ast.Call(ast.Name("TypeError", ast.Load()), [ast.Constant(message)], []))]


class _Dispatch:
    """Split the module at each dispatched call, copying the rest into one arm per function."""

    def __init__(self, groups, holders):
        self.groups = groups
        self.holders = set(holders)
        self.arms = 0

    def statements(self, stmts, before=frozenset()):
        """`stmts` with each dispatched call split, and how many copies of the end it holds.

        `before` holds the names that the enclosing code binds before `stmts`.
        """
        for i, stmt in enumerate(stmts):
            sites = [n for n in ast.walk(stmt) if getattr(n, _SITE, None) is not None]
            if not sites:
                continue
            if isinstance(stmt, _UNCOPYABLE + _COMPOUND):
                raise _Refused
            header = [stmt.test] if isinstance(stmt, ast.If) else [stmt]
            in_header = [
                n for h in header for n in ast.walk(h) if getattr(n, _SITE, None) is not None
            ]
            if isinstance(stmt, ast.If) and not in_header:
                return self._branch(stmts, i, before)
            if len(in_header) != len(sites):
                raise _Refused
            return self._split(stmts, i, min(sites, key=lambda n: (n.lineno, n.col_offset)), before)
        return stmts, 1

    def _branch(self, stmts, i, before):
        """Copy the end of `stmts` into each branch of the `if` at `i`, so a call can split."""
        stmt = stmts[i]
        before = before | _visible_names(stmts[:i] + [stmt.test])
        branches, total = [], 0
        for branch in (stmt.body, stmt.orelse):
            body, leaves = self.statements(branch + copy.deepcopy(stmts[i + 1:]), before)
            branches.append(body)
            total += leaves
        if total > _CAP:
            raise _Refused
        return stmts[:i] + [ast.copy_location(ast.If(stmt.test, *branches), stmt)], total

    def _split(self, stmts, i, site, before):
        end = i + _joined_from(stmts[i:], before | _assigned(stmts[:i]))
        rest = stmts[i:end]
        stored = self._renamed(stmts[:end], i, before)
        group = getattr(site, _SITE)
        callee = site.func
        setattr(site, _CHOSEN, True)
        arms, total = [], 0
        for fn in self.groups[group]:
            arm = copy.deepcopy(rest)
            _call_directly(arm[0], group, callee, fn)
            self._rename(arm, stored)
            body, leaves = self.statements(arm)
            total += leaves
            if total > _CAP:
                raise _Refused
            arms.append(body)
        delattr(site, _CHOSEN)
        tail, leaves = self.statements(stmts[end:], before | _visible_names(stmts[:end]))
        return stmts[:i] + _chain(arms, callee, stmts[i]) + tail, total + leaves * bool(tail)

    def _renamed(self, stmts, i, before):
        """The names that `stmts[i:]` bind, which each arm renames; refuse when it cannot."""
        rest = stmts[i:]
        if any(isinstance(n, _UNCOPYABLE) for s in rest for n in ast.walk(s)):
            raise _Refused
        stored = {
            n.id
            for s in rest
            for n in ast.walk(s) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
        } - self.holders
        if stored & (before | _visible_names(stmts[:i])):
            raise _Refused
        return stored

    def _rename(self, arm, stored):
        self.arms += 1
        for top in arm:
            for node in ast.walk(top):
                if isinstance(node, ast.Name) and node.id in stored:
                    base = re.sub(rf"^{_PREFIX}\d+_", "", node.id)
                    node.id = f"{_PREFIX}{self.arms}_{base}"


def _assigned(stmts):
    """The names that `stmts` assign, in any scope."""
    return {
        n.id
        for s in stmts
        for n in ast.walk(s) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
    }


def _joined_from(rest, earlier):
    """The first position of `rest`, after the call at its start, from which no statement names
    what the statements before it assign or `earlier` holds. The arms of a dispatch join there,
    so what follows is not copied. `len(rest)` when there is no such position."""
    for end in range(1, len(rest)):
        if not (_assigned(rest[:end]) | earlier) & _bound_names(rest[end:]):
            return end
    return len(rest)


def _hoisted_in_groups(module, path):
    """The temporaries of `_hoist_callees` that a mixed group holds."""
    candidate = copy.deepcopy(module)
    _hoist_callees(candidate)
    analysis = _propagated(candidate, path)
    roots = set(_dispatch_groups(analysis))
    return {
        key[2]
        for key in analysis.parent
        if key[0] == "name" and key[2].startswith(_HOISTED) and analysis.find(key) in roots
    }


def _check_hoisted_dispatched(module):
    """A temporary is called only through a dispatch, which calls the function directly."""
    for node in ast.walk(module):
        if isinstance(node, ast.Call) and isinstance(node.func,
                                                     ast.Name) and _HOISTED in node.func.id:
            raise _Refused


def _lift_module_values(module, path):
    """Bring the functions of other modules that `module` uses as values, or calls with them,
    into `module`; return whether any was."""
    lifted = lift_module_functions(module, path)
    return copy_imported_functions(module, path) or lifted


def dispatch_mixed_function_values(module, path):
    """Rewrite calls through mixed function values into dispatches, when every use allows it."""
    candidate = copy.deepcopy(module)
    lifted_methods = _may_lift_methods(module) and lift_bound_methods(candidate)
    lifted_methods = specialise_function_parameters(candidate) or lifted_methods
    lifted_methods = _lift_module_values(candidate, path) or lifted_methods
    base = candidate if lifted_methods else module
    original = _propagated(base, path)
    if not _mixed_groups(original):
        if _may_lift_methods(module):
            lift_bound_methods(module)
        specialise_function_parameters_in_order(module)
        return
    try:
        _lambdas_as_defs(candidate)
        lambdas = _propagated(candidate, path)
        _lambda_args_as_defs(candidate, lambdas, _dispatch_groups(lambdas))
        _inline_once_defs(candidate)
        original = _propagated(candidate, path)
        lifted = lift_nested_defs(candidate,
                                  _nested_members(candidate, original, _dispatch_groups(original)))
        _hoist_callees(candidate, _hoisted_in_groups(candidate, path))
        analysis = _propagated(candidate, path)
        plan = _Plan(candidate, analysis, _dispatch_groups(analysis), lifted)
        plan.check_uses()
        plan.check_param_holders()
        plan.check_imported()
        _Codes().visit(candidate)
        _Direct().visit(candidate)
        _Returns(plan.groups).visit(candidate)
        candidate.body, _ = _Dispatch(plan.groups, plan.holders).statements(candidate.body)
        _check_hoisted_dispatched(candidate)
    except _Refused:
        return
    for node in ast.walk(candidate):
        for mark in (_SITE, _CODE, _IDENTITY, _CALLABLE, _CHOSEN, _DIRECT, _NAMES):
            if hasattr(node, mark):
                delattr(node, mark)
    module.body = candidate.body
    ast.fix_missing_locations(module)


def _propagated(module, path):
    analysis = _Analysis(module, path, dicts=True)
    analysis.propagate()
    return analysis
