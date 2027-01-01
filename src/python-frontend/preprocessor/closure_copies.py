"""Copy a closure factory per call site.

`def func(k): return lambda x: x + k` gives every closure it makes one capture cell for `k`, so
once `func(1)` and `func(2)` have both run the cell holds an arbitrary value (#12207). Each
module-level call after the first gets its own copy of the factory, which is the same code under
another name, and so its own cell. A call that runs more than once still shares its copy's cell.
The copy is exact only while nothing can observe the name, so any use of the factory other than
a direct module-level call, and any reflection anywhere in the module, keeps the module unchanged.

A call `func(a)(b)` of a factory that only returns a lambda needs no closure at all: it is one
call of a def taking the parameters of both, which is typed from its arguments (#10343). Each such
call gets a def of its own. The arguments are names or constants, so none can change another.
`y = func(a)` followed by calls `y(b)` is read as `func(a)(b)` where that is the same (#14337).
"""

import ast
import copy

from preprocessor.binding_sites import binding_sites, is_name
from preprocessor.class_copies import _constructor_calls, _observes_classes
from preprocessor.function_value_dispatch import _takes_positional

# What a lambda's body may hold to be merged: arithmetic and comparisons of names and constants.
_MERGEABLE = (ast.BinOp, ast.UnaryOp, ast.Compare, ast.Name, ast.Constant, ast.operator,
              ast.unaryop, ast.cmpop, ast.expr_context)


def _returns_closure(fn):
    """Whether `fn` returns a lambda or a nested def that reads a name `fn` binds."""
    own = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
    own |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    nested = {s.name: s for s in fn.body if isinstance(s, ast.FunctionDef)}
    for ret in ast.walk(fn):
        value = ret.value if isinstance(ret, ast.Return) else None
        if isinstance(value, ast.Name):
            value = nested.get(value.id)
        if isinstance(value, (ast.Lambda, ast.FunctionDef)) and any(
                isinstance(n, ast.Name) and n.id in own for n in ast.walk(value)):
            return True
    return False


def _copy_factory(module, fn, sites):
    if fn.decorator_list or sites[fn.name] != 1 or not _returns_closure(fn):
        return []
    found = _constructor_calls(module, fn)
    if not found or found[1]:
        return []
    names = [f"{fn.name}__esbmc_site_{i}" for i in range(1, len(found[0]))]
    if any(sites[name] for name in names):
        return []
    copies = []
    for call, name in zip(found[0][1:], names):
        call.func.id = name
        copies.append(copy.deepcopy(fn))
        copies[-1].name = name
    return copies


def _returned_lambda(fn):
    """The lambda that `fn` only returns, when its body is mergeable, or None."""
    body = fn.body[ast.get_docstring(fn) is not None:]
    value = body[0].value if len(body) == 1 and isinstance(body[0], ast.Return) else None
    mergeable = isinstance(value, ast.Lambda) and not fn.decorator_list and all(
        isinstance(n, _MERGEABLE) for n in ast.walk(value.body))
    return value if mergeable else None


def _merged_factory(fn, name):
    """The def `name`, which takes the parameters of `fn`, then of the lambda it returns, and
    returns the lambda's result."""
    lam = _returned_lambda(fn)
    merged = copy.deepcopy(fn)
    merged.name, merged.returns = name, None
    merged.args.args += copy.deepcopy(lam.args.args)
    merged.body[-1].value = copy.deepcopy(lam.body)
    return merged


def _fits(fn, inner, call):
    """Whether `inner` and `call` pass `fn` and its lambda one name or constant for each
    parameter, all of different names."""
    lam = _returned_lambda(fn)
    names = [a.arg for a in fn.args.args + lam.args.args]
    return (_takes_positional(fn, len(inner.args)) and _takes_positional(lam, len(call.args))
            and len(set(names)) == len(names) and not inner.keywords + call.keywords
            and all(isinstance(a, (ast.Name, ast.Constant)) for a in inner.args + call.args))


def _straight_line_nodes(stmts):
    """The nodes of `stmts` that no def, class or lambda among them holds."""
    stack = list(stmts)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _stored_closure(stmt, factories, sites):
    """The name `y` and the factory `func` of a statement `y = func(a)` that alone binds `y`, or
    (None, None)."""
    target = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
    if not isinstance(target, ast.Name) or sites[target.id] != 1:
        return None, None
    fn = factories.get(getattr(getattr(stmt.value, "func", None), "id", None))
    return (target.id, fn) if fn else (None, None)


def _keeps_arguments(module, index):
    """Whether nothing binds a name that the call in the statement at `index` passes, once that
    statement has run."""
    later = binding_sites(module, _straight_line_nodes(module.body[index:]))
    for node in ast.walk(module):
        later.update(node.names if isinstance(node, ast.Global) else [])
    return not any(later[getattr(arg, "id", None)] for arg in module.body[index].value.args)


def _calls_of_stored(module, index, factories, sites):
    """The calls `y(b)` that the statement `y = func(a)` at `index` makes equal to `func(a)(b)`:
    `y` is used only in calls below it, outside any def. Empty when some use of `y` is another."""
    held, fn = _stored_closure(module.body[index], factories, sites)
    if fn is None or not _keeps_arguments(module, index):
        return []
    calls = [
        n for n in _straight_line_nodes(module.body[index + 1:])
        if isinstance(n, ast.Call) and is_name(n.func, held)
    ]
    uses = sum(is_name(n, held) for n in ast.walk(module)) - 1
    fits = all(_fits(fn, module.body[index].value, call) for call in calls)
    return calls if fits and uses == len(calls) else []


def _apply_stored_closures(module, factories, sites):
    """Write `func(a)(b)` for each call `y(b)` of a closure stored by `y = func(a)`."""
    stored = []
    for index, stmt in enumerate(module.body):
        calls = _calls_of_stored(module, index, factories, sites)
        for call in calls:
            call.func = copy.deepcopy(stmt.value)
        if calls:
            stored.append(stmt)
    module.body = [s for s in module.body if s not in stored]


def merge_applied_closure_factories(module):
    """Turn each `func(a)(b)` of a factory that only returns a lambda into one call."""
    sites = binding_sites(module)
    factories = {
        s.name: s
        for s in module.body
        if isinstance(s, ast.FunctionDef) and sites[s.name] == 1 and _returned_lambda(s)
    }
    _apply_stored_closures(module, factories, sites)
    count = 0
    for call in ast.walk(module):
        inner = call.func if isinstance(call, ast.Call) else None
        fn = factories.get(getattr(getattr(inner, "func", None), "id", None))
        name = fn and f"{fn.name}__esbmc_merged_{count}"
        if fn and not sites[name] and _fits(fn, inner, call):
            count += 1
            call.args = inner.args + call.args
            call.func = ast.copy_location(ast.Name(name, ast.Load()), inner)
            module.body.insert(module.body.index(fn) + 1, _merged_factory(fn, name))


def copy_closure_factories_per_call_site(module):
    """Give each module-level call of a closure factory after the first its own copy."""
    if _observes_classes(module):
        return
    sites = binding_sites(module)
    body = []
    for stmt in module.body:
        body.append(stmt)
        if isinstance(stmt, ast.FunctionDef):
            body.extend(_copy_factory(module, stmt, sites))
    module.body = body
