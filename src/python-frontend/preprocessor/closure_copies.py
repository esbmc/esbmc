"""Copy a closure factory per call site.

`def func(k): return lambda x: x + k` gives every closure it makes one capture cell for `k`, so
once `func(1)` and `func(2)` have both run the cell holds an arbitrary value (#12207). Each
module-level call after the first gets its own copy of the factory, which is the same code under
another name, and so its own cell. A call that runs more than once still shares its copy's cell.
The copy is exact only while nothing can observe the name, so any use of the factory other than
a direct module-level call, and any reflection anywhere in the module, keeps the module unchanged.
"""

import ast
import copy

from preprocessor.binding_sites import binding_sites
from preprocessor.class_copies import _constructor_calls, _observes_classes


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
