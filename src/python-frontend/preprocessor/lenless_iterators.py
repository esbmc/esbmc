"""Mark each len() call whose argument has no length in CPython.

The lowering turns a generator into a list and reversed() into a reversed list,
both of which have a length, so `len(x for x in xs)` and `r = reversed([1]); len(r)`
gave a number where CPython raises TypeError. `esbmc_lenless` names the argument's
type, and the converter raises that TypeError.
"""

import ast

from preprocessor.binding_sites import binding_sites, has_star_import
from preprocessor.decorator_lowering import _own_nodes


def _single_arg(node, name):
    """The argument of `node` when it is `name(arg)`, else None."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
            and len(node.args) == 1 and not node.keywords):
        return node.args[0]
    return None


def _iterator_kind(value, sites, returned=None):
    """The type name of the iterator `value` builds, or None. `returned` maps a function name
    to the iterator type its calls give."""
    if isinstance(value, ast.GeneratorExp):
        return "generator"
    if sites["reversed"] == 0 and isinstance(_single_arg(value, "reversed"), ast.List):
        return "list_reverseiterator"
    if returned and isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
        return returned.get(value.func.id)
    return None


def _returned_kinds(module, sites):
    """The iterator type name a call of each module-level function gives on every path: a
    generator for one that yields, else the one kind all its returns give."""
    kinds = {}
    for fn in module.body:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list or sites[fn.name] != 1:
            continue
        own = list(_own_nodes(fn))
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in own):
            kinds[fn.name] = "generator"
            continue
        returned = {_iterator_kind(n.value, sites) for n in own if isinstance(n, ast.Return)}
        if isinstance(fn.body[-1], ast.Return) and len(returned) == 1 and None not in returned:
            kinds[fn.name] = returned.pop()
    return kinds


def mark_lenless_len_calls(module):
    """Set `esbmc_lenless` on each `len(arg)` where arg is a generator or reversed() of a
    list literal, a call of a function that returns one, written in place or held by a name
    the module binds once."""
    sites = binding_sites(module)
    if sites["len"] or has_star_import(module):
        return
    held = {
        n.targets[0].id: n.value
        for n in ast.walk(module)
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
    }
    returned = _returned_kinds(module, sites)
    for node in ast.walk(module):
        arg = _single_arg(node, "len")
        if isinstance(arg, ast.Name):
            arg = held.get(arg.id) if sites[arg.id] == 1 else None
        kind = _iterator_kind(arg, sites, returned)
        if kind:
            node.esbmc_lenless = kind
