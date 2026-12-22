"""Mark each len() call whose argument has no length in CPython.

The lowering turns a generator into a list and reversed() into a reversed list,
both of which have a length, so `len(x for x in xs)` and `r = reversed([1]); len(r)`
gave a number where CPython raises TypeError. `esbmc_lenless` names the argument's
type, and the converter raises that TypeError.
"""

import ast

from preprocessor.binding_sites import binding_sites, has_star_import


def _iterator_kind(value, sites):
    """The type name of the iterator `value` builds, or None."""
    if isinstance(value, ast.GeneratorExp):
        return "generator"
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
            and value.func.id == "reversed" and sites["reversed"] == 0 and len(value.args) == 1
            and not value.keywords and isinstance(value.args[0], ast.List)):
        return "list_reverseiterator"
    return None


def mark_lenless_len_calls(module):
    """Set `esbmc_lenless` on each `len(arg)` where arg is a generator or reversed() of a
    list literal, written in place or held by a name the module binds once."""
    sites = binding_sites(module)
    if sites["len"] or has_star_import(module):
        return
    held = {
        n.targets[0].id: n.value
        for n in ast.walk(module)
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
    }
    for node in ast.walk(module):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and len(node.args) == 1 and not node.keywords):
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Name):
            arg = held.get(arg.id) if sites[arg.id] == 1 else None
        kind = _iterator_kind(arg, sites)
        if kind:
            node.esbmc_lenless = kind
