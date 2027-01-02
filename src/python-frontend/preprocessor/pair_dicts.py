"""Read `dict(PAIRS)` as `{k: v for k, v in PAIRS}`.

The converter takes the argument of `dict()` for a dict, and a view or a list of pairs is none.
"""

import ast
import itertools

from preprocessor.binding_sites import binding_sites, has_star_import, is_name

# Builtins whose result is an iterable of its own, never a mapping.
_ITERABLES = ("enumerate", "list", "reversed", "sorted", "zip")


def _is_call_to(node, names):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
            and not any(isinstance(a, ast.Starred) for a in node.args))


def _list_names(module, bound):
    """The names of `module` bound only once, to a list."""
    return {
        s.targets[0].id
        for s in ast.walk(module) if isinstance(s, ast.Assign) and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name) and bound[s.targets[0].id] == 1 and
        (isinstance(s.value, (ast.List, ast.ListComp)) or _is_call_to(s.value, ("list", "sorted")))
    }


def _is_items_call(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "items" and not node.args and not node.keywords)


def read_dicts_of_pairs(module):
    """Rewrite each `dict()` of pairs in `module`, where the builtins keep their meaning and no
    class has an `items()` of its own."""
    bound = binding_sites(module)
    if (has_star_import(module) or any(bound[n] for n in ("dict", *_ITERABLES))
            or any(isinstance(n, ast.FunctionDef) and n.name == "items" for n in ast.walk(module))):
        return
    lists = _list_names(module, bound)
    numbers = itertools.count()

    class _Rewriter(ast.NodeTransformer):

        def visit_Call(self, node):  # pylint: disable=invalid-name
            self.generic_visit(node)
            if not _is_call_to(node, ("dict", )) or len(node.args) != 1 or node.keywords:
                return node
            pairs = node.args[0]
            if not (_is_items_call(pairs) or _is_call_to(pairs, _ITERABLES)
                    or any(is_name(pairs, name) for name in lists)):
                return node
            number = next(numbers)
            key, value = (f"ESBMC_pair_{number}_{part}" for part in ("key", "value"))
            target = ast.Tuple(elts=[ast.Name(id=n, ctx=ast.Store()) for n in (key, value)],
                               ctx=ast.Store())
            made = ast.DictComp(
                key=ast.Name(id=key, ctx=ast.Load()),
                value=ast.Name(id=value, ctx=ast.Load()),
                generators=[ast.comprehension(target=target, iter=pairs, ifs=[], is_async=0)])
            return ast.fix_missing_locations(ast.copy_location(made, node))

    _Rewriter().visit(module)
