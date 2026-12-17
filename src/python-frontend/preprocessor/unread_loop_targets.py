"""Mark the for loops whose target name is never read (#8919).

The lowering reads each element into the target. A list mixing lists and other values can only be
read at a constant index, so `for x in arr: n += 1` was refused although it reads no element.
"""

import ast

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_INTROSPECTION = {"locals", "vars", "eval", "exec", "dir"}


def _keeps_target(scope, name):
    """Whether `scope` may read `name` other than through a Store: a load or a del of it, a
    global or nonlocal declaration of it, or a call that can see every name."""
    for node in ast.walk(scope):
        if isinstance(node,
                      ast.Name) and (node.id in _INTROSPECTION or
                                     (node.id == name and not isinstance(node.ctx, ast.Store))):
            return True
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return True
    return False


def _own_loops(scope):
    """The for loops of `scope`, not of a scope nested in it, nor of a class body."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPES + (ast.ClassDef, )):
            continue
        if isinstance(node, ast.For):
            yield node
        stack.extend(ast.iter_child_nodes(node))


def mark_unread_loop_targets(module):
    """Set `esbmc_unread_target` on each for loop whose name target its scope never reads.

    A module-level target is checked against the whole module, which another module could
    import from, so only the program's own module is passed here."""
    scopes = [module] + [n for n in ast.walk(module) if isinstance(n, _SCOPES)]
    for scope in scopes:
        whole = module if scope is module else scope
        for loop in _own_loops(scope):
            if isinstance(loop.target, ast.Name) and not _keeps_target(whole, loop.target.id):
                loop.esbmc_unread_target = True
