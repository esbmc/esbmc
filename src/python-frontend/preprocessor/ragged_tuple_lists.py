"""Build the tuples of a list literal whose tuples differ in size as `tuple([...])`.

    [("n",), ()]                        [tuple(["n"]), tuple([])]

A tuple literal is a struct of its own size, so a read of `l[i]` with a
variable index took the first element's struct, and len, iteration and
truth tests read the wrong size (`List[Tuple[str, ...]]`, as NumPy's
`_parse_gufunc_signature` builds). `tuple(list)` is a list marked as a tuple,
which has its size at run time.
"""

import ast


def _ragged_tuples(node):
    """Whether list literal `node` holds only tuple literals, of more than one size."""
    elts = node.elts
    if not (isinstance(node.ctx, ast.Load) and len(elts) > 1
            and all(isinstance(e, ast.Tuple) for e in elts)):
        return False
    starred = any(isinstance(x, ast.Starred) for e in elts for x in e.elts)
    return not starred and len({len(e.elts) for e in elts}) > 1


def _tuple_call(elt):
    call = ast.Call(func=ast.Name(id="tuple", ctx=ast.Load()),
                    args=[ast.List(elts=elt.elts, ctx=ast.Load())],
                    keywords=[])
    return ast.copy_location(call, elt)


def build_ragged_tuple_lists(tree):
    """Rewrite every list literal of `tree` whose tuples differ in size."""
    for node in ast.walk(tree):
        if isinstance(node, ast.List) and _ragged_tuples(node):
            node.elts = [_tuple_call(e) for e in node.elts]
    ast.fix_missing_locations(tree)
