"""Reads of a **kwargs parameter as `kwargs.get("key", default)`, where the default is a constant
or a tuple of such defaults."""

import ast
import keyword


def _is_immutable(node):
    """Whether `node` gives an equal value whenever it is evaluated."""
    if isinstance(node, ast.Tuple):
        return all(_is_immutable(e) for e in node.elts)
    return isinstance(node, ast.Constant)


def same_default(a, b):
    """Whether two defaults have the same value and type."""
    return ast.dump(a) == ast.dump(b)


def kwargs_get(node, kwarg):
    """The key and default of `node` when it is `kwarg.get("key", default)`, else None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get" and isinstance(node.func.value, ast.Name)
            and node.func.value.id == kwarg and not node.keywords and 1 <= len(node.args) <= 2):
        return None
    key = node.args[0]
    default = node.args[1] if len(node.args) == 2 else ast.Constant(value=None)
    if not (isinstance(key, ast.Constant) and isinstance(key.value, str)
            and key.value.isidentifier() and not keyword.iskeyword(key.value)
            and _is_immutable(default)):
        return None
    return key.value, default


def kwargs_get_defaults(nodes, kwarg):
    """The default of each key read as `kwarg.get(...)` among `nodes`, or
    None when `kwarg` is read any other way or a key has two defaults."""
    defaults = {}
    reads = 0
    for node in nodes:
        reads += isinstance(node, ast.Name) and node.id == kwarg
        got = kwargs_get(node, kwarg)
        if got is None:
            continue
        reads -= 1
        key, default = got
        if key in defaults and not same_default(defaults[key], default):
            return None
        defaults[key] = default
    return defaults if reads == 0 else None


def _tuple_type(default):
    """The annotation of a parameter with the default `default` if that is a tuple, else None: no
    call need pass a tuple that would tell its type."""
    if not isinstance(default, ast.Tuple):
        return None
    types = [
        _tuple_type(e) or ast.Name(id=type(e.value).__name__, ctx=ast.Load()) for e in default.elts
    ]
    return ast.Subscript(value=ast.Name(id="tuple", ctx=ast.Load()),
                         slice=ast.Tuple(elts=types, ctx=ast.Load()),
                         ctx=ast.Load())


def read_kwargs_gets_as_parameters(init, defaults):
    """Replace `init`'s **kwargs by a parameter per key of `defaults`, with
    that default, and each `kwargs.get("key", ...)` by a read of it."""
    args = init.args
    kwarg = args.kwarg.arg

    class _ReadParameter(ast.NodeTransformer):

        def visit_Call(self, node):  # pylint: disable=invalid-name,missing-function-docstring
            got = kwargs_get(node, kwarg)
            if got is not None:
                return ast.copy_location(ast.Name(id=got[0], ctx=ast.Load()), node)
            return self.generic_visit(node)

    init.body = [_ReadParameter().visit(stmt) for stmt in init.body]
    args.args += [ast.arg(arg=key, annotation=_tuple_type(d)) for key, d in defaults.items()]
    args.defaults += list(defaults.values())
    args.kwarg = None
    ast.fix_missing_locations(init)
