"""Compute the methods of bytes that the str models would answer wrongly.

A method of a constant is evaluated here. A search in a name known to be bytes,
by a method or `in`, is routed to models/esbmc_bytes.py. What is left either has
its own handling in the converter or is refused there."""

import ast

from preprocessor.binding_sites import binding_sites, is_name
from preprocessor.not_callable_values import _preamble

_MODULE = "esbmc_bytes"
_PREFIX = "ESBMC_bytes_"
# Those that also take an int to search for, and those that do not.
_INT_OR_BYTES = {"find", "rfind", "index", "rindex", "count"}
_BYTES_ONLY = {"startswith", "endswith"}
# A larger width or count is left to the converter.
_MAX_INT = 1024


def _constant(node, kind):
    """The value of the constant @p node when it is a @p kind, else None."""
    if not isinstance(node, (ast.Constant, ast.UnaryOp)):
        return None
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError):
        return None
    return value if type(value) is kind else None  # pylint: disable=unidiomatic-typecheck


def _typed_parameters(args, name):
    """The parameters annotated @p name, but not one that defaults to None."""
    positional = args.posonlyargs + args.args
    defaults = dict(zip(reversed(positional), reversed(args.defaults)))
    defaults.update(zip(args.kwonlyargs, args.kw_defaults))
    for arg in positional + args.kwonlyargs:
        default = defaults.get(arg)
        if is_name(arg.annotation,
                   name) and not (isinstance(default, ast.Constant) and default.value is None):
            yield arg.arg


class _BytesLowering(ast.NodeTransformer):
    """Rewrite the calls and tests of one module."""

    def __init__(self, module):
        self.sites = binding_sites(module)
        self.bytes_names = self._names_of_type(module, bytes)
        self.int_names = self._names_of_type(module, int)
        # A statement of a body itself has run before all that follows it.
        self.unconditional = {
            id(s)
            for n in ast.walk(module)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)) for s in n.body
        }
        self.constants = {}
        self.used = set()

    def _names_of_type(self, module, kind):
        """The names that every binding of theirs in @p module makes a @p kind."""
        typed = []
        for node in ast.walk(module):
            if isinstance(node, ast.arguments):
                typed.extend(_typed_parameters(node, kind.__name__))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                    and is_name(node.annotation, kind.__name__):
                typed.append(node.target.id)
            elif isinstance(node, ast.Assign) and _constant(node.value, kind) is not None:
                typed.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        return {n for n in typed if typed.count(n) == self.sites[n]}

    def visit_Assign(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        self.generic_visit(node)
        value = _constant(node.value, bytes)
        if value is not None and id(node) in self.unconditional:
            self.constants.update((t.id, value) for t in node.targets
                                  if isinstance(t, ast.Name) and self.sites[t.id] == 1)
        return node

    def visit_FunctionDef(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        outer = dict(self.constants)
        self.generic_visit(node)
        self.constants = outer
        return node

    def _bytes_value(self, node):
        if isinstance(node, ast.Name):
            return self.constants.get(node.id)
        return _constant(node, bytes)

    def _is_bytes(self, node):
        return (isinstance(node, ast.Name) and node.id in self.bytes_names
                or _constant(node, bytes) is not None)

    def _is_int(self, node):
        return (isinstance(node, ast.Name) and node.id in self.int_names
                or _constant(node, int) is not None)

    def _evaluated(self, node):
        """The literal that the method call @p node gives, or None."""
        receiver = self._bytes_value(node.func.value)
        args = []
        for arg in node.args:
            value = self._bytes_value(arg)
            args.append(_constant(arg, int) if value is None else value)
        if receiver is None or node.func.attr.startswith("_") or node.keywords or any(
                a is None or isinstance(a, int) and abs(a) > _MAX_INT for a in args):
            return None
        try:
            result = getattr(receiver, node.func.attr)(*args)
            return ast.parse(repr(result), mode="eval").body
        except (AttributeError, TypeError, ValueError):
            return None

    def _model_call(self, method, args):
        self.used.add(_PREFIX + method)
        return ast.Call(func=ast.Name(id=_PREFIX + method, ctx=ast.Load()), args=args, keywords=[])

    def _search(self, node):
        """The model call for isspace or the search @p node, or None."""
        method, receiver = node.func.attr, node.func.value
        if method == "isspace" and self._is_bytes(receiver) and not node.args + node.keywords:
            return self._model_call(method, [receiver])
        if (method not in _INT_OR_BYTES | _BYTES_ONLY or not self._is_bytes(receiver)
                or node.keywords or not 1 <= len(node.args) <= 3):
            return None
        needle, *bounds = node.args
        byte = _constant(needle, int)
        if method in _INT_OR_BYTES and byte in range(256):
            needle = ast.Constant(value=bytes([byte]))
        if not self._is_bytes(needle) or not all(self._is_int(b) for b in bounds):
            return None
        size = ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[receiver], keywords=[])
        bounds += [ast.Constant(value=0), size][len(bounds):]
        return self._model_call(method, [receiver, needle] + bounds)

    def visit_Call(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        self.generic_visit(node)
        if not isinstance(node.func, ast.Attribute):
            return node
        lowered = self._evaluated(node) or self._search(node)
        return ast.copy_location(lowered, node) if lowered else node

    def visit_BinOp(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        self.generic_visit(node)
        data, count = _constant(node.left, bytes), _constant(node.right, int)
        if (not isinstance(node.op, ast.Mult) or data is None or count is None
                or len(data) * count > _MAX_INT):
            return node
        return ast.copy_location(ast.Constant(value=data * count), node)

    def visit_Compare(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        self.generic_visit(node)
        data = node.comparators[0]
        if (len(node.ops) != 1 or not isinstance(node.ops[0], (ast.In, ast.NotIn))
                or not self._is_bytes(data)):
            return node
        if self._is_bytes(node.left):
            found = self._model_call("contains", [data, node.left])
        elif self._is_int(node.left):
            found = self._model_call("contains_int", [data, node.left])
        else:
            return node
        if isinstance(node.ops[0], ast.NotIn):
            found = ast.UnaryOp(op=ast.Not(), operand=found)
        return ast.copy_location(found, node)


def lower_bytes_methods(module):
    """Lower the methods of bytes and `in` over the constants and names of
    @p module known to be bytes, and import the models used."""
    lowering = _BytesLowering(module)
    if lowering.sites["bytes"]:
        return
    lowering.visit(module)
    if lowering.used:
        module.body.insert(
            _preamble(module),
            ast.ImportFrom(module=_MODULE,
                           names=[ast.alias(name=n) for n in sorted(lowering.used)],
                           level=0))
    ast.fix_missing_locations(module)
