"""Route bytearray to its model class (models/esbmc_bytearray.py).

A call with no argument, an int, a list or tuple literal, or a bytes literal
becomes a call of the model; `bytearray` in an annotation or as isinstance's
class names the model class. Any other use, and a method the model does not
define called on a name bound to a bytearray, is refused here rather than
reaching the converter, which would answer differently from CPython.
"""

import ast

from preprocessor.rejection import attach_location

_MODULE = "esbmc_bytearray"
_CLASS = "ESBMC_bytearray"
_ZEROS = "ESBMC_bytearray_zeros"
_METHODS = {"append", "extend", "pop"}
# A bytearray passed straight to one of these keeps the converter's checks.
_CONVERTERS = {"complex", "int", "float"}


def _refuse(node, module_name, detail):
    exc = NotImplementedError(f"unsupported: {detail}")
    attach_location(exc, node, module_name)
    raise exc


def _is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def _rebinds_bytearray(module):
    for node in ast.walk(module):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "bytearray":
                return True
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id == "bytearray":
                return True
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name) == "bytearray" for a in node.names):
                return True
    return False


def _annotated_names(module, is_type):
    """Parameters and annotated assignments whose annotation is_type accepts."""
    names = set()
    for node in ast.walk(module):
        if isinstance(node, ast.arg) and node.annotation is not None \
                and is_type(node.annotation):
            names.add(node.arg)
        elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
              and is_type(node.annotation)):
            names.add(node.target.id)
    return names


def _is_int_list_type(annotation):
    return (isinstance(annotation, ast.Subscript) and _is_name(annotation.value, "list")
            and _is_name(annotation.slice, "int"))


def _is_int_literal(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return (isinstance(node, ast.Constant) and isinstance(node.value, int)
            and not isinstance(node.value, bool))


def _int_list_literal(node):
    """@p node as a list of ints when it is a list, tuple or bytes literal."""
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        return ast.List(elts=[ast.Constant(value=b) for b in node.value], ctx=ast.Load())
    if isinstance(node, (ast.List, ast.Tuple)):
        return ast.List(elts=node.elts, ctx=ast.Load())
    return None


def _model_args(call, int_names):
    """The model call for @p call as (function name, arguments), or None."""
    if call.keywords or len(call.args) > 1:
        return None
    if not call.args:
        return _CLASS, [ast.List(elts=[], ctx=ast.Load())]
    arg = call.args[0]
    values = _int_list_literal(arg)
    if values is not None:
        return _CLASS, [values]
    if (_is_int_literal(arg) or (isinstance(arg, ast.Name) and arg.id in int_names)
            or (isinstance(arg, ast.Call) and _is_name(arg.func, "len"))):
        return _ZEROS, [arg]
    return None


def _is_call_of(node, names):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names


def _converter_args(module):
    """ids of the bytearray calls passed straight to complex/int/float."""
    kept = set()
    for node in ast.walk(module):
        if _is_call_of(node, _CONVERTERS):
            kept.update(id(a) for a in node.args if _is_call_of(a, {"bytearray"}))
    return kept


def _returning_functions(module):
    """Functions annotated to return a bytearray."""
    return {
        n.name
        for n in ast.walk(module)
        if isinstance(n, (ast.FunctionDef,
                          ast.AsyncFunctionDef)) and _is_name(n.returns, "bytearray")
    }


def _bound_names(module, routed, returns):
    """Names assigned a routed call or a call returning a bytearray, or
    annotated bytearray."""
    names = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Assign) and (id(node.value) in routed
                                             or _is_call_of(node.value, returns)):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and _is_name(node.annotation, "bytearray"):
            names.add(node.target.id)
        elif isinstance(node, ast.arg) and _is_name(node.annotation, "bytearray"):
            names.add(node.arg)
    return names


def _annotations(module):
    """ids of the bytearray Names that stand as a type."""
    types = set()
    for node in ast.walk(module):
        anns = []
        if isinstance(node, ast.arg):
            anns = [node.annotation]
        elif isinstance(node, ast.AnnAssign):
            anns = [node.annotation]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            anns = [node.returns]
        elif isinstance(node, ast.Call) and _is_name(node.func, "isinstance") \
                and len(node.args) == 2:
            anns = [node.args[1]]
        types.update(
            id(n) for a in anns if a is not None for n in ast.walk(a) if _is_name(n, "bytearray"))
    return types


def _route_extends(module, module_name, bound):
    """extend() takes a list of ints: a bytes literal is spelled as one, and an
    argument not known to be one is refused."""
    int_lists = _annotated_names(module, _is_int_list_type)
    for node in ast.walk(module):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "extend" and isinstance(node.func.value, ast.Name)
                and node.func.value.id in bound):
            continue
        arg = node.args[0] if len(node.args) == 1 and not node.keywords else None
        values = _int_list_literal(arg) if arg is not None else None
        if values is not None:
            node.args = [values]
        elif not (isinstance(arg, ast.Name) and arg.id in int_lists):
            _refuse(
                node, module_name,
                "bytearray.extend is modelled only for a list[int], or a list, tuple or "
                "bytes literal")


class _UnmodelledOps(ast.NodeVisitor):
    """Refuses what the model lacks: a method other than append/extend/pop, a
    slice, an operator, a conversion, a comparison with another type and a
    subsequence test."""

    def __init__(self, module_name, bound, routed, returns):
        self.module_name = module_name
        self.bound = bound
        self.routed = routed
        self.returns = returns

    def _is_bytearray(self, node):
        return ((isinstance(node, ast.Name) and node.id in self.bound) or id(node) in self.routed
                or _is_call_of(node, self.returns))

    def _refuse(self, node, detail):
        _refuse(node, self.module_name, detail)

    def visit_Attribute(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if isinstance(node.value, ast.Name) and node.value.id in self.bound \
                and node.attr not in _METHODS:
            self._refuse(node, f"bytearray.{node.attr} is not modelled")
        self.generic_visit(node)

    def visit_Subscript(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if self._is_bytearray(node.value) and isinstance(node.slice, ast.Slice):
            self._refuse(node, "slicing a bytearray is not modelled")
        self.generic_visit(node)

    def visit_BinOp(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if self._is_bytearray(node.left) or self._is_bytearray(node.right):
            self._refuse(node, "arithmetic on a bytearray is not modelled")
        self.generic_visit(node)

    def visit_AugAssign(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if self._is_bytearray(node.target):
            self._refuse(node, "arithmetic on a bytearray is not modelled")
        self.generic_visit(node)

    def visit_Call(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if _is_call_of(node, {"bytes", "str"}) and any(self._is_bytearray(a) for a in node.args):
            self._refuse(node, f"{node.func.id}() of a bytearray is not modelled")
        self.generic_visit(node)

    def visit_Compare(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        operands = [node.left] + node.comparators
        for op, left, right in zip(node.ops, operands, operands[1:]):
            if isinstance(op, (ast.Eq, ast.NotEq)) \
                    and self._is_bytearray(left) != self._is_bytearray(right):
                self._refuse(node, "comparing a bytearray with another type is not modelled")
            if isinstance(op, (ast.In, ast.NotIn)) and self._is_bytearray(right) and (
                    self._is_bytearray(left) or
                (isinstance(left, ast.Constant) and isinstance(left.value, (bytes, str)))):
                self._refuse(node, "a bytearray subsequence test is not modelled")
        self.generic_visit(node)


def _route_calls(module, module_name):
    """The model call for each bytearray call not passed straight to a
    converter, keyed by the call's id, and the ids of those passed."""
    int_names = _annotated_names(module, lambda a: _is_name(a, "int"))
    kept = _converter_args(module)
    routed = {}
    for node in ast.walk(module):
        if _is_call_of(node, {"bytearray"}) and id(node) not in kept:
            model = _model_args(node, int_names)
            if model is None:
                _refuse(
                    node, module_name,
                    "bytearray is modelled only with no argument, an int, a list or "
                    "tuple literal, or a bytes literal")
            routed[id(node)] = (node, model)
    return routed, kept


def _name_model_class(module, module_name, routed, kept):
    """Name the model class where bytearray stands as a type; any other use
    that is not a call is refused."""
    types = _annotations(module)
    callees = {id(n.func) for n in ast.walk(module) if id(n) in routed or id(n) in kept}
    for node in ast.walk(module):
        if not _is_name(node, "bytearray") or id(node) in callees:
            continue
        if id(node) not in types:
            _refuse(node, module_name, "using bytearray as a value is not modelled")
        node.id = _CLASS


def lower_bytearray(module, module_name):
    """Route each modelled bytearray use to the model; raise for the first
    use the model cannot represent."""
    if _rebinds_bytearray(module) or not any(_is_name(n, "bytearray") for n in ast.walk(module)):
        return
    routed, kept = _route_calls(module, module_name)
    returns = _returning_functions(module)
    bound = _bound_names(module, routed, returns)
    _UnmodelledOps(module_name, bound, routed, returns).visit(module)
    _route_extends(module, module_name, bound)
    _name_model_class(module, module_name, routed, kept)
    for node, (func, args) in routed.values():
        node.func = ast.Name(id=func, ctx=ast.Load())
        node.args = args
    _import_model(module)


def _import_model(module):
    """Import the model after the module's docstring and __future__ imports."""
    body = module.body
    position = 0
    while position < len(body) and (
        (isinstance(body[position], ast.Expr) and isinstance(body[position].value, ast.Constant)
         and isinstance(body[position].value.value, str)) or
        (isinstance(body[position], ast.ImportFrom) and body[position].module == "__future__")):
        position += 1
    body.insert(
        position,
        ast.ImportFrom(module=_MODULE,
                       names=[ast.alias(name=_CLASS),
                              ast.alias(name=_ZEROS)],
                       level=0))
    ast.fix_missing_locations(module)
