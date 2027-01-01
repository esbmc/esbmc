"""Run the setter of the property that an assignment stores to.

The converter ignores the decorators of a property, so `x.p = v` would store an attribute `p` and
the last def named `p` would be the getter. So each `@p.setter` and `@p.deleter` def becomes a
method with a name of its own, and each `x.p = v`, `x.p += v` and `del x.p` a call of it.
"""

import ast
import copy

from preprocessor.binding_sites import classes_by_name, is_name

_PREFIX = {"setter": "ESBMC_set_", "deleter": "ESBMC_del_"}
_VALUE = "ESBMC_property_value"


def _unsupported(node, module_name, detail):
    exc = NotImplementedError(f"unsupported: {detail}")
    exc.esbmc_location = (module_name, node.lineno, node.col_offset)
    return exc


def _accessor_kind(stmt):
    """"setter" or "deleter" when `stmt` is a def decorated as that of its own name, else None."""
    if not isinstance(stmt, ast.FunctionDef) or len(stmt.decorator_list) != 1:
        return None
    decorator = stmt.decorator_list[0]
    own = isinstance(decorator, ast.Attribute) and is_name(decorator.value, stmt.name)
    return decorator.attr if own and decorator.attr in _PREFIX else None


def _heirs(classes, owners):
    """The classes of `classes` that are in `owners` or derive from one of them."""
    family = set(owners)
    size = 0
    while size != len(family):
        size = len(family)
        family |= {
            name
            for name, cls in classes.items() if any(
                isinstance(b, ast.Name) and b.id in family for b in cls.bases)
        }
    return family


def _binds_attribute(cls, name):
    """Whether `cls` gives its instances an attribute `name`."""
    return any(
        getattr(n, "name", None) == name or isinstance(getattr(n, "ctx", None), ast.Store)
        and name in (getattr(n, "attr", None), getattr(n, "id", None)) for s in cls.body
        for n in ([s] if isinstance(s, ast.FunctionDef) and s.name == name else ast.walk(s)))


def _redefines(cls, name):
    """Whether the body of `cls` itself binds `name`, which hides the property of a base class."""
    return any(
        getattr(s, "name", None) == name or any(is_name(n, name) for n in ast.iter_child_nodes(s))
        for s in cls.body)


def _is_path(node):
    """Whether `node` is a name or an attribute read from one, so reading it twice is harmless."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


class _CallAccessors(ast.NodeTransformer):
    """Turns the stores to the properties in `accessors`, a set of (kind, name), into calls. The
    attributes in `shared` are something else in another class."""

    def __init__(self, module_name, accessors, shared):
        self.module_name = module_name
        self.accessors = accessors
        self.shared = shared
        self.properties = {name for _, name in accessors}

    def _is_property(self, node):
        return isinstance(node, ast.Attribute) and node.attr in self.properties

    def _refuse(self, node):
        raise _unsupported(
            node, self.module_name,
            f"this use of the property '{node.attr}', which has a setter or deleter")

    def _call(self, kind, target, args):
        if ((kind, target.attr) not in self.accessors or target.attr in self.shared
                or not _is_path(target.value)):
            self._refuse(target)
        method = ast.Attribute(value=target.value, attr=_PREFIX[kind] + target.attr, ctx=ast.Load())
        call = ast.Expr(ast.Call(func=method, args=args, keywords=[]))
        return ast.fix_missing_locations(ast.copy_location(call, target))

    def _store(self, stmt, target, value):
        """The statements that evaluate `value` and then store it to `target`."""
        value = self.visit(value)
        if isinstance(target.value, ast.Name) or isinstance(value, (ast.Constant, ast.Name)):
            return self._call("setter", target, [value])
        kept = ast.Assign(targets=[ast.Name(id=_VALUE, ctx=ast.Store())], value=value)
        ast.fix_missing_locations(ast.copy_location(kept, stmt))
        return [kept, self._call("setter", target, [ast.Name(id=_VALUE, ctx=ast.Load())])]

    def visit_Assign(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if len(node.targets) == 1 and self._is_property(node.targets[0]):
            return self._store(node, node.targets[0], node.value)
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if node.value and self._is_property(node.target):
            return self._store(node, node.target, node.value)
        return self.generic_visit(node)

    def visit_AugAssign(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if not self._is_property(node.target):
            return self.generic_visit(node)
        read = copy.deepcopy(node.target)
        read.ctx = ast.Load()
        value = ast.copy_location(ast.BinOp(left=read, op=node.op, right=node.value), node)
        return self._store(node, node.target, value)

    def visit_Delete(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        if len(node.targets) == 1 and self._is_property(node.targets[0]):
            return self._call("deleter", node.targets[0], [])
        return self.generic_visit(node)

    def visit_Attribute(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        """Refuse any other store, such as one through a tuple or a loop target."""
        if self._is_property(node) and not isinstance(node.ctx, ast.Load):
            self._refuse(node)
        return self.generic_visit(node)


def call_property_setters(module, module_name):
    """Call the setters and deleters of the properties of the classes `module` defines."""
    classes = classes_by_name(module)
    owners = {}
    accessors = set()
    for name, cls in classes.items():
        for stmt in cls.body:
            kind = _accessor_kind(stmt)
            if kind:
                owners.setdefault(stmt.name, set()).add(name)
                accessors.add((kind, stmt.name))
                stmt.name = _PREFIX[kind] + stmt.name
                stmt.decorator_list = []
    shared = set()
    for prop, names in owners.items():
        heirs = _heirs(classes, names) - names
        if any((_redefines if name in heirs else _binds_attribute)(cls, prop)
               for name, cls in classes.items() if name not in names):
            shared.add(prop)
    if accessors:
        _CallAccessors(module_name, accessors, shared).visit(module)
