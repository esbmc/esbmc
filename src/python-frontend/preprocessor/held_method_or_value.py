"""Read an attribute that holds a bound method on one path and a constant on another (#14339).

`self.a = self.f` on one path and `self.a = 42` on another leaves the attribute no single type. When
every store into an attribute named `a` is such a method of one class or a constant of one type,
the constant stays in `a`, and a second attribute says whether the instance holds the method. A call
`x.a(...)` then calls the method, or raises the TypeError of calling the constant, and a comparison
of `x.a` with a constant tests the second attribute first. Any other use of `a` keeps the refusal.
"""

import ast
import copy

from preprocessor.binding_sites import binding_sites, parent_map
from preprocessor.held_method_tags import _plain_methods, _reflective, _self_method, _unsubclassed

_CONDITIONAL = (ast.BoolOp, ast.IfExp, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                ast.GeneratorExp)
_SIMPLE = (ast.Assign, ast.AnnAssign, ast.Assert, ast.Expr, ast.Return)


def _uses(module, attr):
    return [n for n in ast.walk(module) if isinstance(n, ast.Attribute) and n.attr == attr]


def _stored(use, parents, owner, methods):
    """The method or the constant that the store to `use` puts in it, or None."""
    store = parents.get(id(use))
    method = owner.get(id(store))
    held = method and _self_method(store, method, methods)
    if held:
        return held
    if (method and isinstance(store, ast.Assign) and len(store.targets) == 1
            and isinstance(store.value, ast.Constant) and method.args.args
            and isinstance(use.value, ast.Name) and use.value.id == method.args.args[0].arg):
        return store.value
    return None


def _method_and_constant(values):
    """The one method among `values` and a constant, when the rest are constants of one type."""
    held = {id(v): v for v in values if isinstance(v, ast.FunctionDef)}
    constants = [v for v in values if isinstance(v, ast.Constant) and v.value is not None]
    if (len(held) != 1 or len({type(c.value)
                               for c in constants}) != 1
            or any(id(v) not in held and v not in constants for v in values)):
        return None
    return next(iter(held.values())), constants[0]


def _class_level_names(cls):
    """The names that the body of `cls` binds. An instance that stores no such attribute reads
    the one of the class."""
    return binding_sites(
        cls,
        [n for s in cls.body for n in ([s] if isinstance(s, ast.FunctionDef) else ast.walk(s))])


def _mixed_attributes(module, cls):
    """`attr -> (method, constant)` for each attribute that every store in `module` binds to that
    method of `cls` or to a constant of the type of that one."""
    methods = _plain_methods(cls) or {}
    names = _class_level_names(cls)
    parents = parent_map(module)
    owner = {id(n): m for m in methods.values() for n in ast.walk(m)}
    stores = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            stores.setdefault(node.attr, []).append(_stored(node, parents, owner, methods))
    mixed = {a: _method_and_constant(values) for a, values in stores.items() if not names[a]}
    return {attr: pair for attr, pair in mixed.items() if pair}


class _Reads:
    """The reads of `attr` in `module`, and what each needs."""

    def __init__(self, module, attr):
        self.parents = parent_map(module)
        self.loads = [n for n in _uses(module, attr) if isinstance(n.ctx, ast.Load)]

    def _statement(self, node):
        """The simple statement that always evaluates `node`, a call, before any other call."""
        parent = self.parents.get(id(node))
        while isinstance(parent, ast.expr) and not isinstance(parent, _CONDITIONAL):
            parent = self.parents.get(id(parent))
        if not isinstance(parent, _SIMPLE):
            return None
        calls = [n for n in ast.walk(parent) if isinstance(n, ast.Call)]
        return parent if len(calls) == 1 else None

    def call(self, load):
        """The call of `load` and its statement, or None."""
        parent = self.parents.get(id(load))
        if not (isinstance(parent, ast.Call) and parent.func is load):
            return None
        statement = self._statement(parent)
        return statement and (parent, statement)

    def comparison(self, load):
        """The `load == constant` or `load != constant` that reads `load`, or None."""
        parent = self.parents.get(id(load))
        if not (isinstance(parent, ast.Compare) and len(parent.ops) == 1
                and isinstance(parent.ops[0], (ast.Eq, ast.NotEq))):
            return None
        other = parent.comparators[0] if parent.left is load else parent.left
        return parent if isinstance(other, ast.Constant) else None

    def supported(self):
        return all(
            isinstance(n.value, ast.Name) and (self.call(n) or self.comparison(n))
            for n in self.loads)


class _Lowering(ast.NodeTransformer):
    """Rewrites the stores and reads of `attr`."""

    def __init__(self, attr, method, constant, reads):
        self.flag = f"ESBMC_holds_method_{attr}"
        self.method = method
        self.constant = constant
        self.reads = {id(n): n for n in reads.loads}
        self.guards = {}
        for load in reads.loads:
            found = reads.call(load)
            if found:
                self.guards[id(found[1])] = found[0]
        self.attr = attr

    def _holds_method(self, receiver):
        return ast.Attribute(value=copy.deepcopy(receiver), attr=self.flag, ctx=ast.Load())

    def visit_Compare(self, node):  # pylint: disable=invalid-name,missing-function-docstring
        load = next((s for s in (node.left, *node.comparators) if id(s) in self.reads), None)
        if load is None:
            return self.generic_visit(node)
        held = self._holds_method(load.value)
        if isinstance(node.ops[0], ast.Eq):
            result = ast.BoolOp(op=ast.And(),
                                values=[ast.UnaryOp(op=ast.Not(), operand=held), node])
        else:
            result = ast.BoolOp(op=ast.Or(), values=[held, node])
        return ast.fix_missing_locations(ast.copy_location(result, node))

    def _store(self, node):
        """The stores for `node`, an assignment to the attribute."""
        target = node.targets[0]
        is_method = not isinstance(node.value, ast.Constant)
        if is_method:
            node.value = ast.copy_location(copy.deepcopy(self.constant), node.value)
        flag = ast.Assign(targets=[
            ast.Attribute(value=copy.deepcopy(target.value), attr=self.flag, ctx=ast.Store())
        ],
                          value=ast.Constant(value=is_method))
        return [node, ast.fix_missing_locations(ast.copy_location(flag, node))]

    def visit(self, node):
        """Rewrites `node`, with the TypeError before the statement that calls a constant."""
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == self.attr):
            return self._store(node)
        call = self.guards.get(id(node))
        node = super().visit(node)
        if call is None:
            return node
        kind = type(self.constant.value).__name__
        guard = ast.parse(f"if not x: raise TypeError(\"'{kind}' object is not callable\")").body[0]
        guard.test.operand = self._holds_method(call.func.value)
        for n in ast.walk(guard):
            ast.copy_location(n, call)
        call.func.attr = self.method.name
        return [ast.fix_missing_locations(guard), node]


def lower_method_or_value_attributes(module):
    """Split each attribute that holds a method or a constant, when every use of it is known."""
    if _reflective(module):
        return
    for cls in _unsubclassed([s for s in module.body if isinstance(s, ast.ClassDef)]):
        for attr, (method, constant) in _mixed_attributes(module, cls).items():
            reads = _Reads(module, attr)
            if reads.supported():
                _Lowering(attr, method, constant, reads).visit(module)
