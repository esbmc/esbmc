"""Mangle private names as CPython does (#13729).

Inside a class, CPython stores an identifier `__x` that does not also end in
`__` as `_C__x`, `C` being the class name without its leading underscores. So
`self.__x` in a class and `self.__x` in its subclass are two attributes, and a
base method keeps reading its own class's one, also once it is copied into a
subclass. This runs before any pass that copies methods or renames classes.

A name is renamed in the class body and in each function in it, and a nested
class renames its own body. An attribute always is, a variable only when the
class binds it, so that a free name such as an ESBMC intrinsic
(`__ESBMC_assume`) keeps its name. As in CPython, neither a call keyword nor
a string, as in `getattr(o, "__x")`, is renamed. Unlike CPython, neither are
the names an import, a match pattern or a type parameter binds in a class.
"""

import ast

_NAMED_BINDERS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler)


def _mangled_name(name, owner):
    """`name` as CPython stores it when it appears in class `owner`."""
    stripped = owner.lstrip("_")
    if not (stripped and name and name.startswith("__")) or name.endswith("__"):
        return name
    return f"_{stripped}{name}"


def _bound_names(cls):
    """The names `cls`'s body, or a function in it, binds."""
    bound = set()
    for node in ast.walk(cls):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, _NAMED_BINDERS) and node is not cls:
            bound.add(node.name)
    return bound


class _Mangler(ast.NodeVisitor):
    """Renames the private names in the body of the class named `owner`."""

    def __init__(self, owner, bound):
        self.owner = owner
        self.bound = bound

    def _rename(self, name):
        return _mangled_name(name, self.owner)

    def visit_ClassDef(self, node):
        # A nested class's body mangles with the name as written; the class is
        # named, decorated and derived in this scope.
        _mangle_class_body(node)
        node.name = self._rename(node.name)
        for child in node.decorator_list + node.bases + node.keywords:
            self.visit(child)

    def visit_FunctionDef(self, node):
        node.name = self._rename(node.name)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

    def visit_ExceptHandler(self, node):
        node.name = self._rename(node.name)
        self.generic_visit(node)

    def visit_arg(self, node):
        node.arg = self._rename(node.arg)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        node.attr = self._rename(node.attr)
        self.generic_visit(node)

    def visit_Name(self, node):
        if node.id in self.bound:
            node.id = self._rename(node.id)

    def visit_Global(self, node):
        node.names = [self._rename(n) if n in self.bound else n for n in node.names]

    visit_Nonlocal = visit_Global  # noqa: N815


def _mangle_class_body(cls):
    mangler = _Mangler(cls.name, _bound_names(cls))
    for stmt in cls.body:
        mangler.visit(stmt)


def mangle_private_names(module):
    """Rename the private names in each class of `module`."""
    pending = [module]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.ClassDef):
            _mangle_class_body(node)
        else:
            pending.extend(ast.iter_child_nodes(node))
