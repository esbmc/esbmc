"""Raise FrozenInstanceError for a write to a field of a frozen dataclass (#13736).

The converter does not see the option, so each write to an attribute that a frozen dataclass has as
a field follows a check of the object's class.
"""

import ast
import copy

from preprocessor.binding_sites import classes_by_name

_ERROR = "FrozenInstanceError"


def _is_frozen(cls):
    """Whether `cls` is decorated with `dataclass(frozen=True)`."""
    return any(
        isinstance(d, ast.Call) and "dataclass" in (
            getattr(d.func, "id", None), getattr(d.func, "attr", None)) and any(
                k.arg == "frozen" and getattr(k.value, "value", None) is True for k in d.keywords)
        for d in cls.decorator_list)


class _WriteGuard(ast.NodeTransformer):
    """Puts the check before each statement that writes a field of one of `owners`, the frozen
    classes that have a field of each name."""

    def __init__(self, owners):
        self.owners = owners
        self.guarded = False

    def visit(self, node):
        """Check the attributes of named objects that `node` assigns or deletes."""
        if not isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            return super().visit(node)
        value = getattr(node, "value", None)
        if value is None and not isinstance(node, ast.Delete):
            return node
        checks = [
            self._check(node, target, owner, value)
            for target in getattr(node, "targets", None) or [node.target]
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
            for owner in self.owners.get(target.attr, [])
        ]
        self.guarded |= bool(checks)
        return checks + [node]

    @staticmethod
    def _check(stmt, target, owner, value):
        action = "assign to" if value else "delete"
        check = ast.parse(f"if isinstance({target.value.id}, {owner}):\n"
                          f"    raise {_ERROR}(\"cannot {action} field '{target.attr}'\")").body[0]
        if value:
            # The value is evaluated before the write fails.
            check.body.insert(0, ast.Expr(copy.deepcopy(value)))
        for n in ast.walk(check):
            ast.copy_location(n, stmt)
        return check


def guard_frozen_fields(module):
    """Check each write to a field name of the frozen dataclasses `module` defines."""
    owners = {}
    for name, cls in classes_by_name(module).items():
        for stmt in cls.body if _is_frozen(cls) else []:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                owners.setdefault(stmt.target.id, []).append(name)
    guard = _WriteGuard(owners)
    guard.visit(module)
    if guard.guarded:
        first = next(i for i, s in enumerate(module.body)
                     if not isinstance(s, ast.Expr) and getattr(s, "module", None) != "__future__")
        imported = ast.ImportFrom("dataclasses", [ast.alias(_ERROR)], 0)
        module.body.insert(first, ast.copy_location(imported, module.body[first]))
        ast.fix_missing_locations(module)
