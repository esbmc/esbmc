"""Call `__init_subclass__`, and refuse the class hooks the converter would ignore (#13738).

CPython runs `__init_subclass__` when a subclass is created, so a call to it follows each subclass.
The call runs on the class that defines the hook, so a hook that uses its class is refused.
"""

import ast

from preprocessor.binding_sites import classes_by_name, is_name
from preprocessor.rejection import refuse

_INIT_SUBCLASS = "__init_subclass__"
_REFUSED = {"__setattr__", "__delattr__", "__instancecheck__", "__subclasscheck__", "__set_name__"}


def _hook(cls):
    """The `__init_subclass__` that `cls` defines, or None."""
    return next((s for s in cls.body if getattr(s, "name", None) == _INIT_SUBCLASS), None)


def _inherited_hook(cls, classes):
    """The nearest of `classes` above `cls` that defines `__init_subclass__`, or None."""
    # In `class X(X)` the base is an earlier X, such as an imported one.
    others = {name: c for name, c in classes.items() if c is not cls}
    for base in cls.bases:
        parent = others.get(getattr(base, "id", None))
        found = parent and (parent if _hook(parent) else _inherited_hook(parent, others))
        if found:
            return found
    return None


def _is_object_hook_call(stmt):
    """Whether `stmt` is `super().__init_subclass__(...)`."""
    call = getattr(stmt, "value", None)
    return (isinstance(stmt, ast.Expr) and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute) and call.func.attr == _INIT_SUBCLASS
            and isinstance(call.func.value, ast.Call) and is_name(call.func.value.func, "super"))


def _make_callable(cls, classes, module_name):
    """Turn the hook of `cls` into a class method that a call can name."""
    hook = _hook(cls)
    if _inherited_hook(cls, classes) is None:
        hook.body = [s for s in hook.body if not _is_object_hook_call(s)] or [ast.Pass()]
    parameters = hook.args.posonlyargs + hook.args.args
    uses_class = {"super", "__class__"} | {p.arg for p in parameters[:1]}
    if not parameters or any(
            isinstance(n, ast.Name) and n.id in uses_class for n in ast.walk(hook)):
        refuse(hook, "an __init_subclass__ that uses its class", module_name)
    if not hook.decorator_list:
        hook.decorator_list = [ast.Name(id="classmethod", ctx=ast.Load())]


def _refuse_hooks(module, classes, module_name):
    """Refuse the hooks that are not modelled, and each `__init_subclass__` of a class that a call
    could not name."""
    for cls in [n for n in ast.walk(module) if isinstance(n, ast.ClassDef)]:
        for stmt in cls.body:
            if getattr(stmt, "name", None) in _REFUSED:
                refuse(stmt, f"a class that defines {stmt.name}", module_name)
        if classes.get(cls.name) is not cls and (_hook(cls) or _inherited_hook(cls, classes)):
            refuse(cls, "an __init_subclass__ of a class not defined once at the top level",
                   module_name)


def _hook_call(cls, owner):
    """The call that runs the hook of `owner` for its new subclass `cls`, which gives up the class
    keywords the hook takes."""
    func = ast.Attribute(ast.Name(owner.name, ast.Load()), _INIT_SUBCLASS, ast.Load())
    passed = [k for k in cls.keywords if k.arg != "metaclass"]
    cls.keywords = [k for k in cls.keywords if k.arg == "metaclass"]
    call = ast.copy_location(ast.Expr(ast.Call(func, [], passed)), cls)
    return ast.fix_missing_locations(call)


def lower_class_hooks(module, module_name):
    """Call each `__init_subclass__` where CPython does, and refuse the other hooks."""
    classes = classes_by_name(module)
    _refuse_hooks(module, classes, module_name)
    body = []
    for stmt in module.body:
        body.append(stmt)
        owner = _inherited_hook(stmt, classes) if isinstance(stmt, ast.ClassDef) else None
        if owner:
            body.append(_hook_call(stmt, owner))
    for cls in classes.values():
        if _hook(cls):
            _make_callable(cls, classes, module_name)
    module.body = body
