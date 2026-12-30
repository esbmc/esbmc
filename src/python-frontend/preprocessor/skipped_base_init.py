"""Flag an attribute only a skipped base `__init__` sets (#8844, #11152).

When a class defines `__init__` without calling its base's on every path, an
attribute that only the base `__init__` sets is missing on its instances, and
reading it raises AttributeError. The converter lays out one struct per class
with every inherited attribute, so the read would get a value instead. The
base that stores such an attribute is annotated with `esbmc_presence_flagged`,
which gives the attribute a presence flag: every constructor clears it, the
store sets it, and a read where it is clear raises AttributeError.
"""

import ast

from preprocessor.binding_sites import classes_by_name


def _self_stores(fn):
    """Attributes `fn` stores through its first parameter."""
    if not fn.args.args:
        return set()
    me = fn.args.args[0].arg
    return {
        n.attr
        for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
        and isinstance(n.value, ast.Name) and n.value.id == me
    }


def _init(cls):
    return next((s for s in cls.body if isinstance(s, ast.FunctionDef) and s.name == "__init__"),
                None)


def _is_init_call(stmt):
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "__init__")


def _returns(stmt):
    return not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and any(
        isinstance(n, ast.Return) for n in ast.walk(stmt))


def _always_calls_an_init(body):
    """Whether `body` calls an `__init__` or raises before it can return, on
    every path (#9308)."""
    for stmt in body:
        if _is_init_call(stmt) or isinstance(stmt, ast.Raise):
            return True
        if (isinstance(stmt, ast.If) and _always_calls_an_init(stmt.body)
                and _always_calls_an_init(stmt.orelse)):
            return True
        if _returns(stmt):
            return False
    return False


def _ancestors(cls, classes):
    """The module's classes `cls` derives from, or None when one is defined
    elsewhere."""
    # In `class X(X)` the base is an earlier X, such as an imported one.
    others = {name: c for name, c in classes.items() if c is not cls}
    found = []
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id == "object":
            continue
        if not isinstance(base, ast.Name) or base.id not in others:
            return None
        parent = others[base.id]
        above = _ancestors(parent, others)
        if above is None:
            return None
        found += [parent] + above
    return found


def _missing_attributes(cls, classes, outside_stores):
    """Attributes only a base `__init__` that `cls` skips would set."""
    init = _init(cls)
    ancestors = _ancestors(cls, classes)
    if init is None or _always_calls_an_init(init.body) or not ancestors:
        return set()
    from_bases = set()
    for parent in ancestors:
        if _init(parent) is not None:
            from_bases |= _self_stores(_init(parent))
    own = set()
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef):
            own |= _self_stores(stmt)
        own |= {
            t.id
            for t in ast.walk(stmt) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
        }
    return from_bases - own - outside_stores


def _attribute_uses(module, classes):
    """Attributes stored outside every class's `__init__`, and attributes read."""
    inits = {id(n) for c in classes.values() for n in ast.walk(_init(c) or ast.Pass())}
    outside_stores, reads = set(), set()
    for n in ast.walk(module):
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
            reads.add(n.attr)
        elif isinstance(n, ast.Attribute) and id(n) not in inits:
            outside_stores.add(n.attr)
    return outside_stores, reads


def flag_skipped_base_init(module):
    """Annotate each base whose `__init__` stores an attribute that a
    subclass skipping it leaves missing and that is read."""
    classes = classes_by_name(module)
    if len(classes) < 2:
        return
    outside_stores, reads = _attribute_uses(module, classes)
    for cls in classes.values():
        missing = _missing_attributes(cls, classes, outside_stores) & reads
        for parent in _ancestors(cls, classes) if missing else ():
            init = _init(parent)
            stored = missing & _self_stores(init) if init else set()
            if stored:
                parent.esbmc_presence_flagged = sorted(
                    stored | set(getattr(parent, "esbmc_presence_flagged", ())))
