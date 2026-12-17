"""A subclass `__init__` that forwards its **kwargs to its base's (#9465).

`class Child(Base)` whose `__init__(self, **kwargs)` calls `Base.__init__(self, **kwargs)` or
`super().__init__(**kwargs)`, where both read **kwargs only as `kwargs.get("key", constant)`.
Each such `__init__` gets a defaulted parameter per key it reads, the forwarding call passes the
base's keys by name, and each construction keeps its keywords. The base ignores the keys only the
subclass reads, as it does in CPython, where it receives them in its **kwargs.
"""

import ast
import copy
from collections import Counter

from preprocessor.check_type_lowering import _bound_names
from preprocessor.kwargs_gets import kwargs_get_defaults, read_kwargs_gets_as_parameters


def _class_defs(module):
    return {s.name: s for s in module.body if isinstance(s, ast.ClassDef)}


def _takes_self_and_kwargs(args):
    plain = len(args.args) == 1 and not (args.defaults or args.vararg or args.posonlyargs)
    return plain and not args.kwonlyargs and args.kwarg is not None


def _kwargs_init(cls):
    """`cls`'s `__init__(self, **kwargs)`, when the class has no other way to
    change what a construction passes it; else None."""
    if cls.keywords or cls.decorator_list:
        return None
    methods = [s for s in cls.body if isinstance(s, ast.FunctionDef)]
    if any(m.name == "__new__" for m in methods):
        return None
    init = next((m for m in methods if m.name == "__init__"), None)
    if init is None or init.decorator_list:
        return None
    if not _takes_self_and_kwargs(init.args):
        return None
    if any(
            isinstance(n, (ast.FunctionDef, ast.Lambda, ast.ClassDef)) for n in ast.walk(init)
            if n is not init):
        return None
    return init


def _forwarding_call(stmt, base, init):
    """The call of `stmt` when it is `base.__init__(self, **kwargs)` or
    `super().__init__(**kwargs)` for `init`'s parameters; else None."""
    if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
        return None
    call = stmt.value
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "__init__"):
        return None
    self_name = init.args.args[0].arg
    by_base = (isinstance(func.value, ast.Name) and func.value.id == base and len(call.args) == 1
               and isinstance(call.args[0], ast.Name) and call.args[0].id == self_name)
    by_super = (isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name)
                and func.value.func.id == "super" and not func.value.args
                and not func.value.keywords and not call.args)
    splat = call.keywords
    if not ((by_base or by_super) and len(splat) == 1 and splat[0].arg is None
            and isinstance(splat[0].value, ast.Name) and splat[0].value.id == init.args.kwarg.arg):
        return None
    return call


def _get_defaults(init, skip=None):
    """The default of each key `init` reads as `kwargs.get`, outside `skip`, or
    None when it reads **kwargs another way or uses a key's name already."""
    skipped = {id(n) for n in ast.walk(skip)} if skip is not None else set()
    nodes = [n for stmt in init.body for n in ast.walk(stmt) if id(n) not in skipped]
    defaults = kwargs_get_defaults(nodes, init.args.kwarg.arg)
    if defaults is None:
        return None
    names = {n.id for n in nodes if isinstance(n, ast.Name)}
    names.add(init.args.args[0].arg)
    return None if names & defaults.keys() else defaults


def _same_constant(a, b):
    return type(a.value) is type(b.value) and a.value == b.value


def _reaches_init_unseen(module, forwarding_funcs):
    """Whether `module` can run an `__init__` other than through a construction
    by class name or one of `forwarding_funcs`: `type(...)`, `__class__` or
    another `.__init__`."""
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and node.id in ("type", "__class__"):
            return True
        if isinstance(node, ast.Attribute) and (node.attr == "__class__" or
                                                (node.attr == "__init__"
                                                 and node not in forwarding_funcs)):
            return True
    return False


def _constructions(module, names, allowed_loads):
    """The calls constructing each class of `names`, or None when a class is
    read other than as a callee or at the loads in `allowed_loads`."""
    calls = {name: [] for name in names}
    callees = set()
    for node in ast.walk(module):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in names):
            calls[node.func.id].append(node)
            callees.add(id(node.func))
    for node in ast.walk(module):
        if (isinstance(node, ast.Name) and node.id in names and isinstance(node.ctx, ast.Load)
                and id(node) not in callees and id(node) not in allowed_loads):
            return None
    return calls


def _passes_only(calls, keys):
    for call in calls:
        names = [kw.arg for kw in call.keywords]
        if call.args or None in names or len(set(names)) != len(names) or not set(names) <= keys:
            return False
    return True


def _base_of(module, child):
    """The class `child` derives from, when that is its one base, a class of
    `module` with no base of its own; else None."""
    if len(child.bases) != 1 or not isinstance(child.bases[0], ast.Name):
        return None
    base = _class_defs(module).get(child.bases[0].id)
    return base if base is not None and not base.bases else None


def _family(module, child):
    """The rewrite of `child` and its base, or None when it does not apply."""
    base = _base_of(module, child)
    child_init = base and _kwargs_init(child)
    base_init = child_init and _kwargs_init(base)
    if not base_init:
        return None
    forwards = [
        call for call in (_forwarding_call(s, base.name, child_init) for s in child_init.body)
        if call is not None
    ]
    if len(forwards) != 1:
        return None
    child_keys = _get_defaults(child_init, forwards[0])
    base_keys = _get_defaults(base_init)
    if child_keys is None or base_keys is None or not child_keys.keys() | base_keys.keys():
        return None
    if any(not _same_constant(child_keys[k], base_keys[k])
           for k in child_keys.keys() & base_keys.keys()):
        return None
    return base, base_init, child_init, forwards[0], child_keys, base_keys


def _missing(keys, present):
    return {k: v for k, v in keys.items() if k not in present}


def _forward_base_keys(forward, base_keys):
    forward.keywords = [
        ast.keyword(arg=key, value=ast.Name(id=key, ctx=ast.Load())) for key in base_keys
    ]


def _subclasses(module, base):
    return [
        n for n in ast.walk(module) if isinstance(n, ast.ClassDef) and any(
            isinstance(b, ast.Name) and b.id == base.name for b in n.bases)
    ]


def _allowed_loads(members):
    """The reads of a base name that the rewrite leaves valid: each subclass's base
    list and `Base.__init__` forwarding call."""
    allowed = {id(child.bases[0]) for child, _ in members}
    for _, family in members:
        if isinstance(family[3].func.value, ast.Name):
            allowed.add(id(family[3].func.value))
    return allowed


def _rewritable_keys(module, found, members, bind_counts):
    """The keys each of `members` takes after the rewrite of `found`'s base, or
    None when the module breaks what the rewrite assumes."""
    base, base_keys = found[0], found[5]
    names = {base.name, *(child.name for child, _ in members)}
    forwarding_funcs = [family[3].func for _, family in members]
    if (any(bind_counts[name] != 1 for name in names)
            or _reaches_init_unseen(module, forwarding_funcs)):
        return None
    calls = _constructions(module, names, _allowed_loads(members))
    if calls is None or not _passes_only(calls[base.name], base_keys.keys()):
        return None
    merged = [{**family[4], **_missing(base_keys, family[4])} for _, family in members]
    if any(not _passes_only(calls[child.name], keys.keys())
           for (child, _), keys in zip(members, merged)):
        return None
    return merged


def forward_init_kwargs(module):
    """Rewrite a base and the subclasses that forward their **kwargs to its `__init__`."""
    if any(
            isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
            for n in ast.walk(module)):
        return
    bind_counts = Counter(name for node in ast.walk(module) for name in _bound_names(node))
    done = set()
    for first in list(_class_defs(module).values()):
        found = _family(module, first)
        if found is None or found[0].name in done:
            continue
        done.add(found[0].name)
        members = [(child, _family(module, child)) for child in _subclasses(module, found[0])]
        if any(family is None or _subclasses(module, child) for child, family in members):
            continue
        merged = _rewritable_keys(module, found, members, bind_counts)
        if merged is None:
            continue
        read_kwargs_gets_as_parameters(found[1], found[5])
        for (_, family), keys in zip(members, merged):
            _forward_base_keys(family[3], found[5])
            read_kwargs_gets_as_parameters(family[2], copy.deepcopy(keys))
