"""Continue super() in the order of the object's class (#13728).

The converter resolves `super().m()` in a class D among the ancestors of D. On an instance of
`class C(D, E)`, Python takes the class after D in the method resolution order of C, which may be
E. So where the two differ, C gets its own copy of the method of D, whose calls name the class that
follows D in C.
"""

import ast
import copy

from preprocessor.binding_sites import binding_sites, classes_by_name, is_name


def _resolution_orders(classes):
    """The classes each class resolves names in, nearest first, by its name. Leaves out a class
    with an ancestor that is neither in `classes` nor `object`."""
    built = {"object": object}
    for cls in classes.values():
        bases = [built.get(getattr(base, "id", None)) for base in cls.bases]
        if None not in bases and not cls.keywords:
            try:
                built[cls.name] = type(cls.name, tuple(bases), {})
            except TypeError:
                pass
    del built["object"]
    return {
        name: [classes[c.__name__] for c in cls.__mro__ if c is not object]
        for name, cls in built.items()
    }


def _method(cls, name):
    return next((s for s in cls.body if isinstance(s, ast.FunctionDef) and s.name == name), None)


def _default_names_member(method, cls):
    """Whether a default of `method` names a member of `cls`, which a copy in another class
    would not find."""
    members = binding_sites(cls)
    defaults = method.args.defaults + [d for d in method.args.kw_defaults if d]
    return any(isinstance(n, ast.Name) and members[n.id] for d in defaults for n in ast.walk(d))


def _is_super_call(node, cls, receiver):
    """Whether `node` is `super().m(...)`, or `super(cls, receiver).m(...)`."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    start = node.func.value
    if not isinstance(start, ast.Call) or not is_name(start.func, "super"):
        return False
    return [getattr(a, "id", None) for a in start.args] in ([], [cls.name, receiver])


def _super_calls(method, cls):
    """The `super().m(...)` calls in `method` of `cls`, or None when it uses super or
    `__class__` in another way, or cannot be copied to another class."""
    if method.decorator_list or not method.args.args or _default_names_member(method, cls):
        return None
    receiver = method.args.args[0].arg
    calls = [n for n in ast.walk(method) if _is_super_call(n, cls, receiver)]
    names = [n for n in ast.walk(method) if isinstance(n, ast.Name)]
    uses = sum(n.id in ("super", "__class__") for n in names)
    rebinds = any(n.id == receiver and not isinstance(n.ctx, ast.Load) for n in names)
    return calls if len(calls) == uses and not rebinds else None


class _Binder:
    """Binds the super() calls that run on instances of `cls`. `inserted` holds the class and
    name of each copy an earlier class got where it defined no method of that name."""

    def __init__(self, cls, orders, inserted):
        self.cls = cls
        self.orders = orders
        self.inserted = inserted
        self.copies = {}
        self.first_definer = {}
        for ancestor in orders[cls.name]:
            for stmt in ancestor.body:
                if isinstance(stmt, ast.FunctionDef):
                    self.first_definer.setdefault(stmt.name, ancestor)

    @staticmethod
    def _targets(order, owner, calls, inserted=()):
        """The class after `owner` in `order` that defines the method of each of `calls`."""
        rest = order[order.index(owner) + 1:]
        return [
            next((c for c in rest
                  if _method(c, call.func.attr) or (c.name, call.func.attr) in inserted), None)
            for call in calls
        ]

    def bind(self, owner, name):
        """This class's copy of `owner`'s method `name`, or None when the method itself does
        the same."""
        key = (owner.name, name)
        if key not in self.copies:
            self.copies[key] = self._copy(owner, name)
        return self.copies[key]

    def _copy(self, owner, name):
        method = copy.deepcopy(_method(owner, name))
        calls = _super_calls(method, owner)
        if calls is None:
            return None
        order = self.orders[self.cls.name]
        targets = self._targets(order, owner, calls)
        if None in targets:
            return None
        copies = [self.bind(c, call.func.attr) for c, call in zip(targets, calls)]
        resolved = self._targets(self.orders[owner.name], owner, calls, self.inserted)
        hidden = self.first_definer[name] is owner and any(
            (c.name, name) in self.inserted for c in order[:order.index(owner)])
        if not any(copies) and targets == resolved and not hidden:
            return None
        for call, target, copied in zip(calls, targets, copies):
            runs = self.cls if copied else target
            call.func.value = ast.copy_location(ast.Name(id=runs.name, ctx=ast.Load()), call)
            call.func.attr = copied.name if copied else call.func.attr
            receiver = ast.Name(id=method.args.args[0].arg, ctx=ast.Load())
            call.args.insert(0, ast.copy_location(receiver, call))
        if self.first_definer[name] is not owner:
            method.name = f"ESBMC_super_{owner.name}_{name}"
        return method

    def run(self):
        """The methods to give the class, each in place of the one it has of that name."""
        for name, owner in self.first_definer.items():
            self.bind(owner, name)
        return [method for method in self.copies.values() if method]


def bind_super_by_object_order(module):
    """Give each class with several bases the copies its methods' super() calls need."""
    classes = classes_by_name(module)
    if sum(isinstance(s, ast.ClassDef) for s in module.body) != len(classes):
        return
    orders = _resolution_orders(classes)
    added = []
    inserted = set()
    for cls in classes.values():
        if len(cls.bases) > 1 and cls.name in orders:
            methods = _Binder(cls, orders, inserted).run()
            added.append((cls, methods))
            inserted.update((cls.name, m.name) for m in methods if not _method(cls, m.name))
    for cls, methods in added:
        # Together, each after those it calls: the converter needs a method that
        # is called through its class to be defined above the call.
        names = {m.name for m in methods}
        kept = [s for s in cls.body if getattr(s, "name", None) not in names]
        first = next((i for i, s in enumerate(cls.body) if s not in kept), len(cls.body))
        cls.body = kept[:first] + methods + kept[first:]
