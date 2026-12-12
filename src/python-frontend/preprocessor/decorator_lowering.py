"""Apply a decorator the program itself defines (#8419).

`@d def f` binds `f` to `d(f)`. The converter otherwise ignored a decorator,
so the undecorated function ran instead of what the decorator returns.
"""

import ast
import copy
from collections import Counter

from preprocessor.check_type_lowering import _bound_names
from preprocessor.rejection import attach_location

UNDECORATED_PREFIX = "ESBMC_undecorated_"
NOT_CALLABLE_PREFIX = "ESBMC_not_callable_"


def _decorator_root(decorator):
    return decorator.func if isinstance(decorator, ast.Call) else decorator


def _is_user_decorator(decorator, user_functions):
    root = _decorator_root(decorator)
    return isinstance(root, ast.Name) and root.id in user_functions


def _refuse(node, what, module_name):
    exc = NotImplementedError(f"{what} is not supported")
    attach_location(exc, node, module_name)
    raise exc


def _returns_lambda(function):
    return any(
        isinstance(n, ast.Return) and isinstance(n.value, ast.Lambda) for n in ast.walk(function))


def _is_factory_call(decorator):
    """`@factory(args)` whose arguments call nothing: they are evaluated after
    the def here, while CPython evaluates them before its defaults."""
    return isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and not any(
        isinstance(n, ast.Call) for arg in decorator.args + decorator.keywords
        for n in ast.walk(arg))


def _check_decorators(function, defined, original, module_name):
    for decorator in function.decorator_list:
        spelled = ast.unparse(decorator)
        if not (isinstance(decorator, ast.Name) or _is_factory_call(decorator)):
            _refuse(decorator, f"the decorator @{spelled}", module_name)
        if not _is_user_decorator(decorator, defined):
            _refuse(decorator, f"the decorator @{spelled} beside one this program defines",
                    module_name)
        root = _decorator_root(decorator).id
        if any(_is_user_decorator(d, defined) for d in original[id(defined[root])]):
            _refuse(decorator, f"the decorator @{spelled}, itself decorated,", module_name)
        if _returns_lambda(defined[root]):
            _refuse(decorator, f"the decorator @{spelled}, which returns a lambda,", module_name)


def _returned_wrapper(decorator):
    """The def that the body of `decorator` only defines and returns, or None."""
    body = decorator.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 2:
        return None
    wrapper, ret = body
    if not isinstance(wrapper, ast.FunctionDef) or wrapper.decorator_list:
        return None
    returns_it = isinstance(ret, ast.Return) and isinstance(ret.value, ast.Name)
    return wrapper if returns_it and ret.value.id == wrapper.name else None


def _liftable(wrapper, param):
    """Whether `wrapper` means the same at top level once `param` is replaced:
    it neither binds `param` nor refers to itself or its enclosing scope."""
    nodes = list(ast.walk(wrapper))
    if any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in nodes):
        return False
    if any(isinstance(n, ast.Name) and n.id == wrapper.name for n in nodes):
        return False
    bound = {b for n in nodes[1:] for b in _bound_names(n)}
    return not {param, wrapper.name} & bound


def _has_plain_params(function):
    args = function.args
    return not (args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg)


def _lifted_wrapper(decorator, inner, name, captured=None):
    """The wrapper `decorator` returns, as a top-level def `name` that calls
    `inner` in place of the decorator's parameter, or None. `captured` renames
    the names of an enclosing factory the wrapper reads.

    Applying such a decorator has no other effect, so a call to the decorated
    function becomes a direct call, whose arguments type the wrapper's
    parameters (#9319).
    """
    captured = captured or {}
    if len(decorator.args.args) != 1 or not _has_plain_params(decorator):
        return None
    wrapper = _returned_wrapper(decorator)
    if wrapper is None:
        return None
    renames = {**captured, decorator.args.args[0].arg: inner}
    if len(renames) != len(captured) + 1 or not all(_liftable(wrapper, p) for p in renames):
        return None
    if any(isinstance(n, ast.Name) and n.id == decorator.name for n in ast.walk(wrapper)):
        return None
    lifted = copy.deepcopy(wrapper)
    lifted.name = name
    for n in ast.walk(lifted):
        if isinstance(n, ast.Name) and n.id in renames:
            n.id = renames[n.id]
    return lifted


def _factory_arguments(factory, call):
    """Each parameter of `factory` with the expression `call` binds it to, or
    None when the binding is not a plain one."""
    params = [a.arg for a in factory.args.args]
    if not _has_plain_params(factory) or len(call.args) > len(params):
        return None
    if any(isinstance(a, ast.Starred) for a in call.args):
        return None
    bound = dict(zip(params, call.args))
    for keyword in call.keywords:
        if keyword.arg not in params or keyword.arg in bound:
            return None
        bound[keyword.arg] = keyword.value
    defaults = factory.args.defaults
    for param, default in zip(params[len(params) - len(defaults):], defaults):
        # A default is evaluated once, when the factory is defined.
        if param not in bound and isinstance(default, ast.Constant):
            bound[param] = default
    return bound if len(bound) == len(params) else None


def _lifted_factory(factory, call, inner, name, prefix):
    """`@factory(args)` as an assignment of each argument to a top-level name,
    then the wrapper lifted as `_lifted_wrapper` does, reading those names in
    place of the factory's parameters; or None."""
    bound = _factory_arguments(factory, call)
    decorator = _returned_wrapper(factory)
    if bound is None or decorator is None or not _has_plain_params(decorator):
        return None
    captured = {param: f"{prefix}_{param}" for param in bound}
    lifted = _lifted_wrapper(decorator, inner, name, captured)
    if lifted is None:
        return None
    assignments = [
        ast.Assign(targets=[ast.Name(id=captured[p], ctx=ast.Store())], value=copy.deepcopy(value))
        for p, value in bound.items()
    ]
    return assignments + [lifted]


def _lifted(decorator, definition, value, name, clone_name):
    """The statements lifting `decorator` applied to `value`, or None."""
    if not isinstance(value, ast.Name):
        return None
    if isinstance(decorator, ast.Name):
        lifted = _lifted_wrapper(definition, value.id, name)
        return lifted and [lifted]
    return _lifted_factory(definition, decorator, value.id, name, clone_name)


def _applied_clone(decorator, definition, value, clone_name):
    """A copy of the decorator `definition`, and the call applying it to `value`."""
    clone = copy.deepcopy(definition)
    clone.name = clone_name
    applied = ast.Name(id=clone.name, ctx=ast.Load())
    if isinstance(decorator, ast.Call):
        applied = ast.Call(func=applied,
                           args=copy.deepcopy(decorator.args),
                           keywords=copy.deepcopy(decorator.keywords))
    return clone, ast.Call(func=applied, args=[value], keywords=[])


def _own_nodes(function):
    """The nodes of the body of `function` outside its nested scopes."""
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            yield node
            pending.extend(ast.iter_child_nodes(node))


def _own_returns(function):
    return [node for node in _own_nodes(function) if isinstance(node, ast.Return)]


def _constant_kind(function):
    """The type name of the constant every `return` of `function` gives, or None."""
    if not function.body or not isinstance(function.body[-1], ast.Return):
        return None
    kinds = {
        type(r.value.value).__name__ if isinstance(r.value, ast.Constant) else None
        for r in _own_returns(function)
    }
    return next(iter(kinds)) if len(kinds) == 1 else None


def _never_callable_kind(value, defs):
    """The type name of `value` when it is a constant, or a call with no arguments of a def in
    `defs` that returns only constants of one type; else None."""
    if isinstance(value, ast.Constant):
        return type(value.value).__name__
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and not value.args
            and not value.keywords and value.func.id in defs):
        return _constant_kind(defs[value.func.id])
    return None


def _applied_decorator(clone, decorator, defined):
    """The def applying `decorator` calls on the decorated function, with the defs its body
    may call by name: `clone` itself, or the nested def a factory `clone` ends by returning."""
    if not isinstance(decorator, ast.Call):
        return clone, defined
    nested = [s for s in clone.body if isinstance(s, ast.FunctionDef)]
    last = clone.body[-1]
    if not (isinstance(last, ast.Return) and isinstance(last.value, ast.Name)):
        return None, {}
    names = Counter(n.name for n in nested)
    applied = [n for n in nested if n.name == last.value.id]
    if len(applied) != 1 or any(count > 1 for count in names.values()):
        return None, {}
    return applied[0], {n.name: n for n in nested}


def _not_callable_stub(function, kind):
    """A def with the parameters of `function` raising the TypeError of calling a `kind`. Its
    unreachable `return` of a call of `function` gives it the same return type."""
    params = ", ".join(a.arg for a in function.args.args)
    stub = ast.parse(f"def {NOT_CALLABLE_PREFIX}{function.name}({params}):\n"
                     f"    raise TypeError(\"'{kind}' object is not callable\")\n"
                     f"    return {UNDECORATED_PREFIX}{function.name}({params})\n").body[0]
    stub.args = copy.deepcopy(function.args)
    stub.returns = copy.deepcopy(function.returns)
    for node in ast.walk(stub):
        ast.copy_location(node, function)
    return stub


def _raise_for_never_callable_returns(clone, decorator, defined, function):
    """When the decorator applied by `clone` returns its parameter on one path and a value no
    call accepts on another, return in its place a def with the parameters of `function` that
    raises the TypeError calling that value raises (#10457). The statements to add before
    `clone`."""
    applied, defs = _applied_decorator(clone, decorator, defined)
    if (applied is None or len(applied.args.args) != 1 or not _has_plain_params(applied)
            or not _has_plain_params(function)):
        return []
    param = applied.args.args[0].arg
    returns = _own_returns(applied)
    if not any(isinstance(r.value, ast.Name) and r.value.id == param for r in returns):
        return []
    kinds = {id(r): _never_callable_kind(r.value, defs) for r in returns}
    rewritten = {kind for kind in kinds.values() if kind}
    if len(rewritten) != 1:
        return []
    stub = _not_callable_stub(function, rewritten.pop())

    def replaced(stmt):
        if not kinds.get(id(stmt)):
            return [stmt]
        done = ast.copy_location(ast.Return(value=ast.Name(id=stub.name, ctx=ast.Load())), stmt)
        if isinstance(stmt.value, ast.Constant):
            return [done]
        return [ast.copy_location(ast.Expr(value=stmt.value), stmt), done]

    for node in [applied, *_own_nodes(applied)]:
        for field in ("body", "orelse", "finalbody"):
            statements = getattr(node, field, None)
            if isinstance(statements, list):
                setattr(node, field, [new for stmt in statements for new in replaced(stmt)])
    return [stub]


def _rebind(function, defined, original, module_name, lift_only=False):
    """`def f` renamed, then `f = d1(d2(renamed))`, as Python applies them;
    a factory `@d(a)` applies `d(a)`. With `lift_only`, None unless every
    wrapper lifts, leaving `function` as it was.

    Each application calls its own copy of the decorator. A nested function
    is one static function here, so the function a wrapper captures would
    otherwise be shared by every function the decorator is applied to.
    """
    _check_decorators(function, defined, original, module_name)
    name = function.name
    statements = []
    value = ast.Name(id=UNDECORATED_PREFIX + name, ctx=ast.Load())
    for position, decorator in reversed(list(enumerate(function.decorator_list))):
        definition = defined[_decorator_root(decorator).id]
        clone_name = f"ESBMC_{definition.name}_{position}_for_{name}"
        lifted = _lifted(decorator, definition, value, clone_name if position else name, clone_name)
        if lifted:
            statements.extend(lifted)
            value = ast.Name(id=lifted[-1].name, ctx=ast.Load())
            continue
        if lift_only:
            return None
        clone, value = _applied_clone(decorator, definition, value, clone_name)
        if position == len(function.decorator_list) - 1:
            statements.extend(_raise_for_never_callable_returns(clone, decorator, defined,
                                                                function))
        statements.append(clone)
    function.name = UNDECORATED_PREFIX + name
    function.decorator_list = []
    if not (isinstance(value, ast.Name) and value.id == name):
        statements.append(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value))
    for statement in statements:
        ast.fix_missing_locations(ast.copy_location(statement, function))
    return statements


class _CallThroughClass(ast.NodeTransformer):
    """Read `inner` as the attribute of class `cls_name`."""

    def __init__(self, inner, cls_name):
        self.inner = inner
        self.cls_name = cls_name

    def visit_Name(self, node):
        if node.id != self.inner:
            return node
        owner = ast.Name(id=self.cls_name, ctx=ast.Load())
        return ast.copy_location(ast.Attribute(value=owner, attr=self.inner, ctx=ast.Load()), node)


def _is_method_wrapper(lifted):
    """Whether `lifted` takes the instance and has the same meaning in a class
    body, which evaluates its defaults in the class scope."""
    return lifted is not None and lifted.args.args and _has_plain_params(lifted) and all(
        isinstance(d, ast.Constant) for d in lifted.args.defaults)


def _is_method_decorator(decorator, defined):
    """`@d` or `@factory(constants)` naming a def this program defines. The
    arguments of a factory are bound at module level ahead of the class, which
    a constant reads the same as the class body would."""
    if isinstance(decorator, ast.Call):
        arguments = decorator.args + [k.value for k in decorator.keywords]
        return _is_factory_call(decorator) and decorator.func.id in defined and all(
            isinstance(a, ast.Constant) for a in arguments)
    return isinstance(decorator, ast.Name) and decorator.id in defined


def _lowered_method(method, cls_name, defined, original, module_name):
    """`@d def m` in class `cls_name` as `def ESBMC_undecorated_m`, then the
    wrapper each `d` returns lifted as a method that calls the method below it
    through the class, as `(statements before the class, class statements)`;
    or None.

    A function stored in a class is a method, so the lifted wrapper is bound
    to the instance as the one `d` returns would be (#9798).
    """
    decorators = method.decorator_list
    if method.name.startswith("__") or not all(
            _is_method_decorator(d, defined) for d in decorators):
        return None
    _check_decorators(method, defined, original, module_name)
    inner = UNDECORATED_PREFIX + method.name
    hoisted, lifted_methods = [], []
    for position, decorator in reversed(list(enumerate(decorators))):
        definition = defined[_decorator_root(decorator).id]
        clone_name = f"ESBMC_{definition.name}_{position}_for_{cls_name}_{method.name}"
        name = clone_name if position else method.name
        if isinstance(decorator, ast.Name):
            statements = [_lifted_wrapper(definition, inner, name)]
        else:
            statements = _lifted_factory(definition, decorator, inner, name, clone_name) or [None]
        lifted = statements[-1]
        if not _is_method_wrapper(lifted):
            return None
        _CallThroughClass(inner, cls_name).visit(lifted)
        hoisted.extend(statements[:-1])
        lifted_methods.append(lifted)
        inner = lifted.name
    method.name = UNDECORATED_PREFIX + method.name
    method.decorator_list = []
    for statement in hoisted + lifted_methods:
        ast.fix_missing_locations(ast.copy_location(statement, method))
    return hoisted, [method] + lifted_methods


def _lower_method_decorators(cls, defined, original, module_name, bind_counts):
    """Lower each method of `cls` that `_lowered_method` can, while `cls` is
    bound once so the lifted calls through it reach this class. Returns the
    statements to run before `cls`."""
    if bind_counts[cls.name] != 1:
        return []
    hoisted, body = [], []
    for stmt in cls.body:
        lowered = isinstance(stmt, ast.FunctionDef) and stmt.decorator_list and _lowered_method(
            stmt, cls.name, defined, original, module_name)
        if lowered:
            hoisted.extend(lowered[0])
        body.extend(lowered[1] if lowered else [stmt])
    cls.body = body
    return hoisted


_SCOPED = (ast.Lambda, ast.NamedExpr, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.Yield, ast.YieldFrom, ast.Await)


def _stores_attribute_of(store, param):
    """Whether `store` only assigns attributes of `param`, binding no name."""
    if isinstance(store, ast.Assign):
        targets = store.targets
    elif isinstance(store, ast.AugAssign):
        targets = [store.target]
    else:
        return False
    return all(
        isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == param
        for t in targets) and not any(isinstance(n, _SCOPED) for n in ast.walk(store))


def _class_updates(decorator):
    """The attribute stores of a decorator that only sets attributes of its
    parameter and returns it, as `(param, stores)`, or None."""
    params = decorator.args.args
    if len(params) != 1 or decorator.args.defaults or not _has_plain_params(decorator):
        return None
    param = params[0].arg
    body = decorator.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    returns_param = body and isinstance(body[-1], ast.Return) and isinstance(
        body[-1].value, ast.Name) and body[-1].value.id == param
    if not returns_param or not all(_stores_attribute_of(s, param) for s in body[:-1]):
        return None
    return param, body[:-1]


def _decorated_class(cls, defined):
    """`@d class C` as the class, then the attribute stores of each `d`, applied
    bottom-up as Python does, with `C` in place of its parameter; or None.
    Each `d` returns its argument, so `C` stays bound to the class."""
    statements = []
    for decorator in reversed(cls.decorator_list):
        definition = isinstance(decorator, ast.Name) and defined.get(decorator.id)
        # A decorated decorator was renamed when its own decorators were lowered.
        renamed = definition and definition.name != decorator.id
        updates = definition and not renamed and _class_updates(definition)
        if not updates:
            return None
        param, stores = updates
        for store in copy.deepcopy(stores):
            for n in ast.walk(store):
                if isinstance(n, ast.Name) and n.id == param:
                    n.id = cls.name
            statements.append(ast.fix_missing_locations(ast.copy_location(store, cls)))
    cls.decorator_list = []
    _declare_new_attributes(cls, statements)
    return statements


def _subclass_decorator(decorator):
    """The parameter and the class of a decorator whose body only defines a
    class deriving from its parameter and returns that class, or None. Neither
    name may be bound inside the class, so each read of them is free there."""
    params = decorator.args.args
    if len(params) != 1 or decorator.args.defaults or not _has_plain_params(decorator):
        return None
    param = params[0].arg
    body = decorator.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 2 or not isinstance(body[0], ast.ClassDef):
        return None
    inner, ret = body
    derives = not inner.decorator_list and not inner.keywords and len(inner.bases) == 1 and \
        isinstance(inner.bases[0], ast.Name) and inner.bases[0].id == param
    returns_inner = isinstance(ret, ast.Return) and isinstance(
        ret.value, ast.Name) and ret.value.id == inner.name
    rebinds = any(
        {param, inner.name} & set(_bound_names(n)) or isinstance(n, (ast.Global, ast.Nonlocal))
        for n in ast.walk(inner) if n is not inner)
    return (param, inner) if derives and returns_inner and not rebinds else None


def _subclassed_class(cls, defined):
    """`@d class C`, where `d` returns a subclass of its argument, as the class
    renamed to `ESBMC_undecorated_C`, then a copy of `d`'s class named `C`
    that derives from it (#10369); or None."""
    if len(cls.decorator_list) != 1 or not isinstance(cls.decorator_list[0], ast.Name):
        return None
    name = cls.decorator_list[0].id
    definition = defined.get(name)
    found = definition and definition.name == name and _subclass_decorator(definition)
    if not found:
        return None
    param, inner = found
    base = UNDECORATED_PREFIX + cls.name
    subclass = copy.deepcopy(inner)
    subclass.name = cls.name
    for node in ast.walk(subclass):
        if isinstance(node, ast.Name) and node.id in (param, inner.name):
            node.id = base if node.id == param else cls.name
    cls.name = base
    cls.decorator_list = []
    return [ast.fix_missing_locations(ast.copy_location(subclass, cls))]


def _lowered_class_decorators(cls, user_functions, defined):
    """The statements `_subclassed_class` or `_decorated_class` adds after
    `cls`, when every decorator of `cls` is one this program defines."""
    if cls.decorator_list and all(
            _is_user_decorator(d, user_functions) for d in cls.decorator_list):
        return _subclassed_class(cls, defined) or _decorated_class(cls, defined) or []
    return []


def _declare_new_attributes(cls, stores):
    """Bind at the top of the class body each attribute a store gives a
    constant and the body never names, so the converter knows it as a class
    attribute. The store runs right after the body, which cannot read the
    binding first since it does not name it."""
    named = {n.id for stmt in cls.body for n in ast.walk(stmt) if isinstance(n, ast.Name)}
    named |= {b for stmt in cls.body for b in _bound_names(stmt)}
    declarations = []
    for store in stores:
        if not isinstance(store, ast.Assign) or not isinstance(store.value, ast.Constant):
            continue
        for target in store.targets:
            if target.attr not in named:
                named.add(target.attr)
                declaration = ast.Assign(targets=[ast.Name(id=target.attr, ctx=ast.Store())],
                                         value=copy.deepcopy(store.value))
                declarations.append(ast.fix_missing_locations(ast.copy_location(declaration, cls)))
    cls.body[:0] = declarations


def _guarded_return(stmt):
    """(test, value) of `if test: return value` with no else; else None."""
    if (isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.Return)):
        return stmt.test, stmt.body[0].value
    return None


def _has_nested_scope(arms):
    """Whether a test or value of `arms` holds a lambda, comprehension or
    assignment expression."""
    scopes = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr)
    parts = [part for arm in arms for part in arm if part]
    return any(isinstance(n, scopes) for part in parts for n in ast.walk(part))


def _choice_arms(decorator):
    """The (test, value) arms of a one-parameter `decorator` whose body only
    returns a value chosen by `if test: return value` statements, the last arm
    with test None; else None."""
    args = decorator.args
    body = decorator.body[1:] if ast.get_docstring(decorator) else decorator.body
    if len(args.args) != 1 or args.defaults or not _has_plain_params(decorator) or not body:
        return None
    if not isinstance(body[-1], ast.Return):
        return None
    arms = [_guarded_return(stmt) for stmt in body[:-1]] + [(None, body[-1].value)]
    if any(arm is None or arm[1] is None for arm in arms) or _has_nested_scope(arms):
        return None
    return arms


def _inlined_choice(function, decorator, defined, later=frozenset()):
    """`@decorator def f`, where `decorator` only chooses what it returns, as
    the def renamed and then `f` assigned the chosen value in an if-chain at
    the decoration point, where CPython evaluates the decorator's tests. A
    free name of `decorator` resolves in the enclosing scope either way. A
    value no call accepts is evaluated, then `f` is bound to a def raising the
    TypeError of calling it (#10457). A value reading a def in `later`, which
    the enclosing body binds only after this point, raises NameError (#8960).
    None when `decorator` has another shape."""
    arms = _choice_arms(decorator)
    if arms is None or not _has_plain_params(function):
        return None
    kinds = [_never_callable_kind(value, defined) for _, value in arms]
    if len({kind for kind in kinds if kind}) > 1:
        return None
    stubs = [_not_callable_stub(function, kind) for kind in kinds if kind][:1]
    param = decorator.args.args[0].arg
    name = function.name
    function.name = UNDECORATED_PREFIX + name
    function.decorator_list = []

    def renamed(node):
        node = copy.deepcopy(node)
        for read in ast.walk(node):
            if isinstance(read, ast.Name) and read.id == param:
                read.id = function.name
        return node

    def bind(value, kind):
        target = [ast.Name(id=name, ctx=ast.Store())]
        unbound = sorted({n.id for n in ast.walk(value) if isinstance(n, ast.Name)} & later)
        if unbound and isinstance(value, ast.IfExp):
            return [
                ast.If(test=renamed(value.test),
                       body=bind(value.body, kind),
                       orelse=bind(value.orelse, kind))
            ]
        if unbound:
            message = f"cannot access free variable '{unbound[0]}'"
            error = ast.Call(func=ast.Name(id="NameError", ctx=ast.Load()),
                             args=[ast.Constant(value=message)],
                             keywords=[])
            return [ast.Raise(exc=error, cause=None)]
        if not kind:
            return [ast.Assign(targets=target, value=renamed(value))]
        bound = ast.Assign(targets=target, value=ast.Name(id=stubs[0].name, ctx=ast.Load()))
        return [bound] if isinstance(value,
                                     ast.Constant) else [ast.Expr(value=renamed(value)), bound]

    chain = []
    for (test, value), kind in reversed(list(zip(arms, kinds))):
        chain = (bind(value, kind) if test is None else
                 [ast.If(test=renamed(test), body=bind(value, kind), orelse=chain)])
    return [ast.fix_missing_locations(ast.copy_location(stmt, function)) for stmt in stubs + chain]


def _choosing_def(factory, params):
    """The def `factory`'s body returns, when the body only defines plain defs
    and returns one that `_choice_arms` accepts, whose parameter shadows no
    name of the factory and whose name only the return reads, and the
    others, which may read no name of the factory's scope; else None."""
    body = factory.body[1:] if ast.get_docstring(factory) else factory.body
    if not body or not isinstance(body[-1], ast.Return):
        return None
    defs, returned = body[:-1], getattr(body[-1].value, "id", None)
    local = set(params) | {d.name for d in defs}
    chosen = [d for d in defs if isinstance(d, ast.FunctionDef) and d.name == returned]
    if len(chosen) != 1 or len(local) != len(params) + len(defs) or any(
            not isinstance(d, ast.FunctionDef) or d.decorator_list for d in defs):
        return None
    siblings = [d for d in defs if d is not chosen[0]]
    if _choice_arms(chosen[0]) is None or chosen[0].args.args[0].arg in local:
        return None
    reads = [(n, chosen[0].name) for n in ast.walk(chosen[0])]
    reads += [(n, name) for d in siblings for n in ast.walk(d) for name in local]
    if any(
            isinstance(n, (ast.Global, ast.Nonlocal)) or isinstance(n, ast.Name) and n.id == name
            for n, name in reads):
        return None
    return chosen[0], siblings


def _factory_choice(factory, call, prefix):
    """The decorator `_choosing_def` finds in `factory`, reading `prefix`-named
    top-level copies of the other defs and of the parameters `call` binds, and
    the statements binding those copies; or None (#10371)."""
    bound = _factory_arguments(factory, call)
    found = bound is not None and _choosing_def(factory, bound)
    if not found:
        return None
    chosen, siblings = found
    renames = {name: f"{prefix}_{name}" for name in [*bound, *(d.name for d in siblings)]}
    decorator = copy.deepcopy(chosen)
    for node in ast.walk(decorator):
        if isinstance(node, ast.Name) and node.id in renames:
            node.id = renames[node.id]
    statements = [
        ast.Assign(targets=[ast.Name(id=renames[p], ctx=ast.Store())], value=copy.deepcopy(v))
        for p, v in bound.items()
    ]
    for sibling in siblings:
        statements.append(copy.deepcopy(sibling))
        statements[-1].name = renames[sibling.name]
    return decorator, statements


def _inlined_factory_choice(function, defined):
    """`@factory(args) def f`, where `_factory_choice` accepts `factory`, as
    the statements binding its arguments and defs at top level, then
    `_inlined_choice` of its decorator; or None."""
    call = function.decorator_list[0] if len(function.decorator_list) == 1 else None
    if not _is_factory_call(call) or call.func.id not in defined:
        return None
    found = _factory_choice(defined[call.func.id], call,
                            f"ESBMC_{call.func.id}_for_{function.name}")
    if found is None:
        return None
    decorator, statements = found
    siblings = {s.name: s for s in statements if isinstance(s, ast.FunctionDef)}
    chain = _inlined_choice(function, decorator, {**defined, **siblings})
    if chain is None:
        return None
    for statement in statements:
        ast.fix_missing_locations(ast.copy_location(statement, function))
    return statements + chain


def _lowered_local_def(stmt, defined, original, module_name, later):
    """The statements lowering the decorators of the local def `stmt`, [] when
    they do not lower, and the names of the decorators inlined at it."""
    if not stmt.decorator_list or not all(
            _is_user_decorator(d, defined) for d in stmt.decorator_list):
        return [], ()
    lowered = _rebind(stmt, defined, original, module_name, lift_only=True)
    decorator = stmt.decorator_list[0] if len(stmt.decorator_list) == 1 else None
    if lowered is None and isinstance(decorator, ast.Name):
        lowered = _inlined_choice(stmt, defined[decorator.id], defined, later)
        return lowered or [], (decorator.id, ) if lowered else ()
    return lowered or [], ()


def _defs_bound_once(body, bind_counts):
    """The names of the defs of `body` that its function binds only there."""
    return {s.name for s in body if isinstance(s, ast.FunctionDef) and bind_counts[s.name] == 1}


def _lower_body_decorators(function, module_name):
    """Lower each def of the body of `function` decorated only by defs that
    body binds once before it, when every wrapper lifts. The lifted def reads
    a free name where the wrapper would: the decorator binds only its
    parameter and the wrapper."""
    if any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(function)):
        return
    bind_counts = Counter(name for node in ast.walk(function) for name in _bound_names(node))
    defined, original, body, inlined = {}, {}, [], set()
    pending = _defs_bound_once(function.body, bind_counts)
    for stmt in function.body:
        body.append(stmt)
        if not isinstance(stmt, ast.FunctionDef):
            continue
        pending.discard(stmt.name)
        original[id(stmt)] = list(stmt.decorator_list)
        lowered, inlined_here = _lowered_local_def(stmt, defined, original, module_name, pending)
        body.extend(lowered)
        inlined.update(inlined_here)
        if bind_counts[stmt.name] == 1:
            defined[stmt.name] = stmt
    # A decorator inlined at each use is left unread; its returns would still
    # count as function values the dispatch must type.
    read = {
        n.id
        for n in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    function.body = [
        stmt for stmt in body
        if not (isinstance(stmt, ast.FunctionDef) and stmt.name in inlined - read)
    ]


def _refuse_later_decorators(function, user_functions, defined, module_name):
    """Refuse a decorator this program defines only further down."""
    for decorator in function.decorator_list:
        if _is_user_decorator(decorator,
                              user_functions) and _decorator_root(decorator).id not in defined:
            _refuse(decorator, f"the decorator @{ast.unparse(decorator)}, defined after its use,",
                    module_name)


def _refuse_local_decorators(module, module_name):
    """Refuse a decorator a function body defines: it would be ignored."""
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    functions = [
        n for n in ast.walk(module) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for func in functions:
        local = {s.name for s in func.body if isinstance(s, ast.FunctionDef)}
        for node in ast.walk(func):
            decorators = node.decorator_list if isinstance(node, scopes) else []
            for decorator in decorators:
                if node is not func and _is_user_decorator(decorator, local):
                    _refuse(decorator, "a decorator a function body defines", module_name)


def _refuse_nested_decorators(module, user_functions, module_name):
    """Refuse a decorator this program defines anywhere but on a top-level def."""
    top_level = {id(s) for s in module.body if isinstance(s, ast.FunctionDef)}
    for node in ast.walk(module):
        if not isinstance(
                node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or id(node) in top_level:
            continue
        for decorator in node.decorator_list:
            if _is_user_decorator(decorator, user_functions):
                _refuse(decorator,
                        "a decorator this program defines on a method, nested function or class",
                        module_name)


def _module_scope_nodes(node):
    """The nodes of `node` that run in the module's scope: a nested def, lambda,
    class or comprehension contributes only itself and what it evaluates there."""
    yield node
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        children = node.decorator_list
        if not isinstance(node, ast.ClassDef):
            children = children + node.args.defaults + [d for d in node.args.kw_defaults if d]
    elif isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        children = []
    else:
        children = list(ast.iter_child_nodes(node))
    for child in children:
        yield from _module_scope_nodes(child)


def _module_decorated(top):
    """The defs and classes of the top-level statement `top` whose decorators the
    module scope evaluates, and the methods of a top-level class, whose
    decorators read module names that the class body does not bind."""
    scoped = [n for n in _module_scope_nodes(top) if hasattr(n, "decorator_list")]
    if isinstance(top, ast.ClassDef):
        scoped += [s for s in top.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return scoped


def _class_bindings(top):
    """The names the body of the top-level class `top` binds, which its methods'
    decorators read in place of the module's; empty for any other statement."""
    if not isinstance(top, ast.ClassDef):
        return set()
    return {b for stmt in top.body for n in _module_scope_nodes(stmt) for b in _bound_names(n)}


def _module_bindings(module, name):
    """How many times the module scope binds `name`; any `global name` counts too."""
    count = sum(name in _bound_names(n) for n in _module_scope_nodes(module))
    return count + sum(isinstance(n, ast.Global) and name in n.names for n in ast.walk(module))


def _alias_target(name, position, module):
    """The def `name` stands for at the top-level statement `position`: `name`
    itself bound once in the module scope, by a top-level `name = d` before it,
    where `d` is a top-level def bound once before that; else None."""
    defs = {s.name: i for i, s in enumerate(module.body) if isinstance(s, ast.FunctionDef)}
    for i, stmt in enumerate(module.body[:position]):
        if isinstance(stmt, ast.Assign) and [_target_id(t) for t in stmt.targets] == [name]:
            value = stmt.value
            if isinstance(value, ast.Name) and value.id in defs and defs[value.id] < i and \
                    _module_bindings(module, name) == 1 and _module_bindings(module, value.id) == 1:
                return value.id
    return None


def _target_id(target):
    return target.id if isinstance(target, ast.Name) else None


def _resolve_decorator_aliases(module, module_name):
    """Spell `@a`, where `a = d` names a def this program defines, as `@d`.
    A decorator named by any other assignment is refused: the converter would
    ignore it and run the undecorated function."""
    defs = {s.name for s in module.body if isinstance(s, ast.FunctionDef)}
    assigned = {
        n.id
        for n in ast.walk(module) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    for position, top in enumerate(module.body):
        shadowed = _class_bindings(top)
        for node in _module_decorated(top):
            for decorator in node.decorator_list:
                root = _decorator_root(decorator)
                if not isinstance(root, ast.Name) or root.id in defs or root.id not in assigned:
                    continue
                target = None if root.id in shadowed else _alias_target(root.id, position, module)
                if target is None:
                    _refuse(decorator, f"the decorator @{ast.unparse(decorator)}, bound by an "
                            "assignment,", module_name)
                root.id = target


def lower_user_decorators(module, module_name):
    """Rebind each top-level function decorated by a top-level function of this
    module, using the definition of the decorator that precedes it. Such a
    decorator anywhere else, or defined only further down, is refused, since it
    would be ignored."""
    user_functions = {s.name: s for s in module.body if isinstance(s, ast.FunctionDef)}
    original = {
        id(s): list(s.decorator_list)
        for s in module.body if isinstance(s, ast.FunctionDef)
    }
    bind_counts = Counter(name for node in ast.walk(module) for name in _bound_names(node))
    _resolve_decorator_aliases(module, module_name)
    defined = {}
    body = []
    for stmt in module.body:
        body.append(stmt)
        if isinstance(stmt, ast.ClassDef):
            body[-1:-1] = _lower_method_decorators(stmt, defined, original, module_name,
                                                   bind_counts)
            body.extend(_lowered_class_decorators(stmt, user_functions, defined))
        if not isinstance(stmt, ast.FunctionDef):
            continue
        name = stmt.name
        _refuse_later_decorators(stmt, user_functions, defined, module_name)
        if any(_is_user_decorator(d, user_functions) for d in stmt.decorator_list):
            _check_decorators(stmt, defined, original, module_name)
            body.extend(
                _inlined_factory_choice(stmt, defined)
                or _rebind(stmt, defined, original, module_name))
        defined[name] = stmt
    module.body = body
    for node in list(ast.walk(module)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _lower_body_decorators(node, module_name)
    _refuse_nested_decorators(module, user_functions, module_name)
    _refuse_local_decorators(module, module_name)
