"""Refuse an attribute read or isinstance on a name whose class depends on the
path (#8408, #8407).

A name holds one C type, the class it is first bound to. When it is bound to
instances of different classes, a method call, attribute read or isinstance on
it would be resolved against that one class on every path. An isinstance whose
answer is known for each class reads a tag the bindings store instead (#9330).
"""

import ast
import itertools

from preprocessor.binding_sites import classes_by_name
from preprocessor.rejection import attach_location
from preprocessor.unbound_locals import _located


def _constructed_classes(value, classes, returns):
    """The classes `value` constructs, directly or through a function
    annotated to return one, or None when it is anything else."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
        if value.func.id in classes:
            return {value.func.id}
        if value.func.id in returns:
            return {returns[value.func.id]}
    if isinstance(value, ast.IfExp):
        arms = [
            set() if isinstance(arm, ast.Constant) and arm.value is None else _constructed_classes(
                arm, classes, returns) for arm in (value.body, value.orelse)
        ]
        if None not in arms and any(arms):
            return arms[0] | arms[1]
    return None


def _is_subclass(cls, name, classes, seen=frozenset()):
    """Whether class `cls` of this module is `name` or derives from it."""
    if cls == name:
        return True
    if cls in seen:
        return False
    return any(
        isinstance(base, ast.Name) and (base.id == name or base.id in classes
                                        and _is_subclass(base.id, name, classes, seen | {cls}))
        for base in classes[cls].bases)


def _has_outside_base(cls, classes, seen=frozenset()):
    """Whether a base of class `cls`, direct or inherited, is not a class of
    this module (other than object), so its ancestry is not known here."""
    if cls in seen:
        return False
    for base in classes[cls].bases:
        if not isinstance(base, ast.Name):
            return True
        if base.id in classes:
            if _has_outside_base(base.id, classes, seen | {cls}):
                return True
        elif base.id != "object":
            return True
    return False


def _classinfo_names(node):
    """The names an isinstance classinfo lists, or None for any other form."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Tuple) and all(isinstance(e, ast.Name) for e in node.elts):
        return [e.id for e in node.elts]
    return None


def _mro(cls, classes, seen=frozenset()):
    """The C3 linearisation of class `cls` over the classes of this module,
    or None when it has none."""
    if cls in seen:
        return None
    bases = [b.id for b in classes[cls].bases if isinstance(b, ast.Name) and b.id in classes]
    seqs = [_mro(base, classes, seen | {cls}) for base in bases] + [bases]
    if None in seqs:
        return None
    merged = _c3_merge(seqs)
    return None if merged is None else [cls] + merged


def _c3_merge(seqs):
    """The C3 merge of the linearisations `seqs`, or None when they conflict."""
    merged = []
    while any(seqs):
        seqs = [s for s in seqs if s]
        head = next((s[0] for s in seqs if not any(s[0] in t[1:] for t in seqs)), None)
        if head is None:
            return None
        merged.append(head)
        seqs = [s[1:] if s[0] == head else s for s in seqs]
    return merged


def _defining_class(cls, attr, classes):
    """The class whose body defines `attr` as a method, searching the bases
    in C3 order; None when no class of this module defines it. A method no
    class defines is missing from every class alike. A class with no MRO
    answers itself, so that it is never taken to share a method."""
    mro = _mro(cls, classes)
    if mro is None:
        return cls
    return next((c for c in mro if any(
        isinstance(s, ast.FunctionDef) and s.name == attr for s in classes[c].body)), None)


def _self_dispatch_diverges(found, defining, classes):
    """Whether the method `defining` defines, run for each of `found`, reads a
    `self` attribute that these classes define differently, directly or through
    the methods it calls on `self`: the one copy of it that the receiver's C
    type selects would then run the wrong class's definition."""
    pending, seen = [defining], set()
    while pending:
        cls, attr = pending.pop()
        if (cls, attr) in seen:
            continue
        seen.add((cls, attr))
        method = next(s for s in classes[cls].body
                      if isinstance(s, ast.FunctionDef) and s.name == attr)
        if not method.args.args:
            continue
        self_name = method.args.args[0].arg
        for node in ast.walk(method):
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == self_name):
                continue
            owners = {_defining_class(c, node.attr, classes) for c in found}
            if len(owners) > 1:
                return True
            if None not in owners:
                pending.append((owners.pop(), node.attr))
    return False


def _scope_nodes(body):
    """The nodes of a scope, without descending into nested scopes."""
    stack = list(body)
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if not isinstance(child,
                              (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                stack.append(child)


def _assigned_literals(body):
    """Per name assigned a list or tuple literal in this scope, the elements
    of those literals."""
    literals = {}
    for node in _scope_nodes(body):
        if not (isinstance(node, (ast.Assign, ast.AnnAssign))
                and isinstance(node.value, (ast.List, ast.Tuple))):
            continue
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                literals.setdefault(target.id, []).extend(node.value.elts)
    return literals


def _iterated_elements(loop, literals):
    """The elements a `for` over a list or tuple literal, or over a name
    assigned one, binds its target to (#10305)."""
    if isinstance(loop.iter, (ast.List, ast.Tuple)):
        return loop.iter.elts
    if isinstance(loop.iter, ast.Name):
        return literals.get(loop.iter.id, [])
    return []


def _name_bindings(body):
    """The (target name, value) of each assignment in this scope to names,
    and of each element a `for` binds a name to."""
    literals = _assigned_literals(body)
    for node in _scope_nodes(body):
        if isinstance(node, ast.Assign):
            targets, values = node.targets, [node.value]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, values = [node.target], [node.value]
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            targets, values = [node.target], _iterated_elements(node, literals)
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                for value in values:
                    yield target.id, value


def _bound_classes(body, classes, returns):
    """Per name bound in this scope to instances of classes of this module,
    directly or through a copy of another name, the set of those classes."""
    bindings = list(_name_bindings(body))
    bound = {}
    for name, value in bindings:
        constructed = _constructed_classes(value, classes, returns)
        if constructed is not None:
            bound.setdefault(name, set()).update(constructed)
    changed = True
    while changed:
        changed = False
        for name, value in bindings:
            if isinstance(value, ast.Name) and value.id in bound:
                found = bound.setdefault(name, set())
                changed |= not bound[value.id] <= found
                found |= bound[value.id]
    return bound


def _receiver_classes(body, classes, returns):
    """Per name bound in this scope to instances of more than one class of
    this module, the set of those classes."""
    bound = _bound_classes(body, classes, returns)
    return {name: found for name, found in bound.items() if len(found) > 1}


def _binds_names_or_attributes(node):
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return False
    return all(isinstance(t, (ast.Name, ast.Attribute)) for t in targets)


def _is_tracked_read(node, parent):
    """Whether a read of a receiver as `node` under `parent` is one this pass
    tracks or leaves to the converter: an attribute read on it, an isinstance,
    type or identity test, a return, a store to an attribute, or a copy to a
    name, which makes that name a receiver too."""
    if isinstance(parent, (ast.Attribute, ast.Return)):
        return True
    if isinstance(parent, ast.Call):
        is_type = isinstance(parent.func, ast.Name) and parent.func.id == "type"
        return is_type or _isinstance_receiver(parent, {node.id}) is not None
    if isinstance(parent, ast.Compare):
        return all(isinstance(op, (ast.Is, ast.IsNot)) for op in parent.ops)
    return _binds_names_or_attributes(parent)


def _check_escapes(body, receivers, module_name):
    """Refuse a receiver stored or passed anywhere else: the container or
    parameter takes the C type of one class."""
    for parent in _scope_nodes(body):
        for node in ast.iter_child_nodes(parent):
            if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                    and node.id in receivers and not _is_tracked_read(node, parent)):
                exc = NotImplementedError(
                    f"storing or passing '{node.id}', which holds an instance of "
                    f"{' or '.join(sorted(receivers[node.id]))} depending on the path, "
                    f"is not supported")
                attach_location(exc, node, module_name)
                raise exc


def _isinstance_answer(cls, classinfo, classes):
    """isinstance's answer for an instance of class `cls`, or None when it is
    not known here."""
    names = _classinfo_names(classinfo)
    if names is None:
        return None
    if not all(n in classes or n == "object" for n in names) and _has_outside_base(cls, classes):
        return None
    return any(n == "object" or _is_subclass(cls, n, classes) for n in names)


def _header_nodes(stmt):
    """The nodes of `stmt` outside its nested statements and scopes."""
    stack = [stmt]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(child for child in ast.iter_child_nodes(node)
                     if not isinstance(child, (ast.stmt, ast.Lambda)))


def _isinstance_receiver(node, receivers):
    """The receiver `node` tests with isinstance, or None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance" and len(node.args) == 2):
        return None
    obj = node.args[0]
    return obj.id if isinstance(obj, ast.Name) and obj.id in receivers else None


def _scope_blocks(body):
    yield body
    for node in _scope_nodes(body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for _, value in ast.iter_fields(node):
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                yield value


def _single_class(stmt, classes, returns):
    """The name `stmt` binds and the one class it constructs, or None."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target, value = stmt.targets[0], stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        target, value = stmt.target, stmt.value
    else:
        return None
    constructed = _constructed_classes(value, classes, returns)
    if isinstance(target, ast.Name) and constructed is not None and len(constructed) == 1:
        return target.id, next(iter(constructed))
    return None


def _definite_classes(body, receivers, classes, returns):
    """Per isinstance call on a receiver, the class a constructor bound the
    receiver to earlier in the same block, with no rebinding in between."""
    result = {}
    for block in _scope_blocks(body):
        current = {}
        for stmt in block:
            for node in _header_nodes(stmt):
                name = _isinstance_receiver(node, receivers)
                if name in current:
                    result[id(node)] = current[name]
            for node in _scope_nodes([stmt]):
                if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                    current.pop(node.id, None)
            bound = _single_class(stmt, classes, returns)
            if bound is not None:
                current[bound[0]] = bound[1]
    return result


def _static_classes(body, receivers, classes, returns):
    """Per receiver, the class of its first binding in source order, which
    gives the name its C type; None when that binding is not a constructor."""
    constructs = {}
    first = {}
    for node in _scope_nodes(body):
        bound = _single_class(node, classes, returns) if isinstance(node, ast.stmt) else None
        if bound is not None:
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            constructs[id(target)] = bound[1]
        if (isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
                and node.id in receivers):
            key = (node.lineno, node.col_offset)
            if node.id not in first or key < first[node.id][0]:
                first[node.id] = (key, node)
    return {name: constructs.get(id(node)) for name, (_, node) in first.items()}


def _check_isinstance(node, receivers, classes, context, module_name):
    """Refuse isinstance on a path-dependent receiver unless its answer is
    known: the check reads the receiver's one static class."""
    name = _isinstance_receiver(node, receivers)
    if name is None:
        return
    definite, static = context
    found = receivers[name]
    answers = {_isinstance_answer(c, node.args[1], classes) for c in found}
    if len(answers) == 1 and None not in answers:
        return
    if id(node) in definite and static.get(name) is not None:
        here = _isinstance_answer(definite[id(node)], node.args[1], classes)
        if here is not None and here == _isinstance_answer(static[name], node.args[1], classes):
            return
    exc = NotImplementedError(
        f"isinstance() on '{name}', which holds an instance of {' or '.join(sorted(found))} "
        f"depending on the path, is not supported")
    attach_location(exc, node, module_name)
    raise exc


def _outside_names(body, params):
    """A scope's parameters and globals, which take their C type from outside
    the scope."""
    return set(params).union(*(node.names for node in _scope_nodes(body)
                               if isinstance(node, (ast.Global, ast.Nonlocal))))


def _isinstance_context(body, receivers, classes, returns, params):
    """The definite class at each isinstance call and each receiver's static
    class, without a parameter or a global, which take their C type from
    outside this scope."""
    outside = _outside_names(body, params)
    static = _static_classes(body, receivers, classes, returns)
    return (_definite_classes(body, receivers, classes, returns), {
        name: cls
        for name, cls in static.items() if name not in outside
    })


def _parameters(func):
    args = func.args
    return {
        a.arg
        for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]
        if a is not None
    }


def _spine_construction(stmt, name, classes):
    """Whether `stmt` binds `name`, and only it, to a direct construction of a
    class of this module."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        target = stmt.target
    else:
        return False
    value = stmt.value
    return (isinstance(target, ast.Name) and target.id == name and isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name) and value.func.id in classes)


def _own_nodes(body):
    """The nodes of a scope, without descending into any def, lambda or class."""
    stack = list(body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _binding_nodes(body, name):
    """The nodes of this scope that bind `name`."""
    for node in _own_nodes(body):
        if isinstance(node, ast.Name):
            bound = node.id == name and not isinstance(node.ctx, ast.Load)
        elif isinstance(node, (ast.ExceptHandler, ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef, ast.MatchAs, ast.MatchStar)):
            bound = node.name == name
        elif isinstance(node, ast.MatchMapping):
            bound = node.rest == name
        elif isinstance(node, ast.alias):
            bound = (node.asname or node.name.split(".")[0]) == name
        else:
            bound = False
        if bound:
            yield node


def _read_in_nested_scope(name, module, scope):
    """Whether a function, lambda or class other than `scope` names `name`."""
    for node in ast.walk(module):
        if node is scope or not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node)):
            return True
    return False


def _read_only_as_receiver(name, body):
    """Whether every read of `name` in this scope is an attribute access on it
    or an isinstance test of it."""
    for parent in _scope_nodes(body):
        for node in ast.iter_child_nodes(parent):
            if (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)
                    and not isinstance(parent, ast.Attribute)
                    and _isinstance_receiver(parent, {name}) is None):
                return False
    return True


def _rebound_on_spine(name, module, scope, classes):
    """Whether every binding of `name` in `scope` (a top-level function, or
    the module when None) constructs a class at the top level of the scope,
    and the name is read only as a receiver and in no other scope. The
    converter then gives each rebinding to another class its own symbol, so
    the name holds one class at each read."""
    body = module.body if scope is None else scope.body
    bindings = list(_binding_nodes(body, name))
    if scope is None and not bindings:
        # The module pass also walks top-level function bodies.
        return all(
            _rebound_on_spine(name, module, f, classes) for f in module.body
            if isinstance(f, ast.FunctionDef) and any(_binding_nodes(f.body, name)))
    outside = set() if scope is None else _outside_names(scope.body, _parameters(scope))
    spine = {
        id(s.targets[0] if isinstance(s, ast.Assign) else s.target)
        for s in body if _spine_construction(s, name, classes)
    }
    return (name not in outside and all(id(node) in spine for node in bindings)
            and _read_only_as_receiver(name, body)
            and not _read_in_nested_scope(name, module, scope))


def _scope_receivers(scope, module, classes, returns):
    """The receivers of the module or a function `scope`, without those the
    converter rebinds on the spine of the module or a top-level function."""
    receivers = _receiver_classes(scope.body, classes, returns)
    if scope is module:
        owner = None
    elif isinstance(scope, ast.FunctionDef) and scope in module.body:
        owner = scope
    else:
        return receivers
    return {
        name: found
        for name, found in receivers.items() if not _rebound_on_spine(name, module, owner, classes)
    }


def _arms(value, classes):
    """The arms of `value`, in order, each with the class it constructs
    directly, or None for a None arm; None when an arm is anything else, such
    as a call of a function annotated to return a class, which may return a
    subclass."""
    if isinstance(value, ast.IfExp):
        body, orelse = _arms(value.body, classes), _arms(value.orelse, classes)
        return None if body is None or orelse is None else body + orelse
    if isinstance(value, ast.Constant) and value.value is None:
        return [(value, None)]
    if isinstance(value, ast.Call) and isinstance(value.func,
                                                  ast.Name) and value.func.id in classes:
        return [(value, value.func.id)]
    return None


def _arm_positions(value, start=0):
    """`value` with each arm replaced by its position from `start`, and the
    position after its last arm; the tests keep their order and are evaluated
    once."""
    if not isinstance(value, ast.IfExp):
        return ast.Constant(value=start), start + 1
    body, middle = _arm_positions(value.body, start)
    orelse, end = _arm_positions(value.orelse, middle)
    return ast.IfExp(test=value.test, body=body, orelse=orelse), end


def _equals(name, number):
    return ast.Compare(left=ast.Name(id=name, ctx=ast.Load()),
                       ops=[ast.Eq()],
                       comparators=[ast.Constant(value=number)])


def _select(selector, options):
    """The expression that is `options[n]` when `selector` is n."""
    chain = options[-1]
    for number in range(len(options) - 2, -1, -1):
        chain = ast.IfExp(test=_equals(selector, number), body=options[number], orelse=chain)
    return chain


def _assign(name, value):
    return ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)


def _name_assignments(body):
    """Per target Name node of a single-target assignment in this scope, the
    assignment."""
    found = {}
    for node in _scope_nodes(body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            found[id(node.targets[0])] = node
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            found[id(node.target)] = node
    return found


def _taggable(body, receivers, classes, excluded):
    """The receivers each of whose bindings in this scope constructs a class
    directly or copies another such receiver."""
    assignments = _name_assignments(body)
    names = {name for name in receivers if any(_binding_nodes(body, name))} - excluded
    changed = True
    while changed:
        changed = False
        for name in list(names):
            for node in _binding_nodes(body, name):
                stmt = assignments.get(id(node))
                value = None if stmt is None else stmt.value
                if not (isinstance(value, ast.Name) and value.id in names
                        or value is not None and _arms(value, classes) is not None):
                    names.discard(name)
                    changed = True
                    break
    return names


def _tag_binding(stmt, tags, index, classes, fresh):
    """The statements replacing the receiver binding `stmt`: it also stores
    the class it binds, as its index, in the receiver's tag."""
    tag = tags[(stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target).id]
    value = stmt.value
    if isinstance(value, ast.Name):
        return [stmt, _assign(tag, ast.Name(id=tags[value.id], ctx=ast.Load()))]
    arms = _arms(value, classes)
    codes = [ast.Constant(value=-1 if cls is None else index[cls]) for _, cls in arms]
    if len(arms) == 1:
        return [stmt, _assign(tag, codes[0])]
    arm = f"ESBMC_receiver_arm_{next(fresh)}"
    positions, _ = _arm_positions(value)
    stmt.value = _select(arm, [construction for construction, _ in arms])
    return [_assign(arm, positions), stmt, _assign(tag, _select(arm, codes))]


def _tagged_isinstance(node, receivers, tags, index, classes):
    """The test of the receiver's tag replacing the isinstance call `node`,
    or None when `node` is not one, names a class not of this module, or has
    one answer for every class, which the converter gives."""
    name = _isinstance_receiver(node, tags)
    names = None if name is None else _classinfo_names(node.args[1])
    if names is None or not all(n in classes or n == "object" for n in names):
        return None
    answers = {cls: _isinstance_answer(cls, node.args[1], classes) for cls in receivers[name]}
    if len(set(answers.values())) == 1:
        return None
    tests = [_equals(tags[name], index[cls]) for cls in sorted(answers) if answers[cls]]
    return tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.Or(), values=tests)


def _tag_receivers(scope, module, classes, returns, fresh):
    """Make isinstance on a receiver read the class its binding stored in a
    tag, rather than the receiver's one C type (#9330). Only this scope's own
    nodes are rewritten: a nested scope may bind the same name."""
    body = scope.body
    receivers = _scope_receivers(scope, module, classes, returns)
    params = frozenset() if scope is module else _parameters(scope)
    declared = {
        name
        for node in ast.walk(module) if isinstance(node, (ast.Global, ast.Nonlocal))
        for name in node.names
    }
    names = _taggable(body, receivers, classes, params | declared)
    if not names:
        return
    tags = {name: f"ESBMC_receiver_class_{name}" for name in names}
    index = {cls: number for number, cls in enumerate(sorted(classes))}
    _rewrite_isinstance(body, receivers, tags, index, classes)
    _tag_bindings(body, tags, index, classes, fresh)


def _rewrite_isinstance(body, receivers, tags, index, classes):
    """Replace each isinstance on a tagged receiver among this scope's own
    nodes with its test of the tag."""
    for parent in list(_own_nodes(body)):
        for field, value in ast.iter_fields(parent):
            children = value if isinstance(value, list) else [value]
            for position, child in enumerate(children):
                test = _tagged_isinstance(child, receivers, tags, index, classes)
                if test is None:
                    continue
                _located([test], child)
                if isinstance(value, list):
                    value[position] = test
                else:
                    setattr(parent, field, test)


def _tag_bindings(body, tags, index, classes, fresh):
    """Make each binding of a tagged receiver also store its class."""
    assignments = _name_assignments(body)
    bindings = {id(assignments[id(node)]) for name in tags for node in _binding_nodes(body, name)}
    for block in list(_scope_blocks(body)):
        rewritten = []
        for stmt in block:
            if id(stmt) in bindings:
                rewritten += _located(_tag_binding(stmt, tags, index, classes, fresh), stmt)
            else:
                rewritten.append(stmt)
        block[:] = rewritten


def _check_scope(scope, module, classes, returns, module_name):
    """Check the module or a function `scope`."""
    body = scope.body
    receivers = _scope_receivers(scope, module, classes, returns)
    if not receivers:
        return
    _check_escapes(body, receivers, module_name)
    params = frozenset() if scope is module else _parameters(scope)
    context = _isinstance_context(body, receivers, classes, returns, params)
    called = set()
    for node in _scope_nodes(body):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            called.add(id(node.func))
    for node in _scope_nodes(body):
        _check_isinstance(node, receivers, classes, context, module_name)
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in receivers):
            continue
        found = receivers[node.value.id]
        defining = {_defining_class(c, node.attr, classes) for c in found}
        owner = next(iter(defining))
        if (id(node) in called and len(defining) == 1
                and (owner is None or not _self_dispatch_diverges(found,
                                                                  (owner, node.attr), classes))):
            continue
        names = " or ".join(sorted(found))
        exc = NotImplementedError(
            f"'{node.value.id}.{node.attr}', where '{node.value.id}' holds an instance of "
            f"{names} depending on the path, is not supported")
        attach_location(exc, node, module_name)
        raise exc


def _check_inline_constructions(module, classes, returns, module_name):
    """Refuse a conditional construction of different classes anywhere but as
    the value of an assignment, where the receiver checks see it."""
    for parent in ast.walk(module):
        if isinstance(parent, ast.IfExp) or _binds_names_or_attributes(parent):
            continue
        for node in ast.iter_child_nodes(parent):
            if not isinstance(node, ast.IfExp):
                continue
            found = _constructed_classes(node, classes, returns)
            if found is not None and len(found) > 1:
                exc = NotImplementedError(
                    f"a conditional expression that constructs an instance of "
                    f"{' or '.join(sorted(found))} is supported only as the value of an "
                    f"assignment")
                attach_location(exc, node, module_name)
                raise exc


def _module_classes(module):
    """The classes of `module` by name, and the class each of its functions
    is annotated to return."""
    classes = classes_by_name(module)
    returns = {
        s.name: s.returns.id
        for s in module.body if isinstance(s, ast.FunctionDef) and isinstance(s.returns, ast.Name)
        and s.returns.id in classes
    }
    return classes, returns


def refuse_path_dependent_receivers(module, module_name):
    classes, returns = _module_classes(module)
    if len(classes) < 2:
        return
    _check_inline_constructions(module, classes, returns, module_name)
    scopes = [module] + [
        node
        for node in ast.walk(module) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    # The module check also reads top-level function bodies, so every scope
    # is tagged first.
    fresh = itertools.count()
    for scope in scopes:
        _tag_receivers(scope, module, classes, returns, fresh)
    for scope in scopes:
        _check_scope(scope, module, classes, returns, module_name)
