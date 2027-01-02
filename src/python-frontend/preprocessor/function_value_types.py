"""Refuse a call through a function value that may return different types (#8404).

A call such as `g()`, where `g` may hold one of several functions, takes one
return type in the converter. When those functions return values of different
types, the result has the wrong type on every path but one, so `isinstance`
and comparisons give verdicts CPython disagrees with. Until the result can
carry its type per path, such a call is rejected.

The functions a value may hold are found by a flow-insensitive analysis over
one module: names, parameters, returns and container elements that a function
value flows through are merged into one group. A name is keyed by the scope
that binds it. A call through a value merges each function of its group's
arguments into that function's parameters and its returns into the call's
result, until nothing changes. A function whose return type cannot be told
from its source never causes a rejection.

When every function of such a group is a module-level def returning a str, an
int or a bool, the call is accepted instead: each def is marked to return a
tagged value, which carries its type, and each call through the group to give
one. The converter checks at each call that the value called is one of the
marked defs.
"""

import ast
import os

_NUMERIC = {"bool", "int", "float", "num"}
# Builtins and attributes that reach module names other than by name.
_REFLECTIVE = {"globals", "locals", "vars", "eval", "exec", "__import__"}
_REFLECTIVE_ATTRS = {"modules", "__dict__", "__globals__"}
_NONDET_PREFIX = "nondet_"
_SHOWN = {"num": "int or float", "function": "a function"}
# Operators no str, list or set supports, so their result is a number.
_NUMERIC_ONLY_OPS = (ast.FloorDiv, ast.Pow, ast.LShift, ast.RShift)
# The return types a tagged value carries for a call through a function value. A float is
# left out: the tagged operations do not all model one.
_TAGGABLE = {"str", "int", "bool"}
_BUILTIN_RESULTS = {
    "str": "str",
    "int": "int",
    "float": "float",
    "bool": "bool",
    "len": "int",
    "repr": "str",
    "list": "list",
    "dict": "dict",
    "tuple": "tuple",
    "set": "set"
}


def _differ(a, b):
    """Whether two known return kinds name different types."""
    if a == b:
        return False
    return not ("num" in (a, b) and {a, b} <= _NUMERIC)


def _unpacked(target, value):
    """Pair each element of the tuple or list target `target` with the expression of the display
    `value` it takes, or a starred element with the list of expressions it takes; None when
    `value` is not a display of a matching length."""
    if not isinstance(value,
                      (ast.Tuple, ast.List)) or any(isinstance(e, ast.Starred) for e in value.elts):
        return None
    starred = [i for i, sub in enumerate(target.elts) if isinstance(sub, ast.Starred)]
    if not starred:
        return list(zip(target.elts, value.elts)) if len(target.elts) == len(value.elts) else None
    first, rest = starred[0], len(value.elts) - len(target.elts) + 1
    if rest < 0:
        return None
    middle = (target.elts[first], value.elts[first:first + rest])
    return list(zip(target.elts[:first], value.elts)) + [middle] + list(
        zip(target.elts[first + 1:], value.elts[first + rest:]))


def _unstarred(target):
    """The name or target that the starred `target` binds, or `target` itself."""
    return target.value if isinstance(target, ast.Starred) else target


class _Scope:
    """A function, lambda or the module, with the names it binds."""

    def __init__(self, node, parent):
        self.node = node
        self.parent = parent
        self.names = set()
        args = getattr(node, "args", None)
        if args is not None:
            self.params = [a.arg for a in args.posonlyargs + args.args]
            self.keywords = self.params[len(args.posonlyargs):] + [a.arg for a in args.kwonlyargs]
            self.names.update(self.params, self.keywords)
        else:
            self.params = []
            self.keywords = []
        declared = set()
        for sub in _own_nodes(node):
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                declared.update(sub.names)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                self.names.add(sub.id)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.names.add(sub.name)
        self.names -= declared


def _reflective(module):
    return any((isinstance(n, ast.Name) and n.id in _REFLECTIVE) or (
        isinstance(n, ast.Attribute) and n.attr in _REFLECTIVE_ATTRS) for n in ast.walk(module))


def _own_nodes(node):
    """The nodes of `node`'s own scope, with nested definitions but not their bodies."""
    body = node.body if isinstance(node.body, list) else [node.body]
    stack = list(body)
    while stack:
        current = stack.pop()
        yield current
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # Defaults are evaluated in the enclosing scope.
            stack.extend(current.args.defaults)
            stack.extend(d for d in current.args.kw_defaults if d is not None)
            continue
        if isinstance(current, ast.ClassDef):
            continue
        stack.extend(ast.iter_child_nodes(current))


def _bound_names(nodes):
    """Every name that `nodes` read or bind, in any scope."""
    names = set()
    for top in nodes:
        for node in ast.walk(top):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.alias):
                names.add(node.asname or node.name.split(".")[0])
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                names.update(node.names)
            elif isinstance(getattr(node, "name", None), str):
                names.add(node.name)
            elif isinstance(getattr(node, "rest", None), str):
                names.add(node.rest)
    return names


class _Analysis:
    """The groups of values that function values flow through in one module."""

    def __init__(self, module, path, dicts=False):
        self.dicts = dicts
        self.dir = os.path.dirname(os.path.abspath(path)) if path else ""
        self.path = path
        self.parent = {}
        self.members = {}
        self.calls = []
        self.scopes = {}
        self.defs = {}
        self.methods = {}
        self.kinds = {}
        self.imports = {}
        self.kind_stack = set()
        self.seen_calls = set()
        self.from_imports = {}
        self.star_names = {}
        self.loaded = {}
        self.module_paths = {}
        self.imported_calls = set()
        self.rebound = {}
        self._collect_scopes(module, None, path)
        self._walk_scopes(set())

    def _walk_scopes(self, skip):
        """Record the statements of every scope whose node id is not in `skip`."""
        for key, scope in list(self.scopes.items()):
            if key in skip:
                continue
            for node in _own_nodes(scope.node):
                self._statement(node, scope)
            if isinstance(scope.node, ast.Lambda):
                self.union(self.result_key(scope.node), self.value(scope.node.body, scope))

    # union-find
    def find(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a, b):
        if a is None or b is None:
            return False
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[ra] = rb
        self.members.setdefault(rb, {}).update(self.members.pop(ra, {}))
        return True

    def add_member(self, key, node, name, kind):
        self.members.setdefault(self.find(key), {})[id(node)] = (node, name, kind)

    # scopes and keys
    def _collect_scopes(self, node, parent, path=None):
        """Record the scopes under `node`, and the imports of the module at `path`."""
        scope = _Scope(node, parent)
        self.scopes[id(node)] = scope
        for sub in _own_nodes(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.defs.setdefault(self._binding_scope(sub.name, scope), []).append(sub)
                self._collect_scopes(sub, scope, path)
            elif isinstance(sub, (ast.Lambda, ast.ClassDef)):
                self._collect_nested(sub, scope, path)
            elif path is None:
                continue
            elif isinstance(sub, ast.ImportFrom) and sub.level == 0 and self.local_module(sub.module
                                                                                          or ""):
                self.from_imports.setdefault(path, {}).update(self._from_import_bindings(sub))
            elif isinstance(sub, ast.Import):
                imports = self.imports.setdefault(path, {})
                for alias in sub.names:
                    root = alias.name.split(".")[0]
                    imports[alias.asname or root] = alias.name if alias.asname else root
        return scope

    def _collect_nested(self, node, scope, path):
        """Record the scope of a lambda, or those of the undecorated methods of a
        class, which a call finds by name."""
        if isinstance(node, ast.Lambda):
            self._collect_scopes(node, scope, path)
            return
        for member in node.body:
            if isinstance(member, ast.FunctionDef) and not member.decorator_list:
                self.methods.setdefault(member.name, []).append(member)
                self._collect_scopes(member, scope, path)

    def _from_import_bindings(self, node):
        """The (module, name) pair each name a `from` import of a local module binds."""
        for alias in node.names:
            if alias.name != "*":
                yield alias.asname or alias.name, (node.module, alias.name)
                continue
            for name in self.star_imported_names(node) or ():
                yield name, (node.module, name)

    def star_imported_names(self, node):
        """A superset of the names `from m import *` binds, or None when they are not
        known: m is a package or not next to the program, may narrow them with
        `__all__`, binds names through a string, or star-imports another module."""
        path = self.local_module(node.module or "") if node.level == 0 else None
        if path is None or os.path.basename(path) == "__init__.py":
            return None
        if path not in self.star_names:
            self.star_names[path] = self._public_names(path)
        return self.star_names[path]

    @staticmethod
    def _public_names(path):
        try:
            with open(path, "rb") as src:
                tree = ast.parse(src.read())
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
            return None
        nodes = list(ast.walk(tree))
        names = _bound_names([tree])
        if "*" in names or names & (_REFLECTIVE | {"__all__", "setattr"}) or any(
                isinstance(n, ast.Attribute) and n.attr in _REFLECTIVE_ATTRS
                or isinstance(n, ast.Constant) and n.value == "__all__" for n in nodes):
            return None
        return {name for name in names if not name.startswith("_")}

    def local_module(self, dotted):
        """The source file of a module next to the program, or None."""
        base = os.path.join(self.dir, *dotted.split("."))
        for path in (base + ".py", os.path.join(base, "__init__.py")):
            if self.dir and os.path.isfile(path):
                return path
        return None

    def _load(self, path):
        """The parsed module at `path`, with the values in its functions recorded."""
        if path not in self.loaded:
            with open(path, "rb") as src:
                tree = ast.parse(src.read())
            self.loaded[path] = tree
            self.module_paths[id(tree)] = path
            known = set(self.scopes)
            self._collect_scopes(tree, None, path)
            self._walk_scopes(known)
        return self.loaded[path]

    def module_def(self, path, name):
        """The function `name` defined at the top of the module at `path`, or None."""
        for stmt in self._load(path).body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
                return stmt
        return None

    def from_imported_def(self, name, scope):
        """The function a `from module import` in `scope`'s module binds to `name`, or None."""
        from_imports = self.from_imports.get(self._path_of(scope), {})
        if name not in from_imports:
            return None
        module, original = from_imports[name]
        return self.module_def(self.local_module(module), original)

    def _path_of(self, scope):
        while scope.parent is not None:
            scope = scope.parent
        return self.module_paths.get(id(scope.node), self.path)

    @staticmethod
    def _binding_scope(name, scope):
        while scope.parent is not None and name not in scope.names:
            scope = scope.parent
        return (id(scope.node), name)

    def name_key(self, name, scope):
        return ("name", ) + self._binding_scope(name, scope)

    @staticmethod
    def result_key(fn):
        return ("result", id(fn))

    def param_key(self, fn, index):
        scope = self.scopes[id(fn)]
        if index >= len(scope.params):
            return None
        return ("name", id(fn), scope.params[index])

    def keyword_key(self, fn, name):
        """The key of `fn`'s parameter that a keyword argument `name` binds, or None."""
        if name not in self.scopes[id(fn)].keywords:
            return None
        return ("name", id(fn), name)

    # values
    def value(self, expr, scope):
        """The key of the group `expr`'s value belongs to, or None."""
        if isinstance(expr, ast.Name):
            key = self.name_key(expr.id, scope)
            fns = self.defs.get(key[1:], [])
            imported = None if fns else self.from_imported_def(expr.id, scope)
            if imported is not None:
                fns = [imported]
            for fn in fns:
                self.add_member(key, fn, fn.name, self.def_kind(fn))
            return key
        if isinstance(expr, ast.Lambda):
            key = ("lambda", id(expr))
            self.add_member(key, expr, f"the lambda on line {expr.lineno}",
                            self.expr_kind(expr.body, self.scopes[id(expr)]))
            return key
        if isinstance(expr, ast.IfExp):
            body = self.value(expr.body, scope)
            orelse = self.value(expr.orelse, scope)
            self.union(body, orelse)
            return body or orelse
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            return self.elements(expr, scope)
        if isinstance(expr, ast.Subscript):
            return self.value(expr.value, scope)
        if isinstance(expr, ast.Attribute):
            return self.imported_value(expr, scope)
        if isinstance(expr, ast.Call):
            return self.call(expr, scope)
        return None

    def elements(self, expr, scope):
        """The key of the values a list, tuple, set or (when asked for) dict literal holds."""
        if isinstance(expr, ast.Dict) and not self.dicts:
            return None
        key = ("elements", id(expr))
        for item in expr.values if isinstance(expr, ast.Dict) else expr.elts:
            self.union(key, self.value(item, scope))
        return key

    def imported_value(self, expr, scope):
        """The key of `module.function`, for a module imported by its path."""
        dotted = []
        node = expr
        while isinstance(node, ast.Attribute):
            dotted.append(node.attr)
            node = node.value
        imports = self.imports.get(self._path_of(scope), {})
        if not isinstance(node, ast.Name) or node.id not in imports or not self.dir:
            return None
        path = self.local_module(".".join(imports[node.id].split(".") + list(reversed(dotted[1:]))))
        if path is None:
            return None
        stmt = self.module_def(path, expr.attr) or self.aliased_def(path, expr.attr)
        if stmt is None:
            return None
        key = ("imported", path, expr.attr)
        self.add_member(key, stmt, f"{imports[node.id]}.{expr.attr}", self.def_kind(stmt))
        return key

    def aliased_def(self, path, name):
        """The function that the one binding of `name` in the module at `path`, an assignment
        `name = f` or `name = m.f`, names: a def of that module or of a module it imports."""
        from preprocessor.function_value_methods import _binding_count
        tree = self._load(path)
        if _binding_count(tree, name) != 1:
            return None
        value = next((stmt.value for stmt in tree.body
                      if isinstance(stmt, ast.Assign) and [ast.unparse(t)
                                                           for t in stmt.targets] == [name]), None)
        if isinstance(value, ast.Name) and _binding_count(tree, value.id) == 1:
            return self.module_def(path, value.id)
        if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and _binding_count(tree, value.value.id) == 1):
            module = self.imported_module(tree, path, value.value.id)
            return module and self.module_def(module, value.attr)
        return None

    def imported_module(self, tree, path, name):
        """The source file of the local module a top-level import binds to `name` in `tree`,
        the module at `path`, or None."""
        for stmt in tree.body:
            if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            for alias in stmt.names:
                if (alias.asname or alias.name) != name:
                    continue
                if isinstance(stmt, ast.Import):
                    return self.local_module(alias.name)
                dotted = ".".join(filter(None, [stmt.module, alias.name]))
                if stmt.level == 0:
                    return self.local_module(dotted)
                base = os.path.abspath(path)
                for _ in range(stmt.level):
                    base = os.path.dirname(base)
                module = os.path.join(base, *dotted.split("."))
                return next((candidate
                             for candidate in (module + ".py", os.path.join(module, "__init__.py"))
                             if os.path.isfile(candidate)), None)
        return None

    def call(self, expr, scope):
        """Record a call of a method by its name or of a function value."""
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in self.methods:
            return self.method_call(expr, scope)
        return self.function_call(expr, scope)

    def function_call(self, expr, scope):
        """Record a call, linking a direct call's arguments to the callee's parameters."""
        self.seen_calls.add(id(expr))
        if self._path_of(scope) != self.path:
            self.imported_calls.add(id(expr))
        if isinstance(expr.func, ast.Name):
            callees = self.defs.get(self.name_key(expr.func.id, scope)[1:], [])
            if callees and not self._rebound(expr.func.id, scope):
                for fn in callees:
                    self.link_call(fn, expr, scope)
                    self.union(self.result_key(callees[0]), self.result_key(fn))
                return self.result_key(callees[0])
        self.link_stored(expr, scope)
        callee = self.value(expr.func, scope)
        args = [self.value(arg, scope) for arg in expr.args]
        keywords = {kw.arg: self.value(kw.value, scope) for kw in expr.keywords if kw.arg}
        if isinstance(expr.func, ast.Name) and expr.func.id in self.from_imports.get(
                self._path_of(scope), {}):
            # The imported function may call what it is given, out of sight.
            self.calls.extend((expr, arg, [], {}, None) for arg in args + list(keywords.values())
                              if arg is not None)
            fn = self.from_imported_def(expr.func.id, scope)
            if fn is None:
                return None
            self.link_args(fn, args, keywords)
            return self.result_key(fn)
        if callee is None:
            return None
        result = ("call", id(expr))
        self.calls.append((expr, callee, args, keywords, result))
        return result

    def method_call(self, expr, scope):
        """Record a call of a method by its name: the result is what each method
        of that name returns. Arguments are not followed into the parameters,
        which the converter types per call."""
        self.seen_calls.add(id(expr))
        if self._path_of(scope) != self.path:
            self.imported_calls.add(id(expr))
        fns = self.methods[expr.func.attr]
        for fn in fns:
            self.union(self.result_key(fns[0]), self.result_key(fn))
        return self.result_key(fns[0])

    def _rebound(self, name, scope):
        """Whether `name` is bound other than by its def."""
        key = self._binding_scope(name, scope)
        if key not in self.rebound:
            self.rebound[key] = any(
                isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store)
                for node in _own_nodes(self.scopes[key[0]].node))
        return self.rebound[key]

    def link_stored(self, call, scope):
        """Merge what `d.update(x)` or `d.setdefault(k, x)` stores into the group of `d`."""
        if self.dicts and isinstance(call.func,
                                     ast.Attribute) and call.func.attr in ("update", "setdefault"):
            for arg in call.args[-1:]:
                self.union(self.value(call.func.value, scope), self.value(arg, scope))

    def link_call(self, fn, call, scope):
        args = [self.value(arg, scope) for arg in call.args]
        keywords = {kw.arg: self.value(kw.value, scope) for kw in call.keywords if kw.arg}
        self.link_args(fn, args, keywords)

    def link_args(self, fn, args, keywords):
        """Merge argument groups into `fn`'s parameters; whether any group changed."""
        changed = False
        for i, arg in enumerate(args):
            changed |= self.union(self.param_key(fn, i), arg)
        for name, arg in keywords.items():
            changed |= self.union(self.keyword_key(fn, name), arg)
        return changed

    def _statement(self, node, scope):
        if isinstance(node, ast.Assign):
            self._assign(node, scope)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self._bind(node.target, self.value(node.value, scope), node.value, scope)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self._bind(node.target, self.value(node.iter, scope), None, scope)
        elif isinstance(node, ast.Return) and node.value is not None:
            self.union(self.result_key(scope.node), self.value(node.value, scope))
        elif isinstance(node, ast.Call) and id(node) not in self.seen_calls:
            self.value(node, scope)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            self._link_defaults(node, scope)

    def _link_defaults(self, fn, scope):
        """Merge each default, evaluated in the enclosing scope, into its parameter."""
        first = len(self.scopes[id(fn)].params) - len(fn.args.defaults)
        for i, default in enumerate(fn.args.defaults):
            self.union(self.param_key(fn, first + i), self.value(default, scope))
        for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            if default is not None:
                self.union(self.keyword_key(fn, arg.arg), self.value(default, scope))

    def _assign(self, node, scope):
        """Bind the targets of `node`. A display unpacked into every target binds each target to
        its own element only."""
        value = None if all(
            isinstance(t, (ast.Tuple, ast.List)) and _unpacked(t, node.value) is not None
            for t in node.targets) else self.value(node.value, scope)
        for target in node.targets:
            self._bind(target, value, node.value, scope)

    def _bind(self, target, value, value_node, scope):
        if isinstance(target, ast.Name):
            self.union(self.name_key(target.id, scope), value)
        elif self.dicts and isinstance(target, ast.Subscript):
            self.union(self.value(target.value, scope), value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            pairs = _unpacked(target, value_node)
            if pairs is None:
                for sub in target.elts:
                    self._bind(_unstarred(sub), value, None, scope)
            for sub, elt in pairs or []:
                self._bind_element(sub, elt, scope)

    def _bind_element(self, sub, elt, scope):
        """Bind `sub` to the expression `elt`, or a starred `sub` to the list of expressions."""
        if isinstance(sub, ast.Starred):
            key = ("elements", id(sub))
            for item in elt:
                self.union(key, self.value(item, scope))
            self._bind(sub.value, key, None, scope)
        else:
            self._bind(sub, self.value(elt, scope), elt, scope)

    # return kinds
    def def_kind(self, fn):
        """The type `fn` returns, or None when the source does not tell."""
        if id(fn) in self.kinds:
            return self.kinds[id(fn)]
        if getattr(fn, "esbmc_kind", None) is not None:
            return fn.esbmc_kind
        if fn.returns is not None:
            kind = ast.unparse(fn.returns)
        elif id(fn) in self.kind_stack:
            return None
        else:
            self.kind_stack.add(id(fn))
            scope = self.scopes.get(id(fn)) or self._collect_scopes(fn, None)
            returns = [n for n in _own_nodes(fn) if isinstance(n, ast.Return)]
            kinds = {
                self.expr_kind(r.value, scope) if r.value is not None else "None"
                for r in returns
            }
            if not returns:
                kinds = {"None"}
            self.kind_stack.discard(id(fn))
            kind = kinds.pop() if len(kinds) == 1 else None
        self.kinds[id(fn)] = kind
        return kind

    def expr_kind(self, expr, scope):
        """The type `expr` evaluates to, or None when the source does not tell."""
        if isinstance(expr, ast.Constant):
            return "None" if expr.value is None else type(expr.value).__name__
        if isinstance(expr, ast.JoinedStr):
            return "str"
        if isinstance(expr, (ast.Lambda, ast.FunctionDef)):
            return "function"
        if isinstance(expr, ast.BinOp):
            return self._binop_kind(expr, scope)
        if isinstance(expr, ast.Name):
            return self._name_kind(expr.id, scope)
        if isinstance(expr, ast.Call):
            return self._call_kind(expr, scope)
        return None

    def _binop_kind(self, expr, scope):
        left = self.expr_kind(expr.left, scope)
        right = self.expr_kind(expr.right, scope)
        if "str" in (left, right):
            return "str"
        known = {k for k in (left, right) if k in _NUMERIC}
        if isinstance(expr.op, ast.Div):
            return "float"
        if isinstance(expr.op, _NUMERIC_ONLY_OPS) and not known:
            return "num"
        if None in (left, right):
            return "num" if known else None
        if {left, right} <= _NUMERIC:
            return "float" if "float" in (left, right) else "int"
        return None

    def _name_kind(self, name, scope):
        key = self._binding_scope(name, scope)
        fns = self.defs.get(key, [])
        if fns:
            return "function"
        owner = self.scopes[key[0]]
        if name in owner.params:
            return None
        values = [
            n.value for n in _own_nodes(owner.node) if isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in n.targets)
        ]
        if len(values) != 1 or self._has_other_bindings(owner, name):
            return None
        return self.expr_kind(values[0], owner)

    @staticmethod
    def _has_other_bindings(owner, name):
        for node in _own_nodes(owner.node):
            if isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For)) and isinstance(
                    node.target, ast.Name) and node.target.id == name:
                return True
        return False

    def _call_kind(self, expr, scope):
        func = expr.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name is None:
            return None
        if name.startswith(_NONDET_PREFIX):
            return name[len(_NONDET_PREFIX):]
        if isinstance(func, ast.Name):
            fns = self.defs.get(self._binding_scope(name, scope), [])
            if len(fns) == 1:
                return self.def_kind(fns[0])
            if not fns and name in _BUILTIN_RESULTS:
                return _BUILTIN_RESULTS[name]
        return None

    # fixpoint and check
    def propagate(self):
        changed = True
        while changed:
            changed = False
            for _, callee, args, keywords, result in self.calls:
                if result is None:
                    continue
                for node, _, _ in list(self.members.get(self.find(callee), {}).values()):
                    changed |= self.union(result, self.result_key(node))
                    if id(node) in self.scopes:
                        changed |= self.link_args(node, args, keywords)

    def flow_kinds(self):
        """The return type of each function whose source does not tell it, reading a
        call through a value as the type all of that value's functions return (#9037).
        """
        callees = {
            id(call): callee
            for call, callee, _, _, result in self.calls if result is not None
        }
        unknown = {
            id(node): node
            for group in self.members.values()
            for node, _, kind in group.values() if kind is None and id(node) in self.scopes
        }
        resolved = {}
        changed = True
        while changed:
            changed = False
            for key, node in unknown.items():
                if key in resolved:
                    continue
                kind = self._returned_kind(node, callees, resolved)
                if kind is not None:
                    resolved[key] = kind
                    changed = True
        return resolved

    def _returned_kind(self, node, callees, resolved):
        scope = self.scopes[id(node)]
        if isinstance(node, ast.Lambda):
            values = [node.body]
        else:
            values = [n.value for n in _own_nodes(node) if isinstance(n, ast.Return)]
        kinds = set()
        for value in values:
            kind = "None" if value is None else self.expr_kind(value, scope)
            if kind is None and id(value) in callees:
                kind = self._group_kind(callees[id(value)], resolved)
            kinds.add(kind)
        return kinds.pop() if len(kinds) == 1 else None

    def _group_kind(self, key, resolved):
        """The one type every function in `key`'s group returns, or None."""
        kinds = set()
        for node, _, kind in self.members.get(self.find(key), {}).values():
            kind = kind if kind is not None else resolved.get(id(node))
            if kind is None:
                return None
            kinds.add(kind)
        return kinds.pop() if len(kinds) == 1 else None

    def mixed_call(self):
        """A call in the program through a value whose functions return different types,
        with two of them. Calls in an imported module only carry values; that module is
        checked on its own.
        """
        resolved = self.flow_kinds()
        for call, callee, _, _, result in self.calls:
            if id(call) in self.imported_calls:
                continue
            seen = []
            members = self.members.get(self.find(callee), {}).values()
            for node, name, kind in sorted(members, key=lambda m: m[0].lineno):
                kind = kind if kind is not None else resolved.get(id(node))
                if kind is None:
                    continue
                for other_name, other_kind in seen:
                    if _differ(kind, other_kind):
                        return call, result is None, (other_name, other_kind), (name, kind)
                seen.append((name, kind))
        return None

    def mixed_groups(self):
        """The calls through each group whose functions return different types, and its
        functions with their return types, None when the source does not tell it."""
        resolved = self.flow_kinds()
        groups = {}
        for entry in self.calls:
            root = self.find(entry[1])
            members = [(node, kind if kind is not None else resolved.get(id(node)))
                       for node, _, kind in self.members.get(root, {}).values()]
            known = [kind for _, kind in members if kind is not None]
            if any(_differ(a, b) for a in known for b in known):
                groups.setdefault(root, ([], members))[0].append(entry)
        return groups


def _tag_mixed_returns(analysis, module, path):
    """Mark each function a mixed call may reach to return a tagged value, and each such call
    to give one, when `_taggable` holds. The marks for another module wait in `_IMPORTED_TAGS`
    until that module is prepared. Whether they were marked."""
    main = os.path.realpath(path or "")
    trees = {main: module}
    trees.update((os.path.realpath(p), tree) for p, tree in analysis.loaded.items())
    owners = {id(node): file for file, tree in trees.items() for node in ast.walk(tree)}
    groups = analysis.mixed_groups()
    if not groups:
        return False
    calls = [entry for entries, _ in groups.values() for entry in entries]
    members = [member for _, group in groups.values() for member in group]
    if not _taggable(analysis, module, trees, owners, groups):
        return False
    for node, _ in members:
        _tag(node, owners[id(node)], main, ("def", node.name))
    for call, _, _, _, result in calls:
        if result is not None:
            _tag(call, owners[id(call)], main, _call_key(call))
    module.esbmc_tagged_returns = True
    return True


def _taggable(analysis, module, trees, owners, groups):
    """Whether every call through `groups` is in `module` or a module it loads, or passes a
    group to a function a `from` import binds, every function of them is a sole module-level
    def of one of those modules that returns a scalar, and every name holding one is bound
    only where the analysis follows it."""
    module_scope = analysis.scopes[id(module)]
    for entries, members in groups.values():
        if not all(_followed_call(analysis, module_scope, owners, entry) for entry in entries):
            return False
        if not all(
                _sole_scalar_def(analysis, trees.get(owners.get(id(node))), node, kind)
                for node, kind in members):
            return False
    return not any(
        _bound_otherwise(analysis, key)
        for key in list(analysis.parent) if key[0] == "name" and analysis.find(key) in groups)


def _followed_call(analysis, module_scope, owners, entry):
    """Whether the call of `entry` is in a module the analysis read, and one that passes a
    function on calls a def that a `from` import of this module binds."""
    call, result = entry[0], entry[-1]
    if id(call) not in owners:
        return False
    return result is not None or (id(call) not in analysis.imported_calls and isinstance(
        call.func, ast.Name) and analysis.from_imported_def(call.func.id, module_scope) is not None)


def _sole_scalar_def(analysis, tree, node, kind):
    """Whether `node` is the one undecorated def of its name at the top of `tree`, bound only
    by that def, and returns a type in `_TAGGABLE`."""
    if kind not in _TAGGABLE or tree is None or not any(node is stmt for stmt in tree.body):
        return False
    defs = sum(isinstance(stmt, ast.FunctionDef) and stmt.name == node.name for stmt in tree.body)
    return defs == 1 and not node.decorator_list and not analysis._rebound(
        node.name, analysis.scopes[id(tree)])


def _names_bound_by(node):
    """The names `node` binds to a value the analysis does not follow, or that a `from` import
    binds; empty for any other node."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {a.asname or a.name.split(".")[0] for a in node.names}
    if isinstance(node, (ast.ClassDef, ast.ExceptHandler)):
        return {node.name}
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return set(node.names)
    parts = {
        ast.For: lambda n: [n.target],
        ast.AsyncFor: lambda n: [n.target],
        ast.With: lambda n: [i.optional_vars for i in n.items if i.optional_vars],
        ast.AsyncWith: lambda n: [i.optional_vars for i in n.items if i.optional_vars],
        ast.AugAssign: lambda n: [n.target],
        ast.NamedExpr: lambda n: [n.target],
        ast.Delete: lambda n: n.targets,
        ast.match_case: lambda n: [n.pattern],
    }.get(type(node))
    return _bound_names(parts(node)) if parts else set()


def _bound_otherwise(analysis, key):
    """Whether the name of `key` is bound in its scope other than by assignment or by one def or
    top-level `from` import, so it may hold a value the analysis does not see."""
    node = analysis.scopes[key[1]].node
    definitions = 0
    for sub in _own_nodes(node):
        if isinstance(sub, ast.ImportFrom) and any(a.name == "*" for a in sub.names):
            return True
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == key[2]:
            definitions += 1
        elif key[2] not in _names_bound_by(sub):
            continue
        elif not isinstance(sub, ast.ImportFrom) or not any(sub is top for top in node.body):
            return True
        else:
            definitions += 1
        if definitions > 1:
            return True
    return False


# Marks for the defs and calls of imported modules, by file, then by name or position.
_IMPORTED_TAGS = {}


def _call_key(call):
    """The key of `call` in `_IMPORTED_TAGS`: where it starts and where it ends, since `f().m()`
    starts where its callee `f()` does."""
    return ("call", call.lineno, call.col_offset, getattr(call, "end_lineno", None),
            getattr(call, "end_col_offset", None))


def _tag(node, file, main, key):
    """Mark `node`, of the module in `file`, now when that is the module being prepared."""
    attribute = "esbmc_tagged_return" if key[0] == "def" else "esbmc_tagged_call"
    if file == main:
        setattr(node, attribute, True)
    else:
        _IMPORTED_TAGS.setdefault(file, {})[key] = attribute


def apply_imported_tags(module, path):
    """Mark the defs and calls of `module` that a module importing it found mixed."""
    tags = _IMPORTED_TAGS.get(os.path.realpath(path or ""))
    if not tags:
        return
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef) and node in module.body:
            key = ("def", node.name)
        elif isinstance(node, ast.Call):
            key = _call_key(node)
        else:
            continue
        if key in tags:
            setattr(node, tags[key], True)


def reject_mixed_function_values(module, path):
    """Raise NotImplementedError at a call through a value whose functions disagree, unless
    they all return scalars that a tagged value can carry."""
    analysis = _Analysis(module, path)
    analysis.propagate()
    found = analysis.mixed_call()
    # The marks follow values through dicts too, so that a call through a dict value, which
    # the converter refuses on its own, is tagged as well.
    with_dicts = _Analysis(module, path, dicts=True)
    with_dicts.propagate()
    if _tag_mixed_returns(with_dicts, module, path) or found is None:
        return
    call, passed, (first, first_kind), (second, second_kind) = found
    what = "a function passed here" if passed else "this call"
    first_kind, second_kind = (_SHOWN.get(k, k) for k in (first_kind, second_kind))
    error = NotImplementedError(
        f"unsupported: {what} may be '{first}' or '{second}', which return different types "
        f"({first_kind} and {second_kind})")
    error.esbmc_location = (path, call.lineno, call.col_offset)
    raise error


def calls_mixed_functions(module, path):
    """Whether reject_mixed_function_values refuses `module`."""
    try:
        reject_mixed_function_values(module, path)
    except NotImplementedError:
        return True
    return False
