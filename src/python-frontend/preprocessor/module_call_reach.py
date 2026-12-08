"""Which of a module's functions running a statement may call.

Covers the module-level defs and the methods of module-level classes. A call
to a def or a class is resolved by name; any other call may run a function
that escapes as a value or is decorated, and any operator or attribute read a
dunder or a decorated method. A def or a class statement runs only its
decorators, defaults, bases and class body.
"""

import ast
# pylint: disable=too-few-public-methods

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_CONSTRUCTION = ("__init__", "__new__")


def _is_dunder(name):
    return name.startswith("__") and name.endswith("__")


class CallReach:
    """The functions of `module` that its statements may run."""

    def __init__(self, module):
        self.functions = []
        self.defs, self.classes, bases = {}, {}, {}
        self.position = {}
        rebound = set()
        for index, stmt in enumerate(module.body):
            for node in ast.walk(stmt):
                self.position[id(node)] = index
            if isinstance(stmt, _FUNCTIONS):
                self.functions.append(stmt)
                self.defs.setdefault(stmt.name, []).append(stmt)
            elif isinstance(stmt, ast.ClassDef):
                methods = [m for m in stmt.body if isinstance(m, _FUNCTIONS)]
                self.functions.extend(methods)
                self.classes.setdefault(stmt.name, []).extend(methods)
                bases.setdefault(stmt.name,
                                 []).extend(b.id for b in stmt.bases if isinstance(b, ast.Name))
            else:
                rebound.update(n.id for n in ast.walk(stmt)
                               if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load))
        for name in rebound:
            self.defs.pop(name, None)
            self.classes.pop(name, None)
        self.classes = {name: self._inherited(name, bases, set()) for name in self.classes}
        self.escaped, self.implicit = self._unresolved(module)
        self._direct = {id(f): self._callees(f.body) for f in self.functions}

    def _unresolved(self, module):
        """The functions a call this class cannot resolve may run, and those
        evaluating any expression may run."""
        callees = {id(n.func) for n in ast.walk(module) if isinstance(n, ast.Call)}
        values = {
            n.id
            for n in ast.walk(module)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in callees
        }
        attributes = {
            n.attr
            for n in ast.walk(module) if isinstance(n, ast.Attribute) and id(n) not in callees
        }
        escaped, implicit = set(), set()
        for name, methods in self.classes.items():
            escaped.update(id(m) for m in methods if name in values or m.name in attributes)
            implicit.update(
                id(m) for m in methods
                if m.decorator_list or (_is_dunder(m.name) and m.name not in _CONSTRUCTION))
        for name, defs in self.defs.items():
            escaped.update(id(d) for d in defs if name in values or d.decorator_list)
        known = {id(f) for fs in list(self.defs.values()) + list(self.classes.values()) for f in fs}
        escaped.update(id(f) for f in self.functions if id(f) not in known)
        return escaped | implicit, implicit

    def _inherited(self, name, bases, seen):
        """The methods of class `name` and of its module-level bases."""
        if name in seen or name not in self.classes:
            return []
        seen.add(name)
        out = list(self.classes[name])
        for base in bases.get(name, []):
            out.extend(self._inherited(base, bases, seen))
        return out

    def _callee(self, func):
        if isinstance(func, ast.Name) and func.id in self.defs:
            return {id(d) for d in self.defs[func.id]}
        if isinstance(func, ast.Name) and func.id in self.classes:
            return {id(m) for m in self.classes[func.id]}
        methods = set()
        if isinstance(func, ast.Attribute):
            methods = {id(m) for ms in self.classes.values() for m in ms if m.name == func.attr}
        return methods | self.escaped

    def _callees(self, nodes):
        out = set()
        for node in nodes:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    out |= self._callee(sub.func)
                elif isinstance(sub, _FUNCTIONS + (ast.ClassDef, )):
                    for decorator in sub.decorator_list:
                        out |= self._callee(decorator)
        return out

    def _definition_callees(self, node):
        """What a def or class statement runs, leaving out the bodies of defs."""
        out = set()
        for decorator in node.decorator_list:
            out |= self._callee(decorator)
        if isinstance(node, _FUNCTIONS):
            return out | self._callees(node.decorator_list + node.args.defaults +
                                       [d for d in node.args.kw_defaults if d])
        out |= self._callees(node.decorator_list + node.bases)
        for stmt in node.body:
            out |= (self._definition_callees(stmt)
                    if isinstance(stmt, _FUNCTIONS + (ast.ClassDef, )) else self._callees([stmt]))
        return out

    def reached(self, parts, stmt):
        """The ids of the functions evaluating `parts` of the module-level
        `stmt`, or of a statement nested in it, may run: those it calls whose
        def is not below `stmt`, since a def binds its function when it runs."""
        direct = set(self.implicit)
        for part in parts:
            direct |= (self._definition_callees(part) if isinstance(
                part, _FUNCTIONS + (ast.ClassDef, )) else self._callees([part]))
        return self._closure(direct, self.position[id(stmt)])

    def _closure(self, ids, last):
        out, work = set(), list(ids)
        while work:
            current = work.pop()
            if current not in out and self.position[current] <= last:
                out.add(current)
                work.extend(self._direct.get(current, ()))
        return out
