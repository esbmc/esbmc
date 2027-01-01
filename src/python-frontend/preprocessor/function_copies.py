"""Give a function a copy for each function that its calls pass it (#14335).

`def run(f): return f()` called as `run(one)` and as `run(text)` calls `one` and `text` through
`f`, which is refused where they return different types. In a copy for `one`, which only the
calls that pass `one` use, the parameter is dropped and `f()` is the direct call `one()`.
"""

import ast
import copy

from preprocessor.binding_sites import parent_map
from preprocessor.function_value_dispatch import dispatch_mixed_function_values
from preprocessor.function_value_methods import (_binding_count, _is_local_to, _module_scope_walk)
from preprocessor.function_value_params import (_body_keeps, _bound_function,
                                                functions_defined_late)
from preprocessor.function_value_types import _own_nodes, calls_mixed_functions

# Two functions that pass each other on could be copied without end.
_MAX_COPIES = 32


def dispatch_function_values(module, path):
    """dispatch_mixed_function_values, after copying the functions that are passed others where
    `module` is refused otherwise."""
    dispatch_mixed_function_values(module, path)
    if not calls_mixed_functions(module, path):
        return
    copied = copy.deepcopy(module)
    if not _copy_functions(copied):
        return
    dispatch_mixed_function_values(copied, path)
    if not calls_mixed_functions(copied, path):
        module.body = copied.body
        ast.fix_missing_locations(module)


def _copy_functions(module):
    """Copy the module-level defs whose calls all pass a module-level def, in place, until there
    are none. Return whether any was copied."""
    copies = _Copies(module)
    while len(copies.names) < _MAX_COPIES and any(
            copies.copy(fn) for fn in module.body if isinstance(fn, ast.FunctionDef)):
        pass
    return bool(copies.names)


class _Copies:
    """The copies made in `module`."""

    def __init__(self, module):
        self.module = module
        self.late = functions_defined_late(module)
        self.names = {}  # of each copy, by the def, the parameter and the function passed
        self.passed = {}  # the functions a copy stands for, which are defined when it is called

    def copy(self, fn):
        """Make the calls of `fn` call copies of it, for the first parameter that they all pass a
        function. Return whether there is one."""
        parents = parent_map(self.module)
        reads = _reads(self.module, fn.name)
        calls = _calls_through(reads, parents)
        arguments = [_all_arguments(call, fn, self.module) for call in calls]
        if not calls or None in arguments or not _has_plain_signature(fn):
            return False
        passed = {id(r) for r in reads} - {id(call.func) for call in calls}
        for index, param in enumerate(fn.args.args):
            # The def may be passed to itself, and nowhere else.
            if not (passed <= {id(given[index])
                               for given in arguments} and _body_keeps(fn, param.arg)):
                continue
            targets = self._targets(fn, [given[index] for given in arguments], calls, parents)
            if targets:
                self._use_copies(fn, index, list(zip(calls, arguments, targets)))
                return True
        return False

    def _targets(self, fn, passed, calls, parents):
        """The function that each of `calls` passes as its argument in `passed`; None unless a copy
        of `fn` can replace each call."""
        targets = [_bound_function(a, c, self.module, parents) for a, c in zip(passed, calls)]
        # A default has no parent: it was evaluated at the def of `fn`.
        if all(t is not None and not _is_local_to(fn, t) and (
                id(a) not in parents or self._is_defined(t, c, parents))
               for t, a, c in zip(targets, passed, calls)):
            return targets
        return None

    def _is_defined(self, name, call, parents):
        """Whether the def of `name` has run when `call` does."""
        top = call
        while parents[id(top)] is not self.module:
            top = parents[id(top)]
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return name in self.passed.get(top.name, ()) or name not in self.late
        before = self.module.body[:self.module.body.index(top)]
        return any(isinstance(s, ast.FunctionDef) and s.name == name for s in before)

    def _use_copies(self, fn, index, sites):
        param = fn.args.args[index].arg
        for call, given, target in sites:
            key = (fn.name, param, target)
            if key not in self.names:
                name = self.names[key] = _copy_name(self.module, fn, target)
                self.passed[name] = {target, *self.passed.get(fn.name, ())}
                self.module.body.insert(
                    self.module.body.index(fn) + 1, _copy_for(fn, index, target, name))
            call.func.id = self.names[key]
            call.args = given[:index] + given[index + 1:]
            call.keywords = []
        # A copy for the function itself calls it again.
        if fn.name not in {target for _, _, target in sites}:
            self.module.body.remove(fn)


def _reads(module, name):
    return [
        n for n in _module_scope_walk(module, name)
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
    ]


def _calls_through(reads, parents):
    """The calls whose callee is one of `reads`."""
    around = [(parents[id(read)], read) for read in reads]
    return [node for node, read in around if isinstance(node, ast.Call) and node.func is read]


def _has_plain_signature(fn):
    """Whether `fn` has no decorator and only parameters that take a position or a keyword."""
    signature = fn.args
    return not (fn.decorator_list or signature.vararg or signature.kwarg or signature.kwonlyargs
                or signature.posonlyargs)


def _copy_name(module, fn, target):
    """An unused name for the copy of `fn` for `target`."""
    name = f"ESBMC_{fn.name.removeprefix('ESBMC_')}_for_{target}"
    while _binding_count(module, name):
        name += "_"
    return name


def _all_arguments(call, fn, module):
    """The arguments of `call`, one for each parameter of `fn`, with those given by keyword or
    left to their default; None where that cannot be told or would change what runs."""
    params = [p.arg for p in fn.args.args]
    if len(call.args) > len(params) or any(isinstance(a, ast.Starred) for a in call.args):
        return None
    given = dict(zip(params, call.args))
    for keyword in call.keywords:
        if keyword.arg not in params or keyword.arg in given or not isinstance(
                keyword.value, (ast.Name, ast.Constant)):
            return None
        given[keyword.arg] = keyword.value
    defaults = fn.args.defaults
    for param, default in zip(params[len(params) - len(defaults):], defaults):
        if param in given:
            continue
        if not _is_fixed(default, fn, module):
            return None
        given[param] = copy.deepcopy(default)
    return [given[p] for p in params] if len(given) == len(params) else None


def _is_fixed(default, fn, module):
    """Whether `default`, evaluated at the def of `fn`, has the same value at any call: a constant
    or a module-level def before `fn` whose name stands for nothing else."""
    if isinstance(default, ast.Constant):
        return True
    return isinstance(default, ast.Name) and _binding_count(module, default.id) == 1 and any(
        isinstance(s, ast.FunctionDef) and s.name == default.id
        for s in module.body[:module.body.index(fn)]) and not any(
            _is_local_to(f, default.id) for f in ast.walk(module)
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))


def _copy_for(fn, index, target, name):
    """`fn` as `name`, with the function `target` for the parameter at `index`."""
    made = copy.deepcopy(fn)
    made.name = name
    param = made.args.args.pop(index).arg
    made.args.defaults = []
    for node in _own_nodes(made):
        if isinstance(node, ast.Name) and node.id == param:
            node.id = target
    return made
