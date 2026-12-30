"""Read a named generator expression or reversed() as an iterator (#13735).

Both are lowered to a list built where they are created. A generator reads its
source when it is consumed, so its creation moves to its first reader when a
statement in between may change what it reads. An iterator is empty once
consumed, so the list is cleared after each reader when another read may follow.
A use neither rewrite covers is refused.
"""

# pylint: disable=invalid-name

import ast
import itertools

from preprocessor.binding_sites import binding_sites, has_star_import, is_name, parent_map
from preprocessor.rejection import refuse_unsupported

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_SIMPLE = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Assert)
_CONSUMERS = {"list", "tuple", "set", "frozenset", "sorted", "sum", "min", "max"}
# Builtins that leave their arguments unchanged and do not advance an iterator.
_INSPECTORS = {"print", "isinstance", "type", "id", "len", "callable"}
_PURE = _INSPECTORS | {"range", "str", "int", "float", "bool", "abs", "ord", "chr", "repr"}


def _loads(tree, name):
    return [n for n in ast.walk(tree) if is_name(n, name) and isinstance(n.ctx, ast.Load)]


def _stores(stmts):
    return {
        n.id
        for stmt in stmts
        for n in ast.walk(stmt) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
    }


def _scalars(module):
    """The names the module assigns a constant somewhere, whose `+=` is taken as rebinding a
    number or a string rather than as extending a list."""
    return {
        t.id
        for n in ast.walk(module)
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) for t in n.targets
        if isinstance(t, ast.Name)
    }


def _appends_to_name(call):
    return (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
            and call.func.attr in ("append", "extend"))


class _Effects:
    """Which code of `module` may change an object or a variable of another scope."""

    def __init__(self, module):
        sites = binding_sites(module)
        known = _PURE | _CONSUMERS | {"reversed", "enumerate", "zip"}
        self.builtins = {n for n in known if not sites[n]}
        self.scalars = _scalars(module)
        self.rebound = {
            name
            for n in ast.walk(module) if isinstance(n, (ast.Global, ast.Nonlocal))
            for name in n.names
        }
        defs = {
            n.name: n
            for n in module.body
            if isinstance(n, ast.FunctionDef) and sites[n.name] == 1 and not n.decorator_list
        }
        self.functions = set(defs)
        while True:
            impure = {n for n in self.functions if any(map(self.changes, ast.walk(defs[n])))}
            if not impure:
                break
            self.functions -= impure

    def is_builtin_call(self, node, names):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in names and node.func.id in self.builtins)

    def _harmless(self, call):
        func = call.func
        if isinstance(func, ast.Attribute):
            return isinstance(func.value, ast.Constant)
        return isinstance(func, ast.Name) and (func.id in self.builtins or func.id in self.functions
                                               or func.id.startswith(("nondet_", "__ESBMC_")))

    def changes(self, node):
        """Whether `node` itself, not a node under it, may have such an effect."""
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return not isinstance(node.ctx, ast.Load)
        if isinstance(node, ast.AugAssign):
            return isinstance(node.target, ast.Name) and node.target.id not in self.scalars
        if isinstance(node, ast.Call):
            return not self._harmless(node)
        return isinstance(node, (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await))


class _Binding:  # pylint: disable=too-many-instance-attributes
    """The statement `stmt` of the block `stmts`, `name = iterator`, which is the only
    binding of `name` in `scope`. `reads` are all the reads of that variable."""

    def __init__(self, scope, stmts, stmt, reads, parents, effects):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.scope = scope
        self.stmts = stmts
        self.stmt = stmt
        self.name = _bound_name(stmt)
        self.value = stmt.value
        self.reads = reads
        self.parents = parents
        self.effects = effects
        names = [n for n in ast.walk(self.value) if isinstance(n, ast.Name)]
        targets = {n.id for n in names if not isinstance(n.ctx, ast.Load)}
        self.free = {n.id for n in names} - targets
        if isinstance(self.value, ast.GeneratorExp):
            source = self.value.generators[0].iter
            self.free |= {n.id for n in ast.walk(source) if isinstance(n, ast.Name)}

    def _ancestors(self, node):
        """The nodes around `node`, innermost first, up to a statement after the binding in
        its block, or inside the scope when `node` is in none."""
        later = self.stmts[self.stmts.index(self.stmt) + 1:] if self.stmt in self.stmts else []
        while node not in later and self.parents[id(node)] is not self.scope:
            node = self.parents[id(node)]
            yield node

    def _changes(self, stmt, late):
        """Whether `stmt` may change what the iterator gives. A reversed() list, which is not
        read `late`, keeps the length it had."""
        for n in ast.walk(stmt):
            if (isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load) and n.id in self.free
                    and late):
                return True
            if self.effects.changes(n) and (late or not isinstance(n, ast.Call)
                                            or not _appends_to_name(n)):
                return True
        return False

    def _first_reader(self):
        """`(block, reader, between)`: the first statement to read the iterator, the block it
        is in, and the statements that run before it. The block is None when the reader may
        run without the binding, so that the creation cannot move there."""
        stmt, stmts, between = self.stmt, self.stmts, []
        while True:
            for later in stmts[stmts.index(stmt) + 1:]:
                if _loads(later, self.name):
                    break
                between.append(later)
            else:
                stmt = self.parents[id(stmt)]
                if stmt is self.scope or not isinstance(stmt, ast.stmt):
                    return None, None, between
                stmts = self._block_of(stmt)
                continue
            break
        block = stmts if stmts is self.stmts else None
        reader = later
        while block and isinstance(reader, ast.If) and not _loads(reader.test, self.name):
            branches = [
                b for b in (reader.body, reader.orelse) if any(_loads(s, self.name) for s in b)
            ]
            inside = sum(len(_loads(s, self.name)) for b in branches for s in b)
            if len(branches) != 1 or inside != len(self.reads):
                break
            between.append(ast.Expr(value=reader.test))
            block = branches[0]
            first = next(i for i, s in enumerate(block) if _loads(s, self.name))
            between += block[:first]
            reader = block[first]
        return block, reader, between

    def read_when_consumed(self, module_name, counter):
        """Move a generator's creation past the statements that may change what it reads."""
        if not self.reads or not self.free:
            return
        late = isinstance(self.value, ast.GeneratorExp)
        block, reader, between = self._first_reader()
        header = reader.iter if isinstance(reader, ast.For) else getattr(reader, "test", reader)
        in_header = isinstance(reader, _SIMPLE +
                               (ast.Return, ast.For, ast.If)) and bool(_loads(header, self.name))
        crossed = between + ([] if in_header or reader is None else [reader])
        body = reader.body if isinstance(reader, ast.For) and in_header else []
        body_changes = any(self._changes(s, late) for s in body)
        if not body_changes and not any(self._changes(s, late) for s in crossed):
            return
        # visit_For reads a one-clause generator lazily where it is the iterable.
        in_place = (late and len(self.reads) == 1 and len(self.value.generators) == 1
                    and isinstance(reader, ast.For) and is_name(reader.iter, self.name))
        if not late or not in_header or not block or (body_changes and not in_place):
            refuse_unsupported(
                self.stmt, f"the values iterator '{self.name}' reads may change before it is "
                "consumed", module_name)
        first = self.value.generators[0]
        first.iter = self._held(first.iter, between + body, itertools.count(), counter)
        self.stmts.remove(self.stmt)
        if body_changes:
            reader.iter = self.value
            self.reads = []
        else:
            block.insert(block.index(reader), self.stmt)
            self.stmts = block

    def _held(self, node, between, parts, counter):
        """`node`, the first iterable, or one of its operands, evaluated where the generator is
        created, as Python does. A name bound to it stands for it if the statements `between`
        may change its value."""
        # No iterator over these is kept by a name, so their operands are.
        if self.effects.is_builtin_call(node, {"range", "enumerate", "zip"}):
            node.args = [self._held(arg, between, parts, counter) for arg in node.args]
            return node
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("items", "keys", "values") and not node.args):
            node.func.value = self._held(node.func.value, between, parts, counter)
            return node
        if isinstance(node, ast.Constant) or (isinstance(node, ast.Name)
                                              and node.id not in self.effects.rebound
                                              and node.id not in _stores(between)):
            return node
        name = f"ESBMC_generator_source_{counter}_{next(parts)}"
        held = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=node)
        self.stmts.insert(self.stmts.index(self.stmt), ast.copy_location(held, self.stmt))
        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)

    def empty_when_consumed(self, module_name):
        """Clear the list after each reader when the iterator may be read again."""
        reads = [r for r in self.reads if self._may_advance(r)]
        if len(reads) < 2 and not any(self._may_repeat(r) for r in reads):
            return
        for read in reads:
            reader = self._sole_consumer(read)
            if reader is None:
                refuse_unsupported(
                    read, f"iterator '{self.name}' may be read more than once, and this read is "
                    "not one that consumes it whole", module_name)
            if isinstance(reader, ast.Return):
                continue
            clear = ast.Expr(value=ast.Call(func=ast.Attribute(
                value=ast.Name(id=self.name, ctx=ast.Load()), attr="clear", ctx=ast.Load()),
                                            args=[],
                                            keywords=[]))
            block = self._block_of(reader)
            block.insert(block.index(reader) + 1, ast.copy_location(clear, reader))

    def _may_advance(self, read):
        """Whether `read` may consume the iterator: inspecting or indexing it does not."""
        parent = self.parents[id(read)]
        if isinstance(parent, ast.Subscript):
            return parent.value is not read
        return not self.effects.is_builtin_call(parent, _INSPECTORS)

    def _may_repeat(self, read):
        """Whether `read` may run again without a new iterator, being in a loop or a function
        that does not create it."""
        inside = read
        for node in self._ancestors(read):
            if isinstance(node, _FUNCTIONS + (ast.While, )):
                return True
            if isinstance(node, _LOOPS) and inside is not node.iter:
                return True
            if isinstance(node, _COMPREHENSIONS) and inside is not node.generators[0]:
                return True
            if isinstance(node, ast.comprehension) and inside is not node.iter:
                return True
            inside = node
        return False

    def _sole_consumer(self, read):
        """The statement that always runs `read`, its only one, to the end; else None."""
        parent = self.parents[id(read)]
        if isinstance(parent, ast.For) and parent.iter is read:
            exits = (ast.Break, ast.Return)
            whole = not parent.orelse and not any(isinstance(n, exits) for n in ast.walk(parent))
            reader = parent if whole else None
        elif isinstance(parent, ast.comprehension) and parent.iter is read:
            built = self.parents[id(parent)]
            eager = isinstance(built, (ast.ListComp, ast.SetComp, ast.DictComp))
            whole = eager and built.generators[0] is parent
            reader = self._statement_running(built) if whole else None
        elif self.effects.is_builtin_call(parent, _CONSUMERS) and parent.args[0] is read:
            reader = self._statement_running(parent)
        elif (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute)
              and parent.func.attr == "join" and isinstance(parent.func.value, ast.Constant)):
            reader = self._statement_running(parent)
        else:
            reader = None
        if reader is None or len(_loads(reader, self.name)) != 1:
            return None
        around = list(self._ancestors(reader))
        return None if any(isinstance(n, _FUNCTIONS + (ast.Try, )) for n in around) else reader

    def _statement_running(self, node):
        """The simple statement around `node` when it always evaluates `node`, else None."""
        lazy = (ast.IfExp, ast.BoolOp, ast.Compare) + _FUNCTIONS + _COMPREHENSIONS
        while not isinstance(node, ast.stmt):
            parent = self.parents[id(node)]
            one_comparison = isinstance(parent, ast.Compare) and len(parent.ops) == 1
            if isinstance(parent, lazy) and not one_comparison:
                return None
            if isinstance(parent, ast.Assert) and parent.msg is node:
                return None
            node = parent
        return node if isinstance(node, _SIMPLE + (ast.Return, )) else None

    def _block_of(self, stmt):
        if stmt in self.stmts:
            return self.stmts
        parent = self.parents[id(stmt)]
        return next(block for _, block in ast.iter_fields(parent)
                    if isinstance(block, list) and stmt in block)


def _is_iterator(value, effects):
    return isinstance(value, ast.GeneratorExp) or (effects.is_builtin_call(value, {"reversed"})
                                                   and len(value.args) == 1)


def _bound_name(stmt):
    """The name that `stmt`, an assignment with one target, binds, else None."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
    else:
        target = getattr(stmt, "target", None) if isinstance(stmt, ast.AnnAssign) else None
    return target.id if isinstance(target, ast.Name) else None


def _variable_nodes(scope, name):
    """The nodes of `scope` where `name` means the variable of that scope."""
    pending = [scope]
    while pending:
        node = pending.pop()
        if node is not scope and isinstance(node, _FUNCTIONS) and binding_sites(node)[name]:
            if not any(
                    isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names
                    for n in ast.walk(node)):
                continue
        yield node
        pending.extend(ast.iter_child_nodes(node))


def _iterator_bindings(module, effects):
    """`(scope, block, stmt)` for each statement of a function or of the module that binds a
    name to an iterator."""
    pending = [(module, module)]
    while pending:
        scope, node = pending.pop()
        if isinstance(node, _FUNCTIONS):
            scope = node
        for _, field in ast.iter_fields(node):
            if isinstance(field, list) and field and isinstance(field[0], ast.stmt):
                for stmt in field:
                    if scope and _bound_name(stmt) and _is_iterator(stmt.value, effects):
                        yield scope, field, stmt
        pending.extend((None if isinstance(child, ast.ClassDef) else scope, child)
                       for child in ast.iter_child_nodes(node) if not isinstance(child, ast.expr))


def lower_one_shot_iterators(module, module_name):
    """Give each `name = (... for ...)` and `name = reversed(...)` iterator semantics."""
    if has_star_import(module):
        return
    effects = _Effects(module)
    # A generator over another one is moved first, so that its source can follow it.
    bindings = sorted(_iterator_bindings(module, effects), key=lambda b: -b[2].lineno)
    for counter, (scope, block, stmt) in enumerate(bindings):
        name = _bound_name(stmt)
        nodes = list(_variable_nodes(scope, name))
        if binding_sites(None, nodes)[name] != 1:
            continue
        reads = [n for n in nodes if is_name(n, name) and isinstance(n.ctx, ast.Load)]
        binding = _Binding(scope, block, stmt, reads, parent_map(module), effects)
        binding.read_when_consumed(module_name, counter)
        binding.empty_when_consumed(module_name)
    ast.fix_missing_locations(module)
