import ast
import copy
from collections import Counter

from preprocessor.binding_sites import is_name, parent_map

# pylint: disable=protected-access,too-many-locals,too-many-boolean-expressions,too-many-statements


def _is_lowering_call(call):
    """Whether a lowering made @p call: to a helper, a method of a temporary or
    the len() of one."""
    func = call.func
    named = call.args[0] if is_name(func, "len") and call.args else func
    root = named.value if isinstance(named, ast.Attribute) else named
    return isinstance(root, ast.Name) and root.id.startswith("ESBMC_")


def _loses_meaning_in_a_name(operand):
    """Whether the frontend reads @p operand right only where it stands: a dict
    view, which is live anyway, and an element of an element."""
    return any(
        isinstance(n, ast.Subscript) and isinstance(n.value, ast.Subscript)
        or isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in
        ("keys", "values", "items") for n in ast.walk(operand))


class ExpressionRewriteMixin:

    @staticmethod
    def replace_filtered_genexp_arg(node):
        """Swap a filtered generator argument for the equivalent list comp.

        An eager consumer of a generator drops the generator's `if` clauses on
        the C++ side, so `sum(x for x in xs if x > 2)` silently summed every
        element. The comprehension lowering keeps the filter, so hand it the
        list comprehension instead, as the str.join rewrite already does.
        """
        if not (isinstance(node.func, ast.Name) and node.func.id in ("sum", "min", "max", "sorted")
                and node.args and isinstance(node.args[0], ast.GeneratorExp)
                and any(gen.ifs for gen in node.args[0].generators)):
            return

        gen = node.args[0]
        listcomp = ast.ListComp(elt=copy.deepcopy(gen.elt),
                                generators=copy.deepcopy(gen.generators))
        ast.copy_location(listcomp, gen)
        ast.fix_missing_locations(listcomp)
        node.args[0] = listcomp

    @staticmethod
    def wrap_range_arg_in_list(node):
        """Pass `list(range(...))` to a builtin that reads a range's elements.

        A bare range() records its length but leaves its elements unwritten, so
        `sum(range(n, m))` summed unconstrained values (#11088).
        """
        if not (isinstance(node.func, ast.Name)
                and node.func.id in ("sum", "min", "max", "sorted", "any", "all") and node.args
                and isinstance(node.args[0], ast.Call) and isinstance(node.args[0].func, ast.Name)
                and node.args[0].func.id == "range"):
            return
        if node.func.id in ("min", "max") and len(node.args) != 1:
            return
        rng = node.args[0]
        wrapped = ast.Call(func=ast.Name(id="list", ctx=ast.Load()), args=[rng], keywords=[])
        ast.copy_location(wrapped, rng)
        ast.fix_missing_locations(wrapped)
        node.args[0] = wrapped

    @staticmethod
    def _is_map_call(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "map" and len(node.args) == 2 and not node.keywords
                and not any(isinstance(a, ast.Starred) for a in node.args))

    def _map_as_listcomp(self, call):
        """map(f, xs) -> [f(t) for t in xs], for a map consumed whole, once."""
        func, iterable = call.args
        if isinstance(func, ast.Lambda) and len(func.args.args) == 1:
            target = ast.Name(id=func.args.args[0].arg, ctx=ast.Store())
            elt = func.body
        else:
            tmp_id = f"ESBMC_map_elt_{self.listcomp_counter}"
            self.listcomp_counter += 1
            target = ast.Name(id=tmp_id, ctx=ast.Store())
            elt = ast.Call(func=func, args=[ast.Name(id=tmp_id, ctx=ast.Load())], keywords=[])
        listcomp = ast.ListComp(
            elt=elt,
            generators=[ast.comprehension(target=target, iter=iterable, ifs=[], is_async=0)])
        ast.copy_location(listcomp, call)
        return ast.fix_missing_locations(listcomp)

    def _map_for_lowerable(self, node, call):
        """Whether `for ... in call` can call f per element: f must be a name
        the loop does not rebind."""
        func = call.args[0]
        return isinstance(func, ast.Name) and not self._binds_name(node, func.id)

    def _map_for_as_plain_for(self, node):
        """for v in map(f, xs): body -> for t in xs: v = f(t); body.

        f is called once per element, when the element is reached, as the
        lazy map calls it."""
        func, iterable = node.iter.args
        tmp_id = f"ESBMC_map_elt_{self.listcomp_counter}"
        self.listcomp_counter += 1
        call = ast.Call(func=func, args=[ast.Name(id=tmp_id, ctx=ast.Load())], keywords=[])
        bind = ast.copy_location(ast.Assign(targets=[node.target], value=call), node)
        node.target = ast.copy_location(ast.Name(id=tmp_id, ctx=ast.Store()), node.target)
        node.iter = iterable
        node.body.insert(0, ast.fix_missing_locations(bind))

    @staticmethod
    def _is_pure_operand(node):
        if isinstance(node, (ast.Name, ast.Constant, ast.Lambda)):
            return True
        if isinstance(node, ast.Attribute):
            return ExpressionRewriteMixin._is_pure_operand(node.value)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return all(map(ExpressionRewriteMixin._is_pure_operand, node.elts))
        return False

    @staticmethod
    def _is_unpacking(node):
        return (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], (ast.Tuple, ast.List)))

    def _map_consumer_slot(self, stmt, name, call):
        """A setter that puts @p call where @p stmt consumes the iterator
        @p name whole, once and in a form lowered here or in visit_Call;
        None when @p stmt does not."""
        if isinstance(stmt, ast.For):
            if is_name(stmt.iter, name) and self._map_for_lowerable(stmt, call):
                return lambda: setattr(stmt, "iter", call)
            return None
        if self._is_unpacking(stmt) and is_name(stmt.value, name):
            return lambda: setattr(stmt, "value", call)
        call_site = self._list_call_on(stmt, name)
        if call_site is None:
            return None
        return lambda: call_site.args.__setitem__(0, call)

    def _list_call_on(self, stmt, name):
        """The `list(name)` call @p stmt evaluates at most once, or None."""
        if not isinstance(
                stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Assert, ast.Return)):
            return None
        nested = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        stack = [stmt]
        while stack:
            n = stack.pop()
            if (isinstance(n, ast.Call) and is_name(n.func, "list") and len(n.args) == 1
                    and not n.keywords and is_name(n.args[0], name)):
                return n
            if not isinstance(n, nested):
                stack.extend(ast.iter_child_nodes(n))
        return None

    def _inline_single_use_map(self, stmts, i, name_counts):
        """Move `r = map(f, xs)` into the next statement when that is r's only
        use, so the map is consumed where it is built. A map is an iterator:
        lowering a bound one to a list would let a second pass over it see the
        elements again, where CPython sees none."""
        stmt = stmts[i]
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and self._is_map_call(stmt.value)
                and all(map(self._is_pure_operand, stmt.value.args))
                and name_counts[stmt.targets[0].id] == 2):
            return False
        put = self._map_consumer_slot(stmts[i + 1], stmt.targets[0].id, stmt.value)
        if put is None:
            return False
        put()
        del stmts[i]
        return True

    def _inline_single_use_maps(self, module):
        name_counts = Counter(n.id for n in ast.walk(module) if isinstance(n, ast.Name))
        for n in ast.walk(module):
            if isinstance(n, (ast.Global, ast.Nonlocal)):
                name_counts.update({g: 2 for g in n.names})
        for parent in list(ast.walk(module)):
            for field in ("body", "orelse", "finalbody"):
                stmts = getattr(parent, field, None)
                i = 0
                while isinstance(stmts, list) and i + 1 < len(stmts):
                    if not self._inline_single_use_map(stmts, i, name_counts):
                        i += 1

    def _is_sorted_of_map(self, node):
        """Whether `node` is sorted(map(f, xs), ...) with a pure `f`."""
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "sorted" and node.args and self._is_map_call(node.args[0])
                and self._is_pure_operand(node.args[0].args[0]))

    def _rewrite_map_values(self, module):
        """Lower the map() uses whose result is consumed once, in full: as the
        value of an unpacking, as the argument of sorted(), as a for-loop
        iterable, and through a name used only by the next statement.
        list(map(...)) is lowered in visit_Call."""
        if self._binds_name(module, "map"):
            return
        self._inline_single_use_maps(module)
        sorted_bound = self._binds_name(module, "sorted")
        for n in ast.walk(module):
            if (self._is_unpacking(n) and self._is_map_call(n.value)
                    and self._is_pure_operand(n.value.args[0])):
                n.value = self._map_as_listcomp(n.value)
            elif not sorted_bound and self._is_sorted_of_map(n):
                n.args[0] = self._map_as_listcomp(n.args[0])
            elif (isinstance(n, ast.For) and self._is_map_call(n.iter)
                  and self._map_for_lowerable(n, n.iter)):
                self._map_for_as_plain_for(n)

    _REDUCE_FIRST = """\
{seq} = list(__iterable)
if len({seq}) == 0:
    raise TypeError("reduce() of empty iterable with no initial value")
{acc} = {seq}[0]
for {i} in range(1, len({seq})):
"""

    _REDUCE_INITIAL = """\
{seq} = list(__iterable)
{acc} = __initial
for {i} in range(0, len({seq})):
"""

    _REDUCE_CALL_STEP = "    {acc} = __function({acc}, {seq}[{i}])\n"

    # The converter cannot call a lambda in place, so its body is inlined.
    _REDUCE_LAMBDA_STEP = "    {x} = {acc}\n    {y} = {seq}[{i}]\n    {acc} = __function\n"

    @staticmethod
    def _functools_binding(node, alias):
        """"reduce" when @p alias of import @p node binds functools.reduce,
        "module" when it binds functools itself, else None."""
        if (isinstance(node, ast.ImportFrom) and node.module == "functools" and not node.level
                and alias.name == "reduce"):
            return "reduce"
        if isinstance(node, ast.Import) and alias.name == "functools":
            return "module"
        return None

    def _scan_functools_reduce_names(self, module):
        """Names that can only mean functools.reduce, and names that can only
        mean the functools module: each bound once, by its import."""
        sites = self._binding_sites(module)
        found = {"reduce": set(), "module": set(), None: set()}
        for n in ast.walk(module):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for alias in n.names:
                    name = alias.asname or alias.name
                    if sites[name] == 1:
                        found[self._functools_binding(n, alias)].add(name)
        self.functools_reduce_names = found["reduce"]
        self.functools_module_names = found["module"]

    def _is_functools_reduce_call(self, node):
        """Whether @p node calls functools.reduce in a form the fold lowers."""
        func = node.func
        named = isinstance(func, ast.Name) and func.id in self.functools_reduce_names
        qualified = (isinstance(func, ast.Attribute) and func.attr == "reduce"
                     and isinstance(func.value, ast.Name)
                     and func.value.id in self.functools_module_names)
        return ((named or qualified) and len(node.args) in (2, 3) and not node.keywords
                and (isinstance(node.args[0], ast.Name) or self._is_inlinable_lambda(node.args[0]))
                and not any(isinstance(a, ast.Starred) for a in node.args))

    @staticmethod
    def _is_inlinable_lambda(node):
        """A two-parameter lambda whose body opens no scope of its own, so
        renaming its parameters' loads renames every use of them."""
        if not isinstance(node, ast.Lambda):
            return False
        args = node.args
        scopes = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                  ast.NamedExpr)
        return (len(args.args) == 2 and not args.posonlyargs and not args.vararg
                and not args.kwonlyargs and not args.kwarg and not args.defaults
                and not any(isinstance(n, scopes) for n in ast.walk(node.body)))

    def _lower_functools_reduce(self, call):
        """reduce(f, xs[, initial]) -> the left fold functools.reduce performs,
        raising its TypeError on an empty sequence without an initial value.
        f is called directly at each step, so its argument and result types
        are the caller's."""
        n = self.listcomp_counter
        self.listcomp_counter += 1
        names = {
            "seq": f"ESBMC_reduce_seq_{n}",
            "acc": f"ESBMC_reduce_acc_{n}",
            "i": f"ESBMC_reduce_i_{n}",
            "x": f"ESBMC_reduce_x_{n}",
            "y": f"ESBMC_reduce_y_{n}"
        }
        function = call.args[0]
        step = self._REDUCE_CALL_STEP
        if isinstance(function, ast.Lambda):
            step = self._REDUCE_LAMBDA_STEP
            function = copy.deepcopy(function.body)
            for param, name in zip(call.args[0].args.args, (names["x"], names["y"])):
                function = self._rename_loads(function, param.arg, name)
        template = (self._REDUCE_FIRST if len(call.args) == 2 else self._REDUCE_INITIAL) + step
        holes = dict(zip(("__function", "__iterable", "__initial"), [function, *call.args[1:]]))

        class _Fill(ast.NodeTransformer):

            def visit_Name(self, node):
                """The argument a template placeholder stands for, else @p node."""
                hole = holes.get(node.id)
                return copy.deepcopy(hole) if hole is not None else node

        tree = ast.parse(template.format(**names))
        for node in ast.walk(tree):
            if isinstance(node, (ast.stmt, ast.expr)):
                ast.copy_location(node, call)
            if isinstance(node, ast.Subscript) and getattr(node.value, "id", "") == names["seq"]:
                node.esbmc_in_bounds = True  # seq is a private copy of fixed length (#10259)
        prefix = []
        for stmt in _Fill().visit(tree).body:
            visited = self.visit(stmt)
            prefix.extend(visited if isinstance(visited, list) else [visited])
        return prefix, self.create_name_node(names["acc"], ast.Load(), call)

    class _ListCompExpressionLowerer(ast.NodeTransformer):
        """Utility transformer that lowers list comprehensions, any(genexpr), and all(genexpr) inside an expression."""

        def __init__(self, preprocessor, root):
            super().__init__()
            self.preprocessor = preprocessor
            self.root = root
            self.statements = []
            # Prefix statements run unconditionally, so an expression that
            # might not be evaluated must not be lowered into them.
            self.conditional_depth = 0

        def _visit_conditionally(self, node):
            """Visit @p node, whose operands may go unevaluated."""
            self.conditional_depth += 1
            try:
                return self.generic_visit(node)
            finally:
                self.conditional_depth -= 1

        visit_Lambda = _visit_conditionally  # noqa: N815

        def _visit_operand(self, holder, key):
            """Visit the operand @p key of @p holder, which may go unevaluated,
            and return the statements it is lowered into."""
            start = len(self.statements)
            self.conditional_depth += 1
            try:
                holder[key] = self.visit(holder[key])
            finally:
                self.conditional_depth -= 1
            lowered = self.statements[start:]
            del self.statements[start:]
            return lowered

        def _run_when(self, holder, key, body, orelse):
            """Run @p body if the condition @p key of @p holder is true, else
            @p orelse. A condition they may change, or that has an effect, is
            bound to a temporary first."""
            if self._effects(holder[key]) or self._may_change(holder[key], body + orelse):
                self.statements.extend(self._bind_operand(holder, key))
            guard = ast.If(test=copy.deepcopy(holder[key]),
                           body=body or [ast.Pass()],
                           orelse=orelse)
            self.statements.append(ast.fix_missing_locations(ast.copy_location(guard, holder[key])))

        def visit_IfExp(self, node):
            """Visit @p node. The statements an arm is lowered into run only when
            the arm is chosen (#13410)."""
            slots = vars(node)
            self.statements.extend(self._visit_operand(slots, "test"))
            body, orelse = (self._visit_operand(slots, arm) for arm in ("body", "orelse"))
            if body or orelse:
                self._run_when(slots, "test", body, orelse)
            return node

        def visit_BoolOp(self, node):
            """Visit @p node. The statements an operand is lowered into run only
            when the operands before it do not decide the result (#13410)."""
            earlier = []
            for value in node.values:
                operand = [value]
                lowered = self._visit_operand(operand, 0)
                if lowered and earlier:
                    decided = {"by": earlier[0]}
                    if len(earlier) > 1:
                        decided["by"] = ast.copy_location(ast.BoolOp(node.op, earlier), node)
                    arms = (lowered, []) if isinstance(node.op, ast.And) else ([], lowered)
                    self._run_when(decided, "by", *arms)
                    earlier = [decided["by"]]
                else:
                    self.statements.extend(lowered)
                earlier.append(operand[0])
            node.values = earlier
            return node

        @staticmethod
        def _operand_slots(node):
            """Where @p node holds its operands, in the order they run, each as
            a container and the key of the operand in it."""
            slots = []
            for name, value in ast.iter_fields(node):
                if isinstance(value, list):
                    slots.extend((value, i) for i in range(len(value)))
                elif isinstance(value, ast.AST):
                    slots.append((vars(node), name))
            if isinstance(node, ast.Dict):
                values = len(node.keys)
                slots = [slot for i in range(values) for slot in (slots[i], slots[values + i])]
            slots = [(holder, key) for holder, key in slots if holder[key] is not None]
            if hasattr(node, "esbmc_keyword_order"):  # keywords moved into parameter order
                slots.sort(key=lambda slot: (getattr(slot[0][slot[1]], "lineno", 0),
                                             getattr(slot[0][slot[1]], "col_offset", 0)))
            return slots

        @staticmethod
        def _effects(tree):
            """The walruses and the program's calls under @p tree."""
            return [
                n for n in ast.walk(tree) if isinstance(n, ast.NamedExpr)
                or isinstance(n, ast.Call) and not _is_lowering_call(n)
            ]

        def _may_change(self, operand, statements):
            """Whether @p operand may evaluate differently, or change what @p
            statements do, when they run first."""
            effects = [n for stmt in statements for n in self._effects(stmt)]
            if not effects or _loses_meaning_in_a_name(operand):
                return False
            rebound = self.preprocessor.rebindable_names
            if rebound is None:
                rebound = self.preprocessor.variable_names
            rebound = rebound | {n.target.id for n in effects if isinstance(n, ast.NamedExpr)}
            attributes = self.preprocessor.rebindable_attributes
            modules = self.preprocessor.imported_module_names
            return bool(self._effects(operand)) or any(
                isinstance(n, ast.Subscript) or isinstance(n, ast.Name) and n.id in rebound
                or self._rebindable_attribute(n, attributes, modules) for n in ast.walk(operand))

        @staticmethod
        def _rebindable_attribute(node, attributes, modules):
            """Whether @p node is an attribute a call may rebind: one named in
            @p attributes, or a global of a module in @p modules (#13418)."""
            return isinstance(node, ast.Attribute) and (node.attr in attributes or isinstance(
                node.value, ast.Name) and node.value.id in modules)

        @staticmethod
        def _runs_first(node, operand):
            """Whether @p operand is an expression that @p node always evaluates,
            other than the function of a call. A chained comparison may stop
            before its third operand."""
            if isinstance(node, ast.Compare):
                return operand is node.left or operand is node.comparators[0]
            return (isinstance(operand, ast.expr)
                    and not isinstance(getattr(operand, "ctx", None), ast.Store)
                    and operand is not getattr(node, "func", None))

        def generic_visit(self, node):
            """Visit the operands of @p node. The statements one is lowered into
            run ahead of the whole expression, so an earlier operand they may
            change is bound to a temporary ahead of them (#13025)."""
            if self.conditional_depth or isinstance(node, ast.DictComp):
                return super().generic_visit(node)
            earlier = []
            for holder, key in self._operand_slots(node):
                start = len(self.statements)
                operand = holder[key] = self.visit(holder[key])
                bindings = [
                    stmt for slot in earlier
                    if self._may_change(slot[0][slot[1]], self.statements[start:])
                    for stmt in self._bind_operand(*slot)
                ]
                self.statements[start:start] = bindings
                if isinstance(operand, (ast.keyword, ast.Starred, ast.FormattedValue)):
                    earlier.append((vars(operand), "value"))
                elif self._runs_first(node, operand):
                    earlier.append((holder, key))
            return node

        def _bind_operand(self, holder, key):
            """Replace the operand @p key of @p holder by a temporary, and
            return the statements that assign it."""
            operand = holder[key]
            name = f"ESBMC_operand_{self.preprocessor.listcomp_counter}"
            self.preprocessor.listcomp_counter += 1
            self.preprocessor.known_variable_types[name] = self.preprocessor._infer_type_from_value(
                operand)
            holder[key] = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), operand)
            inits, value = self.preprocessor._lower_defaultdict_reads_in_expr(operand, operand)
            assign = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)
            ast.copy_location(assign, operand)
            return inits + [ast.fix_missing_locations(assign)]

        def _lower_functools_reduce_call(self, node):
            """The lowered fold for a functools.reduce call, else None."""
            if self.conditional_depth or not self.preprocessor._is_functools_reduce_call(node):
                return None
            return self.preprocessor._lower_functools_reduce(self.generic_visit(node))

        def visit_ListComp(self, node):
            # pylint: disable=protected-access
            prefix, result_expr = self.preprocessor._lower_listcomp(node)
            self.statements.extend(prefix)
            return result_expr

        def _lower_as_listcomp(self, node):
            """Build a ListComp over node's elt/generators and lower it,
            extending self.statements. Shared by SetComp and GeneratorExp,
            which differ only in what they do with the resulting list."""
            # pylint: disable=protected-access
            listcomp = ast.ListComp(elt=node.elt, generators=node.generators)
            ast.copy_location(listcomp, node)
            ast.fix_missing_locations(listcomp)
            prefix, result_expr = self.preprocessor._lower_listcomp(listcomp)
            self.statements.extend(prefix)
            return result_expr

        def visit_SetComp(self, node):
            list_name = self._lower_as_listcomp(node)
            set_call = ast.Call(
                func=ast.Name(id="set", ctx=ast.Load()),
                args=[list_name],
                keywords=[],
            )
            ast.copy_location(set_call, node)
            ast.fix_missing_locations(set_call)
            return set_call

        def visit_GeneratorExp(self, node):
            """Lower a genexp not already handled above (any/all/join/...)."""
            return self._lower_as_listcomp(node)

        def _other_code_may_run(self, comp):
            """True when the expression may run code outside @p comp other than
            the calls enclosing it, which hoisting @p comp would reorder."""
            parents = parent_map(self.root)
            exempt = {id(n) for n in ast.walk(comp)}
            node = comp
            while id(node) in parents:
                node = parents[id(node)]
                exempt.add(id(node))
            return any(
                isinstance(n, (ast.Call, ast.NamedExpr, ast.Await, ast.Yield,
                               ast.YieldFrom)) and id(n) not in exempt for n in ast.walk(self.root))

        def visit_DictComp(self, node):
            """Hoist a dict comprehension over a dict into a temp, so it takes
            the for-loop lowering an assigned one gets (#5444)."""
            if self.conditional_depth or self._other_code_may_run(node):
                return self.generic_visit(node)
            # pylint: disable=protected-access
            tmp_id = f"ESBMC_dictcomp_{self.preprocessor.listcomp_counter}"
            assign = ast.Assign(targets=[ast.Name(id=tmp_id, ctx=ast.Store())], value=node)
            ast.copy_location(assign, node)
            lowered = self.preprocessor._maybe_lower_dictcomp_over_items(assign)
            if lowered is None:
                return self.generic_visit(node)
            self.preprocessor.listcomp_counter += 1
            self.statements.extend(lowered)
            result = ast.Name(id=tmp_id, ctx=ast.Load())
            ast.copy_location(result, node)
            return result

        def visit_Call(self, node):  # pylint: disable=protected-access,too-many-locals,too-many-boolean-expressions,too-many-statements
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "join"
                    and len(node.args) == 1 and not node.keywords
                    and isinstance(node.args[0], ast.GeneratorExp)):
                gen = node.args[0]
                elt_expr = copy.deepcopy(gen.elt)

                if (isinstance(elt_expr, ast.Call) and isinstance(elt_expr.func, ast.Name)
                        and elt_expr.func.id == "str" and len(elt_expr.args) == 1
                        and not elt_expr.keywords):
                    obj_expr = copy.deepcopy(elt_expr.args[0])
                    dunder_attr = ast.Attribute(
                        value=obj_expr,
                        attr="__str__",
                        ctx=ast.Load(),
                    )
                    elt_expr = ast.Call(func=dunder_attr, args=[], keywords=[])
                    ast.copy_location(elt_expr, gen.elt)
                    ast.fix_missing_locations(elt_expr)

                listcomp = ast.ListComp(
                    elt=elt_expr,
                    generators=copy.deepcopy(gen.generators),
                )
                ast.copy_location(listcomp, gen)
                ast.fix_missing_locations(listcomp)

                new_call = copy.deepcopy(node)
                new_call.args = [listcomp]
                ast.copy_location(new_call, node)
                ast.fix_missing_locations(new_call)

                return self.visit(new_call)

            self.preprocessor.replace_filtered_genexp_arg(node)

            if (isinstance(node.func, ast.Name) and node.func.id == "any" and len(node.args) == 1
                    and not node.keywords and isinstance(node.args[0], ast.GeneratorExp)):
                prefix, result = self.preprocessor._lower_any_genexp(node.args[0])
                self.statements.extend(prefix)
                return result

            if (isinstance(node.func, ast.Name) and node.func.id == "all" and len(node.args) == 1
                    and not node.keywords and isinstance(node.args[0], ast.GeneratorExp)):
                prefix, result = self.preprocessor._lower_all_genexp(node.args[0])
                self.statements.extend(prefix)
                return result

            is_list_map_call = (isinstance(node.func, ast.Name) and node.func.id == "list"
                                and len(node.args) == 1 and not node.keywords
                                and isinstance(node.args[0], ast.Call)
                                and isinstance(node.args[0].func, ast.Name)
                                and node.args[0].func.id == "map" and len(node.args[0].args) == 2)
            if is_list_map_call:
                map_call = node.args[0]
                func_expr = map_call.args[0]
                iterable_expr = map_call.args[1]
                if isinstance(func_expr, ast.Lambda) and len(func_expr.args.args) == 1:
                    param = func_expr.args.args[0]
                    target = ast.Name(id=param.arg, ctx=ast.Store())
                    elt = func_expr.body
                else:
                    tmp_id = f"ESBMC_map_elt_{self.preprocessor.listcomp_counter}"
                    target = ast.Name(id=tmp_id, ctx=ast.Store())
                    elt = ast.Call(
                        func=func_expr,
                        args=[ast.Name(id=tmp_id, ctx=ast.Load())],
                        keywords=[],
                    )
                listcomp = ast.ListComp(
                    elt=elt,
                    generators=[
                        ast.comprehension(target=target, iter=iterable_expr, ifs=[], is_async=0)
                    ],
                )
                ast.copy_location(listcomp, node)
                ast.fix_missing_locations(listcomp)
                return self.visit(listcomp)

            # list(filter(pred, seq)) -> [x for x in seq if pred(x)], the exact
            # CPython desugaring (filter keeps the elements for which pred is
            # truthy, in order). filter(None, seq) keeps the truthy elements,
            # so the guard is the element itself. The for-loop form is handled
            # separately by loop_mixin._transform_filter_for.
            is_list_filter_call = (isinstance(node.func, ast.Name) and node.func.id == "list"
                                   and len(node.args) == 1 and not node.keywords
                                   and isinstance(node.args[0], ast.Call)
                                   and isinstance(node.args[0].func, ast.Name)
                                   and node.args[0].func.id == "filter"
                                   and len(node.args[0].args) == 2)
            if is_list_filter_call:
                filter_call = node.args[0]
                func_expr = filter_call.args[0]
                iterable_expr = filter_call.args[1]
                if isinstance(func_expr, ast.Lambda) and len(func_expr.args.args) == 1:
                    param = func_expr.args.args[0]
                    target = ast.Name(id=param.arg, ctx=ast.Store())
                    elt = ast.Name(id=param.arg, ctx=ast.Load())
                    test = func_expr.body
                else:
                    tmp_id = f"ESBMC_filter_elt_{self.preprocessor.listcomp_counter}"
                    target = ast.Name(id=tmp_id, ctx=ast.Store())
                    elt = ast.Name(id=tmp_id, ctx=ast.Load())
                    if isinstance(func_expr, ast.Constant) and func_expr.value is None:
                        test = ast.Name(id=tmp_id, ctx=ast.Load())
                    else:
                        test = ast.Call(
                            func=func_expr,
                            args=[ast.Name(id=tmp_id, ctx=ast.Load())],
                            keywords=[],
                        )
                listcomp = ast.ListComp(
                    elt=elt,
                    generators=[
                        ast.comprehension(target=target, iter=iterable_expr, ifs=[test], is_async=0)
                    ],
                )
                ast.copy_location(listcomp, node)
                ast.fix_missing_locations(listcomp)
                return self.visit(listcomp)

            gen_call, arity_check = self.preprocessor._unguard_starred_call(node)
            if (isinstance(node.func, ast.Name) and node.func.id == "list" and len(node.args) == 1
                    and not node.keywords and isinstance(gen_call, ast.Call)
                    and isinstance(gen_call.func, ast.Name)
                    and gen_call.func.id in self.preprocessor.generator_funcs):
                prefix, result = self.preprocessor._lower_list_gen_call(gen_call, node)
                if prefix is not None:
                    self.statements.extend(arity_check + prefix)
                    return result

            # sum(range(EXPR)) -> (EXPR * (EXPR - 1) // 2 if EXPR > 0 else 0).
            # Without this, range(EXPR) creates a PyListObj with size=EXPR but
            # unpopulated items; sum() then reads nondet via list[i], so
            # `sum_to_n(1) = sum(range(2))` returns nondet instead of 1.
            # Limited to single-argument range and single-argument sum.
            # EXPR is evaluated multiple times in the rewritten tree; this
            # matches the convention of the surrounding ListComp / genexpr
            # rewrites and is safe for the side-effect-free expressions seen
            # in practice (variables, integer arithmetic).
            if (isinstance(node.func, ast.Name) and node.func.id == "sum" and len(node.args) == 1
                    and not node.keywords and isinstance(node.args[0], ast.Call)
                    and isinstance(node.args[0].func, ast.Name) and node.args[0].func.id == "range"
                    and len(node.args[0].args) == 1):
                stop = node.args[0].args[0]
                # Build: stop * (stop - 1) // 2
                product = ast.BinOp(
                    left=copy.deepcopy(stop),
                    op=ast.Mult(),
                    right=ast.BinOp(
                        left=copy.deepcopy(stop),
                        op=ast.Sub(),
                        right=ast.Constant(value=1),
                    ),
                )
                gauss = ast.BinOp(left=product, op=ast.FloorDiv(), right=ast.Constant(value=2))
                # Python: sum(range(n)) == 0 for n <= 0. Guard the formula so
                # the rewrite is exact for the full integer domain, not just
                # the positive case.
                formula = ast.IfExp(
                    test=ast.Compare(
                        left=copy.deepcopy(stop),
                        ops=[ast.Gt()],
                        comparators=[ast.Constant(value=0)],
                    ),
                    body=gauss,
                    orelse=ast.Constant(value=0),
                )
                ast.copy_location(formula, node)
                ast.fix_missing_locations(formula)
                return self.visit(formula)

            self.preprocessor.wrap_range_arg_in_list(node)
            node = self.preprocessor._pack_min_max_key_args(node)
            node = self.preprocessor._spread_min_max_tuples(node)
            # Ordered: each constant fold gets first refusal, then the scan
            # that handles what it could not fold.
            for lower in (
                    self.preprocessor._lower_sorted_with_key_call,
                    self.preprocessor._lower_min_max_with_key_call,
                    self.preprocessor._lower_min_max_key_scan,
                    self.preprocessor._lower_sorted_key_scan,
                    self.preprocessor._lower_tuple_sorted_pair_call,
                    self._lower_functools_reduce_call,
            ):
                lowered = lower(node)
                if lowered is not None:
                    prefix, result = lowered
                    self.statements.extend(prefix)
                    return result

            return self.generic_visit(node)

    def visit_Return(self, node):
        node = self.generic_visit(node)
        prefix, new_value, _ = self._lower_listcomp_in_expr(node.value)
        node.value = new_value
        if node.value is not None:
            dd_inits, node.value = self._lower_defaultdict_reads_in_expr(node.value, node)
            prefix = dd_inits + prefix
        prefix = prefix + self._name_returned_sorted(node)
        if prefix:
            return prefix + [node]
        return node

    def _name_returned_sorted(self, node):
        """Bind `return sorted(x)` to a name first: the elements of a returned name's
        value keep their types where those of a returned call do not (#9736)."""
        value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == "sorted"):
            return []
        name = f"ESBMC_sorted_ret_{self._next_unpack_tmp_id()}"
        assign = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)
        ast.copy_location(assign, node)
        ast.copy_location(assign.targets[0], node)
        node.value = ast.Name(id=name, ctx=ast.Load())
        ast.copy_location(node.value, node)
        ast.fix_missing_locations(assign)
        return [assign]

    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        if node.attr == "flat" and isinstance(node.ctx, ast.Load):
            ravel_call = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="np", ctx=ast.Load()),
                    attr="ravel",
                    ctx=ast.Load(),
                ),
                args=[node.value],
                keywords=[],
            )
            ast.copy_location(ravel_call, node)
            ast.fix_missing_locations(ravel_call)
            return ravel_call
        return node

    def visit_Subscript(self, node):
        node = self.generic_visit(node)

        # Only constant-fold subscript *reads* (Load context). A subscript in a
        # Store/Del context (e.g. `del a[1]`, `a[1] = x`) is an lvalue target;
        # replacing it with the element's literal value corrupts the statement
        # (a `del a[1]` would become `del 2`).
        if not isinstance(getattr(node, "ctx", None), ast.Load):
            return node

        if (isinstance(node.value, ast.Name) and node.value.id in self.list_literal_values):
            list_node = self.list_literal_values[node.value.id]

            idx_node = node.slice
            if isinstance(idx_node, ast.Index):
                idx_node = idx_node.value

            idx = None
            if isinstance(idx_node, ast.Constant) and isinstance(idx_node.value, int):
                idx = idx_node.value
            elif (isinstance(idx_node, ast.UnaryOp) and isinstance(idx_node.op,
                                                                   (ast.UAdd, ast.USub))
                  and isinstance(idx_node.operand, ast.Constant)
                  and isinstance(idx_node.operand.value, int)):
                sign = -1 if isinstance(idx_node.op, ast.USub) else 1
                idx = sign * idx_node.operand.value

            if idx is not None:
                elts = list_node.elts
                if idx < 0:
                    idx = len(elts) + idx
                if 0 <= idx < len(elts):
                    elt = elts[idx]
                    is_pure_literal = isinstance(
                        elt, ast.Constant) or (isinstance(elt, ast.UnaryOp) and isinstance(
                            elt.op, (ast.UAdd, ast.USub)) and isinstance(elt.operand, ast.Constant))
                    if is_pure_literal:
                        folded = copy.deepcopy(elt)
                        # Each fold is a fresh copy, so record which element it
                        # reads for `is` to compare by identity (#8412).
                        folded.esbmc_list_element = f"{node.value.id}[{idx}]"
                        self.ensure_all_locations(folded, node)
                        ast.fix_missing_locations(folded)
                        return folded

        return self._range_getitem(node)

    def _range_getitem(self, node):
        """`r[i]` of a range `r`, or of a name bound once to one, as a call that
        computes the element."""
        rng = self._inline_stored_range(node.value)
        if (isinstance(node.slice, ast.Slice) or not isinstance(rng, ast.Call)
                or not isinstance(rng.func, ast.Name) or rng.func.id != "range" or rng.keywords
                or not 1 <= len(rng.args) <= 3):
            return node
        args = rng.args if rng is node.value else copy.deepcopy(rng.args)
        if len(args) == 1:
            args = [ast.Constant(value=0), args[0]]
        if len(args) == 2:
            args = args + [ast.Constant(value=1)]
        self.range_getitem_helper_added = True
        call = ast.Call(func=ast.Name(id="ESBMC_range_getitem_", ctx=ast.Load()),
                        args=args + [node.slice],
                        keywords=[])
        self.ensure_all_locations(call, node)
        ast.fix_missing_locations(call)
        return call

    def visit_Expr(self, node):
        rewritten = self._maybe_rewrite_list_sort_with_key(node)
        if rewritten is not None:
            return rewritten

        node = self.generic_visit(node)

        next_gen_info = self._find_generator_next_call(node.value)
        if next_gen_info is not None:
            gen_var, func_name = next_gen_info
            if func_name in self.early_return_generator_funcs:
                return self._build_stop_iteration_raise(node)
            stmts = self._inline_next_call(None, func_name, gen_var, node)
            if stmts is not None:
                return stmts

        rewritten_seq_next = self._maybe_rewrite_seq_next_expr(node)
        if rewritten_seq_next is not None:
            return rewritten_seq_next

        prefix, new_value, _ = self._lower_listcomp_in_expr(node.value)
        node.value = new_value
        dd_inits, node.value = self._lower_defaultdict_reads_in_expr(node.value, node)
        prefix = dd_inits + prefix
        if prefix:
            return prefix + [node]
        return node

    def visit_If(self, node):
        # A literal one arm binds is not what the other arm, or the code after
        # the join, reads: visit the else arm from the literals known before
        # the if, then forget every name either arm changes (#8617).
        before = (dict(self.list_literal_values), dict(self.dict_literal_values))
        orelse, node.orelse = node.orelse, []
        node = self.generic_visit(node)
        self.list_literal_values, self.dict_literal_values = (dict(before[0]), dict(before[1]))
        else_arm = ast.Module(body=orelse, type_ignores=[])
        node.orelse = self.generic_visit(else_arm).body
        self._forget_literals_changed_in(node)
        prefix, new_test, _ = self._lower_listcomp_in_expr(node.test)
        node.test = new_test
        node.test = self._transform_list_truthiness(node.test, node)
        if prefix:
            return prefix + [node]
        return node

    def _transform_list_truthiness(self, test_expr, source_node):
        if not isinstance(test_expr, ast.Name):
            return test_expr

        var_name = test_expr.id
        var_type = self.known_variable_types.get(var_name)
        if var_type != "list":
            return test_expr

        len_call = ast.Call(
            func=self.create_name_node("len", ast.Load(), source_node),
            args=[self.create_name_node(var_name, ast.Load(), source_node)],
            keywords=[],
        )
        self.ensure_all_locations(len_call, source_node)

        comparison = ast.Compare(
            left=len_call,
            ops=[ast.Gt()],
            comparators=[self.create_constant_node(0, source_node)],
        )
        self.ensure_all_locations(comparison, source_node)
        return comparison

    def visit_Try(self, node):
        # A handler runs after any prefix of the body, and the code after the
        # statement follows either, so no literal the statement changes is
        # known inside it or after it (#8617).
        self._forget_literals_changed_in(node)
        node = self.generic_visit(node)
        self._forget_literals_changed_in(node)
        return node

    def visit_While(self, node):
        # Hoist generator initialisation (e.g. `j = 0`) for `var = next(gen)`
        # loop bodies out of the loop *before* visiting it, so the init runs
        # once and the generator's state persists across iterations. Without
        # this the init is inlined inside the loop body and resets every pass,
        # so `next(gen)` always yields the first value and the loop never makes
        # progress (wedges into an unbounded loop). Mirrors the range-for path
        # in _visit_for_inner.
        gen_pre_stmts = self._hoist_generator_inits(node.body, node)
        self._forget_literals_changed_in(node)
        node = self.generic_visit(node)
        # A break skips the else arm, so neither the body's literals nor the
        # else arm's are known after the loop (#8617).
        self._forget_literals_changed_in(node)
        # Lower `while ... else: <orelse>` (the else runs when the loop ends
        # without break) into a did-not-break flag, the same desugaring used for
        # for-else. Without this the while node keeps its orelse, which the
        # converter emits as an invalid third operand of the GOTO `while`
        # ("while takes two operands"). _lower_for_else is a no-op when there is
        # no orelse and clears node.orelse otherwise.
        while_else_pre, while_else_post = self._lower_for_else(node)
        prefix, new_test, _ = self._lower_listcomp_in_expr(node.test)
        node.test = self._transform_list_truthiness(new_test, node)
        if prefix:
            self._move_test_prefix_into_body(node, prefix)
        result = [node]
        if while_else_pre or while_else_post:
            result = while_else_pre + result + while_else_post
        result = gen_pre_stmts + result
        return result if len(result) > 1 else node

    def _move_test_prefix_into_body(self, node, prefix):
        """Rewrite `while <test>` as `while True` whose body starts with
        `<prefix>; if not <test>: break`, so the statements a comprehension in
        the test lowers to run before every evaluation of the test, not once
        before the loop. Breaks were already rewritten for while-else, so this
        one still lets the else clause run."""
        exit_test = ast.If(test=ast.UnaryOp(op=ast.Not(), operand=node.test),
                           body=[ast.Break()],
                           orelse=[])
        self.ensure_all_locations(exit_test, node)
        node.body = prefix + [exit_test] + node.body
        node.test = self.create_constant_node(True, node)

    def _simplify_isinstance(self, node):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "isinstance" and len(node.args) == 2):
            return node
        obj_node, type_node = node.args[0], node.args[1]
        if not (isinstance(obj_node, ast.Name) and isinstance(type_node, ast.Name)):
            return node
        ann = self.variable_annotations.get(obj_node.id)
        if not isinstance(ann, ast.Name) or ann.id == "Any":
            return node
        if ann.id == type_node.id:
            if obj_node.id in self._subscript_inferred_vars:
                return node
            return ast.Constant(value=True)
        # Annotations are not enforced: `a: A` may hold a subclass instance.
        if self._is_subclass_of(type_node.id, ann.id):
            return node
        return ast.Constant(value=False)

    def _is_subclass_of(self, name, base, seen=None):
        """Whether user class `name` derives from `base`, at any depth."""
        seen = seen if seen is not None else set()
        if name in seen:
            return False
        seen.add(name)
        parents = getattr(self, "class_bases", {}).get(name, [])
        return base in parents or any(self._is_subclass_of(p, base, seen) for p in parents)

    # Symmetric equality-shape rewrites attempted on `assert L == R`. Each
    # returns the rewritten test or None; the cascade stops at the first hit.
    _SYMMETRIC_EQ_TRANSFORMS = (
        "_try_transform_items_set_eq",
        "_try_transform_items_list_eq",
        "_try_transform_keys_view_eq",
        "_try_transform_values_view_eq",
        "_try_transform_list_tuple_eq",
    )

    def _resolve_call_origin(self, node):
        """Return a deepcopy of ``x``'s tracked Call origin when ``node`` is
        the Name ``x``, else return ``node`` unchanged. Refuse the inline
        for items-view origins on non-dict receivers — the downstream
        cascade only rejects receivers explicitly recorded as non-dict, so
        an unannotated user class with .items() would otherwise be rewritten
        into a dict-membership check.
        """
        if isinstance(node, ast.Name):
            origin = self._assignment_call_origins.get(node.id)
            if origin is None:
                return node
            if self._is_items_view_call(origin):
                recv = self._items_view_receiver_name(origin)
                if recv is None or not self._is_known_dict_name(recv):
                    return node
            return copy.deepcopy(origin)
        return node

    def _apply_assert_eq_rewrites(self, node):
        if not (isinstance(node.test, ast.Compare) and len(node.test.ops) == 1
                and isinstance(node.test.ops[0], ast.Eq) and len(node.test.comparators) == 1):
            return [], None
        left, right = node.test.left, node.test.comparators[0]
        left_inlined = self._resolve_call_origin(left)
        right_inlined = self._resolve_call_origin(right)
        # Cross-product of raw and origin-substituted sides so transforms
        # that match Name on one side and Call on the other still fire.
        candidate_pairs = [(left, right)]
        if left_inlined is not left:
            candidate_pairs.append((left_inlined, right))
        if right_inlined is not right:
            candidate_pairs.append((left, right_inlined))
        if left_inlined is not left and right_inlined is not right:
            candidate_pairs.append((left_inlined, right_inlined))
        for name in self._SYMMETRIC_EQ_TRANSFORMS:
            fn = getattr(self, name)
            for pair_left, pair_right in candidate_pairs:
                for lhs, rhs in ((pair_left, pair_right), (pair_right, pair_left)):
                    rewritten = fn(lhs, rhs, node)
                    if rewritten is not None:
                        return [], rewritten
        for lhs, rhs in ((left, right), (right, left)):
            prefix, rewritten = self._try_lower_expr_tuple_literal_eq(lhs, rhs, node)
            if rewritten is not None:
                return prefix or [], rewritten
        return [], None

    def visit_Assert(self, node):
        node = self.generic_visit(node)
        tuple_eq_prefix, rewritten = self._apply_assert_eq_rewrites(node)
        if rewritten is not None:
            node.test = rewritten
            # The rewrite deep-copies part of the test into its prefix, and only
            # node.test is lowered below, so a comprehension carried into the
            # prefix would reach the converter raw (#7692).
            hoisted = []
            for stmt in tuple_eq_prefix:
                comp_prefix, stmt.value, _ = self._lower_listcomp_in_expr(stmt.value)
                hoisted.extend(comp_prefix)
                hoisted.append(stmt)
            tuple_eq_prefix = hoisted
        eq_prefix, maybe_eq_test = self._lower_assert_eq_literal(node.test, node)
        node.test = maybe_eq_test
        node.test = self._simplify_isinstance(node.test)
        prefix, new_test, _ = self._lower_listcomp_in_expr(node.test)
        node.test = new_test
        dd_inits, node.test = self._lower_defaultdict_reads_in_expr(node.test, node)
        prefix = tuple_eq_prefix + eq_prefix + dd_inits + prefix
        if node.msg:
            msg_prefix, new_msg, _ = self._lower_listcomp_in_expr(node.msg)
            node.msg = new_msg
            prefix.extend(msg_prefix)
        if prefix:
            return prefix + [node]
        return node

    def visit_Compare(self, node):
        for i, (op, right) in enumerate(zip(node.ops, node.comparators)):
            if isinstance(op, (ast.In, ast.NotIn)) and self._is_dict_items_call(right):
                node.comparators[i] = self._dict_item_pairs(right)
        node = self.generic_visit(node)
        return self._distribute_over_conditional(node)

    @staticmethod
    def _distribute_over_conditional(node):
        """`x == (a if c else b)` as `(x == a) if c else (x == b)`, and likewise for `!=` and a
        conditional on the left, when one of the constants `a` and `b` is a str and the other a
        number. A conditional takes one type, so the other arm would be compared as that type.
        `x` and `c` are names or constants, so evaluating `c` before `x` changes nothing."""
        if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            return node
        sides = (node.left, node.comparators[0])
        for i, cond in enumerate(sides):
            other = sides[1 - i]
            if ExpressionRewriteMixin._mixes_str_and_number(cond) and isinstance(
                    other, (ast.Name, ast.Constant)):
                arms = [[arm, other] if i == 0 else [other, arm]
                        for arm in (cond.body, cond.orelse)]
                compares = [
                    ast.Compare(copy.deepcopy(a), node.ops, [copy.deepcopy(b)]) for a, b in arms
                ]
                return ast.fix_missing_locations(
                    ast.copy_location(ast.IfExp(cond.test, *compares), node))
        return node

    @staticmethod
    def _mixes_str_and_number(node):
        """`a if c else b` with a name or constant `c`, and constants `a` and `b` of which one is
        a str and the other an int, a float or a bool."""
        if not (isinstance(node, ast.IfExp) and isinstance(node.test, (ast.Name, ast.Constant))):
            return False
        arms = (node.body, node.orelse)
        if not all(
                isinstance(a, ast.Constant) and type(a.value) in (str, int, float, bool)
                for a in arms):
            return False
        return isinstance(arms[0].value, str) != isinstance(arms[1].value, str)

    @staticmethod
    def _literal_list_truth(node):
        """Whether a list literal of constants is truthy, or None for any other operand."""
        if isinstance(node, ast.List) and all(isinstance(e, ast.Constant) for e in node.elts):
            return bool(node.elts)
        return None

    def visit_BoolOp(self, node):
        """Fold the operands decided by a list literal on the left: `[1] and x` is `x`,
        `[] and x` is `[]`, `[1] or x` is `[1]` and `[] or x` is `x`, so the result has the
        type of the operand that is kept. `(a and b) and c` has the value of `a and b and c`,
        so a nested operand with the same operator is spliced in."""
        node = self.generic_visit(node)
        is_and = isinstance(node.op, ast.And)
        values = []
        for value in node.values:
            if isinstance(value, ast.BoolOp) and type(value.op) is type(node.op):
                values.extend(value.values)
            else:
                values.append(value)
        node.values = list(values)
        while len(values) > 1:
            truth = self._literal_list_truth(values[0])
            if truth is None:
                break
            if truth == is_and:
                values = values[1:]
            else:
                values = values[:1]
        if len(values) == len(node.values):
            return node
        if len(values) == 1:
            return values[0]
        node.values = values
        return node
