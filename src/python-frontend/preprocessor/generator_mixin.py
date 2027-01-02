"""GeneratorMixin — extracted from preprocessor.

Holds the lowering of comprehensions / generator expressions and the
inlining of generator function calls. All shared state lives on
Preprocessor (set in Preprocessor.__init__); this mixin only adds
methods.
"""
import ast
import copy
from collections import Counter
# pylint: disable=too-many-locals,too-many-branches,too-many-statements
import sys

from preprocessor.binding_sites import has_yield, names_in
from preprocessor.receiver_classes import _assign as store
from preprocessor.rejection import attach_location
from preprocessor.unread_loop_targets import keeps_target

CONTRACT_CLAUSES = ("__ESBMC_requires", "__ESBMC_ensures")


def load(name):
    """A read of the variable `name`."""
    return ast.Name(id=name, ctx=ast.Load())


def _is_contract_clause_call(expr):
    """True for a call to a contract clause intrinsic."""
    return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id in CONTRACT_CLAUSES)


def _is_next_of_name(expr):
    """True for `next(g)` on a bare name g."""
    return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id == "next" and len(expr.args) == 1
            and isinstance(expr.args[0], ast.Name))


def _is_generator_binding(n, gen_defs):
    """True for `g = genfunc(...)` with genfunc in gen_defs."""
    return (isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id in gen_defs)


def _param_bindings(params, call, stores):
    """`p = arg` for each parameter of a generator bound by `call`, or None when
    an argument is not a constant or a name bound at most once, so its value at
    the first next() could differ from its value at the call."""
    positional = params.posonlyargs + params.args
    if params.vararg or params.kwarg or params.kwonlyargs or call.keywords:
        return None
    missing = len(positional) - len(call.args)
    if missing < 0 or missing > len(params.defaults):
        return None
    args = call.args + params.defaults[len(params.defaults) - missing:]
    if not all(
            isinstance(a, ast.Constant) or (isinstance(a, ast.Name) and stores.get(a.id, 0) <= 1)
            for a in args):
        return None
    bindings = []
    for param, arg in zip(positional, args):
        target = ast.Name(id=param.arg, ctx=ast.Store())
        if param.annotation is None:
            stmt = ast.Assign(targets=[target], value=copy.deepcopy(arg))
        else:
            stmt = ast.AnnAssign(target=target,
                                 annotation=copy.deepcopy(param.annotation),
                                 value=copy.deepcopy(arg),
                                 simple=1)
        bindings.append(ast.fix_missing_locations(ast.copy_location(stmt, call)))
    return bindings


_LOOPS = (ast.For, ast.AsyncFor, ast.While)


class _GeneratorConsumerScan:
    """Per scope, the names used and stored, each `g = genfunc(...)` binding
    and each `next(g)` call, with the context it runs in: "linear", "loop",
    "try", "loop-try" (a try body in a loop) or "branch"."""

    def __init__(self, gen_defs, whole_value, new_scope, branching):
        self.gen_defs = gen_defs
        self.whole_value = whole_value
        self.new_scope = new_scope
        self.branching = branching
        self.scopes = [{"all": set(), "stored": set(), "function": False}]
        self.func_scope, self.bindings, self.calls, self.stores = {}, {}, {}, {}

    def visit(self, n, scope, ctx):
        self._record(n, scope, ctx)
        if isinstance(n, self.new_scope):
            self._visit_scope(n)
            return
        for field, value in ast.iter_fields(n):
            child_ctx = self._child_ctx(n, field, ctx)
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    self.visit(child, scope, child_ctx)

    def _record(self, n, scope, ctx):
        if isinstance(n, ast.Name):
            self.scopes[scope]["all"].add(n.id)
            if isinstance(n.ctx, ast.Store):
                self.scopes[scope]["stored"].add(n.id)
                self.stores[n.id] = self.stores.get(n.id, 0) + 1
        elif _is_generator_binding(n, self.gen_defs):
            self.bindings.setdefault(n.targets[0].id, []).append((scope, ctx, n.value.func.id))
        elif _is_next_of_name(n):
            self.calls.setdefault(n.args[0].id, []).append(
                (scope, ctx, self.whole_value.get(id(n))))

    def _visit_scope(self, n):
        is_function = isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        params = {a.arg for a in self._params(n)} if is_function else set()
        self.scopes.append({"all": set(params), "stored": params, "function": is_function})
        child_scope = len(self.scopes) - 1
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.func_scope[n.name] = child_scope
        child_ctx = "linear" if is_function else "branch"
        for child in ast.iter_child_nodes(n):
            self.visit(child, child_scope, child_ctx)

    @staticmethod
    def _params(fn):
        args = fn.args
        return [
            a for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]
            if a is not None
        ]

    def _child_ctx(self, n, field, ctx):
        if field == "body" and isinstance(n, _LOOPS + (ast.Try, )):
            if isinstance(n, ast.Try) and ctx in ("loop", "loop-try"):
                return "loop-try"
            if ctx != "linear":
                return "branch"
            return "try" if isinstance(n, ast.Try) else "loop"
        if isinstance(n, _LOOPS + (ast.Try, ) + self.branching):
            return "branch"
        return ctx


class GeneratorMixin:

    class _YieldFromToFor(ast.NodeTransformer):
        """Rewrite a statement `yield from it` into `for v in it: yield v`.

        The two differ only in forwarding send()/throw() and in the value of
        the `yield from` expression; neither is modelled, and an expression
        `yield from` is left to the existing refusal.
        """

        def __init__(self, preprocessor):
            self.preprocessor = preprocessor
            self.depth = 0

        def _visit_scope(self, node):
            if self.depth > 0:
                return node
            self.depth += 1
            self.generic_visit(node)
            self.depth -= 1
            return node

        visit_FunctionDef = _visit_scope  # noqa: N815
        visit_AsyncFunctionDef = _visit_scope  # noqa: N815

        def visit_Lambda(self, node):
            return node

        def visit_ClassDef(self, node):
            return node

        def visit_Expr(self, node):
            if not isinstance(node.value, ast.YieldFrom):
                return node
            var = f"ESBMC_yieldfrom_{self.preprocessor.listcomp_counter}"
            self.preprocessor.listcomp_counter += 1
            loop = ast.For(
                target=ast.Name(id=var, ctx=ast.Store()),
                iter=node.value.value,
                body=[ast.Expr(value=ast.Yield(value=ast.Name(id=var, ctx=ast.Load())))],
                orelse=[],
            )
            ast.copy_location(loop, node)
            self.preprocessor.ensure_all_locations(loop, node)
            ast.fix_missing_locations(loop)
            return loop

    class _YieldToAppend(ast.NodeTransformer):

        def __init__(self, result_var, source_node):
            self.result_var = result_var
            self.source_node = source_node

        def visit_YieldFrom(self, node):
            raise NotImplementedError("yield from is not supported for generator inlining")

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Yield):
                append_expr = ast.Expr(value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id=self.result_var, ctx=ast.Load()),
                        attr="append",
                        ctx=ast.Load(),
                    ),
                    args=[
                        node.value.value if node.value.value is not None else ast.Constant(
                            value=None)
                    ],
                    keywords=[],
                ))
                ast.copy_location(append_expr, node)
                ast.fix_missing_locations(append_expr)
                return append_expr
            return self.generic_visit(node)

    class _YieldReplacer(ast.NodeTransformer):

        def __init__(self, target_name, body_dest, source_node):
            self.target_name = target_name
            self.body_dest = body_dest
            self.source_node = source_node

        def visit_YieldFrom(self, node):
            raise NotImplementedError("yield from is not supported for generator inlining")

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Yield):
                assign = ast.Assign(
                    targets=[ast.Name(id=self.target_name, ctx=ast.Store())],
                    value=node.value.value if node.value.value is not None else ast.Constant(
                        value=None),
                )
                ast.copy_location(assign, node)
                ast.fix_missing_locations(assign)
                body_copy = [copy.deepcopy(stmt) for stmt in self.body_dest]
                for stmt in body_copy:
                    ast.copy_location(stmt, self.source_node)
                    ast.fix_missing_locations(stmt)
                return [assign] + body_copy
            return self.generic_visit(node)

    def _resolve_list_literal_iterable(self, iterable_expr):
        if isinstance(iterable_expr, ast.List):
            return iterable_expr
        if isinstance(iterable_expr, ast.Name):
            return self.list_literal_values.get(iterable_expr.id)
        return None

    @staticmethod
    def _select_min_max_index(key_values, is_min):
        best_idx = 0
        for i in range(1, len(key_values)):
            if (is_min and key_values[i] < key_values[best_idx]) or (not is_min and key_values[i]
                                                                     > key_values[best_idx]):
                best_idx = i
        return best_idx

    @staticmethod
    def _outer_stored_names(module):
        """The names that @p module binds other than as a comprehension target:
        by assignment, import, def or class (#12901)."""
        in_comprehension = {}
        stored = {}
        for node in ast.walk(module):
            if isinstance(node, ast.comprehension):
                for name in ast.walk(node.target):
                    if isinstance(name, ast.Name):
                        in_comprehension[name.id] = in_comprehension.get(name.id, 0) + 1
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                stored[node.id] = stored.get(node.id, 0) + 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stored[node.name] = stored.get(node.name, 0) + 1
            elif isinstance(node, ast.alias) and node.name != "*":
                bound = node.asname or node.name.split(".")[0]
                stored[bound] = stored.get(bound, 0) + 1
        return {name for name, count in stored.items() if count > in_comprehension.get(name, 0)}

    def _rename_shadowing_targets(self, node):
        """Rename a comprehension target that shadows an outer variable, bound
        before or after it, or the target of an earlier comprehension.

        Python 3 scopes a comprehension's target to the comprehension, so the
        rename is semantically free. Without it the outer and inner bindings
        share one symbol, and an outer object rebound to elements aborts the
        converter in member2t; two comprehensions over elements of different
        types give that symbol two types and crash the solver (#9126).
        """
        for generator in node.generators:
            if not isinstance(generator.target, ast.Name):
                continue
            old = generator.target.id
            if (old not in self.known_variable_types and old not in self.comprehension_targets
                    and old not in self.outer_stored_names):
                self.comprehension_targets.add(old)
                continue

            new = f"ESBMC_compvar_{self.listcomp_counter}_{old}"
            self.listcomp_counter += 1
            index = node.generators.index(generator)
            scopes = list(generator.ifs)
            shadowed = False
            for later in node.generators[index + 1:]:
                scopes.append(later.iter)
                if old in self._bound_target_names(later.target):
                    shadowed = True
                    break
                scopes.extend(later.ifs)
            if not shadowed:
                scopes.append(node.elt)
            for scope in scopes:
                self._rename_free_name(scope, old, new)
            generator.target.id = new
        return node

    def visit_GeneratorExp(self, node):
        """A generator expression reaches the converter unlowered, so rename its
        shadowing target here rather than in the comprehension lowering."""
        node = self._rename_shadowing_targets(node)
        return self.generic_visit(node)

    def _hoist_shadowed_iter(self, gen_iter, bound_names, node):
        """Evaluate a leftmost iterable that the comprehension itself shadows.

        Python evaluates the leftmost iterable in the enclosing scope, before
        the comprehension binds its target. Leaving it in the generated `for`
        evaluated it after, so `[node for node in node.xs]` read `node.xs` off
        an element instead of the outer object.
        """
        used = names_in(gen_iter)
        if not (used & bound_names):
            return [], gen_iter

        tmp_name = f"ESBMC_compiter_{self.listcomp_counter}"
        self.listcomp_counter += 1
        hoist = ast.Assign(
            targets=[self.create_name_node(tmp_name, ast.Store(), node)],
            value=gen_iter,
        )
        self.ensure_all_locations(hoist, node)
        ast.fix_missing_locations(hoist)
        replacement = self.create_name_node(tmp_name, ast.Load(), node)
        self.ensure_all_locations(replacement, node)
        return [hoist], replacement

    def _lower_listcomp(self, node):
        """Lower a list comprehension into prefix statements and result expression.

        A comprehension with multiple `for` clauses is not a nested comprehension:
        it is semantically equivalent to nested for-loops:
            [f(i,j) for i in A for j in B]  =>  for i in A: for j in B: tmp.append(f(i,j))
        """
        for generator in node.generators:
            if getattr(generator, "is_async", False):
                err = NotImplementedError("Async list comprehensions are not supported")
                # Consumed by parser.main to locate the rejection in the user's
                # file; the raising frame is inside ESBMC (#7547).
                err.esbmc_location = (self.module_name, node.lineno, node.col_offset)
                raise err

        node = self._rename_shadowing_targets(node)

        # Create a unique temporary list that will collect results.
        tmp_name = f"ESBMC_listcomp_{self.listcomp_counter}"
        self.listcomp_counter += 1
        self.known_variable_types[tmp_name] = "list"

        # Step 1: initialise the result list literal.
        init_assign = ast.Assign(
            targets=[self.create_name_node(tmp_name, ast.Store(), node)],
            value=ast.List(elts=[], ctx=ast.Load()),
        )
        self.ensure_all_locations(init_assign, node)
        ast.fix_missing_locations(init_assign)

        # Step 2: build the append expression that pushes each produced element.
        append_expr = ast.Expr(value=ast.Call(
            func=ast.Attribute(
                value=self.create_name_node(tmp_name, ast.Load(), node),
                attr="append",
                ctx=ast.Load(),
            ),
            args=[self.visit(node.elt)],
            keywords=[],
        ))
        self.ensure_all_locations(append_expr, node.elt)

        # Step 3: build nested for-loops from innermost generator outward.
        bound_names = set()
        for generator in node.generators:
            bound_names.update(self._target_names(generator.target))
        outermost = node.generators[0]

        loop_body = [append_expr]
        for generator in reversed(node.generators):
            if generator.ifs:
                cond = self._combine_comprehension_ifs(generator.ifs)
                if_stmt = ast.If(test=cond, body=loop_body, orelse=[])
                self.ensure_all_locations(if_stmt, generator.ifs[0])
                ast.fix_missing_locations(if_stmt)
                loop_body = [if_stmt]
            # A comprehension used directly as the iterable — e.g.
            # [x for x in [y for y in xs]], which is how list(filter(p, [..]))
            # desugars — must be materialised into its own temp list first.
            # Otherwise the inner comprehension is left in the For's iter and
            # reaches the C++ converter unlowered ("Unsupported expression
            # ListComp"). The lowered prefix runs just before this loop.
            gen_iter = generator.iter
            if isinstance(gen_iter, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
                iter_prefix, gen_iter, _ = self._lower_listcomp_in_expr(gen_iter)
            else:
                iter_prefix = []
                gen_iter = self.visit(gen_iter)
            if generator is outermost:
                hoist_prefix, gen_iter = self._hoist_shadowed_iter(gen_iter, bound_names, node)
                iter_prefix = iter_prefix + hoist_prefix
            for_stmt = ast.For(
                target=generator.target,
                iter=gen_iter,
                body=loop_body,
                orelse=[],
            )
            if (isinstance(generator.target, ast.Name)
                    and not keeps_target(node, generator.target.id)):
                for_stmt.esbmc_unread_target = True
            self.ensure_all_locations(for_stmt, node)
            loop_body = iter_prefix + [for_stmt]

        # loop_body is [<already-lowered iter prefix...>, outermost_for]; only
        # the For node built above still needs lowering to a while loop.
        *pre_stmts, outer_for = loop_body
        transformed_for = self.visit_For(outer_for)
        if not isinstance(transformed_for, list):
            transformed_for = [transformed_for]
        transformed_for = pre_stmts + transformed_for

        for stmt in transformed_for:
            self.ensure_all_locations(stmt, node)
            ast.fix_missing_locations(stmt)

        # The comprehension evaluates to the temporary list, so expose it to callers.
        result_name = self.create_name_node(tmp_name, ast.Load(), node)
        self.ensure_all_locations(result_name, node)

        return [init_assign] + transformed_for, result_name

    def _isolate_genexp_targets(self, genexp_node):
        isolated = copy.deepcopy(genexp_node)

        for index, generator in enumerate(isolated.generators):
            if not isinstance(generator.target, ast.Name):
                continue

            old_name = generator.target.id
            new_name = f"ESBMC_gen_{self.listcomp_counter}_{old_name}"
            self.listcomp_counter += 1

            generator.target = ast.copy_location(ast.Name(id=new_name, ctx=ast.Store()),
                                                 generator.target)
            generator.ifs = [self._rename_loads(cond, old_name, new_name) for cond in generator.ifs]

            shadowed = False
            for later_generator in isolated.generators[index + 1:]:
                # Comprehension iterables are evaluated before the later target is bound.
                later_generator.iter = self._rename_loads(later_generator.iter, old_name, new_name)

                if old_name in self._bound_target_names(later_generator.target):
                    shadowed = True
                    break

                later_generator.ifs = [
                    self._rename_loads(cond, old_name, new_name) for cond in later_generator.ifs
                ]

            if not shadowed:
                isolated.elt = self._rename_loads(isolated.elt, old_name, new_name)

        ast.fix_missing_locations(isolated)
        return isolated

    def _prepare_genexp(self, genexp_node):
        genexp_node = self._isolate_genexp_targets(genexp_node)

        for generator in genexp_node.generators:
            # Generator-expression lowering (sum/any/all/... over a genexp) has
            # a separate, currently-incomplete path; keep rejecting multiple
            # `if` clauses here rather than emit a misleading verdict. List and
            # set comprehensions (via _lower_listcomp) do support them.
            if len(getattr(generator, "ifs", [])) > 1:
                raise NotImplementedError(
                    "Only a single if-condition is supported in generator expressions")
            if getattr(generator, "is_async", False):
                raise NotImplementedError("Async generator expressions are not supported")

        return genexp_node

    def _combine_comprehension_ifs(self, ifs):
        """Combine a generator's `if` clauses into one condition.

        Python allows several `if` clauses in a single comprehension generator
        (`[x for x in A if c1 if c2]`), which is equivalent to conjoining them
        (`if c1 and c2`). Return the visited single condition, or a BoolOp(And)
        over all of them.
        """
        if len(ifs) == 1:
            cond = self.visit(ifs[0])
        else:
            cond = ast.BoolOp(op=ast.And(), values=[self.visit(i) for i in ifs])
        self.ensure_all_locations(cond, ifs[0])
        ast.fix_missing_locations(cond)
        return cond

    def _build_reduction_guard(self, tmp_name, source_node, negated):
        guard_expr = self.create_name_node(tmp_name, ast.Load(), source_node)
        if negated:
            guard_expr = ast.UnaryOp(op=ast.Not(), operand=guard_expr)
        self.ensure_all_locations(guard_expr, source_node)
        ast.fix_missing_locations(guard_expr)
        return guard_expr

    def _build_genexp_for_body(self, generator, loop_body, guard, source_node):
        if not generator.ifs:
            guarded_body = ast.If(test=guard, body=loop_body, orelse=[])
            self.ensure_all_locations(guarded_body, source_node)
            ast.fix_missing_locations(guarded_body)
            return [guarded_body]

        cond_tmp_name = f"ESBMC_genif_{self.listcomp_counter}"
        self.listcomp_counter += 1
        self.known_variable_types[cond_tmp_name] = "bool"

        cond = self.visit(generator.ifs[0])
        self.ensure_all_locations(cond, generator.ifs[0])
        cond_init = self._create_bool_ann_assign(cond_tmp_name,
                                                 self.create_constant_node(False, source_node),
                                                 source_node)
        cond_update = self._create_bool_ann_assign(cond_tmp_name, cond, generator.ifs[0])
        eval_cond = ast.If(test=guard, body=[cond_update], orelse=[])
        self.ensure_all_locations(eval_cond, source_node)
        ast.fix_missing_locations(eval_cond)
        run_body = ast.If(
            test=self.create_name_node(cond_tmp_name, ast.Load(), source_node),
            body=loop_body,
            orelse=[],
        )
        self.ensure_all_locations(run_body, source_node)
        ast.fix_missing_locations(run_body)
        return [cond_init, eval_cond, run_body]

    def _finalize_lowered_genexp(self, for_stmt, source_node):
        transformed_for = self.visit_For(for_stmt)
        if not isinstance(transformed_for, list):
            transformed_for = [transformed_for]

        for stmt in transformed_for:
            self.ensure_all_locations(stmt, source_node)
            ast.fix_missing_locations(stmt)

        return transformed_for

    def _lower_reduction_genexp(self, genexp_node, reduction_stmt, state):
        # state bundles (tmp_name, initial_value, negated_guard) so the helper
        # stays under pylint's positional-argument limit.
        tmp_name, initial_value, negated_guard = state
        init_assign = ast.Assign(
            targets=[self.create_name_node(tmp_name, ast.Store(), genexp_node)],
            value=self.create_constant_node(initial_value, genexp_node),
        )
        self.ensure_all_locations(init_assign, genexp_node)
        ast.fix_missing_locations(init_assign)

        loop_body = [reduction_stmt]
        for generator in reversed(genexp_node.generators):
            guard = self._build_reduction_guard(tmp_name, genexp_node, negated_guard)
            for_body = self._build_genexp_for_body(generator, loop_body, guard, genexp_node)
            for_stmt = ast.For(
                target=generator.target,
                iter=self.visit(generator.iter),
                body=for_body,
                orelse=[],
            )
            self.ensure_all_locations(for_stmt, genexp_node)
            ast.fix_missing_locations(for_stmt)
            loop_body = [for_stmt]

        transformed_for = self._finalize_lowered_genexp(loop_body[0], genexp_node)
        result_name = self.create_name_node(tmp_name, ast.Load(), genexp_node)
        return [init_assign] + transformed_for, result_name

    def _lower_any_genexp(self, genexp_node):
        """Lower any(elt for target in iter [if cond]) to prefix stmts + boolean result.

        Transforms:
            any(elt for target in iter if cond)
        Into:
            ESBMC_any_N = False
            for target in iter:
                if cond:          # only when ifs are present
                    if elt:
                        ESBMC_any_N = True
            <result: ESBMC_any_N>
        """
        genexp_node = self._prepare_genexp(genexp_node)

        # if not ESBMC_any_N and elt: ESBMC_any_N = True
        # Guard with `not ESBMC_any_N` so the element expression is not
        # evaluated on remaining iterations once a truthy value is found,
        # approximating Python's short-circuit semantics without break.
        tmp_name = f"ESBMC_any_{self.listcomp_counter}"
        self.listcomp_counter += 1
        self.known_variable_types[tmp_name] = "bool"
        set_true = ast.Assign(
            targets=[self.create_name_node(tmp_name, ast.Store(), genexp_node)],
            value=self.create_constant_node(True, genexp_node),
        )
        self.ensure_all_locations(set_true, genexp_node)
        ast.fix_missing_locations(set_true)

        if_true = ast.If(test=self.visit(genexp_node.elt), body=[set_true], orelse=[])
        self.ensure_all_locations(if_true, genexp_node)
        ast.fix_missing_locations(if_true)

        return self._lower_reduction_genexp(genexp_node, if_true, (tmp_name, False, True))

    def _lower_all_genexp(self, genexp_node):
        """Lower all(elt for target in iter [if cond]) to prefix stmts + boolean result.

        Transforms:
            all(elt for target in iter if cond)
        Into:
            ESBMC_all_N = True
            for target in iter:
                if cond:          # only when ifs are present
                    if ESBMC_all_N:
                        if not elt:
                            ESBMC_all_N = False
            <result: ESBMC_all_N>

        Uses guard-based short-circuit (checking ESBMC_all_N before evaluating)
        instead of break to avoid ESBMC's break+empty-list type inference issue.
        """
        genexp_node = self._prepare_genexp(genexp_node)

        # if ESBMC_all_N: if not elt: ESBMC_all_N = False
        # Guard-based short-circuit instead of break to avoid ESBMC break+empty-list bug.
        tmp_name = f"ESBMC_all_{self.listcomp_counter}"
        self.listcomp_counter += 1
        self.known_variable_types[tmp_name] = "bool"
        set_false = ast.Assign(
            targets=[self.create_name_node(tmp_name, ast.Store(), genexp_node)],
            value=self.create_constant_node(False, genexp_node),
        )
        self.ensure_all_locations(set_false, genexp_node)
        ast.fix_missing_locations(set_false)

        not_elt = ast.UnaryOp(op=ast.Not(), operand=self.visit(genexp_node.elt))
        self.ensure_all_locations(not_elt, genexp_node)
        ast.fix_missing_locations(not_elt)

        if_falsy = ast.If(test=not_elt, body=[set_false], orelse=[])
        self.ensure_all_locations(if_falsy, genexp_node)
        ast.fix_missing_locations(if_falsy)

        return self._lower_reduction_genexp(genexp_node, if_falsy, (tmp_name, True, False))

    def _build_param_assigns(self, param_names, call_args, parent_node):
        """Build ``param = arg`` assignments used when inlining generator calls."""
        stmts = []
        for param, arg in zip(param_names, call_args):
            assign = ast.Assign(
                targets=[ast.Name(id=param, ctx=ast.Store())],
                value=copy.deepcopy(arg),
                type_comment=None,
            )
            self.ensure_all_locations(assign, parent_node)
            ast.fix_missing_locations(assign)
            stmts.append(assign)
        return stmts

    def _apply_yield_replacer(self, body_stmts, replacer_spec, func_name):
        """Inline a generator body, replacing ``yield val`` via ``_YieldReplacer``.

        ``replacer_spec`` is ``(target_name, body_dest, template_node)``.

        Returns the transformed statement list, or ``None`` if the body uses a
        construct ``_YieldReplacer`` cannot rewrite.
        """

        target_name, body_dest, template_node = replacer_spec
        inlined = copy.deepcopy(body_stmts)
        replacer = self._YieldReplacer(target_name, body_dest, template_node)
        result = []
        try:
            for stmt in inlined:
                out = replacer.visit(stmt)
                if isinstance(out, list):
                    result.extend(out)
                elif out is not None:
                    result.append(out)
        except NotImplementedError as e:
            print(f"warning: cannot inline generator '{func_name}': {e}", file=sys.stderr)
            return None
        return result

    @staticmethod
    def _unguard_starred_call(call):
        """The one argument of `call`, with a statement raising the arity
        TypeError when it is the guard _lower_starred_call_argument spells
        `f(a, *xs)` as: then `f(xs[0], ..., xs[k-1])` and the statement.
        list(gen(*xs)) is inlined as statements, so the guard moves ahead of
        them (#8670)."""
        if len(call.args) != 1:
            return None, []
        node = call.args[0]
        raising = node.orelse if isinstance(node, ast.IfExp) else None
        if not (isinstance(raising, ast.Subscript) and isinstance(raising.value, ast.Tuple)
                and len(raising.value.elts) == 2 and isinstance(raising.value.elts[0], ast.Call)
                and isinstance(raising.value.elts[0].func, ast.Name)
                and raising.value.elts[0].func.id == "_starred_arity_error"):
            return node, []
        check = ast.If(test=ast.UnaryOp(op=ast.Not(), operand=node.test),
                       body=[ast.Expr(value=raising.value.elts[0])],
                       orelse=[])
        ast.copy_location(check, node)
        ast.fix_missing_locations(check)
        return node.body, [check]

    def _lower_list_gen_call(self, gen_call_node, parent_node):
        """Lower list(gen_func(args...)) to an inline list construction.

        Transforms list(gen_func(a, b)) into:
            param_0 = a
            param_1 = b
            ESBMC_list_gen_N: list = []
            # generator body with yield val -> ESBMC_list_gen_N.append(val)

        Returns (prefix_stmts, result_name_expr), or (None, gen_call_node) if
        inlining is not possible (body has return/yield-from, keyword args, or
        positional-arg count mismatch).
        """
        func_name = gen_call_node.func.id
        # Defensive: generator_funcs and generator_func_defs are kept in sync
        # by visit_FunctionDef, so this guard should never fire in practice.
        body_stmts = self.generator_func_defs.get(func_name)
        if body_stmts is None:
            return None, gen_call_node

        # Keyword arguments on the generator call are not handled.
        if gen_call_node.keywords:
            return None, gen_call_node

        # Generators with return or yield-from cannot be safely inlined at the
        # call site: 'return' would exit the enclosing scope, and 'yield from'
        # is not transformed by _YieldToAppend.
        if self._body_has_node_shallow(body_stmts, ast.Return) or self._body_has_node_shallow(
                body_stmts, ast.YieldFrom):
            return None, gen_call_node

        # Emit parameter assignments so inlined body can reference them.
        param_names = self.functionParams.get(func_name, [])
        if len(param_names) != len(gen_call_node.args):
            return None, gen_call_node

        result_var = f"ESBMC_list_gen_{self.listcomp_counter}"
        self.listcomp_counter += 1

        stmts = self._build_param_assigns(param_names, gen_call_node.args, parent_node)

        # result_var: list = []
        init = ast.AnnAssign(
            target=ast.Name(id=result_var, ctx=ast.Store()),
            annotation=ast.Name(id="list", ctx=ast.Load()),
            value=ast.List(elts=[], ctx=ast.Load()),
            simple=1,
        )
        self.ensure_all_locations(init, parent_node)
        ast.fix_missing_locations(init)
        stmts.append(init)

        # Replace every `yield val` in the body with `result_var.append(val)`.
        transformer = self._YieldToAppend(result_var, parent_node)
        for stmt in body_stmts:
            transformed = transformer.visit(copy.deepcopy(stmt))
            if isinstance(transformed, list):
                stmts.extend(transformed)
            else:
                stmts.append(transformed)

        for stmt in stmts:
            self.ensure_all_locations(stmt, parent_node)
            ast.fix_missing_locations(stmt)

        self.known_variable_types[result_var] = "list"

        result_expr = ast.Name(id=result_var, ctx=ast.Load())
        self.ensure_all_locations(result_expr, parent_node)
        ast.fix_missing_locations(result_expr)

        return stmts, result_expr

    def _has_early_return_before_yield(self, body):
        """Return True if body has a Return statement before any Yield (linear top-level scan)."""
        for stmt in body:
            if isinstance(stmt, ast.Return):
                return True
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Yield, ast.YieldFrom)):
                return False
        return False

    @staticmethod
    def _is_recursive_call(func_name, body):
        """Return True if any Call in *body* references func_name directly.

        Skips nested FunctionDef/AsyncFunctionDef/Lambda bodies: a call to
        func_name from inside a nested helper belongs to that helper's scope,
        not the generator's, so it must not be treated as a recursive call
        (otherwise an unrelated nested helper that happens to reference the
        outer name triggers a false-positive recursive-generator transform).
        """
        return any(True for _ in GeneratorMixin._recursive_calls(func_name, body))

    @staticmethod
    def _recursive_calls(func_name, body):
        """Yield (call, parent) for each direct call to func_name in *body*."""

        def walk(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                return
            for child in ast.iter_child_nodes(node):
                if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                        and child.func.id == func_name):
                    yield child, node
                yield from walk(child)

        yield from walk(ast.Module(body=body, type_ignores=[]))

    def _transform_recursive_generator(self, node):
        """Transform a recursive generator function to accumulate-and-return.

        Converts:
            def f(args):
                ...
                yield val
                ...

        Into:
            def f(args) -> list:
                ESBMC_gen_result: list = []
                ...
                ESBMC_gen_result.append(val)
                ...
                return ESBMC_gen_result
        """
        result_var = "ESBMC_gen_result"
        template = node.body[0] if node.body else node

        # The transform runs every recursive call eagerly, which matches
        # CPython only when the call's generator is iterated in place.
        # Elsewhere CPython keeps an unstarted generator object (#4786).
        for call, parent in self._recursive_calls(node.name, node.body):
            if not (isinstance(parent, (ast.For, ast.comprehension)) and parent.iter is call):
                err = NotImplementedError(
                    f"using the generator returned by recursive generator '{node.name}' "
                    "other than as a for-loop iterable is not supported")
                attach_location(err, call, self.module_name)
                raise err

        # Annotate unannotated parameters as list[Any].  Without this the C++
        # annotator infers Any from the recursive call site (flatten(x) where
        # x: Any), which types the parameter as void*.  Subscripting void*
        # then crashes the index2t IR constructor.  Recursive generators always
        # recurse on a list-like iterable, so list[Any] is the right type.
        for arg in node.args.args:
            if arg.annotation is None:
                ann = ast.Subscript(
                    value=ast.Name(id="list", ctx=ast.Load()),
                    slice=ast.Name(id="Any", ctx=ast.Load()),
                    ctx=ast.Load(),
                )
                ast.copy_location(ann, template)
                ast.fix_missing_locations(ann)
                arg.annotation = ann

        # Add result list initialisation at the start of the body
        init = ast.AnnAssign(
            target=ast.Name(id=result_var, ctx=ast.Store()),
            annotation=ast.Name(id="list", ctx=ast.Load()),
            value=ast.List(elts=[], ctx=ast.Load()),
            simple=1,
        )
        ast.copy_location(init, template)
        ast.fix_missing_locations(init)

        # Replace all yield statements with append calls
        new_body = [self._YieldToAppend(result_var, template).visit(s) for s in node.body]

        # Append return statement
        ret = ast.Return(value=ast.Name(id=result_var, ctx=ast.Load()))
        ast.copy_location(ret, template)
        ast.fix_missing_locations(ret)

        node.body = [init] + new_body + [ret]
        node.returns = ast.Name(id="list", ctx=ast.Load())
        ast.copy_location(node.returns, template)
        ast.fix_missing_locations(node.returns)
        return node

    def _inline_generator_for(self, node):
        """
        Inline a generator-based for loop.

        Transforms:
            for x in g:       # where g = gen_func()
                body

        Into the generator body with each `yield val` replaced by:
            x = val
            body

        Returns the list of inlined statements, or None if inlining is not possible.
        """

        if not isinstance(node.iter, ast.Name):
            return None
        gen_var = node.iter.id
        func_name = self.generator_vars.get(gen_var)
        if func_name is None:
            return None
        body_stmts = self.generator_func_defs.get(func_name)
        if body_stmts is None:
            return None

        if not hasattr(node.target, "id"):
            return None  # Only handle simple name targets

        result = self._apply_yield_replacer(body_stmts, (node.target.id, node.body, node),
                                            func_name)
        if result is None:
            return None

        for stmt in result:
            self.ensure_all_locations(stmt, node)
            ast.fix_missing_locations(stmt)

        return result

    def _inline_generator_call_for(self, node):
        """Inline a for loop over a direct generator function call.

        Transforms:
            for x in gen_func(a, b):
                body

        Into the generator body with each `yield val` replaced by:
            param_0 = a
            param_1 = b
            x = val
            body

        Returns the list of inlined statements, or None if inlining is not
        possible (unknown generator, keyword args, arg count mismatch,
        non-simple loop target, or generator body contains return/yield-from).
        """

        gen_call = node.iter
        func_name = gen_call.func.id

        body_stmts = self.generator_func_defs.get(func_name)
        if body_stmts is None:
            return None

        if gen_call.keywords:
            return None

        # Generators with early return or yield-from cannot be safely inlined:
        # a bare `return` inlined into the enclosing scope would prematurely
        # exit it instead of just stopping the inner generator's iteration.
        if self._body_has_node_shallow(body_stmts, ast.Return) or self._body_has_node_shallow(
                body_stmts, ast.YieldFrom):
            return None

        param_names = self.functionParams.get(func_name, [])
        if len(param_names) != len(gen_call.args):
            return None

        if not hasattr(node.target, "id"):
            return None

        stmts = self._build_param_assigns(param_names, gen_call.args, node)

        inlined_body = self._apply_yield_replacer(body_stmts, (node.target.id, node.body, node),
                                                  func_name)
        if inlined_body is None:
            return None
        stmts.extend(inlined_body)

        for stmt in stmts:
            self.ensure_all_locations(stmt, node)
            ast.fix_missing_locations(stmt)

        return stmts

    @staticmethod
    def _collect_post(stmts, start):
        """Collect stmts[start:] up to (not including) the first yield-containing statement."""
        post = []
        j = start
        while j < len(stmts):
            if has_yield(stmts[j]):
                break
            post.append(stmts[j])
            j += 1
        return post, j

    def _find_generator_next_call(self, node):
        """Return (gen_var, func_name) if node contains next(g) for a tracked generator, else None."""
        for child in ast.walk(node):
            if _is_next_of_name(child):
                gen_var = child.args[0].id
                func_name = self.generator_vars.get(gen_var)
                if func_name is not None and gen_var not in self._gen_next_blacklist:
                    return (gen_var, func_name)
        return None

    def _scan_generator_consumers(self, node):
        """Blacklist generator variables whose next() calls cannot be inlined.

        _inline_next_call picks each next(g)'s yield by its place in the
        source, emits the generator's setup at the first next(g), and pastes
        the generator's statements into the caller. That matches execution
        only when:

          * g is bound once, in straight-line code, and consumed in that scope;
          * every next(g) is the whole value of an assignment or a statement;
          * each next(g) runs in source order: straight-line code, or the last
            one inside a try body. A generator whose only yield sits in a loop
            gives the same value at every call, so after the first call any
            position works, and the first may be an assignment directly in a
            straight-line loop, whose setup _hoist_generator_inits emits, or in
            a try body there, when that setup cannot raise;
          * no name the generator binds is used by the caller, nor (in a
            function) any name it reads bound by the caller.

        A blacklisted next(g) is left alone, so it stays unsupported."""
        gen_defs = {
            n.name: n
            for n in ast.walk(node)
            if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and has_yield(n)
                and not self._is_recursive_call(n.name, n.body)
                and not self._has_early_return_before_yield(n.body))
        }
        self._split_next_augassigns(node, gen_defs)
        whole_value = {
            id(stmt.value): type(stmt)
            for stmt in ast.walk(node) if isinstance(stmt, (ast.Assign, ast.Expr))
        }
        scan = _GeneratorConsumerScan(
            gen_defs, whole_value,
            self._ast_types("FunctionDef", "AsyncFunctionDef", "Lambda", "ClassDef", "ListComp",
                            "SetComp", "DictComp", "GeneratorExp"),
            self._ast_types("If", "IfExp", "BoolOp", "With", "AsyncWith", "Match", "TryStar"))
        scan.visit(node, 0, "linear")
        self._gen_next_blacklist = {
            var
            for var in scan.bindings if not self._consumers_in_order(var, scan, gen_defs)
        }
        self._gen_dynamic = {
            var
            for var in self._gen_next_blacklist if self._consumers_on_state(var, scan, gen_defs)
        }
        self._gen_next_blacklist -= self._gen_dynamic
        self._record_param_bindings(node, gen_defs, scan)

    def _record_param_bindings(self, node, gen_defs, scan):
        """Record the parameter bindings each inlined generator needs, and
        blacklist one whose arguments cannot be bound."""
        instances = Counter(func_name for binds in scan.bindings.values()
                            for _, _, func_name in binds)
        for n in ast.walk(node):
            if not _is_generator_binding(n,
                                         gen_defs) or n.targets[0].id in self._gen_next_blacklist:
                continue
            func_name = n.value.func.id
            bindings = _param_bindings(gen_defs[func_name].args, n.value, scan.stores)
            # Instances of one generator would share its parameters.
            if bindings is None or (bindings and instances[func_name] > 1):
                self._gen_next_blacklist.add(n.targets[0].id)
                self._gen_dynamic.discard(n.targets[0].id)
            else:
                self._gen_param_bindings[n.targets[0].id] = bindings

    def _split_next_augassigns(self, node, gen_defs):
        """Rewrite `x op= next(g)` on a name x as `t = next(g)` then `x op= t`.

        Reading x first can only raise NameError, and guard_unbound_locals has
        already put that check before the statement."""
        gen_vars = {n.targets[0].id for n in ast.walk(node) if _is_generator_binding(n, gen_defs)}
        for parent in ast.walk(node):
            for field in ("body", "orelse", "finalbody"):
                stmts = getattr(parent, field, None)
                if not isinstance(stmts, list):
                    continue
                split = []
                for stmt in stmts:
                    if (isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name)
                            and _is_next_of_name(stmt.value) and stmt.value.args[0].id in gen_vars):
                        tmp = f"ESBMC_next_value_{self._next_unpack_tmp_id()}"
                        split.append(
                            ast.copy_location(
                                ast.Assign(targets=[ast.Name(id=tmp, ctx=ast.Store())],
                                           value=stmt.value), stmt))
                        stmt.value = ast.copy_location(ast.Name(id=tmp, ctx=ast.Load()), stmt)
                        ast.fix_missing_locations(split[-1])
                    split.append(stmt)
                stmts[:] = split

    def _consumers_in_order(self, var, scan, gen_defs):
        """Whether every next(var) can be inlined at its place in the source."""
        uses = scan.calls.get(var, [])
        setup, yields = self._collect_yields(gen_defs[scan.bindings[var][0][2]].body)
        only_loop = len(yields) == 1 and yields[0][3]
        # A setup moved before the loop leaves the try that catches what it raises.
        quiet = all(
            isinstance(s, (ast.Assign, ast.AnnAssign)) and isinstance(s.value, ast.Constant)
            for s in setup)
        loops = ("loop", "loop-try") if quiet else ("loop", )
        return self._consumers_fit(var, scan) and all(
            self._use_in_order(i == 0, i == len(uses) -
                               1, "loop" if c in loops else c, kind, only_loop)
            for i, (_, c, kind) in enumerate(uses))

    def _consumers_on_state(self, var, scan, gen_defs):
        """Whether every next(var) can read a state kept in var, which does
        not depend on their order but needs every yield outside a loop."""
        yields = self._collect_yields(gen_defs[scan.bindings[var][0][2]].body)[1]
        return not any(y[3] for y in yields) and self._consumers_fit(var, scan)

    def _consumers_fit(self, var, scan):
        """var is bound once in straight-line code, every next(var) is the
        whole value of a statement in that scope, and the generator and the
        caller share no name."""
        binds = scan.bindings[var]
        scope, ctx, func_name = binds[0]
        uses = scan.calls.get(var, [])
        gen_scope = scan.scopes[scan.func_scope[func_name]]
        caller = scan.scopes[scope]
        return (len(binds) == 1 and scan.stores.get(var) == 1 and ctx == "linear"
                and all(s == scope and kind is not None
                        for s, _, kind in uses) and not gen_scope["stored"] & caller["all"]
                and not (caller["function"] and gen_scope["all"] & caller["stored"]))

    @staticmethod
    def _use_in_order(first, last, ctx, kind, only_loop):
        return (ctx == "linear" or (ctx == "try" and last)
                or (only_loop and (not first or (ctx == "loop" and kind is ast.Assign))))

    def _collect_loop_yields(self, stmt, yields):
        """Process a ``While``/``For`` body. Append yields and return ``True`` if any."""
        loop_init, loop_yields = self._collect_yields(stmt.body, in_loop=True)
        if not loop_yields:
            return False
        # For while loops, prepend a guard so _inline_next_call raises
        # StopIteration when the loop condition becomes false.
        if isinstance(stmt, ast.While):
            guard = ast.If(
                test=ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(stmt.test)),
                body=[self._build_stop_iteration_raise(stmt)],
                orelse=[],
            )
            self.ensure_all_locations(guard, stmt)
            ast.fix_missing_locations(guard)
            loop_init = [guard] + loop_init
        first_pre, iv, ipo, ir = loop_yields[0]
        loop_yields[0] = (loop_init + first_pre, iv, ipo, ir)
        yields.extend(loop_yields)
        return True

    def _make_ternary_yield_value(self, stmt, if_val, else_val):
        """Combine if/else yield values into a single ternary expression."""
        ternary_val = ast.IfExp(
            test=copy.deepcopy(stmt.test),
            body=copy.deepcopy(if_val),
            orelse=copy.deepcopy(else_val),
        )
        self.ensure_all_locations(ternary_val, stmt)
        ast.fix_missing_locations(ternary_val)
        return ternary_val

    def _absorb_if_only_yields(self, if_init, if_yields, post, yields):
        """Splice if-branch yields into the parent yields list, including outer post."""
        first_pre, iv, ipo, ir = if_yields[0]
        if_yields[0] = (if_init + first_pre, iv, ipo + post, ir)
        yields.extend(if_yields)

    def _collect_if_yields(self, stmts, i, accum, in_loop):
        """Process an ``If``. Returns the next index if yields were absorbed, else ``None``.

        ``accum`` is ``(current_pre, yields)``.
        """
        current_pre, yields = accum
        stmt = stmts[i]
        if_init, if_yields = self._collect_yields(stmt.body, in_loop=in_loop)
        else_yields = (self._collect_yields(stmt.orelse, in_loop=in_loop)[1] if stmt.orelse else [])
        if not if_yields:
            return None
        post, j = self._collect_post(stmts, i + 1)
        if else_yields:
            ternary = self._make_ternary_yield_value(stmt, if_yields[0][1], else_yields[0][1])
            yields.append((current_pre[:], ternary, post, in_loop))
        else:
            self._absorb_if_only_yields(if_init, if_yields, post, yields)
        return j

    def _collect_yields(self, stmts, in_loop=False):
        """
        Collect yield points from a generator body.

        Returns (outer_init, yields) where:
          outer_init : top-level statements before the first yield/loop-with-yield
                       (generator initialisation -- emitted once per generator var).
          yields     : list of (pre_stmts, yield_val, post_stmts, is_repeating)
            pre_stmts : statements inside the innermost scope before this yield.
                        For while-loop yields the first item is a guard:
                        `if not (loop_cond): raise StopIteration`
            yield_val : the yielded expression (may be an IfExp ternary for if/else)
            post_stmts: statements after this yield until the next yield
                        (e.g. `i += 1` after `yield i`)
            is_repeating: True when the yield is inside a loop
        """

        outer_init = []
        yields = []
        current_pre = []
        found_yield = False
        i = 0
        while i < len(stmts):
            stmt = stmts[i]
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Yield):
                post, j = self._collect_post(stmts, i + 1)
                yields.append((current_pre[:], stmt.value.value, post, in_loop))
                current_pre = []
                found_yield = True
                i = j
                continue
            if isinstance(stmt, (ast.While, ast.For)):
                if self._collect_loop_yields(stmt, yields):
                    current_pre = []
                    found_yield = True
                else:
                    (current_pre if found_yield else outer_init).append(stmt)
                i += 1
                continue
            if isinstance(stmt, ast.If):
                next_i = self._collect_if_yields(stmts, i, (current_pre, yields), in_loop)
                if next_i is not None:
                    current_pre = []
                    found_yield = True
                    i = next_i
                else:
                    (current_pre if found_yield else outer_init).append(stmt)
                    i += 1
                continue
            (current_pre if found_yield else outer_init).append(stmt)
            i += 1
        return outer_init, yields

    def _resolve_next_yield(self, gen_var, func_name):
        """Look up the next yield to inline for ``gen_var``.

        Returns ``(outer_init, entry)`` where ``entry`` is one of:
          * ``None``       -- generator unknown or yields nothing (cannot inline)
          * ``"stop"``     -- generator is exhausted; caller should raise StopIteration
          * tuple          -- ``(pre_stmts, yield_val, post_stmts, is_repeating)``
        """
        body_stmts = self.generator_func_defs.get(func_name)
        if body_stmts is None:
            return None, None
        outer_init, yields = self._collect_yields(body_stmts)
        if not yields:
            return None, None
        idx = self.generator_next_index.get(gen_var, 0)
        if idx >= len(yields):
            return outer_init, "stop"
        entry = yields[idx]
        if not entry[3]:  # not is_repeating
            self.generator_next_index[gen_var] = idx + 1
        return outer_init, entry

    def _inline_next_call(self, targets, func_name, gen_var, template_node):
        """
        Inline `x = next(g)` for a normal generator.

        Emits outer_init (generator initialisation) on the first call for
        gen_var, then per-call: pre_stmts + assignment + post_stmts.
        For yields inside loops (is_repeating=True) the index is not advanced.
        Pass targets=None for a standalone next(g) with no assignment target.
        Returns list of statements, or None if inlining is not possible.
        """

        if gen_var in self._gen_dynamic:
            return self._dynamic_next_call(targets, func_name, gen_var, template_node)
        outer_init, entry = self._resolve_next_yield(gen_var, func_name)
        if entry is None:
            return None
        if entry == "stop":
            return [self._build_stop_iteration_raise(template_node)]

        pre_stmts, yield_val, post_stmts, _ = entry

        result = []
        # Emit init code once per generator variable
        if gen_var not in self.generator_emitted_init:
            result.extend(self._generator_setup(gen_var, outer_init))

        result.extend([copy.deepcopy(s) for s in pre_stmts])
        if targets is not None:
            assign = ast.Assign(targets=targets, value=copy.deepcopy(yield_val), type_comment=None)
            ast.copy_location(assign, template_node)
            ast.fix_missing_locations(assign)
            result.append(assign)
        result.extend([copy.deepcopy(s) for s in post_stmts])
        for stmt in result:
            self.ensure_all_locations(stmt, template_node)
            ast.fix_missing_locations(stmt)
        return result

    def _dynamic_next_call(self, targets, func_name, gen_var, template_node):
        """Inline `x = next(g)` as a chain on the state kept in `g`: state k
        runs the pre-statements, the k-th yield and its post-statements, and
        moves to k + 1; the first state also runs the generator's setup.
        Past the last yield the call raises StopIteration."""
        outer_init, yields = self._collect_yields(self.generator_func_defs[func_name])
        chain = [self._build_stop_iteration_raise(template_node)]
        for k in reversed(range(len(yields))):
            pre_stmts, yield_val, post_stmts, _ = yields[k]
            body = self._generator_setup(gen_var, outer_init) if k == 0 else []
            body += [copy.deepcopy(s) for s in pre_stmts]
            if targets is not None:
                body.append(ast.Assign(targets=targets, value=copy.deepcopy(yield_val)))
            body += [copy.deepcopy(s) for s in post_stmts]
            body.append(
                ast.Assign(targets=[ast.Name(id=gen_var, ctx=ast.Store())],
                           value=ast.Constant(value=k + 1)))
            test = ast.Compare(left=ast.Name(id=gen_var, ctx=ast.Load()),
                               ops=[ast.Eq()],
                               comparators=[ast.Constant(value=k)])
            chain = [ast.If(test=test, body=body, orelse=chain)]
        for stmt in chain:
            self.ensure_all_locations(stmt, template_node)
            ast.fix_missing_locations(stmt)
        return chain

    def _lower_listcomp_in_expr(self, expr):
        """Lower all list comprehensions inside an expression node.

        Returns (prefix_stmts, new_expr, result_type) where result_type
        is inferred from the transformed root expression.
        """
        if expr is None or _is_contract_clause_call(expr):
            # A contract clause is lowered into a single assumption or
            # assertion, so hoisting part of it into the body would leave the
            # clause naming a temporary the contract wrapper never declares.
            # Leave it as written; the frontend's clause check rejects by name.
            return [], expr, "Any"
        lowerer = self._ListCompExpressionLowerer(self, expr)
        new_expr = lowerer.visit(expr)
        result_type = self._infer_type_from_value(new_expr)
        return lowerer.statements, new_expr, result_type

    def _lower_sorted_with_key_call(self, call_node):
        """Lower ``sorted(iterable, key=...)`` for constant list-literal iterables.

        Supports any constant-foldable ``key=`` (see ``_eval_const_key_value``):
        identity ``lambda x: x``, unary ``-x``/``+x``, binary arithmetic over the
        parameter and constants, a constant subscript ``lambda x: x[K]`` over a
        tuple element, and the ``abs``/``len`` builtins. The key is evaluated at
        preprocess time on each constant element and the original element nodes
        are reordered accordingly (a stable sort, matching CPython); the elements
        themselves are preserved, so their runtime values are unchanged. Returns
        ``(prefix, expr)`` on success, or None when the iterable or key is not
        constant-foldable (the caller then leaves ``key=`` unapplied, as before).
        """
        if not (isinstance(call_node, ast.Call) and isinstance(call_node.func, ast.Name)
                and call_node.func.id == "sorted" and len(call_node.args) == 1):
            return None

        key_kw = self._single_key_keyword(call_node, ("reverse", ))
        reverse = self._sorted_reverse(call_node)
        if key_kw is None or not self._is_bool_constant(reverse):
            return None

        folded = self._fold_dict_getitem_key(call_node.args[0], key_kw.value)
        if folded is None:
            iterable_literal = self._resolve_list_literal_iterable(call_node.args[0])
            if iterable_literal is None:
                return None
            key_values = self._eval_const_key_values(key_kw.value, iterable_literal.elts)
            if key_values is None:
                return None
            folded = iterable_literal.elts, key_values
        elts, key_values = folded

        try:
            order = sorted(range(len(elts)), key=lambda i: key_values[i], reverse=reverse.value)
        except TypeError:
            # Mutually incomparable key values (e.g. mixed str/int) — CPython
            # raises at runtime; bail to the existing key-drop fallback rather
            # than crashing the preprocessor.
            return None
        folded_sorted = ast.List(elts=[copy.deepcopy(elts[i]) for i in order], ctx=ast.Load())
        self.ensure_all_locations(folded_sorted, call_node)
        ast.fix_missing_locations(folded_sorted)
        return [], folded_sorted

    def _fold_dict_getitem_key(self, iterable, key_node):
        """For ``sorted(d, key=d.__getitem__)`` (or ``d.keys()``) over a tracked
        constant dict literal, return ``(key_nodes, value_list)`` so the keys
        are ordered by their values; None when the pattern does not apply."""
        receiver = self._dict_getitem_key_receiver(iterable, key_node)
        literal = self.dict_literal_values.get(receiver) if receiver else None
        if literal is None or None in literal.keys:
            return None
        key_consts = [self._const_element_value(k) for k in literal.keys]
        values = [self._const_scalar_value(v) for v in literal.values]
        if None in key_consts or None in values or len(set(key_consts)) != len(key_consts):
            return None
        return literal.keys, values

    @staticmethod
    def _dict_getitem_key_receiver(iterable, key_node):
        """Name ``d`` when the call is ``sorted(d | d.keys(), key=d.__getitem__)``."""
        if (isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Attribute)
                and iterable.func.attr == "keys" and not iterable.args):
            iterable = iterable.func.value
        if (isinstance(iterable, ast.Name) and isinstance(key_node, ast.Attribute)
                and key_node.attr == "__getitem__" and isinstance(key_node.value, ast.Name)
                and key_node.value.id == iterable.id):
            return iterable.id
        return None

    def _const_element_value(self, node):
        """Constant value of a scalar or tuple-of-scalars element, else None."""
        if isinstance(node, ast.Tuple):
            members = [self._const_scalar_value(e) for e in node.elts]
            return None if None in members else tuple(members)
        return self._const_scalar_value(node)

    @staticmethod
    def _pack_min_max_key_args(call_node):
        """``min``/``max(a, b, ..., key=f)`` as ``min``/``max([a, b, ...], key=f)``,
        which CPython defines to be the same, so the key lowerings see their
        one-iterable form. A call argument is left alone: the element type of
        a list literal holding it cannot be inferred when the callee has no
        return annotation."""
        is_min_max = isinstance(call_node.func, ast.Name) and call_node.func.id in ("min", "max")
        unpackable = any(isinstance(arg, (ast.Starred, ast.Call)) for arg in call_node.args)
        only_key = [kw.arg for kw in call_node.keywords] == ["key"]
        if not is_min_max or len(call_node.args) < 2 or unpackable or not only_key:
            return call_node
        packed = ast.List(elts=call_node.args, ctx=ast.Load())
        ast.copy_location(packed, call_node.args[0])
        call = ast.Call(func=call_node.func, args=[packed], keywords=call_node.keywords)
        ast.copy_location(call, call_node)
        ast.fix_missing_locations(call)
        return call

    @staticmethod
    def _spread_min_max_tuples(call_node):
        """``min``/``max([t, u, ...])`` of tuple displays as ``min``/``max(t, u, ...)``,
        which CPython defines to be the same: the converter orders several tuples, and
        the model of the one-iterable form takes numbers and strs."""
        if not (isinstance(call_node.func, ast.Name) and call_node.func.id in ("min", "max")
                and len(call_node.args) == 1 and not call_node.keywords
                and isinstance(call_node.args[0], ast.List)):
            return call_node
        elts = call_node.args[0].elts
        if len(elts) > 1 and all(isinstance(elt, ast.Tuple) for elt in elts):
            call_node.args = elts
        return call_node

    def _lower_min_max_with_key_call(self, call_node):  # pylint: disable=too-many-return-statements,too-many-locals,too-many-branches
        """Lower min/max(iterable, key=...) for literal-list iterables with a
        constant-foldable key.

        Two key forms are supported over a list literal whose relevant values
        are constants: a one-arg ``lambda x: x[K]`` (constant index) over a
        list of tuples, and the ``abs``/``len`` builtins over a list of
        constant scalars/strings. The key is evaluated at preprocess time and
        the winning *element* (not its key) is returned, breaking ties toward
        the first occurrence (CPython semantics). Returns (prefix, expr) on
        success, or None when the pattern does not apply (caller falls back to
        the regular dispatch, which today drops the key= keyword).
        """
        if not (isinstance(call_node, ast.Call) and isinstance(call_node.func, ast.Name)
                and call_node.func.id in ("min", "max") and len(call_node.args) == 1):
            return None

        key_kw = None
        for kw in call_node.keywords:
            if kw.arg == "key":
                if key_kw is not None:
                    return None
                key_kw = kw
            elif kw.arg == "default":
                # default= is honoured by the typed _default model variants
                # added in #4360; keep it on the call so the regular dispatch
                # forwards it. It only matters for an empty iterable, which we
                # defer below.
                pass
            else:
                return None

        if key_kw is None:
            return None

        iterable_literal = self._resolve_list_literal_iterable(call_node.args[0])
        if iterable_literal is None or not iterable_literal.elts:
            # Missing literal / empty iterable — defer to the regular dispatch
            # so the empty case (default= or ValueError) is handled uniformly.
            return None

        key_values = self._eval_const_key_values(key_kw.value, iterable_literal.elts)
        if key_values is None:
            return None

        is_min = call_node.func.id == "min"
        # Pick the index whose key is the minimum / maximum, breaking ties
        # toward the first occurrence (matches CPython semantics).
        try:
            best_idx = self._select_min_max_index(key_values, is_min)
        except TypeError:
            # Mutually incomparable key values — bail to the regular dispatch
            # rather than crashing the preprocessor.
            return None

        result = copy.deepcopy(iterable_literal.elts[best_idx])
        self.ensure_all_locations(result, call_node)
        ast.fix_missing_locations(result)
        return [], result

    @staticmethod
    def _is_scannable_key(key_value):
        """True for the key shapes a scan lowering can emit.

        A single-parameter lambda is inlined, or bound to a temporary and called
        when _inlinable_key_lambda declines it; a plain name is called directly (binding one yields a symbol the callee
        resolution does not accept). Of the bound methods only ``__getitem__``
        qualifies, because it is emitted as a subscript -- a scan's own
        statements are not re-visited, so any other would be a call nothing gets
        the chance to rewrite.
        """
        if isinstance(key_value, ast.Lambda):
            return len(key_value.args.args) == 1
        if isinstance(key_value, ast.Attribute):
            return key_value.attr == "__getitem__"
        return isinstance(key_value, ast.Name)

    @staticmethod
    def _scan_key_call(key_value, bind_name, arg_expr):
        """Build one application of a scan lowering's ``key=``.

        ``d.__getitem__`` becomes a subscript rather than a call: the statements
        a lowering emits are not re-visited, so the dunder-to-operator rewrite in
        visit_Call would never reach it and the frontend would raise
        AttributeError on the method spelling.
        """
        if GeneratorMixin._inlinable_key_lambda(key_value):
            return GeneratorMixin._inline_key_lambda(key_value, arg_expr)
        if bind_name is not None:
            return ast.Call(func=ast.Name(id=bind_name, ctx=ast.Load()),
                            args=[arg_expr],
                            keywords=[])
        if isinstance(key_value, ast.Attribute) and key_value.attr == "__getitem__":
            return ast.Subscript(value=copy.deepcopy(key_value.value),
                                 slice=arg_expr,
                                 ctx=ast.Load())
        return ast.Call(func=copy.deepcopy(key_value), args=[arg_expr], keywords=[])

    @staticmethod
    def _inlinable_key_lambda(key_value):
        """A ``lambda x: body`` a scan applies by substituting its argument, a
        pure read, for ``x``. Bound and called instead, its parameter is typed
        before the scan's temporaries exist and defaults to double (#7745).
        """
        if not isinstance(key_value, ast.Lambda):
            return False
        args = key_value.args
        if len(args.args) != 1 or any((args.posonlyargs, args.kwonlyargs, args.vararg, args.kwarg,
                                       args.defaults, args.kw_defaults)):
            return False
        rebinding = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                     ast.NamedExpr)
        return not any(isinstance(node, rebinding) for node in ast.walk(key_value.body))

    # Builtin keys and the dunder each dispatches to on a user class.
    _BUILTIN_KEY_DUNDERS = {"len": "__len__", "abs": "__abs__"}

    @classmethod
    def _scan_unobservable_builtin_keys(cls, module_node):
        """Builtin keys a scan may re-apply: unbound in the module, and no class
        it can see defines their dunder, so a call has no side effect. A module
        importing anything but ``typing`` may receive such a class, and is
        excluded outright."""
        bound, dunders = set(), set()
        for n in ast.walk(module_node):
            if isinstance(n, ast.Import) or (isinstance(n, ast.ImportFrom)
                                             and n.module != "typing"):
                return frozenset()
            bound.update(cls._names_bound_by(n))
            if isinstance(n, ast.ClassDef):
                dunders.update(m.name for m in n.body if isinstance(m, ast.FunctionDef))
        return frozenset(name for name, dunder in cls._BUILTIN_KEY_DUNDERS.items()
                         if name not in bound and dunder not in dunders)

    @classmethod
    def _scan_closed_lambda_bindings(cls, module_node):
        """Names the module binds exactly once, to a one-parameter lambda whose
        body reads nothing but that parameter: inlining such a body wherever the
        name is used cannot capture a different variable."""
        counts, lambdas = {}, {}
        for n in ast.walk(module_node):
            for name in cls._names_bound_by(n):
                counts[name] = counts.get(name, 0) + 1
            if (isinstance(n, ast.Assign) and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Lambda)
                    and cls._inlinable_key_lambda(n.value)):
                param = n.value.args.args[0].arg
                if all(m.id == param for m in ast.walk(n.value.body) if isinstance(m, ast.Name)):
                    lambdas[n.targets[0].id] = n.value
        return {name: lam for name, lam in lambdas.items() if counts.get(name) == 1}

    def _resolve_lambda_key_name(self, key_kw):
        """``key=k`` for a name _scan_closed_lambda_bindings recorded, as the
        lambda itself: called through the name, the scan's call resolves ``k``
        as a function symbol and aborts conversion."""
        if not isinstance(key_kw.value, ast.Name):
            return key_kw
        lam = self._closed_lambda_bindings.get(key_kw.value.id)
        if lam is None:
            return key_kw
        return ast.keyword(arg=key_kw.arg,
                           value=ast.copy_location(copy.deepcopy(lam), key_kw.value))

    @staticmethod
    def _binds_key(key_value):
        """Whether a scan binds its key lambda to a name before applying it."""
        return isinstance(key_value,
                          ast.Lambda) and not GeneratorMixin._inlinable_key_lambda(key_value)

    @staticmethod
    def _inline_key_lambda(key_value, arg_expr):
        """The body of @p key_value with its parameter replaced by @p arg_expr."""
        param = key_value.args.args[0].arg

        class _Substitute(ast.NodeTransformer):

            def visit_Name(self, node):
                if node.id == param and isinstance(node.ctx, ast.Load):
                    return ast.copy_location(copy.deepcopy(arg_expr), node)
                return node

        return _Substitute().visit(copy.deepcopy(key_value.body))

    @staticmethod
    def _single_key_keyword(call_node, allowed=()):
        """The call's one ``key=`` keyword, None when it has none or a keyword
        outside ``key`` and ``allowed``."""
        key_kw = None
        for kw in call_node.keywords:
            if kw.arg == "key" and key_kw is None:
                key_kw = kw
            elif kw.arg not in allowed:
                return None
        return key_kw

    @staticmethod
    def _keyword_value(call_node, name):
        return next((kw.value for kw in call_node.keywords if kw.arg == name), None)

    @staticmethod
    def _sorted_reverse(call_node):
        """The ``reverse=`` value of a ``sorted`` call, ``False`` when absent."""
        for kw in call_node.keywords:
            if kw.arg == "reverse":
                return kw.value
        return ast.Constant(value=False)

    @staticmethod
    def _is_bool_constant(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, bool)

    @staticmethod
    def _literal_contains_tuple(literal):
        return any(isinstance(elt, ast.Tuple) for elt in literal.elts)

    def _const_scalar_list_literal(self, literal):
        return all(self._const_scalar_value(elt) is not None for elt in literal.elts)

    def _sorted_scan_key_supported(self, key_value, literal):
        if isinstance(key_value, ast.Attribute):
            return False
        if literal is not None and self._literal_contains_tuple(literal):
            return False
        return True

    def _scan_key_argument(self, call_node, func_names):
        """Return the ``key=`` keyword a scan lowering should apply, else None.

        Rejects anything the scans cannot lower: a call that is not
        ``<name>(iterable, key=...)``, a second keyword, a multi-parameter
        lambda, and a key that is not a lambda, a plain name or a bound method
        (see _lower_min_max_key_scan for why). An all-constant list
        literal is rejected too: the constant fold above owns that case and
        declined only because the key values are mutually incomparable, which
        the regular dispatch reports as a mixed-element-type error -- scanning
        instead would bury that behind a vaguer one.
        """
        if not (isinstance(call_node, ast.Call) and isinstance(call_node.func, ast.Name)
                and call_node.func.id in func_names and len(call_node.args) == 1):
            return None

        key_kw = self._single_key_keyword(call_node, ("reverse", ) if "sorted" in func_names else
                                          ("default", ))
        if key_kw is None:
            return None
        key_kw = self._resolve_lambda_key_name(key_kw)

        if not self._is_scannable_key(key_kw.value):
            return None

        literal = self._resolve_list_literal_iterable(call_node.args[0])
        if call_node.func.id == "sorted" and not self._sorted_scan_key_supported(
                key_kw.value, literal):
            return None
        # The constant fold owns a non-empty constant literal unless reverse=
        # is only known at run time.
        if (literal is not None and literal.elts and self._const_scalar_list_literal(literal)
                and self._is_bool_constant(self._sorted_reverse(call_node))):
            return None
        return key_kw

    def _key_indexes_element(self, key_value):
        """True when applying ``key_value`` indexes the element it is given.

        A key bound by assignment rather than by a def reads as not indexing,
        so such a call is still lowered to a scan.
        """
        if isinstance(key_value, ast.Lambda):
            return self.indexes_name(key_value.body, key_value.args.args[0].arg)
        return isinstance(key_value, ast.Name) and key_value.id in self._param_subscripting_funcs

    def _is_scan_supported(self, iterable_expr, key_value):
        """True when a sort scan lowers to operations the frontend models.

        The scan copies the iterable with a full slice and applies the key to
        each element, and two shapes exceed what the frontend models: copying a
        dict view does not terminate at the default unwind, and an element the
        key indexes raises a spurious IndexError. A key reading a dict entry
        by a string constant is scanned. Declining leaves
        reject_unfoldable_key to report the unsupported key, which beats a hang
        or a wrong verdict.
        """
        if (isinstance(iterable_expr, ast.Call) and isinstance(iterable_expr.func, ast.Attribute)
                and iterable_expr.func.attr in ("keys", "values", "items")):
            return False
        return not self._key_indexes_element(key_value)

    def _lower_sorted_key_iterable(self, call_node):
        """Lower a key'd ``sorted()`` standing where an iterable is expected.

        Applies the same order as the expression rewriter -- constant fold
        first, scan for what it could not fold -- on behalf of the loop
        lowering, which builds its iterable assignment after that rewriter has
        already run.
        """
        for lower in (self._lower_sorted_with_key_call, self._lower_sorted_key_scan):
            lowered = lower(call_node)
            if lowered is not None:
                return lowered
        return None

    def _lower_sorted_key_scan(self, call_node):
        """Lower ``sorted(iterable, key=f)`` to an explicit insertion sort.

        Only reached once ``_lower_sorted_with_key_call`` has declined, i.e. the
        iterable or the key is not constant-foldable. The runtime sort model
        takes no key parameter, so without this the key is dropped and the call
        answers by natural order. Returns ``(prefix_statements, expr)``, or None
        when the shape does not apply.

        Insertion sort with a strict ``>`` is stable, as CPython's sort is. The
        key is applied once per element, in order, into a parallel list the sort
        moves with the elements: CPython calls it exactly that way, and an impure
        key re-applied in the shift loop was observable. A builtin key whose call
        has no side effect is re-applied instead, since the second list costs the
        solver several times the sort itself (humaneval_149). The working list is
        copied with a full slice rather than ``list(iterable)``, which aliases
        its argument -- sorting through the alias would mutate the caller's
        list, and ``sorted`` must not.
        """
        key_kw = self._scan_key_argument(call_node, ("sorted", ))
        if key_kw is None or not self._is_scan_supported(call_node.args[0], key_kw.value):
            return None

        n = self.minmax_key_counter
        self.minmax_key_counter += 1
        key_fn = f"ESBMC_srckey_{n}"
        out = f"ESBMC_srt_{n}"
        i = f"ESBMC_srti_{n}"
        j = f"ESBMC_srtj_{n}"
        cur = f"ESBMC_srtc_{n}"
        cur_key = f"ESBMC_srtck_{n}"
        keys = f"ESBMC_srtk_{n}"
        rev = f"ESBMC_srtr_{n}"

        def num(value):
            return ast.Constant(value=value)

        def add(left, right):
            return ast.BinOp(left=left, op=ast.Add(), right=right)

        def sub(left, right):
            return ast.BinOp(left=left, op=ast.Sub(), right=right)

        def at(index_expr, ctx=None, name=out):
            return ast.Subscript(value=load(name), slice=index_expr, ctx=ctx or ast.Load())

        bind_key = self._binds_key(key_kw.value)

        def call_key(arg_expr):
            return self._scan_key_call(key_kw.value, key_fn if bind_key else None, arg_expr)

        def length(name):
            return ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[load(name)], keywords=[])

        once = not (isinstance(key_kw.value, ast.Name)
                    and key_kw.value.id in self._unobservable_builtin_keys)

        def key_at(index_expr):
            return at(index_expr, name=keys) if once else call_key(at(index_expr))

        def move(dst_index, src_value, name):
            return ast.Assign(targets=[at(dst_index, ast.Store(), name)], value=src_value)

        def move_key(dst_index, src_value):
            return [move(dst_index, src_value, keys)] if once else []

        fill_keys = ast.While(
            test=ast.Compare(left=load(i), ops=[ast.Lt()], comparators=[length(out)]),
            body=[
                ast.Expr(value=ast.Call(func=ast.Attribute(
                    value=load(keys), attr="append", ctx=ast.Load()),
                                        args=[call_key(at(load(i)))],
                                        keywords=[])),
                store(i, add(load(i), num(1))),
            ],
            orelse=[],
        )

        # reverse=True sorts as if each comparison were reversed, so equal
        # keys keep their order there too.
        reverse = self._sorted_reverse(call_node)

        def out_of_order(op):
            return ast.Compare(left=key_at(load(j)), ops=[op], comparators=[load(cur_key)])

        if self._is_bool_constant(reverse):
            shifts = out_of_order(ast.Lt() if reverse.value else ast.Gt())
        else:
            shifts = ast.IfExp(test=load(rev),
                               body=out_of_order(ast.Lt()),
                               orelse=out_of_order(ast.Gt()))
        shift = ast.While(
            test=ast.BoolOp(op=ast.And(),
                            values=[
                                ast.Compare(left=load(j), ops=[ast.GtE()], comparators=[num(0)]),
                                shifts,
                            ]),
            body=[
                move(add(load(j), num(1)), at(load(j)), out),
                *move_key(add(load(j), num(1)), at(load(j), name=keys)),
                store(j, sub(load(j), num(1))),
            ],
            orelse=[],
        )

        outer = ast.While(
            test=ast.Compare(left=load(i), ops=[ast.Lt()], comparators=[length(out)]),
            body=[
                store(cur, at(load(i))),
                store(cur_key,
                      at(load(i), name=keys) if once else call_key(load(cur))),
                store(j, sub(load(i), num(1))),
                shift,
                move(add(load(j), num(1)), load(cur), out),
                *move_key(add(load(j), num(1)), load(cur_key)),
                store(i, add(load(i), num(1))),
            ],
            orelse=[],
        )

        # A full slice copies; list(iterable) aliases (see the docstring). The
        # iterable is sliced in place rather than bound to a temporary first:
        # a dict view carries its element types on the member expression, and
        # binding it to a name loses them before the slice can copy them.
        whole_slice = ast.Subscript(
            value=copy.deepcopy(call_node.args[0]),
            slice=ast.Slice(lower=None, upper=None, step=None),
            ctx=ast.Load(),
        )

        prefix = []
        if bind_key:
            prefix.append(store(key_fn, copy.deepcopy(key_kw.value)))
        prefix.append(store(out, whole_slice))
        if not self._is_bool_constant(reverse):
            # Evaluated once, before the key runs, as CPython evaluates the
            # call's arguments.
            prefix.append(store(rev, copy.deepcopy(reverse)))
        if once:
            prefix += [store(keys, ast.List(elts=[], ctx=ast.Load())), store(i, num(0)), fill_keys]
        prefix += [store(i, num(1)), outer]

        result = load(out)
        for node in prefix + [result]:
            self.ensure_all_locations(node, call_node)
            ast.fix_missing_locations(node)
        return prefix, result

    def _lower_min_max_key_scan(self, call_node):
        """Lower ``min``/``max(iterable, key=f)`` to an explicit linear scan.

        Only reached once ``_lower_min_max_with_key_call`` has declined, i.e. the
        iterable or the key is not constant-foldable. The runtime model takes no
        key parameter, so without this the key is dropped and the call answers by
        natural order. Returns ``(prefix_statements, expr)``, or None when the
        shape does not apply.

        Ties keep the first occurrence, matching CPython. An empty iterable
        raises IndexError here where CPython raises ValueError.
        """
        # A lambda _binds_key declines to inline is bound to a name first (an
        # inline lambda argument is not resolved as a callee); a plain name is
        # called directly, since a function alias assignment does not produce a
        # callable symbol.
        key_kw = self._scan_key_argument(call_node, ("min", "max"))
        if key_kw is None:
            return None

        n = self.minmax_key_counter
        self.minmax_key_counter += 1
        seq = f"ESBMC_mmseq_{n}"
        key_fn = f"ESBMC_mmkey_{n}"
        best = f"ESBMC_mmbest_{n}"
        best_key = f"ESBMC_mmbestk_{n}"
        idx = f"ESBMC_mmi_{n}"
        cur = f"ESBMC_mmcur_{n}"
        cur_key = f"ESBMC_mmcurk_{n}"
        default_name = f"ESBMC_mmdef_{n}"

        bind_key = self._binds_key(key_kw.value)

        def call_key(arg_name):
            return self._scan_key_call(key_kw.value, key_fn if bind_key else None, load(arg_name))

        def at(index_expr):
            return ast.Subscript(value=load(seq), slice=index_expr, ctx=ast.Load())

        # max keeps a strictly greater key, min a strictly smaller one, so the
        # first occurrence wins a tie either way.
        better = ast.Gt() if call_node.func.id == "max" else ast.Lt()

        loop_body = [
            store(cur, at(load(idx))),
            store(cur_key, call_key(cur)),
            ast.If(
                test=ast.Compare(left=load(cur_key), ops=[better], comparators=[load(best_key)]),
                body=[store(best, load(cur)),
                      store(best_key, load(cur_key))],
                orelse=[],
            ),
            store(idx, ast.BinOp(left=load(idx), op=ast.Add(), right=ast.Constant(value=1))),
        ]

        prefix = [store(seq, copy.deepcopy(call_node.args[0]))]
        if bind_key:
            prefix.append(store(key_fn, copy.deepcopy(key_kw.value)))
        default = self._keyword_value(call_node, "default")
        if default is not None:
            # Evaluated with the other arguments, before the key runs.
            prefix.append(store(default_name, copy.deepcopy(default)))
        scan = [
            store(best, at(ast.Constant(value=0))),
            store(best_key, call_key(best)),
            store(idx, ast.Constant(value=1)),
            ast.While(
                test=ast.Compare(
                    left=load(idx),
                    ops=[ast.Lt()],
                    comparators=[
                        ast.Call(func=ast.Name(id="len", ctx=ast.Load()),
                                 args=[load(seq)],
                                 keywords=[])
                    ],
                ),
                body=loop_body,
                orelse=[],
            ),
        ]
        if default is None:
            prefix += scan
        else:
            empty = ast.Compare(left=ast.Call(func=ast.Name(id="len", ctx=ast.Load()),
                                              args=[load(seq)],
                                              keywords=[]),
                                ops=[ast.Eq()],
                                comparators=[ast.Constant(value=0)])
            prefix.append(ast.If(test=empty, body=[store(best, load(default_name))], orelse=scan))

        result = load(best)
        for node in prefix + [result]:
            self.ensure_all_locations(node, call_node)
            ast.fix_missing_locations(node)
        return prefix, result

    def _eval_const_key_values(self, key_node, elts):
        """Return the list of constant key values for `key=` applied to each
        element, or None when the key form or elements are not constant-
        foldable. See ``_eval_const_key_value`` for the supported key forms."""
        values = []
        for elt in elts:
            value = self._eval_const_key_value(key_node, elt)
            if value is None:
                return None
            values.append(value)
        return values

    def _eval_const_key_value(self, key_node, element):
        """Evaluate a constant-foldable ``key=`` argument over one constant list
        element, returning the key's Python value or None when not foldable.

        ``element`` is the element's AST node (a constant scalar, a unary +/-
        over one, or a tuple of such constants). ``key_node`` is either a
        one-parameter ``lambda`` whose body is built from the parameter, numeric
        constants, unary +/-, binary arithmetic, a constant subscript ``p[K]``,
        and the ``abs``/``len`` builtins; or the bare ``abs``/``len`` builtin
        name. None means "leave the key unapplied" (the caller's existing
        fallback), so a value of None is never treated as a foldable key."""
        if isinstance(key_node, ast.Lambda):
            if len(key_node.args.args) != 1:
                return None
            return self._eval_key_body(key_node.body, key_node.args.args[0].arg, element)
        if isinstance(key_node, ast.Name) and key_node.id in self._single_return_funcs:
            param, body = self._single_return_funcs[key_node.id]
            return self._eval_key_body(body, param, element)
        # Matched by name: assumes abs/len are the builtins (ESBMC does not model
        # user code shadowing them, consistent with the rest of the frontend).
        if isinstance(key_node, ast.Name) and key_node.id in ("abs", "len"):
            return self._apply_builtin(key_node.id, self._const_scalar_value(element))
        return None

    def _eval_key_body(self, node, param, element):
        """Evaluate a lambda key body for the parameter bound to ``element``."""
        if isinstance(node, ast.Name):
            return self._const_scalar_value(element) if node.id == param else None
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp):
            value = self._eval_key_body(node.operand, param, element)
            if value is None:
                return None
            try:
                if isinstance(node.op, ast.USub):
                    return -value
                if isinstance(node.op, ast.UAdd):
                    return +value
            except TypeError:
                return None
            return None
        if isinstance(node, ast.BinOp):
            left = self._eval_key_body(node.left, param, element)
            right = self._eval_key_body(node.right, param, element)
            if left is None or right is None:
                return None
            return self._apply_arith(node.op, left, right)
        index = self._param_subscript_index(node, param)
        if index is not None:
            if not (isinstance(element, ast.Tuple) and index < len(element.elts)):
                return None
            return self._const_scalar_value(element.elts[index])
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("abs", "len") and len(node.args) == 1 and not node.keywords):
            return self._apply_builtin(node.func.id,
                                       self._eval_key_body(node.args[0], param, element))
        return self._const_dict_entry(node, param, element)

    def _const_dict_entry(self, node, param, element):
        """Constant value of ``param["k"]`` over a dict literal of constants, else None."""
        if not (isinstance(element, ast.Dict) and isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name) and node.value.id == param
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
            return None
        keys = [None if k is None else self._const_scalar_value(k) for k in element.keys]
        values = [self._const_element_value(v) for v in element.values]
        if None in keys or None in values or node.slice.value not in keys:
            return None
        return dict(zip(keys, values))[node.slice.value]

    @staticmethod
    def _param_subscript_index(node, param):
        """Return the constant non-negative index of ``param[K]``, or None when
        ``node`` is not a constant subscript on the lambda parameter ``param``."""
        if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == param):
            return None
        if not (isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int)
                and node.slice.value >= 0):
            return None
        return node.slice.value

    @staticmethod
    def _apply_builtin(name, value):
        if value is None:
            return None
        try:
            return abs(value) if name == "abs" else len(value)
        except TypeError:
            return None

    @staticmethod
    def _apply_arith(op, left, right):
        try:
            if isinstance(op, ast.Add):
                return left + right
            if isinstance(op, ast.Sub):
                return left - right
            if isinstance(op, ast.Mult):
                return left * right
            if isinstance(op, ast.Mod):
                return left % right
            if isinstance(op, ast.FloorDiv):
                return left // right
            if isinstance(op, ast.Div):
                return left / right
            if isinstance(op, ast.Pow):
                return left**right
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        return None

    @staticmethod
    def _const_scalar_value(node):
        """Return the constant value of a literal `node`, handling unary +/-
        over a numeric constant (Python parses ``-5`` as UnaryOp(USub, 5)), or
        None when the node is not a constant literal."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            if isinstance(node.op, ast.USub):
                try:
                    return -node.operand.value
                except TypeError:
                    return None
            if isinstance(node.op, ast.UAdd):
                return node.operand.value
        return None

    def _lower_tuple_sorted_pair_call(self, call_node):  # pylint: disable=too-many-statements,too-many-locals,too-many-branches
        """Lower tuple(sorted([a, b])) to a conditional pair assignment.

        Instead of ``(a, b) if a <= b else (b, a)`` (which ESBMC encodes as a
        pointer to a temporary struct — a known crash pattern), we emit:

            _lo = a if a <= b else b
            _hi = b if a <= b else a
            (_lo, _hi)

        The result is a 2-tuple whose elements are plain scalar variables.
        ESBMC can handle named-scalar tuple construction without the
        pointer-to-temporary issue.
        """
        if not (isinstance(call_node, ast.Call) and isinstance(call_node.func, ast.Name)
                and call_node.func.id == "tuple" and len(call_node.args) == 1
                and not call_node.keywords):
            return None

        sorted_call = call_node.args[0]
        if not (isinstance(sorted_call, ast.Call) and isinstance(sorted_call.func, ast.Name)
                and sorted_call.func.id == "sorted" and len(sorted_call.args) == 1
                and not sorted_call.keywords):
            return None

        iterable = sorted_call.args[0]
        if not (isinstance(iterable, ast.List) and len(iterable.elts) == 2):
            return None

        left = iterable.elts[0]
        right = iterable.elts[1]

        # Avoid duplicating side effects by only rewriting pure expressions.
        if not (self._is_pure_assert_expr(left) and self._is_pure_assert_expr(right)):
            return None

        # Produce scalar temporaries and fill them via an explicit if/else
        # (instead of IfExp) to avoid irep2 branch-type mismatches.
        counter = self.listcomp_counter
        self.listcomp_counter += 1
        lo_name = f"ESBMC_sorted_lo_{counter}"
        hi_name = f"ESBMC_sorted_hi_{counter}"

        cond = ast.Compare(
            left=copy.deepcopy(left),
            ops=[ast.LtE()],
            comparators=[copy.deepcopy(right)],
        )
        ast.copy_location(cond, call_node)
        ast.fix_missing_locations(cond)

        # Try to determine the element type so ESBMC can type the temporaries
        # correctly (e.g. float instead of void*).
        def _infer_scalar_type(node):
            if isinstance(node, ast.Constant):
                return type(node.value).__name__
            if isinstance(node, ast.Name):
                ann = self.variable_annotations.get(node.id)
                if ann is not None and isinstance(ann, ast.Name):
                    return ann.id
            return None

        elem_type = _infer_scalar_type(left) or _infer_scalar_type(right)
        if elem_type not in {"int", "float", "bool"}:
            elem_type = None

        lo_store = ast.Name(id=lo_name, ctx=ast.Store())
        ast.copy_location(lo_store, call_node)
        if elem_type:
            lo_assign = ast.AnnAssign(
                target=lo_store,
                annotation=ast.Name(id=elem_type, ctx=ast.Load()),
                value=copy.deepcopy(left),
                simple=1,
            )
        else:
            lo_assign = ast.Assign(targets=[lo_store], value=copy.deepcopy(left), type_comment=None)
        ast.copy_location(lo_assign, call_node)
        ast.fix_missing_locations(lo_assign)

        hi_store = ast.Name(id=hi_name, ctx=ast.Store())
        ast.copy_location(hi_store, call_node)
        if elem_type:
            hi_assign = ast.AnnAssign(
                target=hi_store,
                annotation=ast.Name(id=elem_type, ctx=ast.Load()),
                value=copy.deepcopy(right),
                simple=1,
            )
        else:
            hi_assign = ast.Assign(targets=[hi_store],
                                   value=copy.deepcopy(right),
                                   type_comment=None)
        ast.copy_location(hi_assign, call_node)
        ast.fix_missing_locations(hi_assign)

        then_lo = ast.Assign(
            targets=[ast.Name(id=lo_name, ctx=ast.Store())],
            value=copy.deepcopy(left),
            type_comment=None,
        )
        then_hi = ast.Assign(
            targets=[ast.Name(id=hi_name, ctx=ast.Store())],
            value=copy.deepcopy(right),
            type_comment=None,
        )
        else_lo = ast.Assign(
            targets=[ast.Name(id=lo_name, ctx=ast.Store())],
            value=copy.deepcopy(right),
            type_comment=None,
        )
        else_hi = ast.Assign(
            targets=[ast.Name(id=hi_name, ctx=ast.Store())],
            value=copy.deepcopy(left),
            type_comment=None,
        )
        for stmt in (then_lo, then_hi, else_lo, else_hi):
            ast.copy_location(stmt, call_node)
            ast.fix_missing_locations(stmt)

        cond_stmt = ast.If(test=copy.deepcopy(cond),
                           body=[then_lo, then_hi],
                           orelse=[else_lo, else_hi])
        ast.copy_location(cond_stmt, call_node)
        ast.fix_missing_locations(cond_stmt)

        result_tuple = ast.Tuple(
            elts=[
                ast.Name(id=lo_name, ctx=ast.Load()),
                ast.Name(id=hi_name, ctx=ast.Load()),
            ],
            ctx=ast.Load(),
        )
        self.ensure_all_locations(result_tuple, call_node)
        ast.fix_missing_locations(result_tuple)

        return [lo_assign, hi_assign, cond_stmt], result_tuple

    def _maybe_rewrite_list_sort_with_key(self, expr_node):
        """If expr_node is `name.sort(key=lambda ...)` (with optional reverse=),
        rewrite to `name = sorted(name, key=..., reverse=...)`. Returns the
        replacement Assign, or None when the pattern does not apply."""
        call = expr_node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "sort" and isinstance(call.func.value, ast.Name)
                and not call.args):
            return None
        has_key = any(kw.arg == "key" for kw in call.keywords)
        if not has_key:
            return None  # plain reverse= keeps today's path
        target_name = call.func.value.id
        sorted_call = ast.Call(
            func=ast.Name(id="sorted", ctx=ast.Load()),
            args=[ast.Name(id=target_name, ctx=ast.Load())],
            keywords=[copy.deepcopy(kw) for kw in call.keywords],
        )
        assign = ast.Assign(
            targets=[ast.Name(id=target_name, ctx=ast.Store())],
            value=sorted_call,
        )
        ast.copy_location(sorted_call, expr_node)
        ast.copy_location(assign, expr_node)
        ast.fix_missing_locations(assign)
        return self.visit(assign)

    def _lower_assert_eq_literal(self, test_node, source_node):
        # Disabled by default: this optimization introduced broad semantic/type
        # inference drift across regression suites. Keep original assert shape
        # unless explicitly enabled for focused experiments.
        if not getattr(self, "_enable_assert_eq_literal_lowering", False):
            return [], test_node

        if not (isinstance(test_node, ast.Compare) and len(test_node.ops) == 1
                and isinstance(test_node.ops[0], ast.Eq) and len(test_node.comparators) == 1):
            return [], test_node

        left = test_node.left
        right = test_node.comparators[0]
        left = self._resolve_known_literal_expr(left)
        right = self._resolve_known_literal_expr(right)

        if self._is_assert_literal_shape(left) and self._is_assert_literal_shape(right):
            try:
                result = ast.literal_eval(left) == ast.literal_eval(right)
                return [], ast.Constant(value=result)
            except (ValueError, SyntaxError, TypeError):
                pass

        literal_node = None
        expr_node = None
        if self._is_assert_literal_shape(right) and self._is_pure_assert_expr(left):
            literal_node = right
            expr_node = left
        elif self._is_assert_literal_shape(left) and self._is_pure_assert_expr(right):
            literal_node = left
            expr_node = right
        else:
            return [], test_node

        # String equality lowering through a synthetic temporary has shown
        # semantic drift on dataclass attribute reads; keep native equality.
        if isinstance(literal_node, ast.Constant) and isinstance(literal_node.value, str):
            return [], test_node

        # Keep non-trivial expressions untouched to avoid semantic/runtime drift
        # (e.g. subscripts/attributes that may involve model-specific lowering).
        if not isinstance(expr_node, ast.Name):
            return [], test_node

        tmp_name = f"__esbmc_assert_eq_tmp_{self._assert_eq_counter}"
        self._assert_eq_counter += 1
        tmp_assign = ast.Assign(
            targets=[ast.Name(id=tmp_name, ctx=ast.Store())],
            value=copy.deepcopy(expr_node),
        )
        self.ensure_all_locations(tmp_assign, source_node)

        tmp_load = ast.Name(id=tmp_name, ctx=ast.Load())
        checks = self._build_assert_literal_checks(tmp_load, literal_node, source_node)
        if not checks:
            return [], test_node
        if len(checks) == 1:
            new_test = checks[0]
        else:
            new_test = ast.BoolOp(op=ast.And(), values=checks)
            self.ensure_all_locations(new_test, source_node)
        ast.fix_missing_locations(new_test)
        return [tmp_assign], new_test

    def _try_lower_expr_tuple_literal_eq(self, expr_side, tuple_side, source_node):
        """Lower ``expr == (c0, c1, ...)`` where *expr* is not a bare Name.

        Instead of a struct-to-struct equality (which requires identical Z3
        sorts and fails when the function-return struct type differs from the
        literal tuple struct type), we compare each element individually:

            _t = expr
            assert len(_t) == n and _t[0] == c0 and _t[1] == c1 and ...

        A constant index of a tuple is a struct member access (``element_0``,
        ``element_1``, ...), so each element carries its own type (e.g.
        ``double_floatbv``), and element-wise scalar comparisons avoid the
        struct-sort mismatch entirely. The length comes first: an ``expr`` of
        another length fails the assertion, as in CPython, and its elements
        are not read.

        Returns ``(prefix_stmts, new_test)`` when the pattern matches, or
        ``(None, None)`` when it does not.  Only applies when *tuple_side* is a
        tuple literal whose elements are all ``_is_assert_literal_shape`` values
        and *expr_side* is not already a ``Name``.
        """
        if isinstance(expr_side, ast.Name):
            return None, None
        if not isinstance(tuple_side, ast.Tuple) or not tuple_side.elts:
            return None, None
        if not all(self._is_assert_literal_shape(e) for e in tuple_side.elts):
            return None, None

        counter = self.listcomp_counter
        self.listcomp_counter += 1
        whole_name = f"ESBMC_assert_unpack_{counter}"

        whole_assign = ast.Assign(
            targets=[ast.Name(id=whole_name, ctx=ast.Store())],
            value=copy.deepcopy(expr_side),
            type_comment=None,
        )
        ast.copy_location(whole_assign, source_node)
        ast.fix_missing_locations(whole_assign)

        # len(_t) == n and _t[0] == c0 and _t[1] == c1 ...
        length = ast.Call(func=ast.Name(id="len", ctx=ast.Load()),
                          args=[ast.Name(id=whole_name, ctx=ast.Load())],
                          keywords=[])
        checks = [
            ast.Compare(left=length,
                        ops=[ast.Eq()],
                        comparators=[ast.Constant(value=len(tuple_side.elts))])
        ]
        for i, elt in enumerate(tuple_side.elts):
            checks.append(
                ast.Compare(
                    left=ast.Subscript(value=ast.Name(id=whole_name, ctx=ast.Load()),
                                       slice=ast.Constant(value=i),
                                       ctx=ast.Load()),
                    ops=[ast.Eq()],
                    comparators=[copy.deepcopy(elt)],
                ))
        new_test = ast.BoolOp(op=ast.And(), values=checks)
        ast.copy_location(new_test, source_node)
        ast.fix_missing_locations(new_test)

        return [whole_assign], new_test

    def _is_assert_literal_shape(self, node):
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (str, int, float, bool, type(None)))
        if isinstance(node, (ast.List, ast.Tuple)):
            return all(self._is_assert_literal_shape(elt) for elt in node.elts)
        return False

    def _resolve_known_literal_expr(self, node):
        if isinstance(node, ast.Name) and node.id in self._known_literal_values:
            return copy.deepcopy(self._known_literal_values[node.id])

        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id in self._known_literal_values
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int)):
            base = self._known_literal_values[node.value.id]
            idx = node.slice.value
            if isinstance(base, (ast.List, ast.Tuple)) and 0 <= idx < len(base.elts):
                return copy.deepcopy(base.elts[idx])

        return node

    def _is_pure_assert_expr(self, node):
        if isinstance(node, ast.Name):
            return True
        if isinstance(node, ast.Attribute):
            return self._is_pure_assert_expr(node.value)
        if isinstance(node, ast.Subscript):
            return self._is_pure_assert_expr(node.value) and self._is_assert_literal_shape(
                node.slice)
        return isinstance(node, (ast.List, ast.Tuple)) and all(
            self._is_pure_assert_expr(elt) or self._is_assert_literal_shape(elt)
            for elt in node.elts)

    def _build_assert_literal_checks(self, actual_expr, literal_node, source_node):
        if isinstance(literal_node, ast.Constant):
            if isinstance(literal_node.value, str):
                cmp_node = ast.Compare(
                    left=copy.deepcopy(actual_expr),
                    ops=[ast.Eq()],
                    comparators=[copy.deepcopy(literal_node)],
                )
                self.ensure_all_locations(cmp_node, source_node)
                return [cmp_node]
            cmp_node = ast.Compare(
                left=copy.deepcopy(actual_expr),
                ops=[ast.Eq()],
                comparators=[copy.deepcopy(literal_node)],
            )
            self.ensure_all_locations(cmp_node, source_node)
            return [cmp_node]

        if not isinstance(literal_node, (ast.List, ast.Tuple)):
            return None

        checks = [
            ast.Compare(
                left=ast.Call(
                    func=self.create_name_node("len", ast.Load(), source_node),
                    args=[copy.deepcopy(actual_expr)],
                    keywords=[],
                ),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=len(literal_node.elts))],
            )
        ]
        self.ensure_all_locations(checks[0], source_node)

        for idx, elt in enumerate(literal_node.elts):
            sub = ast.Subscript(
                value=copy.deepcopy(actual_expr),
                slice=ast.Constant(value=idx),
                ctx=ast.Load(),
            )
            self.ensure_all_locations(sub, source_node)
            sub_checks = self._build_assert_literal_checks(sub, elt, source_node)
            if sub_checks is None:
                return None
            checks.extend(sub_checks)
        return checks

    def _hoist_generator_inits(self, body, template_node):
        """
        Scan a loop body, and the try bodies in it, for direct
        `var = next(gen_var)` assignments.
        For each normal generator whose outer_init hasn't been emitted yet,
        deep-copy the outer_init statements and return them (to be placed
        before the loop), and mark the generator as initialized so that
        _inline_next_call won't re-emit them inside the loop body.
        """

        pre_stmts = []
        for stmt in body:
            if isinstance(stmt, ast.Try):
                pre_stmts += self._hoist_generator_inits(stmt.body, template_node)
            if not isinstance(stmt, ast.Assign):
                continue
            info = self._find_generator_next_call(stmt.value)
            if info is None:
                continue
            gen_var, func_name = info
            if func_name in self.early_return_generator_funcs:
                continue
            if gen_var in self.generator_emitted_init or gen_var in self._gen_dynamic:
                continue
            body_stmts = self.generator_func_defs.get(func_name)
            if body_stmts is None:
                continue
            outer_init, _ = self._collect_yields(body_stmts)
            for s in self._generator_setup(gen_var, outer_init):
                self.ensure_all_locations(s, template_node)
                ast.fix_missing_locations(s)
                pre_stmts.append(s)
        return pre_stmts

    def _generator_setup(self, gen_var, outer_init):
        """Copies of the parameter bindings and setup that run before the first
        yield of `gen_var`, marked as emitted."""
        self.generator_emitted_init.add(gen_var)
        return [copy.deepcopy(s) for s in self._gen_param_bindings.get(gen_var, []) + outer_init]

    def _get_dict_expr_from_items_call(self, call_node):
        """If call_node is d.items() on a known dict, return the dict expression. Else None."""
        if not (isinstance(call_node, ast.Call) and isinstance(call_node.func, ast.Attribute)
                and call_node.func.attr == "items" and not call_node.args
                and not getattr(call_node, "keywords", [])):
            return None
        base = call_node.func.value
        if isinstance(base, ast.Name):
            known_type = self.known_variable_types.get(base.id)
            if known_type is not None and known_type != "dict":
                return None
        return base

    @staticmethod
    def _items_call_as_written(node):
        """The call that _maybe_rewrite_dict_items_call() made @p node from, or @p node."""
        return getattr(node, "_esbmc_items_of", node)

    def _get_items_dict_expr(self, node, wrappers):
        """Return (dict_expr, wrapper) if node is W(X) where W in `wrappers` and X is a dict_items source.

        Returns (None, None) on no match. The wrapper name lets the caller
        apply soundness checks that depend on which wrapper is in use
        (list/sorted/set differ in ordering semantics). ``sorted(list(...))``
        folds to ``sorted(...)`` (list() is identity on a view) so the
        cascade matches both idioms.
        """
        node = self._items_call_as_written(node)
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id
                in wrappers and len(node.args) == 1 and not getattr(node, "keywords", [])):
            return None, None
        wrapper = node.func.id
        arg = self._items_call_as_written(node.args[0])
        if wrapper == "sorted":
            if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name)
                    and arg.func.id == "list" and len(arg.args) == 1
                    and not getattr(arg, "keywords", [])):
                arg = arg.args[0]
        if isinstance(arg, ast.Name) and arg.id in self.dict_items_vars:
            return self.dict_items_vars[arg.id], wrapper
        dict_expr = self._get_dict_expr_from_items_call(arg)
        return (dict_expr, wrapper) if dict_expr is not None else (None, None)

    @staticmethod
    def _all_constants_distinct(elts):
        """Return True iff all elts are ast.Constant with statically distinct hashable values."""
        if not all(isinstance(e, ast.Constant) for e in elts):
            return False
        values = [e.value for e in elts]
        try:
            return len(set(values)) == len(values)
        except TypeError:
            return False

    @staticmethod
    def _is_sorted_const_list(elts, *, by="self"):
        """Return True iff elts is statically known to be sorted (ascending).

        by="self": each elt is ast.Constant, sort by elt.value.
        by="first": each elt is ast.Tuple of Constants, sort by first element.

        Returns False if any elt is non-Constant or has incomparable types
        (conservative — bail when sortedness cannot be statically verified).
        """
        if len(elts) <= 1:
            return True
        keys = []
        for e in elts:
            if by == "self":
                if not isinstance(e, ast.Constant):
                    return False
                keys.append(e.value)
            else:
                if not (isinstance(e, ast.Tuple) and e.elts
                        and isinstance(e.elts[0], ast.Constant)):
                    return False
                keys.append(e.elts[0].value)
        try:
            return all(keys[i] <= keys[i + 1] for i in range(len(keys) - 1))
        except TypeError:
            return False

    def _get_dict_view_call(self, node, attr):
        """If node is W(d.<attr>()) where W in {list, sorted, set}, return (dict_expr, wrapper).

        Returns (None, None) on no match. The wrapper name lets the caller
        enforce wrapper-vs-literal-type compatibility (e.g. set wrapper
        requires a Set literal). ``sorted(list(...))`` is peeled to
        ``sorted(...)`` since list() is identity on a view.
        """
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("list", "sorted", "set") and len(node.args) == 1
                and not getattr(node, "keywords", [])):
            return None, None
        wrapper = node.func.id
        inner = node.args[0]
        if wrapper == "sorted":
            if (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
                    and inner.func.id == "list" and len(inner.args) == 1
                    and not getattr(inner, "keywords", [])):
                inner = inner.args[0]
        if not (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) and
                inner.func.attr == attr and not inner.args and not getattr(inner, "keywords", [])):
            return None, None
        base = inner.func.value
        if isinstance(base, ast.Name):
            known_type = self.known_variable_types.get(base.id)
            if known_type is not None and known_type != "dict":
                return None, None
        return base, wrapper

    def _try_transform_items_set_eq(self, set_side, literal_side, source_node):
        """Transform set(d.items()) == {(k,v),...} into dict membership checks.

        Rewrites to: set(d.keys()) == {k,...} and d[k1] == v1 and d[k2] == v2 ...
        This avoids tuple struct comparison and uses only proven-working primitives.
        Returns the new AST node, or None if the pattern doesn't match.
        """
        dict_expr, _ = self._get_items_dict_expr(set_side, ("set", ))
        if dict_expr is None:
            return None
        if not isinstance(literal_side, ast.Set) or not literal_side.elts:
            return None
        pairs = []
        for elt in literal_side.elts:
            if not (isinstance(elt, ast.Tuple) and len(elt.elts) == 2):
                return None
            pairs.append((elt.elts[0], elt.elts[1]))
        # Pair keys must be statically distinct Constants. Dict keys are
        # distinct, and set literals dedupe by value at runtime; without
        # this guard, e.g. {(1,'a'),(1,'a')} (CPython len 1) would rewrite
        # to len(d)==2, turning a True assertion on {1:'a'} into False.
        if not self._all_constants_distinct([k for k, _ in pairs]):
            return None

        # Avoid set-equality backend path: prove same keys via size + membership.
        len_eq = ast.Compare(
            left=ast.Call(
                func=ast.Name(id="len", ctx=ast.Load()),
                args=[copy.deepcopy(dict_expr)],
                keywords=[],
            ),
            ops=[ast.Eq()],
            comparators=[ast.Constant(value=len(pairs))],
        )

        # Build: (k in d) and d[k] == v for each pair.
        value_checks = [len_eq]
        for k, v in pairs:
            key_in_dict = ast.Compare(
                left=copy.deepcopy(k),
                ops=[ast.In()],
                comparators=[copy.deepcopy(dict_expr)],
            )
            subscript = ast.Subscript(value=dict_expr, slice=k, ctx=ast.Load())
            val_eq = ast.Compare(left=subscript, ops=[ast.Eq()], comparators=[v])
            value_checks.append(key_in_dict)
            value_checks.append(val_eq)

        result = ast.BoolOp(op=ast.And(), values=value_checks)
        self.ensure_all_locations(result, source_node)
        ast.fix_missing_locations(result)
        return result

    def _try_transform_keys_view_eq(self, view_side, literal_side, source_node):
        """Transform W(d.keys()) == literal into membership checks, where W is one of
        list/sorted/set.

        Rewrites to ``len(d) == N and k1 in d and k2 in d ...`` — set-equality
        semantics. Soundness guards (each bails when violated):
        - wrapper-vs-literal type: set ↔ ast.Set; list/sorted ↔ ast.List
          (CPython makes ``list == set`` always False otherwise).
        - literal keys must be statically distinct Constants. Dict keys are
          distinct, so any literal with duplicate keys mismatches CPython
          semantics: for set wrapper, ``{1,1}`` dedupes to ``{1}`` (length
          mismatch); for list/sorted, ``[1,1]`` never equals any view of a
          real dict. Bailing here is sound.
        - sorted wrapper: literal must be statically sorted ascending
          (otherwise CPython is always False but the rewrite would say True).
        - list wrapper: literal must have at most one element
          (ESBMC's dict model does not preserve insertion order).
        """
        dict_expr, wrapper = self._get_dict_view_call(view_side, "keys")
        if dict_expr is None:
            return None
        if wrapper == "set":
            if not isinstance(literal_side, ast.Set):
                return None
        else:
            if not isinstance(literal_side, ast.List):
                return None
        keys = list(literal_side.elts)
        if keys and not self._all_constants_distinct(keys):
            return None
        if wrapper == "sorted" and not self._is_sorted_const_list(keys):
            return None
        if wrapper == "list" and len(keys) > 1:
            return None
        len_eq = ast.Compare(
            left=ast.Call(
                func=ast.Name(id="len", ctx=ast.Load()),
                args=[copy.deepcopy(dict_expr)],
                keywords=[],
            ),
            ops=[ast.Eq()],
            comparators=[ast.Constant(value=len(keys))],
        )
        if not keys:
            self.ensure_all_locations(len_eq, source_node)
            ast.fix_missing_locations(len_eq)
            return len_eq
        checks = [len_eq]
        for k in keys:
            checks.append(
                ast.Compare(
                    left=copy.deepcopy(k),
                    ops=[ast.In()],
                    comparators=[copy.deepcopy(dict_expr)],
                ))
        result = ast.BoolOp(op=ast.And(), values=checks)
        self.ensure_all_locations(result, source_node)
        ast.fix_missing_locations(result)
        return result

    def _try_transform_values_view_eq(self, view_side, literal_side, source_node):
        """Transform list/sorted(d.values()) == [literal] into membership checks.

        Rewrites to ``len(d) == N and v1 in d.values() and ...``. Soundness
        guards (each bails when violated):
        - set wrapper is rejected entirely: dict values may repeat, so the
          rewrite cannot soundly relate ``len(d)`` to ``len(literal_set)``.
        - literal must be ast.List of distinct Constants (duplicates would
          collapse to fewer ``in`` checks but pass the length test, turning
          a False assertion into True).
        - sorted wrapper: literal must be statically sorted ascending.
        - list wrapper: literal must have at most one element (insertion
          order is not modelled).
        """
        dict_expr, wrapper = self._get_dict_view_call(view_side, "values")
        if dict_expr is None or wrapper == "set":
            return None
        if not isinstance(literal_side, ast.List):
            return None
        values = list(literal_side.elts)
        if values and not self._all_constants_distinct(values):
            return None
        if wrapper == "sorted" and not self._is_sorted_const_list(values):
            return None
        if wrapper == "list" and len(values) > 1:
            return None
        len_eq = ast.Compare(
            left=ast.Call(
                func=ast.Name(id="len", ctx=ast.Load()),
                args=[copy.deepcopy(dict_expr)],
                keywords=[],
            ),
            ops=[ast.Eq()],
            comparators=[ast.Constant(value=len(values))],
        )
        if not values:
            self.ensure_all_locations(len_eq, source_node)
            ast.fix_missing_locations(len_eq)
            return len_eq
        checks = [len_eq]
        for v in values:
            values_call = ast.Call(
                func=ast.Attribute(
                    value=copy.deepcopy(dict_expr),
                    attr="values",
                    ctx=ast.Load(),
                ),
                args=[],
                keywords=[],
            )
            checks.append(
                ast.Compare(
                    left=copy.deepcopy(v),
                    ops=[ast.In()],
                    comparators=[values_call],
                ))
        result = ast.BoolOp(op=ast.And(), values=checks)
        self.ensure_all_locations(result, source_node)
        ast.fix_missing_locations(result)
        return result

    def _try_transform_items_list_eq(self, list_side, literal_side, source_node):
        """Transform list/sorted(d.items()) == [(k,v),...] into dict membership checks.

        Rewrites to ``len(d) == N and k_i in d and d[k_i] == v_i`` per pair.
        Soundness guards:
        - pair keys must be statically distinct Constants. Dict keys are
          distinct, so any literal pair list with duplicate keys never
          equals a real dict's items view; without this guard, e.g.
          ``[(1,'a'),(1,'a')]`` would rewrite to a satisfiable formula
          (``{1:'a', 2:anything}``) — unsound.
        - sorted wrapper: literal must be statically sorted by first tuple
          element (CPython sorts tuples by key first; an unsorted literal
          would compare False but the rewrite would say True).
        - list wrapper: literal must have at most one pair (ESBMC's dict
          model does not preserve insertion order).
        """
        dict_expr, wrapper = self._get_items_dict_expr(list_side, ("list", "sorted"))
        if dict_expr is None:
            return None
        if not isinstance(literal_side, ast.List):
            return None
        pairs = []
        for elt in literal_side.elts:
            if not (isinstance(elt, ast.Tuple) and len(elt.elts) == 2):
                return None
            pairs.append((elt.elts[0], elt.elts[1]))
        if pairs and not self._all_constants_distinct([k for k, _ in pairs]):
            return None
        if wrapper == "sorted" and not self._is_sorted_const_list(literal_side.elts, by="first"):
            return None
        if wrapper == "list" and len(pairs) > 1:
            return None

        len_eq = ast.Compare(
            left=ast.Call(
                func=ast.Name(id="len", ctx=ast.Load()),
                args=[copy.deepcopy(dict_expr)],
                keywords=[],
            ),
            ops=[ast.Eq()],
            comparators=[ast.Constant(value=len(pairs))],
        )

        if not pairs:
            self.ensure_all_locations(len_eq, source_node)
            ast.fix_missing_locations(len_eq)
            return len_eq

        # d[k] emits THROW KeyError, use d.get(k) on Name receivers.
        use_get = isinstance(dict_expr, ast.Name)
        value_checks = [len_eq]
        for k, v in pairs:
            key_in_dict = ast.Compare(
                left=copy.deepcopy(k),
                ops=[ast.In()],
                comparators=[copy.deepcopy(dict_expr)],
            )
            if use_get:
                value_lookup = ast.Call(
                    func=ast.Attribute(value=copy.deepcopy(dict_expr), attr="get", ctx=ast.Load()),
                    args=[copy.deepcopy(k)],
                    keywords=[],
                )
            else:
                value_lookup = ast.Subscript(
                    value=copy.deepcopy(dict_expr),
                    slice=copy.deepcopy(k),
                    ctx=ast.Load(),
                )
            val_eq = ast.Compare(left=value_lookup, ops=[ast.Eq()], comparators=[copy.deepcopy(v)])
            value_checks.append(key_in_dict)
            value_checks.append(val_eq)

        result = ast.BoolOp(op=ast.And(), values=value_checks)
        self.ensure_all_locations(result, source_node)
        ast.fix_missing_locations(result)
        return result

    def _try_transform_list_tuple_eq(self, left_side, literal_side, source_node):
        """Transform x == [(a,b), ...] into len/index comparisons for x."""
        if not isinstance(left_side, ast.Name):
            return None
        if not isinstance(literal_side, ast.List):
            return None

        tuple_rows = []
        for elt in literal_side.elts:
            if not isinstance(elt, ast.Tuple):
                return None
            tuple_rows.append(elt)

        checks = [
            ast.Compare(
                left=ast.Call(
                    func=ast.Name(id="len", ctx=ast.Load()),
                    args=[ast.Name(id=left_side.id, ctx=ast.Load())],
                    keywords=[],
                ),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=len(tuple_rows))],
            )
        ]

        # A whole row is compared, so a row that is a list or of another
        # length is not equal to the tuple.
        for row_idx, tuple_node in enumerate(tuple_rows):
            lhs = ast.Subscript(
                value=ast.Name(id=left_side.id, ctx=ast.Load()),
                slice=ast.Constant(value=row_idx),
                ctx=ast.Load(),
            )
            checks.append(
                ast.Compare(
                    left=lhs,
                    ops=[ast.Eq()],
                    comparators=[copy.deepcopy(tuple_node)],
                ))

        # An empty literal (``x == []``) yields a single ``len(x) == 0`` check.
        # A one-value ``BoolOp(And)`` is degenerate AST that lowers to a
        # malformed single-operand ``and`` expr, so collapse it to the lone
        # check (mirrors the guards in _lower_assert_eq_literal and
        # _try_lower_expr_tuple_literal_eq).
        if len(checks) == 1:
            result = checks[0]
        else:
            result = ast.BoolOp(op=ast.And(), values=checks)
        self.ensure_all_locations(result, source_node)
        ast.fix_missing_locations(result)
        return result
