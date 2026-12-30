import ast


class AssignmentVisitorsMixin:

    def visit_AnnAssign(self, node):
        """Track type annotations and lower annotated assignments."""
        if node.annotation is not None:
            node.annotation = self._resolve_annotation_aliases(node.annotation)

        self._update_assignment_call_origins([node.target], node.value)
        self._type_nondet_collection_from_annotation(node.value, node.annotation)

        node = self.generic_visit(node)

        if getattr(node, "value", None) is not None:
            prefix, lowered_value, lowered_type = self._lower_listcomp_in_expr(node.value)
            node.value = lowered_value
            if prefix:
                if not isinstance(node.target, ast.Name):
                    raise NotImplementedError(
                        "Annotated list comprehension assignment requires a simple target name")
                lowered_assign = ast.AnnAssign(
                    target=node.target,
                    annotation=node.annotation,
                    value=node.value,
                    simple=node.simple,
                )
                self._copy_location_info(node, lowered_assign)
                self.ensure_all_locations(lowered_assign, node)
                ast.fix_missing_locations(lowered_assign)
                self.known_variable_types[node.target.id] = lowered_type
                self.variable_annotations[node.target.id] = node.annotation
                return prefix + [lowered_assign]

        if isinstance(node.target, ast.Name) and node.annotation is not None:
            var_name = node.target.id
            var_type = self._extract_type_from_annotation(node.annotation)
            self.known_variable_types[var_name] = var_type
            self.variable_annotations[var_name] = node.annotation
            self._track_literal_binding(var_name, node.value)

            if (node.value is not None and isinstance(node.value, ast.Call)
                    and self._is_defaultdict_call(node.value)):
                factory = self._get_defaultdict_factory(node.value)
                if factory is not None:
                    self._defaultdict_factory[var_name] = factory
                empty_dict = ast.Dict(keys=[], values=[])
                ast.copy_location(empty_dict, node.value)
                ast.fix_missing_locations(empty_dict)
                node.value = empty_dict

        if (node.value is not None and isinstance(node.value, ast.Subscript)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in self._defaultdict_factory):
            dict_name = node.value.value.id
            key_node = node.value.slice
            factory = self._defaultdict_factory[dict_name]
            init_stmts, key_expr = self._make_defaultdict_missing_check(
                dict_name, key_node, factory, node)
            node.value.slice = key_expr
            return init_stmts + [node]

        return node

    def _bind_indices_read_twice(self, node):
        """`xs[i] += v` becomes `xs[i] = xs[i] + v`, but evaluates i once and
        before v. So bind each index that calls something (#13732), or that a
        walrus in v rebinds (#13225), to a temporary; return the assignments."""
        rebound = {n.target.id for n in ast.walk(node.value) if isinstance(n, ast.NamedExpr)}
        levels = []
        level = node.target
        while isinstance(level, ast.Subscript):
            levels.insert(0, level)
            level = level.value
        assigns = []
        for level in levels:
            index = level.slice
            if isinstance(index, ast.Slice) or not (self._may_have_effect(index) or any(
                    isinstance(n, ast.Name) and n.id in rebound for n in ast.walk(index))):
                continue
            name = f"ESBMC_operand_{self.listcomp_counter}"
            self.listcomp_counter += 1
            self.known_variable_types[name] = self._infer_type_from_value(index)
            assign = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=index)
            ast.copy_location(assign, node)
            level.slice = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), index)
            assigns.append(ast.fix_missing_locations(assign))
        return assigns

    def visit_AugAssign(self, node):
        """Lower augmented assignment into simple assignment when needed."""
        if isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
            self.list_literal_values.pop(node.target.value.id, None)
            self.dict_literal_values.pop(node.target.value.id, None)

        self._update_assignment_call_origins([node.target], None)

        node = self.generic_visit(node)

        if not isinstance(node.target, ast.Subscript):
            return node

        pre_stmts = self._bind_indices_read_twice(node)
        if (isinstance(node.target.value, ast.Name)
                and node.target.value.id in self._defaultdict_factory):
            dict_name = node.target.value.id
            key_node = node.target.slice
            factory = self._defaultdict_factory[dict_name]
            checks, key_expr = self._make_defaultdict_missing_check(dict_name, key_node, factory,
                                                                    node)
            pre_stmts += checks
            node.target.slice = key_expr

        load_target = self._as_load_target(node.target, node)
        binop = ast.BinOp(left=load_target, op=node.op, right=node.value)
        assign = ast.Assign(targets=[node.target], value=binop)
        self._copy_location_info(node, assign)
        self.ensure_all_locations(assign, node)
        ast.fix_missing_locations(assign)

        if pre_stmts:
            return pre_stmts + [assign]
        return assign
