import ast
from typing import cast, TypeGuard
from .dataflow_solver import analyze_function, dotted_expression_name, has_unresolved_inferred_parameter, canonical_module_key, save_module_summary, infer_type_from_expr, process_imported_module_summaries, collect_known_classes, InferenceContext, collect_function_argument_types, function_key, function_owner, register_function_context, update_method_signature, subscript_root_name
from .lattice import *
from .lattice import IntType, ListType, StrType, TupleType, BoolType, UnionType, InstanceType, NoneType, AnyType, Unknown, Bottom, Type, CallableType, ComplexType, FloatType
from .cfg_builder import UnsupportedCFGError


def derive_param_and_return_types(
    func_node,
    out_envs,
    return_types,
    context: InferenceContext,
):
    merged = merge_out_envs(out_envs)

    for be in out_envs:
        for k, v in be.items():
            if k in merged:
                merged[k] = merged[k].join(v)

    #Bottom type means that no type has been observed yet.
    ret_type = Bottom()

    for typ in return_types.values():
        if isinstance(
                typ,
            (Unknown, AnyType),
        ):
            ret_type = Unknown()
            break

        ret_type = ret_type.join(typ)

    param_types = {}
    #context is a list of inferred parameter types
    known_param_types = context.function_params.get(
        function_key(func_node, context), [],
    )
    # func_node is an AST node, args is an array of arguments for each node representing a whole line in a function, and args.args and leads direclty to the argument representing a variable 
    for i, arg in enumerate(func_node.args.args):
        if i < len(known_param_types):
            param_types[arg.arg] = merged.get(arg.arg, Unknown())
        else:
            param_types[arg.arg] = Unknown()

    return param_types, ret_type


def annotate_parameters(funct_node: ast.FunctionDef, param_types, skip_names=None):

    if skip_names is None:
        skip_names = set()

    for arg in funct_node.args.args:
        if arg.annotation is not None:
            continue

        if arg.arg in skip_names:
            continue

        t = param_types.get(arg.arg, Unknown())

        if isinstance(t, Unknown):
            continue

        if not can_make_annotation(t):
            continue

        if isinstance(t, UnionType):
            supported_types = (IntType, BoolType, FloatType)
            support_union = True

            for member in t.members:
                if not isinstance(member, supported_types):
                    support_union = False
                    break

            if not support_union:
                continue

        annotation = type_to_ast_annotation(t)

        if annotation is None:
            continue

        if annotation is not None:
            arg.annotation = annotation

def safe_parameter_to_annotate(function_name, index, observed_params):
    observed = observed_params.get(function_name, [],)

    if index >= len(observed):
        return True

    return len(observed[index]) <= 1

def collect_unsafe_function_signatures(ast_node, context,) -> set[str]:
    unsafe: set[str] = set()

    for function_name, observations in (context.function_param_observations.items()):
        for observed_types in observations:
            if len(observed_types) > 1:
                unsafe.add(function_name)
                break

    changed = True

    while changed:
        changed = False

        for func_node in ast.walk(ast_node):
            if not isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef),):
                continue

            current_key = function_key(func_node, context)

            parameter_names = {arg.arg for arg in func_node.args.args}

            for node in ast.walk(func_node):
                if not isinstance(node, ast.Call,):
                    continue

                if not isinstance(node.func,ast.Name,):
                    continue

                called_name = node.func.id

                if (called_name not in context.function_keys.values()):
                    continue

                unsafe_argument = False

                for arg in node.args:
                    for child in ast.walk(arg):
                        if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name,) and child.func.id in unsafe):
                            unsafe_argument = True
                            break

                        if (current_key in unsafe and isinstance(arg, ast.Name,) and arg.id in parameter_names):
                                unsafe_argument = True
                        if unsafe_argument:
                            break

                    if (unsafe_argument and called_name not in unsafe):
                        unsafe.add(called_name)
                        changed = True

    return unsafe   

def initialize_instance_attributes(
    target_name,
    class_name,
    env,
    context,
):
    class_info = context.known_classes.get(
        class_name
    )

    if class_info is None:
        return

    for attr_name, attr_type in (
        class_info.attributes.items()
    ):
        if isinstance(
            attr_type,
            CallableType,
        ):
            continue

        env[
            f"{target_name}.{attr_name}"
        ] = attr_type                         

class FunctionReferenceCollector(
    ast.NodeVisitor
):
    def __init__(
        self,
        known_functions,
    ):
        self.known_functions = (
            known_functions
        )

        self.references = set()

    def visit_Name(
        self,
        node,
    ):
        if (
            node.id
            in self.known_functions
        ):
            self.references.add(
                node.id
            )

    def visit_Attribute(
        self,
        node,
    ):
        name = (
            dotted_expression_name(
                node
            )
        )

        if (
            name is not None
            and name
            in self.known_functions
        ):
            self.references.add(
                name
            )
            return

        self.generic_visit(
            node
        )

    def visit_Call(
        self,
        node,
    ):
        # A direct call:
        #
        #     f()
        #
        # does not mean f escaped as a value.
        #
        # But a dynamically selected callee:
        #
        #     (f if c else g)()
        #
        # does contain first-class function values.

        direct_callee = dotted_expression_name(
            node.func
        )

        if (
            direct_callee is None
            or direct_callee
            not in self.known_functions
        ):
            self.visit(node.func)
        
        # IMPORTANT:
        #
        # f()
        #
        # is a call, not a first-class
        # use of the function object.
        #
        # Therefore do NOT visit
        # node.func here.
        #
        # But:
        #
        # foo(f)
        #
        # does pass f as a value, so
        # arguments must still be visited.

        for arg in node.args:
            self.visit(
                arg
            )

        for keyword in node.keywords:
            self.visit(
                keyword.value
            )

def collect_function_value_references(
    ast_node,
    known_functions,
):
    collector = (
        FunctionReferenceCollector(
            known_functions
        )
    )

    collector.visit(
        ast_node
    )

    return collector.references

def collect_incompatible_function_values(
    ast_node,
    context,
) -> set[str]:
    functions: set[str] = set()

    known_function_names = set(
        context.function_keys.values()
    )

    function_value_references = (
        collect_function_value_references(
            ast_node,
            known_function_names,
        )
    )
    functions.update(
        function_value_references
    )


    print(
        "[INCOMPATIBLE] known functions:",
        known_function_names,
    )

    print(
        "[INCOMPATIBLE] function value references:",
        function_value_references,
    )    

    print(
        "[INCOMPATIBLE] returns:",
        context.function_returns,
    )

    function_aliases: dict[str, str] = {}

    #Handles functions with different signatures 

    # Case 1:
    # A conditional expression directly selects
    # between different function values:
    #
    #     s if c else i
    #for node in ast.walk(ast_node):

    for node in ast.walk(ast_node):
        if not isinstance(
            node,
            ast.Call,
        ):
            continue

        for arg in node.args:
            if (
                isinstance(
                    arg,
                    ast.Name,
                )
                and arg.id
                in known_function_names
            ):
                functions.add(
                    arg.id
                )


    # Functions assigned to the same variable.
    #
    # Example:
    #
    #     if c:
    #         f = func
    #     else:
    #         f = func_outer_only
    #
    # If the functions have incompatible return types,
    # keep their inferred signatures internal.
    assigned_functions: dict[
        str,
        set[str],
    ] = {}

    for node in ast.walk(ast_node):
        if not isinstance(
            node,
            ast.Assign,
        ):
            continue

        if not isinstance(
            node.value,
            ast.Name,
        ):
            continue

        function_name = node.value.id

        if (
            function_name
            not in known_function_names
        ):
            continue

        functions.add(function_name)    

        for target in node.targets:
            if not isinstance(
                target,
                ast.Name,
            ):
                continue

            assigned_functions.setdefault(
                target.id,
                set(),
            ).add(
                function_name
            )

    for function_names in (
        assigned_functions.values()
    ):
        if len(function_names) < 2:
            continue

        return_types = [
            context.function_returns.get(
                name
            )
            for name in function_names
        ]

        known_return_types = [
            typ
            for typ in return_types
            if typ is not None
        ]

        if len(known_return_types) < 2:
            continue

        first_type = known_return_types[0]

        if any(
            typ != first_type
            for typ in known_return_types[1:]
        ):
            functions.update(
                function_names
            )


    # A function itself is returned:
    #
    #     return func
    for node in ast.walk(ast_node):
        if not isinstance(
            node,
            ast.Return,
        ):
            continue

        if (
            isinstance(
                node.value,
                ast.Name,
            )
            and node.value.id
            in known_function_names
        ):
            functions.add(
                node.value.id
            )


    # Case 1:
    # A conditional expression selects between
    # functions with different return types:
    #
    #     s if c else i
    for node in ast.walk(ast_node):
        if not isinstance(
            node,
            ast.IfExp,
        ):
            continue

        if not isinstance(
            node.body,
            ast.Name,
        ):
            continue

        if not isinstance(
            node.orelse,
            ast.Name,
        ):
            continue

        left_name = node.body.id
        right_name = node.orelse.id

        left_return = (
            context.function_returns.get(
                left_name
            )
        )

        right_return = (
            context.function_returns.get(
                right_name
            )
        )

        if (
            left_return is not None
            and right_return is not None
            and left_return != right_return
        ):
            functions.add(
                left_name
            )
            functions.add(
                right_name
            )

    # Case 2:
    # A function returns different function values
    # along different paths:
    #
    #     if c:
    #         return s
    #     return i
    for func_node in ast.walk(ast_node):
        if not isinstance(
            func_node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            ):
                continue

        function_valued_default_types = list(func_node.args.defaults)

        function_valued_default_types.extend(default for default in func_node.args.kw_defaults if default is not None)

        for default in function_valued_default_types:
            if (isinstance(default, ast.Name,) and default.id in known_function_names):
                functions.add(default.id)       


        returned_functions = set()
        pending: list[ast.AST] = list(func_node.body)

        while pending:
            node = pending.pop()

            # Do not collect returns belonging to
            # nested functions or classes.
            if isinstance(
                    node,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.Lambda,
                        ast.ClassDef,
                    ),
                ):
                    continue

            if isinstance(node, ast.Return):
                if (
                        isinstance(node.value, ast.Name)
                        and node.value.id
                        in context.function_returns
                    ):
                        returned_functions.add(
                            node.value.id
                        )

                        continue

                pending.extend(
                    ast.iter_child_nodes(node)
                )

            if len(returned_functions) < 2:
                continue

            returned_types = [
                context.function_returns[name]
                for name in returned_functions
            ]

            first_type = returned_types[0]

            if any(
                typ != first_type
                for typ in returned_types[1:]
            ):
                functions.update(
                    returned_functions
                )
    # Case 3:
    # Different methods are assigned to the same
    # instance attribute:
    #
    #     self.smth = self.func2
    #     self.smth = self.func3
    for class_node in ast_node.body:
        if not isinstance(class_node, ast.ClassDef,):
             continue

        attribute_methods: dict[str, set[str],] = {}

        for member in class_node.body:
            if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef),):
                    continue

            for node in ast.walk(member):
                if not isinstance(node, ast.Assign,):
                        continue

                if len(node.targets) != 1:
                        continue

                target = node.targets[0]

                if not isinstance(target, ast.Attribute,):
                        continue

                if not isinstance(target.value, ast.Name):
                        continue

                if not isinstance(node.value, ast.Attribute):
                        continue

                if not isinstance(node.value.value, ast.Name,):
                        continue

                if node.value.value.id != "self":
                        continue

                method_key = (f"{class_node.name}." f"{node.value.attr}")

                print("[INCOMPATIBLE DEBUG] assignment:", target.attr, "<-", method_key,)

                if (method_key not in context.function_returns):

                    print("[INCOMPATIBLE DEBUG] no return type:", method_key,)
                    continue

                print( "[INCOMPATIBLE DEBUG] return:", method_key, "=>", context.function_returns[method_key],)                                

                attribute_methods.setdefault(target.attr, set(),).add(method_key)

                for method_keys in (attribute_methods.values()):
                    if len(method_keys) < 2:
                        continue

                    print("[INCOMPATIBLE DEBUG] attributes:", attribute_methods,)

                    return_types = [context.function_returns[key] for key in method_keys]

                    print("[INCOMPATIBLE DEBUG] final:", functions,)

                    first_type = return_types[0]

                    if any(typ != first_type for typ in return_types[1:]):
                        functions.update(method_keys)
        


        for node in ast.walk(ast_node):
            if not isinstance(
                node,
                ast.Assign,
            ):
                continue

            if not isinstance(
                node.value,
                ast.Name,
            ):
                continue

            function_name = node.value.id

            # Use function_returns here because these
            # are exactly the functions whose inferred
            # return types we need to compare.
            if (
                function_name
                not in context.function_returns
            ):
                continue

            for target in node.targets:
                if not isinstance(
                    target,
                    ast.Name,
                ):
                    continue

                assigned_functions.setdefault(
                    target.id,
                    set(),
                ).add(
                    function_name
                )

            for function_names in (
                assigned_functions.values()
            ):
                if len(function_names) < 2:
                    continue

                names = list(
                    function_names
                )

                first_type = (
                    context.function_returns.get(
                        names[0]
                    )
                )

                if first_type is None:
                    continue

                incompatible = False

                for name in names[1:]:
                    return_type = (
                        context.function_returns.get(
                            name
                        )
                    )

                    if (
                        return_type is not None
                        and return_type != first_type
                    ):
                        incompatible = True
                        break

                if incompatible:
                    functions.update(
                        function_names
                    )
    print("[INCOMPATIBLE] assigned functions:", assigned_functions,)                    

    return functions


def annotate_return(func_node: ast.FunctionDef, ret_type):

    if ret_type is None:
        return

    if not can_make_annotation(ret_type):
        return

    if isinstance(ret_type, Bottom):
        return

    if isinstance(ret_type, (Unknown, AnyType, Bottom)):
        return

    if isinstance(ret_type, UnionType):
        supported_types = (BoolType, IntType, FloatType)

        for member in ret_type.members:
            if not isinstance(member, supported_types):
                return

    if isinstance(ret_type, TupleType):
        for member in ret_type.elems:
            if isinstance(member, (Unknown, AnyType, Bottom)):
                return

    annotation = type_to_ast_annotation(ret_type)

    if annotation is None:
        return

    if func_node.returns is not None:
        return

    func_node.returns = annotation


def merge_out_envs(out_envs):
    merged = {}

    for env in out_envs:
        for name, typ in env.items():
            if name in merged:
                merged[name] = merged[name].join(typ)
            else:
                merged[name] = typ

    return merged


def convert_assign_to_annassign(stmt, inferred_type):
    annotation = type_to_ast_annotation(inferred_type)

    if annotation is None:
        return stmt

    ann = ast.AnnAssign(target=ast.Name(id=stmt.targets[0].id, ctx=ast.Store()),
                        annotation=annotation,
                        value=stmt.value,
                        simple=1)

    ast.copy_location(ann, stmt)
    return ann


def convert_lambda_assignment(stmt):
    lam = stmt.value

    ann = ast.AnnAssign(target=ast.Name(id=stmt.targets[0].id, ctx=ast.Store()),
                        annotation=ast.Name(id="callable", ctx=ast.Load()),
                        value=lam,
                        simple=1)

    ast.copy_location(ann, stmt)

    return ann


def is_simple_assignment(stmt):
    return (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name))


def is_lambda_assignment(stmt):
    return (is_simple_assignment(stmt) and isinstance(stmt.value, ast.Lambda))


def collect_reassigned_names(func_node):
    counts = {}

    class WriteCollector(ast.NodeVisitor):

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store):
                counts[node.id] = counts.get(node.id, 0) + 1

        def visit_FunctionDef(self, node):
            pass

        def visit_AsyncFunctionDef(self, node):
            pass

        def visit_ClassDef(self, node):
            pass

        def visit_Lambda(self, node):
            pass

    collector = WriteCollector()

    for stmt in func_node.body:
        collector.visit(stmt)

    reassigned = set()

    for name, count in counts.items():
        if count > 1:
            reassigned.add(name)

    return reassigned


def collect_rebound_parameters(func_node):
    parameter_names = {arg.arg for arg in func_node.args.args}

    rebound = set()

    class ReboundCollector(ast.NodeVisitor):

        def visit_Name(self, node):
            if (isinstance(node.ctx, ast.Store) and node.id in parameter_names):
                rebound.add(node.id)

        def visit_FunctionDef(self, node):
            pass

        def visit_AsyncFunctionDef(self, node):
            pass

        def visit_ClassDef(self, node):
            pass

        def visit_Lambda(self, node):
            pass

    collector = ReboundCollector()

    for stmt in func_node.body:
        collector.visit(stmt)

    return rebound


def annotate_function_with_env_and_signatures(
    func_node,
    out_envs,
    return_types,
    context: InferenceContext,
    skip_function_signatures,
):
    param_types, ret_type = derive_param_and_return_types(
        func_node,
        out_envs,
        return_types,
        context,
    )

    rebound_parameters = collect_rebound_parameters(func_node)

    skip_parameters = set(
        rebound_parameters
    )

    owner = function_owner(
        func_node,
        context,
    )

    if (
        owner is not None
        and func_node.args.args
    ):
        skip_parameters.add(
            func_node.args.args[0].arg
        )
    

    key = function_key( func_node, context,) 

    safe_signature = True  

    for i, _ in enumerate(
        func_node.args.args):
        if (
            function_owner(
                func_node,
                context,
            )
            is not None
            and i == 0
        ):
            # self
            continue

        if not safe_parameter_to_annotate(
            key,
            i,
            context.function_param_observations,
        ):
            safe_signature = False
            break

    if has_unresolved_inferred_parameter(func_node, context,):
        safe_signature = False

    print(
        "[PYTYPE SIGNATURE SAFETY]",
        key,
        "=>",
        safe_signature,
    )

    print(
        "[PYTYPE OBSERVED PARAMS]",
        context.function_param_observations,
    )

    if (
        key not in skip_function_signatures
        and safe_signature
    ):
        annotate_parameters(
            func_node,
            param_types,
            skip_parameters,
        )

        annotate_return(
            func_node,
            ret_type,
        )

    merged = merge_out_envs(out_envs)

    parameter_names = set()

    for arg in func_node.args.args:
        parameter_names.add(arg.arg)

    for stmt in func_node.body:
        if not isinstance(stmt, ast.Assign):
            continue

        if len(stmt.targets) != 1:
            continue

        target = stmt.targets[0]

        if not isinstance(target, ast.Name):
            continue

        if not isinstance(stmt.value, ast.Subscript):
            continue

        root_name = subscript_root_name(stmt.value.value)

        if root_name is None:
            continue

        if root_name not in parameter_names:
            continue

        print(
            "[ANNOTATE DEBUG] removing inferred local:",
            target.id,
            "because it comes from parameter",
            root_name,
        )

        merged.pop(target.id, None)

    reassigned = collect_reassigned_names(func_node)
 
    for name in reassigned:
        merged.pop(name, None)

    for name in rebound_parameters:   
        merged.pop(name, None)

    new_body = []
    already_annotated = set()

    func_node.body = process_statements(func_node.body, merged, already_annotated, context)

    for stmt in func_node.body:

        if is_lambda_assignment(stmt):
            new_body.append(stmt)
            continue

        if is_typed_assignment(
            stmt,
            merged,
            already_annotated,
        ):
            if not isinstance(stmt, ast.Assign):
                new_body.append(stmt)
                continue

            if len(stmt.targets) != 1:
                new_body.append(stmt)
                continue

            target = stmt.targets[0]

            if not isinstance(target, ast.Name):
                new_body.append(stmt)
                continue

            name = target.id
            t = merged[name]

            print(
                f"[ANNOTATE DEBUG] converting assignment "
                f"{name} -> "
                f"{t.to_ann_name()}"
            )

            new_body.append(
                convert_assign_to_annassign(
                    stmt,
                    t,
                )
            )

            already_annotated.add(name)
            continue

        new_body.append(stmt)

    func_node.body = new_body

    return func_node


def is_typed_assignment(stmt, merged, already_annotated) -> TypeGuard[ast.Assign]:
    if not isinstance(stmt, ast.Assign):
        return False

    if len(stmt.targets) != 1:
        return False

    target = stmt.targets[0]

    if not isinstance(target, ast.Name):
        return False

    name = target.id

    if name in already_annotated:
        return False

    if name not in merged:
        return False

    inferred_type = merged[name]

    if not can_make_annotation(inferred_type):
        return False


# if isinstance(stmt.value, ast.List):
# if len(stmt.value.elts) == 0:
#    return False

    if isinstance(inferred_type, CallableType):
        for param_type in inferred_type.param_types:
            if isinstance(
                    param_type,
                (Unknown, AnyType, Bottom),
            ):
                return False

        if isinstance(
                inferred_type.ret,
            (Unknown, AnyType, Bottom),
        ):
            return False

    return True


def module_annotation_adds_information(
    stmt,
    inferred_type,
    context,
    env,
):

    if not isinstance(stmt, ast.Assign):
        return False

    if len(stmt.targets) != 1:
        return False

    if not isinstance(stmt.targets[0], ast.Name):
        return False

    if not can_make_annotation(inferred_type):
        return True

    initial_type = infer_type_from_expr(
        stmt.value,
        env,
        context,
    )

    if not can_make_annotation(initial_type):
        return True

    initial_annotation = type_to_ast_annotation(initial_type)

    inferred_annotation = type_to_ast_annotation(inferred_type)

    if initial_annotation is None or inferred_annotation is None:
        return False

    return (ast.dump(
        initial_annotation,
        include_attributes=False,
    ) != ast.dump(
        inferred_annotation,
        include_attributes=False,
    ))


def return_type_uncertain_case(
    func_node,
    out_envs,
    return_types,
    ret_type,
):
    if not isinstance(ret_type, NoneType):
        return ret_type, return_types

    returned_names = set()

    for stmt in ast.walk(func_node):
        if not isinstance(stmt, ast.Return):
            continue

        if not isinstance(stmt.value, ast.Name):
            continue

        returned_names.add(stmt.value.id)

    uncertain = False

    for name in returned_names:
        for env in out_envs:
            typ = env.get(name)

            if isinstance(typ, Unknown):
                uncertain = True
                break

        if uncertain:
            break

    if not uncertain:
        return ret_type, return_types

    print(
        "[PYTYPE] suppressing unsafe None return for",
        func_node.name,
    )

    safe_return_types = {}

    for key, typ in return_types.items():
        if isinstance(typ, NoneType):
            safe_return_types[key] = Unknown()
        else:
            safe_return_types[key] = typ

    return Unknown(), safe_return_types


def process_statements(statements, merged, already_annotated, context):
    new_body = []

    for stmt in statements:
        if isinstance(stmt, ast.If):

            stmt.body = process_statements(stmt.body, merged, already_annotated.copy(), context)

            stmt.orelse = process_statements(stmt.orelse, merged, already_annotated.copy(), context)

            new_body.append(stmt)
            continue

        if is_typed_assignment(stmt, merged, already_annotated):
            assert isinstance(stmt, ast.Assign)

            target = stmt.targets[0]
            assert isinstance(target, ast.Name)

            name = target.id
            t = merged[name]

            if not module_annotation_adds_information(
                    stmt,
                    t,
                    context,
                    merged,
            ):
                new_body.append(stmt)
                continue

            print(f"[ANNOTATE DEBUG] converting assignment "
                  f"{name} -> {t.to_ann_name()}")

            new_body.append(convert_assign_to_annassign(stmt, t))
            already_annotated.add(name)
            continue

        if isinstance(stmt, (ast.For, ast.AsyncFor)):

            stmt.body = process_statements(stmt.body, merged, already_annotated.copy(), context)

            stmt.orelse = process_statements(stmt.orelse, merged, already_annotated.copy(), context)

            new_body.append(stmt)
            continue

        if isinstance(stmt, ast.While):

            stmt.body = process_statements(stmt.body, merged, already_annotated.copy(), context)

            stmt.orelse = process_statements(stmt.orelse, merged, already_annotated.copy(), context)

            new_body.append(stmt)
            continue

        if is_lambda_assignment(stmt):
            new_body.append(stmt)
            continue

        new_body.append(stmt)

    return new_body


def is_container_type(t):
    return isinstance(t, (
        ListType,
        TupleType,
        DictType,
        SetType,
        CallableType,
        UnionType,
        InstanceType,
    ))


def type_to_ast_annotation(t: Type) -> ast.expr | None:

    if isinstance(t, Bottom):
        return ast.Name(id="Any", ctx=ast.Load())

    if isinstance(t, BoolType):
        return ast.Name(id="bool", ctx=ast.Load())

    if isinstance(t, IntType):
        return ast.Name(id="int", ctx=ast.Load())

    if isinstance(t, FloatType):
        return ast.Name(id="float", ctx=ast.Load())

    if isinstance(t, StrType):
        return ast.Name(id="str", ctx=ast.Load())

    if isinstance(t, ComplexType):
        return ast.Name(id="complex", ctx=ast.Load())

    if isinstance(t, NoneType):
        return ast.Constant(value=None)

    if isinstance(t, AnyType):
        return ast.Name(id="Any", ctx=ast.Load())

    if isinstance(t, Unknown):
        return ast.Name(id="Any", ctx=ast.Load())

    if isinstance(t, ListType):
        elem = type_to_ast_annotation(t.elem)

        if elem is None:
            elem = ast.Name(id="Any", ctx=ast.Load())

        return ast.Subscript(
            value=ast.Name(id="list", ctx=ast.Load()),
            slice=elem,
            ctx=ast.Load(),
        )

    if isinstance(t, SetType):
        elem = type_to_ast_annotation(t.elem)

        if elem is None:
            elem = ast.Name(id="Any", ctx=ast.Load())

        return ast.Subscript(
            value=ast.Name(id="Set", ctx=ast.Load()),
            slice=elem,
            ctx=ast.Load(),
        )

    if isinstance(t, TupleType):
        elements = [type_to_ast_annotation(member) for member in t.elems]

        elements = [
            elem if elem is not None else ast.Name(id="Any", ctx=ast.Load()) for elem in elements
        ]

        if any(elem is None for elem in elements):
            return ast.Name(id="tuple", ctx=ast.Load())

        if not elements:
            return ast.Name(id="tuple", ctx=ast.Load())

        return ast.Subscript(
            value=ast.Name(id="tuple", ctx=ast.Load()),
            slice=ast.Tuple(
                elts=elements,
                ctx=ast.Load(),
            ),
            ctx=ast.Load(),
        )

    if isinstance(t, DictType):
        key_type = type_to_ast_annotation(t.key_t)
        value_type = type_to_ast_annotation(t.val_t)

        if key_type is None:
            key_type = ast.Name(id="Any", ctx=ast.Load())

        if value_type is None:
            value_type = ast.Name(id="Any", ctx=ast.Load())

        return ast.Subscript(
            value=ast.Name(id="dict", ctx=ast.Load()),
            slice=ast.Tuple(
                elts=[key_type, value_type],
                ctx=ast.Load(),
            ),
            ctx=ast.Load(),
        )

    if isinstance(t, UnionType):
        members = [type_to_ast_annotation(member) for member in t.members]

        members = [m for m in members if m is not None]

        if not members:
            return ast.Name(id="Any", ctx=ast.Load())

        result = members[0]

        for member in members[1:]:
            result = ast.BinOp(
                left=result,
                op=ast.BitOr(),
                right=member,
            )

        return result

    if isinstance(t, CallableType):
        param_nodes = []

        for param in t.param_types:
            node = type_to_ast_annotation(param)

            if node is None:
                node = ast.Name(id="Any", ctx=ast.Load())

            param_nodes.append(node)

        return_node = type_to_ast_annotation(t.ret)

        if return_node is None:
            return_node = ast.Name(id="Any", ctx=ast.Load())

        param_list = ast.List(elts=param_nodes, ctx=ast.Load())

        callable_args = ast.Tuple(elts=[param_list, return_node], ctx=ast.Load())

        return ast.Subscript(
            value=ast.Name(id="Callable", ctx=ast.Load()),
            slice=callable_args,
            ctx=ast.Load(),
        )

    if isinstance(t, InstanceType):
        return ast.Name(
            id=t.class_name,
            ctx=ast.Load(),
        )

    return None


def contains_instance_type(t):
    if isinstance(t, InstanceType):
        return True

    if isinstance(t, ListType):
        return contains_instance_type(t.elem)

    if isinstance(t, SetType):
        return contains_instance_type(t.elem)

    if isinstance(t, TupleType):
        for member in t.elems:
            if contains_instance_type(member):
                return True

        return False

    if isinstance(t, DictType):
        return (contains_instance_type(t.key_t) or contains_instance_type(t.val_t))

    if isinstance(t, UnionType):
        for member in t.members:
            if contains_instance_type(member):
                return True

        return False

    return False


def can_make_annotation(t):
    if isinstance(t, (Unknown, AnyType, Bottom)):
        return False

    if isinstance(
            t,
        (BoolType, IntType, FloatType, StrType, ComplexType, NoneType, InstanceType),
    ):
        return True

    if isinstance(t, UnionType):
        supported_types = (BoolType, IntType, FloatType)

        for member in t.members:
            if not isinstance(member, supported_types):
                return False

        return True

    if isinstance(t, ListType):
        return can_make_annotation(t.elem)

    if isinstance(t, SetType):
        return can_make_annotation(t.elem)

    if isinstance(t, TupleType):
        for member in t.elems:
            if not can_make_annotation(member):
                return False

        return True

    if isinstance(t, DictType):
        return (can_make_annotation(t.key_t) and can_make_annotation(t.val_t))

    if isinstance(t, CallableType):
        for param in t.param_types:
            if not can_make_annotation(param):
                return False

        return can_make_annotation(t.ret)

    return False


def annotate_module_with_outenvs(
    module_node: ast.Module,
    out_envs_by_func,
    return_types_by_func,
    context: InferenceContext,
    skip_function_signatures,
):
    for node, out_envs in out_envs_by_func.items():
        return_types = return_types_by_func.get(node, {})
        # if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        #        continue
        #if node.name not in out_envs_by_func:
        #       continue

        # out_envs = out_envs_by_func[node.name]
        #return_types = return_types_by_func.get(node.name, {})
        #print(ast.dump(module_node, indent=4))
        #print(ast.unparse(module_node))

        print(f"\n[ANNOTATE DEBUG] BEFORE function: {node.name}")
        print(ast.unparse(node))

        print("[ANNOTATE DEBUG] outenvs:")
        print(out_envs)
        annotate_function_with_env_and_signatures(node, out_envs, return_types, context, skip_function_signatures,)

        print(f"[ANNOTATE DEBUG] AFTER function: {node.name}")
        print(ast.unparse(node))

    return module_node


def analyze_module_body(
    module_node: ast.Module,
    context: InferenceContext,
):
    module_statements = []

    for stmt in module_node.body:
        if isinstance(
                stmt,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Import,
                ast.ImportFrom,
            ),
        ):
            continue

        module_statements.append(stmt)

    if not module_statements:
        return None

    wrapper = cast(
        ast.FunctionDef,
        ast.parse("def __pytype_module__():\n"
                  "    pass\n").body[0],
    )

    wrapper.body = module_statements

    if not isinstance(wrapper, ast.FunctionDef):
        raise RuntimeError("Internal pytype error: "
                           "module wrapper is not a FunctionDef")

    try:
        return analyze_function(
            wrapper,
            context,
        )

    except UnsupportedCFGError as exc:
        print(
            "[PYTYPE] skipping module body:",
            exc,
        )
        return None

    #wrapper = wrapper_node

    #wrapper.body = list(module_statements)

    #ast.fix_missing_locations(wrapper)

    #return analyze_function(wrapper, context)


def annotate_module_assignments(
    module_node: ast.Module,
    out_envs,
    context,
):
    merged = merge_out_envs(out_envs)

    reassigned_names = (collect_module_reassigned_names(module_node))

    print(
        "[ANNOTATE MODULE] reassigned:",
        reassigned_names,
    )

    already_annotated = set()

    new_body = []

    for stmt in module_node.body:
        if isinstance(
                stmt,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Import,
                ast.ImportFrom,
            ),
        ):
            new_body.append(stmt)
            continue

        if (isinstance(stmt, ast.Assign) and is_typed_assignment(
                stmt,
                merged,
                already_annotated,
        )):
            if (len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name)):
                new_body.append(stmt)
                continue

            name = stmt.targets[0].id

            if name in reassigned_names:
                new_body.append(stmt)
                continue

            inferred_type = merged[name]

            if contains_instance_type(inferred_type):
                new_body.append(stmt)
                continue

            if not module_annotation_adds_information(
                    stmt,
                    inferred_type,
                    context,
                    merged,
            ):
                new_body.append(stmt)
                continue

            print("[ANNOTATE MODULE] converting "
                  f"{name} -> "
                  f"{inferred_type.to_ann_name()}")

            new_body.append(convert_assign_to_annassign(
                stmt,
                inferred_type,
            ))

            already_annotated.add(name)
            continue

        new_body.append(stmt)

    module_node.body = new_body


def collect_module_reassigned_names(module_node: ast.Module, ) -> set[str]:

    counts = {}
    reassigned: set[str] = set()

    for stmt in module_node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    counts[target.id] = (counts.get(target.id, 0) + 1)

        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name):
                counts[stmt.target.id] = (counts.get(stmt.target.id, 0) + 1)

    for name, count in counts.items():
        if count > 1:
            reassigned.add(name)

    return reassigned


# def collect_module_reassigned_names(module_node: ast.Module,):
#     counts = {}

#     for stmt in module_node.body:
#         if isinstance(stmt, ast.Assign):
#             for target in stmt.targets:
#                 if isinstance(target, ast.Name):
#                     name = target.id
#                     counts[name] = counts.get(name, 0) + 1

#                 elif isinstance(stmt, ast.AnnAssign):
#                     if isinstance(stmt.target, ast.Name):
#                         name = stmt.target.id
#                         counts[name] = counts.get(name, 0) + 1

#         reassigned = set()

#         for name, count in counts.items():
#             if count > 1:
#                 reassigned.add(name)

#         return reassigned

def receiver_attribute_environment(
    receiver_name,
    self_name,
    env,
):
    result = {}

    prefix = f"{receiver_name}."

    for name, typ in env.items():
        if not name.startswith(prefix):
            continue

        attr_name = name[
            len(prefix):
        ]

        result[
            f"{self_name}.{attr_name}"
        ] = typ

    return result



def annotate_ast(ast_node, opts=None):

    opts = opts or {}

    module_name = canonical_module_key(opts.get(
        "module_name"
    ))

    defer_function_signatures = (opts.get("defer_function_signatures", False))

    print(
    "[PYTYPE ANNOTATE TREE MODULE]",
        repr(module_name),
    )

    ast.fix_missing_locations(ast_node)

    known_classes = collect_known_classes(
        ast_node
    )

    context = InferenceContext(
        known_classes=known_classes
    )

    register_function_context(
        ast_node,
        context,
    )

    external_function_nodes = (
        process_imported_module_summaries(ast_node, context)
    )

    print(
    "[PYTYPE CLASSES AFTER IMPORT]",
    list(
        context.known_classes.keys()
    ),
    )

    print(
        "[PYTYPE RETURNS AFTER IMPORT]",
        context.function_returns,
    )

    local_function_nodes = [
        node
        for node in ast.walk(ast_node)
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        )
    ]

    function_nodes = list(local_function_nodes)

    function_nodes.extend(external_function_nodes)

    out_envs_by_func = {}
    return_types_by_func = {}

    # Keep the latest successful module analysis.
    module_result = None
    module_cfg = None
    module_in_envs = None
    module_out_envs = None
    module_return_types = None

    max_interprocedural_iters = 10

    for iteration in range(
        max_interprocedural_iters
    ):
        print(
            "[PYTYPE] interprocedural iteration",
            iteration + 1,
        )

        old_params = {
            name: list(types)
            for name, types
            in context.function_params.items()
        }

        old_returns = dict(
            context.function_returns
        )

        old_class_attributes = {
            name: dict(
                class_info.attributes
            )
            for name, class_info
            in context.known_classes.items()
        }

        # Recompute argument types using all
        # information available at the start
        # of this iteration.
        collect_function_argument_types(
            ast_node,
            context,
        )

        print(
            "[PYTYPE PARAMS]",
            context.function_params,
        )

        current_out_envs = {}
        current_return_types = {}

        for node in function_nodes:
            try:
                result = analyze_function(
                    node,
                    context,
                )

            except UnsupportedCFGError as exc:
                print(
                    f"[PYTYPE] skipping "
                    f"{node.name}: {exc}"
                )
                continue

            if result is None:
                print(
                    f"[PYTYPE] Skipping "
                    f"{node.name}: "
                    "no convergence"
                )
                continue

            key = function_key(
                node,
                context,
            )

            print(
                f"[PYTYPE] Converged: "
                f"{node.name}"
            )

            (
                cfg,
                in_envs,
                out_envs,
                return_types,
            ) = result

            _, ret_type = (
                derive_param_and_return_types(
                    node,
                    out_envs,
                    return_types,
                    context,
                )
            )

            (
                ret_type,
                return_types,
            ) = return_type_uncertain_case(
                node,
                out_envs,
                return_types,
                ret_type,
            )

            if isinstance(
                ret_type,
                (
                    Bottom,
                    Unknown,
                ),
            ):
                context.function_returns.pop(
                    key,
                    None,
                )

            else:
                context.function_returns[
                    key
                ] = ret_type

            update_method_signature(
                node,
                ret_type,
                context,
            )

            print(
                "[FUNCTION RETURN]",
                key,
                "=>",
                ret_type,
            )

            print(cfg)
            print(out_envs)

            current_out_envs[
                node
            ] = out_envs

            current_return_types[
                node
            ] = return_types

        # Some calls can only be inferred after
        # function return types became known.
        collect_function_argument_types(
            ast_node,
            context,
        )

        # Keep the latest function-analysis results.
        out_envs_by_func = (
            current_out_envs
        )

        return_types_by_func = (
            current_return_types
        )

        try:
            current_module_result = (
                analyze_module_body(
                    ast_node,
                    context,
                )
            )

        except UnsupportedCFGError as exc:
            print(
                "[PYTYPE] skipping module body:",
                exc,
            )

            current_module_result = None

        module_result = (
            current_module_result
        )

        if module_result is not None:
            (
                module_cfg,
                module_in_envs,
                module_out_envs,
                module_return_types,
            ) = module_result

        else:
            module_cfg = None
            module_in_envs = None
            module_out_envs = None
            module_return_types = None

        # IMPORTANT:
        # Take the class-attribute snapshot only
        # AFTER module analysis.
        #
        # Module statements such as:
        #
        #     a.b = 5
        #
        # may have widened the class summary.
        current_class_attributes = {
            name: dict(
                class_info.attributes
            )
            for name, class_info
            in context.known_classes.items()
        }

        if (
            context.function_params
            == old_params
            and context.function_returns
            == old_returns
            and current_class_attributes
            == old_class_attributes
        ):
            print(
                "[PYTYPE] interprocedural "
                "analysis converged"
            )
            break

    else:
        print(
            "[PYTYPE] interprocedural "
            "analysis reached iteration limit"
        )

    for (key, node,) in (context.external_inferred_return_nodes.items()):
        original_type = (
            context.external_original_returns.get(
                key
            )
        )

        current_type = (context.function_returns.get(key))

        if (
            current_type is None
            or isinstance(
                current_type,
                (
                    Unknown,
                    UnionType,
                ),
            )
            or current_type
            != original_type
        ):
            print(
                "[PYTYPE INVALIDATING EXTERNAL RETURN]",
                key,
                original_type,
                "->",
                current_type,
            )

            node.returns = None

    if module_name is not None:
        save_module_summary(module_name, ast_node, context,)

    skip_function_signatures = (
        collect_incompatible_function_values(
            ast_node,
            context,
        )
    )

    unsafe_function_signatures = (
        collect_unsafe_function_signatures(
            ast_node,
            context,
        )
    )
    skip_function_signatures.update(
        unsafe_function_signatures
    )

    if defer_function_signatures:
        for node in local_function_nodes:
            skip_function_signatures.add(function_key(node, context,))

    print(
        "[PYTYPE UNSAFE SIGNATURES]",
        unsafe_function_signatures,
    )

    print(
        "[PYTYPE] keeping inferred signatures "
        "internal for:",
        skip_function_signatures,
    )

    # Only materialise annotations after both
    # function and module information have
    # reached the fixpoint.
    annotate_module_with_outenvs(
        ast_node,
        out_envs_by_func,
        return_types_by_func,
        context,
        skip_function_signatures,
    )

    if (
        module_result is not None
        and module_cfg is not None
        and module_out_envs is not None
    ):
        print(
            "[PYTYPE] Converged: <module>"
        )

        print(module_cfg)
        print(module_out_envs)

        annotate_module_assignments(
            ast_node,
            module_out_envs,
            context,
        )

    ast.fix_missing_locations(
        ast_node
    )

    print(
        "[PYTYPE] FINAL SOURCE"
    )

    print(
        ast.unparse(ast_node)
    )

    return ast_node