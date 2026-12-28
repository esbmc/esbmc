import ast
import pytype_infer

from preprocessor.kwargs_forwarding import forward_init_kwargs
from preprocessor.numpy_annotations import drop_ndarray_annotations
from preprocessor.numpy_path_bindings import lower_numpy_path_bindings
from preprocessor.numpy_returned_views import lower_numpy_returned_views
from preprocessor.path_dependent_attributes import lower_path_dependent_attributes
from preprocessor.receiver_classes import refuse_path_dependent_receivers
from preprocessor.receiver_split import split_path_dependent_receivers
from preprocessor import *


class ModuleLifecycleMixin:
    pytype_module_name: str | None
    is_entry_module: bool

    def adopt_module_signatures(self, other, imported_names, include_methods=False):
        """Learn an imported module's call signatures and defaults.

        Each module gets its own Preprocessor, so a call to an imported
        function is otherwise converted without the arguments its signature
        defaults would supply.

        Only entries owned by a name in `imported_names` are taken; the tables
        are keyed by bare name, so adopting wholesale would let another
        module's `__init__` answer arity checks for a local class. Methods are
        taken only when `include_methods` is set, which excludes the operational
        models: those deliberately simplify a constructor, and checking calls
        against one would reject calls the converter handles (#4665).
        Own definitions win: a locally defined name keeps its own signature.
        """
        for table, source in (
            (self.functionParams, other.functionParams),
            (self.functionKwonlyParams, other.functionKwonlyParams),
            (self.functionDefaults, other.functionDefaults),
        ):
            for key, value in source.items():
                name = key[0] if isinstance(key, tuple) else key
                owner, dot, _ = name.partition(".")
                if owner not in imported_names or (dot and not include_methods):
                    continue
                table.setdefault(key, value)

        # These are sets, not signature tables, so they need their own pass.
        # Without it a function's parameters cross the module boundary while
        # the flag describing them does not: the importing module strips a real
        # parameter as self (#7546), or drops the *args arity exemption and
        # rejects a valid variadic call (#7543).
        for flags, source in (
            (self.static_methods, other.static_methods),
            (self.functionVarargs, other.functionVarargs),
        ):
            for name in source:
                owner, dot, _ = name.partition(".")
                if owner in imported_names and (include_methods or not dot):
                    flags.add(name)

        for (name, arity), spec in other.exported_vararg_specs.items():
            if name in imported_names:
                self._imported_vararg_specs.setdefault((name, arity), spec)

    def _recheck_path_dependent_receivers(self, node):
        """Split or refuse again once heirs have their own copies of a method:
        a call the receiver check took to one shared definition may now reach
        copies with different result types (#11149)."""
        split_path_dependent_receivers(node, self.module_name)
        refuse_path_dependent_receivers(node, self.module_name)

    def finalize_module(self, node):
        """Run generic_visit and inject helper nodes requested during traversal."""
        self._bind_classmethod_constructors(node)
        self._bind_overridden_method_calls(node)
        self._bind_class_alias_calls(node)
        self._bind_type_values(node)
        self._bind_nested_classes_via_self(node)
        if self.is_entry_module:
            lower_path_dependent_attributes(node)
            lower_numpy_returned_views(node)
            lower_numpy_path_bindings(node)
            drop_ndarray_annotations(node)
        if self._copy_methods_into_heirs(node):
            self._recheck_path_dependent_receivers(node)
        self._builtin_shadow_names = self._scan_builtin_shadow_names(node)
        self._unobservable_builtin_keys = self._scan_unobservable_builtin_keys(node)
        self._closed_lambda_bindings = self._scan_closed_lambda_bindings(node)
        if self.is_entry_module:
            forward_init_kwargs(node)
        self._fix_constructor_varargs(node)
        self._fixed_length_starred = self._scan_fixed_length_starred(node)
        self._vararg_alias_calls = self._scan_vararg_alias_calls(node)
        # Per-module scope for the eq-only set and call-origin map.
        saved_eq_only = set(self._eq_only_items_view_targets)
        self._eq_only_items_view_targets = (self._scan_eq_only_items_view_targets(node.body))
        saved_call_origins = dict(self._assignment_call_origins)
        self._assignment_call_origins.clear()
        try:
            node = self.generic_visit(node)
            self._import_used_vararg_specs(node)

            #print("Before pytype module annotations:")
            print(ast.unparse(ast.fix_missing_locations(node)))
            print(
                "[PREPROCESSOR PYTYPE MODULE]",
                repr(self.pytype_module_name),
            )
            node = pytype_infer.annotate_tree(
                node,
                module_name=self.pytype_module_name,
                defer_function_signatures=(not self.is_entry_module),
            )

            # print("After pytype annotation module:")
            #print(ast.unparse(node))

            if self._needs_dataclass_initvar_import:
                self._ensure_dataclass_initvar_import(node)

            if self.helper_functions_added:
                helper_functions = self._create_helper_functions()
                for func in helper_functions:
                    self.ensure_all_locations(func)
                    ast.fix_missing_locations(func)
                node.body = helper_functions + node.body

            if self.range_getitem_helper_added:
                helper = self._create_range_getitem_helper()
                self.ensure_all_locations(helper)
                node.body = [helper] + node.body

            if self._needs_dataclass_field_helper:
                helper_class = self._build_dataclass_field_helper_class(node)
                node.body = [helper_class] + node.body

            if self._needs_dataclass_replace_error_helper:
                helper_fn = self._build_dataclass_replace_error_helper(node)
                node.body = [helper_fn] + node.body

            self._specialize_external_varargs()
            self._drop_unused_vararg_aliases(node)
            self._inject_vararg_specializations(node)

            if self._needs_dataclass_getattr_helper:
                helper_fn = self._build_dataclass_getattr_helper(node)
                node.body = [helper_fn] + node.body

            return node
        finally:
            self._eq_only_items_view_targets = saved_eq_only
            self._assignment_call_origins = saved_call_origins

    def visit_Module(self, node):
        """Back-compat entry point for callers not using import-aware seeds."""
        self.prepare_module(node)
        return self.finalize_module(node)
