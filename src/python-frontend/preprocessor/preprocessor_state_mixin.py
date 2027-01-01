"""State initialization for composed preprocessor mixins."""


class PreprocessorStateMixin:

    def _init_preprocessor_state(self, module_name):  # pylint: disable=too-many-statements
        self.target_name = ""
        self.functionDefaults = {}
        self.hoisted_default_names = set()
        self.functionParams = {}
        self.module_name = module_name
        self.is_range_loop = False
        self.known_variable_types = {}
        self.range_loop_counter = 0
        self.iterable_loop_counter = 0
        self.enumerate_loop_counter = 0
        self._iter_counter = 0
        self.iterator_classes = set()
        self.iterator_params = set()
        self.helper_functions_added = False
        self.range_getitem_helper_added = False
        self.functionKwonlyParams = {}
        self.static_methods = set()
        self.is_entry_module = False
        self.hoisted_classes = {}
        self._builtin_shadow_names = None
        # The parameters of the defs being visited: a call through one is no call of a def.
        self._enclosing_params = frozenset()
        self._unobservable_builtin_keys = frozenset()
        self._closed_lambda_bindings = {}
        self._fixed_length_starred = {}
        self._vararg_alias_calls = {}
        self._vararg_alias_stmts = []
        self._redefined_names = set()
        self.functionVarargs = set()
        self.functionAnyKeywords = set()
        self._vararg_func_defs = {}
        self._vararg_module_defs = set()
        self._vararg_callee_defs = {}
        self._vararg_specializations = {}
        self._vararg_dropped_defs = set()
        self._vararg_scope_stack = []
        self._vararg_def_owners = {}
        self._vararg_owner_specs = {}
        # (name, arity) -> copy of a variadic def an importer calls; see
        # _specialize_external_varargs and _call_imported_vararg_spec.
        self.external_vararg_arities = {}
        self.exported_vararg_specs = {}
        self._imported_vararg_specs = {}
        self._used_imported_vararg_specs = {}
        self._vararg_once_bound = set()
        # Calls the entry module makes into a def of this module, by def name,
        # and the names that module binds; see _specialise_requested_function.
        self.external_type_calls = {}
        self.blocked_type_functions = set()
        self.external_bound_names = set()
        self.exported_type_specs = {}
        self.listcomp_counter = 0
        self.comprehension_targets = set()
        self.outer_stored_names = set()
        self.literals_changed_across_scopes = set()
        self.rebindable_names = None
        self.rebindable_attributes = set()
        self.functools_reduce_names = set()
        self.functools_module_names = set()
        self.minmax_key_counter = 0
        self.variable_annotations = {}
        self.function_return_annotations = {}
        self.class_attr_annotations = {}
        self.instance_class_map = {}
        self.attr_list_element_classes = {}
        self.decimal_imported = False
        self.decimal_module_imported = False
        self.decimal_class_alias = None
        self.decimal_module_alias = None
        self.defaultdict_imported = False
        self.defaultdict_alias = None
        self.collections_module_imported = False
        self.collections_module_alias = None
        self.numpy_module_names = set()
        self.numpy_constructor_names = {}
        self._subscript_inferred_vars = set()
        self.generator_funcs = set()
        self.early_return_generator_funcs = set()
        self.generator_vars = {}
        self.generator_func_defs = {}
        self.generator_next_index = {}
        self.generator_emitted_init = set()
        self._gen_next_blacklist = set()
        self._gen_dynamic = set()
        self._gen_param_bindings = {}
        # Sequence-iterator protocol lowering (range_iter): maps a name bound to
        # a statically-sized sequence (range()/list/tuple literal) to that
        # length, an iterator var (from ``seq.__iter__()``) to its captured
        # length, the running per-iterator consumption index, and the set of
        # iterator names disqualified because they are consumed inside a loop or
        # rebound (so static index tracking would be unsound).
        self._static_seq_len = {}
        self.seq_iterator_length = {}
        self.seq_iterator_index = {}
        self._seq_iter_blacklist = set()
        self.dict_items_vars = {}
        self._class_defines_items = False
        self._defaultdict_factory = {}
        self._defaultdict_initialized_keys = {}
        self.het_dict_literals = {}
        self.het_value_dict_literals = {}
        # Names currently bound to a dict literal (any key types). Used to
        # rewrite list(d)/sorted(d) into the correctly-typed d.keys() path.
        self.dict_literal_vars = set()
        # Pre-pass results for unannotated parameter-dict element recovery
        # (#5444): function name -> list of per-call positional shape lists,
        # where each entry is the inferred dict[K, V] annotation of that
        # argument (or None when unknown). Argument names are resolved within
        # the scope of their call site so a function-local dict never poisons a
        # same-named module global. Recovery succeeds only when every call site
        # agrees (see _recover_param_dict_annotation).
        self._dict_param_call_shapes = {}
        self.bound_method_vars = {}
        self.unscoped_binding_names = set()
        self._bound_method_scopes = []
        # Filled by _scan_fixed_receivers; empty, an unpacked bound method
        # is never resolved at its calls.
        self.fixed_receivers = {}
        self.once_bound_names = set()
        self.once_bound_values = {}
        self.module_statements = {}
        self.unbound_checked_globals = set()
        # Name -> values stored by `name[key] = value` anywhere in the module.
        self.subscript_stored_values = {}
        self.dict_merge_targets = set()
        self.variable_names = set()
        self.scope_binding_counts = {}
        self.in_order_bindings = set()
        self.called_names = set()
        self.referenced_names = set()
        # nondet_list/nondet_dict the module defines itself, so the
        # rewrite to a typed builder must leave those calls alone.
        self.shadowed_nondet_collections = set()
        # Names bound only by a module-level `import`, whose attributes may
        # name nondet functions as the bare imported names do.
        self.imported_module_names = set()
        self.list_literal_values = {}
        # Names bound to a dict literal, mapped to that literal; invalidated on
        # any mutation, scoped like list_literal_values.
        self.dict_literal_values = {}
        # Module-level ``def f(p): return <expr>``: name -> (param, expr).
        self._single_return_funcs = {}
        self._param_subscripting_funcs = set()
        self._plain_function_names = set()
        # Map var -> RHS Call node; used by _apply_assert_eq_rewrites to
        # substitute the Name back to its defining call.
        self._assignment_call_origins = {}
        # Items-view target names safe to neutralise to `[]` at Assign time.
        # Populated by _scan_eq_only_items_view_targets per scope.
        self._eq_only_items_view_targets = set()
        self.newtype_vars = set()
        self.newtype_names = {"NewType"}
        self.typing_module_names = set()
        self._typing_imported_names = set()
        self._with_counter = 0
        self._unroll_counter = 0
        self.type_aliases = {}
        self._dataclass_decorator_names = {"dataclass"}
        self._dataclass_field_names = {"field"}
        self._dataclass_initvar_names = {"InitVar"}
        self._dataclass_is_dataclass_names = {"is_dataclass"}
        self._dataclass_fields_api_names = {"fields"}
        self._dataclass_asdict_names = {"asdict"}
        self._dataclass_astuple_names = {"astuple"}
        self._dataclass_replace_names = {"replace"}
        self.dataclasses_module_names = {"dataclasses"}
        self._typing_classvar_names = {"ClassVar"}
        self._classes_with_post_init = set()
        self._dataclass_class_specs = {}
        self._needs_dataclass_field_helper = False
        self._needs_dataclass_replace_error_helper = False
        self._needs_dataclass_getattr_helper = False
        self._needs_dataclass_initvar_import = False
        self._assert_eq_counter = 0
        self._known_literal_values = {}
        self._identity_functions = set()
        self.exported_range_aliases = set()
        self.exported_range_wrappers = {}
        self.module_dunder_all = None
        self._pending_method_default_inits = []
        self._class_stack = []
