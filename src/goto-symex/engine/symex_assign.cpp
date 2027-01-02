#include <algorithm>
#include <cassert>
#include <climits>
#include <functional>
#include <optional>
#include <unordered_map>
#include <goto-programs/loop_numbers.h>
#include <goto-symex/engine/dynamic_allocation.h>
#include <goto-symex/scheduler/execution_state.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <goto-symex/witness/witnesses.h>
#include <util/lang/c_types.h>
#include <util/symtab/cprover_prefix.h>
#include <util/expr/expr_util.h>
#include <util/expr/simplify_assumptions.h>
#include <util/base/i2string.h>
#include <util/message/message.h>
#include <util/base/usr_utils.h>
#include <irep2/irep2.h>
#include <util/irep/migrate.h>
#include <util/irep/std_expr.h>

/// A literal holding one lvalue per element: an array member, or a vector a
/// dereference rebuilt lane by lane (#7907).
static bool is_elementwise_literal(const expr2tc &e)
{
  return is_constant_array2t(e) || is_constant_vector2t(e);
}

static void collect_if_arms(const expr2tc &lhs, std::vector<expr2tc> &arms)
{
  if (!is_if2t(lhs))
  {
    arms.push_back(lhs);
    return;
  }
  collect_if_arms(to_if2t(lhs).true_value, arms);
  collect_if_arms(to_if2t(lhs).false_value, arms);
}

/// The structs whose member \p arm writes, innermost first.
static std::vector<expr2tc> written_struct_bases(expr2tc arm)
{
  std::vector<expr2tc> bases;
  while (true)
  {
    if (is_member2t(arm))
    {
      arm = to_member2t(arm).source_value;
      if (is_struct_type(arm))
        bases.push_back(arm);
    }
    else if (is_index2t(arm))
      arm = to_index2t(arm).source_value;
    else if (is_typecast2t(arm))
      arm = to_typecast2t(arm).from;
    else if (is_bitcast2t(arm))
      arm = to_bitcast2t(arm).from;
    else if (is_byte_extract2t(arm))
      arm = to_byte_extract2t(arm).source_value;
    else if (is_extract2t(arm))
      arm = to_extract2t(arm).from;
    else if (is_concat2t(arm))
      arm = to_concat2t(arm).side_1;
    else
      return bases;
  }
}

/// The struct whose members most arms of \p lhs write, the innermost on a
/// tie, if at least two arms do; nil otherwise.
static expr2tc struct_written_by_arms(const expr2tc &lhs)
{
  std::vector<expr2tc> arms;
  collect_if_arms(lhs, arms);
  std::vector<std::vector<expr2tc>> bases;
  bases.reserve(arms.size());
  for (const expr2tc &arm : arms)
    bases.push_back(written_struct_bases(arm));

  std::unordered_map<expr2tc, size_t, irep2_hash> counts;
  for (const auto &arm_bases : bases)
    for (const expr2tc &base : arm_bases)
      ++counts[base];

  expr2tc best;
  size_t best_count = 1;
  for (const auto &arm_bases : bases)
    for (const expr2tc &base : arm_bases)
      if (counts[base] > best_count)
      {
        best = base;
        best_count = counts[base];
      }
  return best;
}

/// \p src with its member \p name replaced by \p value.
static expr2tc
with_member(const expr2tc &src, const irep_idt &name, const expr2tc &value)
{
  type2tc str_type = array_type2tc(
    get_uint8_type(), gen_ulong(name.as_string().size() + 1), false);
  return with2tc(
    src->type,
    src,
    constant_string2tc(str_type, name, constant_string_kindt::DEFAULT),
    value);
}

/// The members leading from \p base to \p e, if \p e is reached from \p base
/// through struct members only.
static std::optional<std::vector<irep_idt>>
struct_member_path(expr2tc e, const expr2tc &base)
{
  std::vector<irep_idt> path;
  while (is_member2t(e) && is_struct_type(to_member2t(e).source_value))
  {
    path.push_back(to_member2t(e).member);
    e = to_member2t(e).source_value;
    if (e == base)
    {
      std::reverse(path.begin(), path.end());
      return path;
    }
  }
  return std::nullopt;
}

static bool
is_strict_prefix(const std::vector<irep_idt> &p, const std::vector<irep_idt> &q)
{
  return p.size() < q.size() && std::equal(p.begin(), p.end(), q.begin());
}

/// \p e with each subexpression equal to a key of \p values replaced, in one
/// pass: a replacement is not searched again. An address names an object, not
/// the value stored in it, so nothing under an address_of is replaced.
static expr2tc replace_subexprs(
  expr2tc e,
  const std::vector<std::pair<expr2tc, expr2tc>> &values)
{
  if (is_address_of2t(e))
    return e;
  for (const auto &[from, to] : values)
    if (e == from)
      return to;
  e->Foreach_operand([&values](expr2tc &op) {
    if (!is_nil_expr(op))
      op = replace_subexprs(op, values);
  });
  return e;
}

goto_symext::goto_symext(
  const namespacet &_ns,
  contextt &_new_context,
  const goto_functionst &_goto_functions,
  std::shared_ptr<symex_targett> _target,
  optionst &opts)
  : options(opts),
    guard_identifier_s("goto_symex::guard"),
    first_loop(0),
    total_claims(0),
    remaining_claims(0),
    simplified_claims(0),
    max_unwind(options.get_option("unwind").c_str()),
    ns(_ns),
    new_context(_new_context),
    goto_functions(_goto_functions),
    target(std::move(_target)),
    cur_state(nullptr),
    no_return_value_opt(options.get_bool_option("no-return-value-opt")),
    stack_limit(atol(options.get_option("stack-limit").c_str())),
    total_stack_limit(atol(options.get_option("total-stack-limit").c_str())),
    depth_limit(atol(options.get_option("depth").c_str())),
    break_insn(atol(options.get_option("break-at").c_str())),
    memory_leak_check(options.get_bool_option("memory-leak-check")),
    no_reachable_memleak(options.get_bool_option("no-reachable-memory-leak")),
    no_assertions(options.get_bool_option("no-assertions")),
    check_vacuity(options.get_bool_option("check-vacuity")),
    no_simplify(options.get_bool_option("no-simplify")),
    no_unwinding_assertions(options.get_bool_option("no-unwinding-assertions")),
    partial_loops(options.get_bool_option("partial-loops")),
    k_induction(options.is_kind()),
    k_step(
      k_induction || options.get_bool_option("incremental-bmc") ||
      options.get_bool_option("falsification") ||
      options.get_bool_option("termination")),
    base_case(options.get_bool_option("base-case")),
    forward_condition(options.get_bool_option("forward-condition")),
    inductive_step(options.get_bool_option("inductive-step")),
    validate_witness(options.get_bool_option("validate-violation-witness"))
{
  const std::string &set = options.get_option("unwindset");
  unsigned int length = set.length();

  for (unsigned int idx = 0; idx < length; idx++)
  {
    std::string::size_type next = set.find(',', idx);
    std::string val = set.substr(idx, next - idx);
    unsigned long id = atoi(val.substr(0, val.find(':', 0)).c_str());
    BigInt uw(val.substr(val.find(':', 0) + 1).c_str());
    unwind_set[id] = uw;
    if (next == std::string::npos)
      break;
    idx = next;
  }

  // Parse --unwindsetname option (name:loop_index:bound,...)
  const std::string &func_set = options.get_option("unwindsetname");
  if (!func_set.empty())
  {
    std::string::size_type start = 0;
    while (start < func_set.length())
    {
      std::string::size_type comma = func_set.find(',', start);
      std::string val = func_set.substr(
        start, comma == std::string::npos ? std::string::npos : comma - start);

      // Parse name:index:bound from the right: only the last two fields are
      // fixed, and a USR name is itself colon-prefixed (`c:@F@f#`).
      std::string::size_type bound_colon = val.rfind(':');
      std::string::size_type index_colon =
        bound_colon == std::string::npos || bound_colon == 0
          ? std::string::npos
          : val.rfind(':', bound_colon - 1);

      if (index_colon != std::string::npos)
      {
        std::string user_name = val.substr(0, index_colon);
        unsigned loop_index = atoi(
          val.substr(index_colon + 1, bound_colon - index_colon - 1).c_str());
        BigInt bound(val.substr(bound_colon + 1).c_str());

        // Key on the name --show-loops prints. A user name cannot be turned
        // back into a function id: ESBMC ids follow clang's USR spelling, so a
        // C function is `c:@F@f` while a C++ one carries its parameter
        // mangling (`c:@F@f#i#`). Normalising the id down to the user name is
        // the only direction that matches both.
        std::string key_name = usr_to_user_name(user_name);

        // Only add valid entries (must have function name)
        if (!key_name.empty())
          unwind_func_set[std::make_pair(key_name, loop_index)] = bound;
      }

      if (comma == std::string::npos)
        break;
      start = comma + 1;
    }
  }

  // Build mapping: global_loop_id -> (function_name, per-function loop index)
  // Also populate unwind_set from #pragma unroll annotations
  for (const auto &func_pair : _goto_functions.function_map)
  {
    unsigned position = 0;
    for (const auto &instruction : func_pair.second.body.instructions)
    {
      if (instruction.is_backwards_goto())
      {
        loop_id_to_func_index[instruction.loop_number] =
          loop_name(instruction, func_pair.first, position++);

        // Handle #pragma unroll annotations
        // pragma_unroll_count: 0 = not specified, UINT_MAX = unlimited, else =
        // specific count
        if (instruction.pragma_unroll_count > 0)
        {
          unwind_set[instruction.loop_number] =
            instruction.pragma_unroll_count == UINT_MAX
              ? 0
              : BigInt(instruction.pragma_unroll_count);
          log_debug(
            "[symex]",
            "Applying #pragma unroll {} to loop {} in file {} line "
            "{} column {} function {}",
            unwind_set[instruction.loop_number],
            instruction.loop_number,
            instruction.location.get_file(),
            instruction.location.get_line(),
            instruction.location.get_column(),
            instruction.location.get_function());
        }
      }
    }
  }

  art1 = nullptr;

  // Guard pruning is on by default (disable with --no-interval-symex-guard);
  // assertion pruning is opt-in via --interval-symex-assert. Build the online
  // interval domain when either is active.
  const bool guard_enabled =
    !options.get_bool_option("no-interval-symex-guard");
  const bool assert_enabled = options.get_bool_option("interval-symex-assert");
  if (guard_enabled || assert_enabled)
  {
    if (guard_enabled)
      options.set_option("interval-symex-guard", true);
    interval_domaint::set_options(options);
    interval_domain_state.emplace();
    interval_domain_state->make_top();
  }

  valid_ptr_arr_name = "c:@__ESBMC_alloc";
  alloc_size_arr_name = "c:@__ESBMC_alloc_size";
  dyn_info_arr_name = "c:@__ESBMC_is_dynamic";

  setup_inductive_claims();
}

goto_symext::goto_symext(const goto_symext &sym)
  : options(sym.options),
    ns(sym.ns),
    new_context(sym.new_context),
    goto_functions(sym.goto_functions)
{
  *this = sym;
}

goto_symext &goto_symext::operator=(const goto_symext &sym)
{
  unwind_set = sym.unwind_set;
  unwind_func_set = sym.unwind_func_set;
  loop_id_to_func_index = sym.loop_id_to_func_index;
  max_unwind = sym.max_unwind;
  total_claims = sym.total_claims;
  remaining_claims = sym.remaining_claims;
  simplified_claims = sym.simplified_claims;
  bounded_loop_truncations = sym.bounded_loop_truncations;
  guard_identifier_s = sym.guard_identifier_s;
  // These maps bind L2 generation numbers; a forked/replayed execution
  // state re-allocates generations from its snapshot's counters, so it
  // must start from the snapshot's bindings, not empty or stale ones.
  guard_definitions = sym.guard_definitions;
  copy_definitions = sym.copy_definitions;
  stored_pointer_bytes = sym.stored_pointer_bytes;
  guard_prefix_index = sym.guard_prefix_index;
  deferred_assumptions = sym.deferred_assumptions;
  depth_limit = sym.depth_limit;
  break_insn = sym.break_insn;
  memory_leak_check = sym.memory_leak_check;
  no_reachable_memleak = sym.no_reachable_memleak;
  no_assertions = sym.no_assertions;
  check_vacuity = sym.check_vacuity;
  no_simplify = sym.no_simplify;
  no_unwinding_assertions = sym.no_unwinding_assertions;
  partial_loops = sym.partial_loops;
  k_induction = sym.k_induction;
  k_step = sym.k_step;
  base_case = sym.base_case;
  forward_condition = sym.forward_condition;
  inductive_step = sym.inductive_step;
  first_loop = sym.first_loop;
  cut_loops = sym.cut_loops;
  base_case_cut_loops = sym.base_case_cut_loops;
  outermost_loop = sym.outermost_loop;
  single_instance_loops = sym.single_instance_loops;

  valid_ptr_arr_name = sym.valid_ptr_arr_name;
  alloc_size_arr_name = sym.alloc_size_arr_name;
  dyn_info_arr_name = sym.dyn_info_arr_name;

  dynamic_memory = sym.dynamic_memory;
  dynamic_object_sizes = sym.dynamic_object_sizes;
  uf_applications = sym.uf_applications;
  va_started = sym.va_started;
  va_copied_from = sym.va_copied_from;
  interval_domain_state = sym.interval_domain_state;

  stack_limit = sym.stack_limit;
  total_stack_limit = sym.total_stack_limit;
  no_return_value_opt = sym.no_return_value_opt;
  validate_witness = sym.validate_witness;
  witness_cursor = sym.witness_cursor;
  unresolved_reads = sym.unresolved_reads;
  rust_tracked_objects = sym.rust_tracked_objects;
  rust_tracked_objects_known = sym.rust_tracked_objects_known;

  // Art ptr is shared
  art1 = sym.art1;

  // Symex target is another matter; a higher up class needs to decide
  // whether we're duplicating it or using the same one.
  target = nullptr;

  return *this;
}

void goto_symext::do_simplify(expr2tc &expr)
{
  if (no_simplify)
    return;
  simplify(expr);
  if (stored_pointer_bytes.empty())
    return;
  restored_mapt restored;
  if (
    expr2tc e = restore_stored_pointers(expr, restored); e.get() != expr.get())
  {
    expr = e;
    simplify(expr);
  }
}

/// \p e without the casts and bitcasts between integers around it.
static const expr2tc &strip_integer_casts(const expr2tc &e)
{
  const expr2tc *p = &e;
  while ((is_bitcast2t(*p) || is_typecast2t(*p)) && is_bv_type(*p) &&
         is_bv_type(*(*p)->get_sub_expr(0)))
    p = (*p)->get_sub_expr(0);
  return *p;
}

void goto_symext::record_stored_pointer_byte(
  const expr2tc &renamed_lhs,
  const expr2tc &rhs)
{
  if (!is_array_type(rhs) || !is_with2t(rhs))
    return;
  const with2t &store = to_with2t(rhs);
  const expr2tc &value = strip_integer_casts(store.update_value);
  if (!is_constant_int2t(store.update_field) || !is_byte_extract2t(value))
    return;
  const expr2tc &bits = to_byte_extract2t(value).source_value;
  if (is_bitcast2t(bits) && pointer_survives_bitcast(to_bitcast2t(bits).from))
    stored_pointer_bytes.set(
      irep_idt(to_symbol2t(renamed_lhs).get_symbol_name()),
      {store.update_field, value});
}

/// The leaves of the concatenation \p e replaced by the pointer bytes stored
/// there; false if one is not such a byte.
bool goto_symext::substitute_stored_bytes(expr2tc &e) const
{
  if (is_concat2t(e))
  {
    concat2t &c = to_concat2t(e);
    return substitute_stored_bytes(c.side_1) &&
           substitute_stored_bytes(c.side_2);
  }
  const expr2tc &read = strip_integer_casts(e);
  if (!is_index2t(read) || !is_symbol2t(to_index2t(read).source_value))
    return false;
  const index2t &index = to_index2t(read);
  const auto *stored = stored_pointer_bytes.find(
    irep_idt(to_symbol2t(index.source_value).get_symbol_name()));
  if (!stored || stored->first != index.index)
    return false;
  e = stored->second;
  return true;
}

expr2tc goto_symext::restore_stored_pointers(
  const expr2tc &e,
  restored_mapt &restored) const
{
  // An array is a chain of stores, not a read.
  if (is_nil_expr(e) || is_array_type(e))
    return e;
  if (auto it = restored.find(e.get()); it != restored.end())
    return it->second;

  expr2tc result = e;
  if (is_concat2t(e))
  {
    if (expr2tc bytes = e; substitute_stored_bytes(bytes))
    {
      simplify(bytes);
      // Anything else is not one whole pointer.
      if (is_bitcast2t(bytes))
        result = bytes;
    }
  }
  else
  {
    std::vector<expr2tc> operands;
    bool changed = false;
    e->foreach_operand([&](const expr2tc &op) {
      operands.push_back(restore_stored_pointers(op, restored));
      changed |= operands.back().get() != op.get();
    });
    auto next = operands.begin();
    if (changed)
      result->Foreach_operand([&next](expr2tc &op) { op = *next++; });
  }
  restored.emplace(e.get(), result);
  return result;
}

expr2tc goto_symext::branch_decision_guard(const expr2tc &guard) const
{
  if (!no_simplify)
    return guard;

  expr2tc decided = guard;
  simplify(decided);
  return decided;
}

void goto_symext::handle_sideeffect(
  const expr2tc &lhs,
  const sideeffect2t &effect,
  const guard2tc &guard)
{
  switch (effect.kind)
  {
  case sideeffect2t::allockind::cpp_new:
  case sideeffect2t::allockind::cpp_new_arr:
    symex_cpp_new(lhs, effect, guard);
    break;
  case sideeffect2t::allockind::realloc:
    symex_realloc(lhs, effect, guard2tc());
    break;
  case sideeffect2t::allockind::malloc:
    symex_malloc(lhs, effect, guard);
    break;
  case sideeffect2t::allockind::alloca:
    symex_alloca(lhs, effect, guard);
    break;
  case sideeffect2t::allockind::va_arg:
    symex_va_arg(lhs, effect, guard);
    break;
  case sideeffect2t::allockind::printf2:
    // Do nothing for printf
    break;
  case sideeffect2t::allockind::old_snapshot:
    // __ESBMC_old() snapshots are handled during contract processing.
    // If we encounter one here, it means we're in the original function body
    // (contracts_original_xxx) where the ensures/requires clause is still
    // present. Store the ADDRESS of the inner expression in lhs (void*), so
    // that
    // *(T*)lhs correctly reads the value via pointer dereference.
    // The ensures/requires in contracts_original evaluate BEFORE the function
    // body modifies anything, so address_of(inner) gives the correct pre-state
    // value.
    {
      expr2tc inner = effect.operand;

      // Only an lvalue has an address. When the snapshotted expression reads
      // through a pointer into an untyped allocation -- which is what
      // __ESBMC_is_fresh produces, a byte array -- dereference lowering hands
      // back a value reassembled from bytes rather than a place, and taking
      // its address reaches the SMT layer as address_of(bitcast(concat(...)))
      // and aborts there. Materialise the value into storage of its own and
      // point at that instead: `*(T*)lhs` still reads the pre-state value,
      // which is all the caller wants.
      if (!is_lvalue(inner))
        inner = materialise_old_snapshot(inner, guard);

      // address_of2tc(subtype, expr): subtype is T, result type is T*
      expr2tc addr = address_of2tc(inner->type, inner);
      // Cast to lhs type (void*)
      expr2tc result = addr;
      if (result->type != lhs->type)
        result = typecast2tc(lhs->type, result);
      symex_assign(code_assign2tc(lhs, result), true, guard);
    }
    break;
  case sideeffect2t::allockind::assigns_target:
    // __ESBMC_assigns() targets are handled during contract processing
    // In --enforce-contract mode, the assigns clause is extracted and checked,
    // but we don't need to execute anything here during symex.
    // Simply ignore the assigns_target side effect.
    break;
  default:
    assert(0 && "unexpected side effect");
  }
}

bool goto_symext::handle_conditional(
  const expr2tc &lhs,
  const if2t &if_effect,
  const guard2tc &guard)
{
  bool has_sideeffect = false;
  const expr2tc &cond = if_effect.cond;
  const expr2tc &true_value = if_effect.true_value;
  const expr2tc &false_value = if_effect.false_value;

  // Handle true_value side effects
  if (is_sideeffect2t(true_value))
  {
    guard2tc g(guard);
    g.add(cond);
    handle_sideeffect(lhs, to_sideeffect2t(true_value), g);
    has_sideeffect = true;
  }

  // Handle false_value side effects
  if (is_sideeffect2t(false_value))
  {
    guard2tc g(guard);
    g.add(not2tc(cond));
    handle_sideeffect(lhs, to_sideeffect2t(false_value), g);
    has_sideeffect = true;
  }

  return has_sideeffect;
}

/// Give \p value storage of its own and return a reference to it, so that the
/// caller has something addressable holding the pre-state value.
expr2tc goto_symext::materialise_old_snapshot(
  const expr2tc &value,
  const guard2tc &guard)
{
  static unsigned counter = 0;

  symbolt symbol;
  symbol.name = "old_snapshot_value_" + i2string(counter++);
  symbol.id = "symex::" + id2string(symbol.name);
  symbol.lvalue = true;
  symbol.mode = "C";
  const type2tc type = ns.follow(value->type);
  symbol.set_type(type);
  new_context.add(symbol);

  expr2tc place = symbol2tc(type, symbol.id);
  symex_assign(code_assign2tc(place, value), true, guard);
  return place;
}

static bool contains_dereference(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (is_dereference2t(e))
    return true;
  bool found = false;
  e->foreach_operand(
    [&found](const expr2tc &op) { found = found || contains_dereference(op); });
  return found;
}

void goto_symext::symex_assign(
  const expr2tc &code_assign,
  const bool hidden,
  const guard2tc &guard)
{
  const code_assign2t &code = to_code_assign2t(code_assign);

  // A variable-length array's size reaches symex only here; bound it before the
  // object it sizes can put an offset above PTRDIFF_MAX in the comparator. R40.
  bound_dynamic_object_size(code);

  // Sanity check: if the target has zero size, then we've ended up assigning
  // to/from either a C++ POD class with no fields or an empty C struct or
  // union. The rest of the model checker isn't rated for dealing with this
  // concept; perform a NOP.
  /* TODO: either we support empty classes/structs/unions, or we don't. */
  if (
    (is_structure_type(code.target->type)) &&
    (struct_union_members(code.target->type).empty()))

    return;

  expr2tc original_lhs = code.target;
  const bool through_pointer = contains_dereference(original_lhs);
  expr2tc lhs = split_rewrite(code.target);
  expr2tc rhs = split_read(code.source, code.target);

  replace_nondet(lhs);
  replace_nondet(rhs);
  volatile_check(rhs);

  dereference(lhs, dereferencet::WRITE);
  dereference(rhs, dereferencet::READ);
  replace_dynamic_allocation(lhs);
  replace_dynamic_allocation(rhs);

  record_rust_tracked_object(lhs, rhs);

  replace_races_check(lhs);
  replace_races_check(rhs);
  simplify_python_builtins(rhs);

  // If rhs is a printf expression, handle it specially
  if (is_code_printf2t(rhs))
  {
    symex_printf(lhs, rhs);
  }

  // Handle sideeffect2t (side effects) expressions
  if (is_sideeffect2t(rhs))
  {
    handle_sideeffect(lhs, to_sideeffect2t(rhs), guard);
    return;
  }

  // Handle conditional (if2t) expressions
  if (is_if2t(rhs))
  {
    const if2t &if_effect = to_if2t(rhs);
    if (handle_conditional(lhs, if_effect, guard))
      return;
  }

  bool hidden_ssa = hidden || cur_state->top().hidden;
  if (!hidden_ssa)
  {
    auto const maybe_symbol = assigned_object(lhs, code.target);
    if (is_symbol2t(maybe_symbol))
    {
      auto const s = to_symbol2t(maybe_symbol).thename.as_string();
      hidden_ssa |= (s.contains('$')) || (s.contains("__ESBMC_"));
    }
  }

  guard2tc g(guard); // NOT the state guard!
  const bool saved_through_pointer = writing_through_pointer;
  writing_through_pointer = through_pointer;
  symex_assign_target(lhs, original_lhs, rhs, g, hidden_ssa);
  writing_through_pointer = saved_through_pointer;

  if (validate_witness && is_symbol2t(original_lhs))
  {
    const std::string nm = to_symbol2t(original_lhs).thename.as_string();
    if (nm.contains("$tmp::return_value$_"))
    {
      irep_idt call_line;
      if (cur_state->source.pc->is_return())
      {
        call_line = cur_state->top().calling_location.pc->location.get_line();
        symex_witness_function_return(original_lhs, call_line);
      }
      else
      {
        // A nondet call's function_return waypoint sits on its ')' (#9881).
        const locationt &call = cur_state->source.pc->location;
        symex_witness_function_enter(call.get_line());
        symex_witness_function_return(
          original_lhs, nondet_call_rparen(call).value_or(call).get_line());
      }
    }
  }
}

void goto_symext::symex_assign_rec(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  if (is_symbol2t(lhs))
  {
    symex_assign_symbol(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_index2t(lhs))
  {
    symex_assign_array(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_member2t(lhs))
  {
    symex_assign_member(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_if2t(lhs))
  {
    symex_assign_if(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_typecast2t(lhs) || is_bitcast2t(lhs))
  {
    symex_assign_typecast(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_constant_string2t(lhs) || is_null_object2t(lhs))
  {
    // ignore
  }
  else if (is_byte_extract2t(lhs))
  {
    symex_assign_byte_extract(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_concat2t(lhs))
  {
    symex_assign_concat(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_constant_struct2t(lhs))
  {
    symex_assign_structure(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_elementwise_literal(lhs))
  {
    symex_assign_array_structure(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_constant_union2t(lhs))
  {
    symex_assign_union(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_extract2t(lhs))
  {
    symex_assign_extract(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else if (is_bitand2t(lhs))
  {
    symex_assign_bitfield(lhs, full_lhs, rhs, full_rhs, guard, hidden);
  }
  else
  {
    log_error("assignment to {} not handled", get_expr_id(lhs));
    abort();
  }
}

void goto_symext::symex_assign_symbol(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden,
  const bool full_rhs_after_write)
{
  forget_unresolved_reads(to_symbol2t(lhs).thename);

  // Each failed dereference makes a fresh sink (make_failed_symbol), so a
  // write to one is never read back; its validity claim is already emitted.
  if (has_prefix(to_symbol2t(lhs).thename.as_string(), "symex::invalid_object"))
    return;

  // The step is guarded by the path guard, so its values are read only where
  // it holds (plan §16, Q6).
  const simplify_assumptions::sourcet source = path_conditions();
  const simplify_assumptions::canonicalt canonical = canonicaliser();
  const simplify_assumptions under_path_guard(source, canonical);

  // The step records the guard read in the state before the write, as the rhs
  // reads it; unrenamed, its L1 names would be free in the formula.
  expr2tc step_guard = guard.as_expr();
  if (!guard.is_true())
  {
    rhs = if2tc(rhs->type, step_guard, rhs, lhs);
    cur_state->rename(step_guard);
    do_simplify(step_guard);
  }

  cur_state->rename(rhs);
  // Kept whole so a size passed on to malloc still types the object.
  if (!is_sizeof2t(rhs))
    do_simplify(rhs);

  if (!is_nil_expr(full_rhs) && !full_rhs_after_write)
  {
    cur_state->rename(full_rhs);
    do_simplify(full_rhs);
  }

  expr2tc havoc_entry;
  if (cur_state->source.pc->loop_invariant_havoc)
  {
    havoc_entry = lhs;
    cur_state->rename(havoc_entry);
    note_loop_havoc(lhs, guard);
  }
  else if (in_loop_havoc_call)
    note_loop_havoc(lhs, guard);
  else if (writing_through_pointer)
    check_loop_write(lhs, guard);

  expr2tc renamed_lhs = lhs;
  cur_state->rename_type(renamed_lhs);
  // Reads past a loop-invariant havoc name its lhs, so pinning that to
  // havoc_entry pins every read (bmct::solve_from_loop_entry, #11027).
  cur_state->assignment(renamed_lhs, rhs, true, is_nil_expr(havoc_entry));

  if (!is_nil_expr(full_rhs) && full_rhs_after_write)
  {
    cur_state->rename(full_rhs);
    do_simplify(full_rhs);
  }

  // A guarded assignment wrapped rhs in an ite above, so only genuine
  // unconditional copies reach the copy-chain map.
  record_copy_definition(renamed_lhs, rhs);
  record_stored_pointer_byte(renamed_lhs, rhs);

  // Special case when the lhs is an array access, we need to get the
  // right symbol for the index
  expr2tc new_lhs = full_lhs;
  for (expr2tc *e = &new_lhs; is_index2t(*e); e = &to_index2t(*e).source_value)
    cur_state->rename(to_index2t(*e).index);

  if (is_member_ref2t(rhs))
    // In pointer-to-member, the following assignment will occur:
    // int S::* pm = &S::x;
    // This assignment is static and we do not need to generate an SSA for it,
    // we can simply skip it - constant propagation can handle it.
    return;

  guard2tc tmp_guard(cur_state->guard);
  tmp_guard.add(step_guard);

  // do the assignment
  target->assignment(
    tmp_guard.as_expr(),
    renamed_lhs,
    new_lhs,
    rhs,
    full_rhs,
    cur_state->source,
    cur_state->gen_stack_trace(),
    hidden,
    first_loop,
    havoc_entry);
}

void goto_symext::symex_assign_structure(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  const type2tc layout = struct_layout(lhs->type);
  const struct_type2t &structtype = to_struct_type(layout);
  const constant_struct2t &the_structure = to_constant_struct2t(lhs);

  // Explicitly project lhs fields out of structure, assignment will just undo
  // any member operations. If user is assigning to a structure literal, we
  // will croak after recursing. Otherwise, we are assigning to a re-constituted
  // structure, through dereferencing.
  unsigned int i = 0;
  for (auto const &it : structtype.members)
  {
    const expr2tc &lhs_memb = the_structure.datatype_members[i];
    expr2tc rhs_memb = member2tc(it, rhs, structtype.member_names[i]);
    symex_assign_rec(lhs_memb, full_lhs, rhs_memb, full_rhs, guard, hidden);
    i++;
  }
}

const std::vector<expr2tc> *
goto_symext::split_fields(const irep_idt &name) const
{
  return art1 ? art1->split_structs.all_fields(name) : nullptr;
}

expr2tc
goto_symext::assigned_object(const expr2tc &lhs, const expr2tc &target) const
{
  return get_base_object(is_split_whole(target) ? target : lhs);
}

bool goto_symext::is_split_whole(const expr2tc &target) const
{
  return is_symbol2t(target) && split_fields(to_symbol2t(target).thename);
}

void goto_symext::symex_assign_target(
  const expr2tc &lhs,
  const expr2tc &original_lhs,
  expr2tc &rhs,
  guard2tc &guard,
  const bool hidden)
{
  if (is_split_whole(original_lhs))
    symex_assign_split(lhs, original_lhs, rhs, guard, hidden);
  else
    symex_assign_rec(lhs, original_lhs, rhs, expr2tc(), guard, hidden);
}

expr2tc goto_symext::split_rewrite(const expr2tc &e) const
{
  if (!art1 || art1->split_structs.empty())
    return e;
  return art1->split_structs.rewrite(e);
}

expr2tc goto_symext::split_read(const expr2tc &e, const expr2tc &dest)
{
  expr2tc whole = split_rewrite(e);
  // A split destination takes the read field by field, so no literal is
  // carried, and reading through the symbol would lose a constant sibling
  // whenever a pointer field keeps #7597's pinned literal unpropagated.
  if (!is_split_whole(e) || (!is_nil_expr(dest) && is_split_whole(dest)))
    return whole;
  cur_state->rename(whole);
  std::vector<std::pair<expr2tc, expr2tc>> leaves;
  split_leaves(whole, whole, leaves);
  if (std::none_of(leaves.begin(), leaves.end(), [this](const auto &f) {
        return is_symbol2t(f.first) && art1->split_structs.is_opaque(f.first);
      }))
    return split_rewrite(e);
  guard2tc guard;
  expr2tc no_full_rhs;
  symex_assign_symbol(e, e, whole, no_full_rhs, guard, true);
  return e;
}

void goto_symext::split_rewrite_operands(std::vector<expr2tc> &operands) const
{
  for (expr2tc &op : operands)
    op = split_rewrite(op);
}

void goto_symext::split_leaves(
  const expr2tc &lhs,
  const expr2tc &rhs,
  std::vector<std::pair<expr2tc, expr2tc>> &leaves)
{
  const bool array = is_array_type(lhs->type);
  const std::vector<expr2tc> &fields =
    array ? to_constant_array2t(lhs).datatype_members
          : to_constant_struct2t(lhs).datatype_members;
  for (size_t k = 0; k < fields.size(); k++)
  {
    expr2tc rhs_k;
    if (is_constant_struct2t(rhs))
      rhs_k = to_constant_struct2t(rhs).datatype_members[k];
    else if (is_constant_array2t(rhs))
      rhs_k = to_constant_array2t(rhs).datatype_members[k];
    else if (array)
      rhs_k = index2tc(
        fields[k]->type, rhs, constant_int2tc(index_type2(), BigInt(k)));
    else
    {
      const struct_type2t &st = to_struct_type(lhs->type);
      rhs_k = member2tc(st.members[k], rhs, st.member_names[k]);
    }
    if (is_constant_struct2t(fields[k]) || is_constant_array2t(fields[k]))
      split_leaves(fields[k], rhs_k, leaves);
    else
      leaves.emplace_back(fields[k], rhs_k);
  }
}

void goto_symext::symex_assign_split(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  guard2tc &guard,
  const bool hidden)
{
  std::vector<std::pair<expr2tc, expr2tc>> leaves;
  split_leaves(lhs, rhs, leaves);
  const size_t last = leaves.size() - 1;
  const bool nondet = guard.is_true() && is_symbol2t(rhs) &&
                      has_prefix(to_symbol2t(rhs).thename, "nondet$symex::");
  // The step that prints shows the right-hand side, as a whole write of an
  // unsplit object does: a field's model value alone can lose a pointer's
  // provenance. Fields of a nondet write have no right-hand side to show.
  expr2tc printed;
  if (!hidden && !nondet)
  {
    printed = if2tc(rhs->type, guard.as_expr(), rhs, lhs);
    cur_state->rename(printed);
    do_simplify(printed);
  }
  for (size_t k = 0; k <= last; k++)
  {
    auto &[field, rhs_k] = leaves[k];
    // A fresh L2 name is as free as a nondet value; only a field the value
    // set could track needs the assignment step.
    if (nondet && k != last && split_structst::is_untracked_scalar(field->type))
    {
      expr2tc l1_field = field;
      cur_state->top().level1.rename(l1_field);
      cur_state->level2.make_assignment(l1_field, expr2tc(), expr2tc());
      continue;
    }
    expr2tc full_rhs = k != last || hidden ? expr2tc() : nondet ? lhs : printed;
    symex_assign_symbol(
      field, full_lhs, rhs_k, full_rhs, guard, hidden || k != last, nondet);
  }
}

void goto_symext::symex_assign_array_structure(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  const type2tc &subtype = array_or_vector_subtype(lhs->type);
  const std::vector<expr2tc> &elems =
    is_constant_vector2t(lhs) ? to_constant_vector2t(lhs).datatype_members
                              : to_constant_array2t(lhs).datatype_members;

  // Explicitly project lhs elements out of the array literal and recurse,
  // mirroring symex_assign_structure. This handles a re-constituted array
  // (e.g. an array-typed struct member surfaced by symex_assign_structure)
  // by assigning element-wise through the index expressions. A vector rebuilt
  // lane by lane is assigned the same way.
  //
  // The sibling constant_array_of2t (repeat-initialised array) is deliberately
  // not handled here: its members alias a single initializer value rather than
  // distinct element lvalues, so it falls through to the unhandled-lhs abort as
  // before. Projecting it would need per-index lvalues that it does not carry.
  for (std::size_t i = 0; i < elems.size(); i++)
  {
    const expr2tc &lhs_elem = elems[i];
    expr2tc rhs_elem =
      index2tc(subtype, rhs, constant_int2tc(index_type2(), BigInt(i)));
    symex_assign_rec(lhs_elem, full_lhs, rhs_elem, full_rhs, guard, hidden);
  }
}

void goto_symext::symex_assign_union(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // For unions, assign through the active member
  const constant_union2t &the_union = to_constant_union2t(lhs);
  // A member-less union has no active member to assign (#7498).
  if (the_union.datatype_members.empty())
    return;
  const expr2tc &lhs_memb = the_union.datatype_members[0];
  expr2tc rhs_memb = member2tc(lhs_memb->type, rhs, the_union.init_field);

  symex_assign_rec(lhs_memb, full_lhs, rhs_memb, full_rhs, guard, hidden);
}

void goto_symext::symex_assign_typecast(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // these may come from dereferencing on the lhs
  assert(lhs->type->type_id == rhs->type->type_id);

  expr2tc rhs_typecasted;
  expr2tc from;
  if (is_typecast2t(lhs))
  {
    assert(!is_array_type(lhs));
    assert(!is_vector_type(lhs));

    from = to_typecast2t(lhs).from;
    if (is_struct_type(lhs) && lhs->type != from->type)
    {
      /* See dereference_type_compare() for the conditions allowed here. */

      /* cast only between structs */
      assert(is_struct_type(from));

      /* lhs->type must be a prefix of from->type; the prefix could be empty
       * when it is, e.g., an empty C++ base class of from's type. */
      assert(to_struct_type(migrate_type_back(lhs->type))
               .is_prefix_of(to_struct_type(migrate_type_back(from->type))));

      const struct_type2t &lhs_data = to_struct_type(lhs->type);
      const struct_type2t &from_data = to_struct_type(from->type);

      size_t n = lhs_data.members.size();
      assert(n <= from_data.members.size());

      /* Only the prefix changes, the members untouched by this assignment stay
       * the same. Turn
       *
       *   (struct To)from := rhs
       *
       * into
       *
       *   from := new_rhs
       *
       * The 'new_rhs' is a big nested with2t
       *
       *   WITH (WITH (... (WITH from [? := ?]) ...) [? := ?]) [? := ?]
       *
       * where each element i in [0,n) has the form
       *
       *   WITH src_i [.from_name[i] := (from_type[i])rhs.lhs_name[i]]
       *
       * and where
       * - 'src_i' is the inner element, the initial 'src_0' is 'from';
       * - 'from_type[i]' is the type of the member in the struct type of 'from'
       *   and 'from_name[i]' is its member_name;
       * - 'lhs_name[i]' is the name of the corresponding member in the prefix
       *   type of lhs.
       */
      expr2tc new_rhs = from;
      const std::vector<type2tc> &lhs_type = lhs_data.members;
      const std::vector<irep_idt> &lhs_name = lhs_data.member_names;
      const std::vector<type2tc> &from_type = from_data.members;
      const std::vector<irep_idt> &from_name = from_data.member_names;
      for (size_t i = 0; i < n; i++)
      {
        new_rhs = with2tc(
          from->type,
          new_rhs,
          constant_string2tc(
            array_type2tc(
              get_uint8_type(), gen_ulong(from_name[i].size() + 1), false),
            from_name[i],
            constant_string_kindt::DEFAULT),
          typecast2tc(from_type[i], member2tc(lhs_type[i], rhs, lhs_name[i])));
      }

      /* XXX fbrausse: do we need to assign from := from in case the lhs->type
       *               is empty? */
      rhs_typecasted = new_rhs;
    }
    else
    {
      /* XXX fbrausse: is this really the semantics?
       * What about
       *
       *   (int)f := 42
       *
       * where f is a symbol of float type? */
      rhs_typecasted = typecast2tc(from->type, rhs);
    }
  }
  else
  {
    from = to_bitcast2t(lhs).from;
    rhs_typecasted = bitcast2tc(from->type, rhs);
  }

  symex_assign_rec(from, full_lhs, rhs_typecasted, full_rhs, guard, hidden);
}

void goto_symext::symex_assign_array(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // lhs must be index operand
  // that takes two operands: the first must be an array
  // the second is the index

  const index2t &index = to_index2t(lhs);

  assert(
    is_array_type(index.source_value) || is_vector_type(index.source_value));

  // turn
  //   a[i]=e
  // into
  //   a'==a WITH [i:=e]

  expr2tc new_rhs = rhs;
  if (new_rhs->type != index.type)
    new_rhs = typecast2tc(index.type, new_rhs);

  if (!is_nil_expr(full_rhs) && full_rhs->type != index.type)
    full_rhs = typecast2tc(index.type, full_rhs);

  new_rhs =
    with2tc(index.source_value->type, index.source_value, index.index, new_rhs);

  symex_assign_rec(
    index.source_value, full_lhs, new_rhs, full_rhs, guard, hidden);
}

bool goto_symext::record_member_store(
  const expr2tc &lhs,
  const expr2tc &rhs,
  const guard2tc &guard)
{
  const expr2tc &base = member_stores->base;
  std::optional<std::vector<irep_idt>> path = struct_member_path(lhs, base);
  if (!path)
    return false;

  // The stores of this arm share its guard and sit at the end.
  std::vector<member_store> &stores = member_stores->stores;
  expr2tc store_guard = guard.as_expr();
  auto arm = stores.end();
  while (arm != stores.begin() && std::prev(arm)->guard == store_guard)
    --arm;
  const std::vector<member_store> earlier(arm, stores.end());
  // Under a member this arm already wrote: store to that member instead.
  for (const member_store &store : earlier)
    if (is_strict_prefix(store.path, *path))
      return false;

  // Earlier stores of this arm have already happened when this one reads the
  // members they wrote, or a struct enclosing one.
  std::vector<std::pair<expr2tc, expr2tc>> written;
  for (const member_store &store : earlier)
  {
    written.emplace_back(store.member, store.value);
    std::vector<irep_idt> enclosing = store.path;
    for (expr2tc e = to_member2t(store.member).source_value; e != base;
         e = to_member2t(e).source_value)
    {
      enclosing.pop_back();
      if (std::none_of(written.begin(), written.end(), [&e](const auto &w) {
            return w.first == e;
          }))
      {
        std::vector<const member_store *> inside;
        for (const member_store &s : earlier)
          if (is_strict_prefix(enclosing, s.path))
            inside.push_back(&s);
        written.emplace_back(
          e, merge_member_stores(e, enclosing.size(), inside, false));
      }
    }
  }
  expr2tc value = replace_subexprs(rhs, written);

  stores.erase(
    std::remove_if(
      arm,
      stores.end(),
      [&path](const member_store &store) {
        return store.path == *path || is_strict_prefix(*path, store.path);
      }),
    stores.end());
  stores.push_back({lhs, std::move(*path), store_guard, value});
  return true;
}

expr2tc goto_symext::merge_member_stores(
  const expr2tc &obj,
  size_t depth,
  const std::vector<const member_store *> &stores,
  bool guarded) const
{
  const struct_type2t &type = to_struct_type(obj->type);
  std::unordered_map<irep_idt, std::vector<const member_store *>, irep_id_hash>
    stores_of;
  for (const member_store *store : stores)
    stores_of[store->path[depth]].push_back(store);
  std::vector<expr2tc> members;
  std::vector<const member_store *> union_stores;
  for (size_t i = 0; i < type.members.size(); i++)
  {
    expr2tc value = member2tc(type.members[i], obj, type.member_names[i]);
    auto found = stores_of.find(type.member_names[i]);
    if (found != stores_of.end())
    {
      std::vector<const member_store *> whole;
      std::vector<const member_store *> inside;
      for (const member_store *store : found->second)
        (store->path.size() == depth + 1 ? whole : inside).push_back(store);
      if (!inside.empty())
        value = merge_member_stores(value, depth + 1, inside, guarded);
      for (const member_store *store : whole)
      {
        if (!guarded)
          value = store->value;
        else if (is_union_type(type.members[i]))
          union_stores.push_back(store);
        else
          value = if2tc(type.members[i], store->guard, store->value, value);
      }
    }
    members.push_back(value);
  }
  const expr2tc merged = constant_struct2tc(obj->type, members);

  // The solvers encode a union written through a with2t, but not as an arm of
  // an if: store to it through the enclosing struct instead. Arms are
  // exclusive, so each arm's union stores apply to the members merged above.
  std::vector<std::pair<expr2tc, expr2tc>> arm_writes;
  for (const member_store *store : union_stores)
  {
    auto arm = std::find_if(
      arm_writes.begin(), arm_writes.end(), [store](const auto &w) {
        return w.first == store->guard;
      });
    if (arm == arm_writes.end())
      arm = arm_writes.insert(arm_writes.end(), {store->guard, merged});
    arm->second = with_member(arm->second, store->path.back(), store->value);
  }
  expr2tc result = merged;
  for (const auto &[guard, value] : arm_writes)
    result = if2tc(obj->type, guard, value, result);
  return result;
}

void goto_symext::symex_assign_member(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // symbolic execution of a struct member assignment

  // lhs must be member operand
  // that takes one operands, which must be a structure

  const member2t &member = to_member2t(lhs);

  assert(
    is_struct_type(member.source_value) || is_union_type(member.source_value) ||
    is_complex_type(member.source_value));

  const irep_idt &component_name = member.member;

  if (member_stores && record_member_store(lhs, rhs, guard))
    return;

  expr2tc real_lhs = member.source_value;

  // typecasts involved? C++ does that for inheritance.
  if (is_typecast2t(member.source_value))
  {
    const typecast2t &cast = to_typecast2t(member.source_value);
    if (is_null_object2t(cast.from))
    {
      // ignore
    }
    else
    {
      // remove the type cast, we assume that the member is there
      real_lhs = cast.from;
      assert(
        is_struct_type(real_lhs) || is_union_type(real_lhs) ||
        is_complex_type(member.source_value));
    }
  }

  // turn
  //   a.c=e
  // into
  //   a'==a WITH [c:=e]

  expr2tc new_rhs = with_member(real_lhs, component_name, rhs);

  symex_assign_rec(
    member.source_value, full_lhs, new_rhs, full_rhs, guard, hidden);
}

void goto_symext::narrow_arm_range(
  std::vector<arm_range> &ranges,
  size_t subject,
  const std::optional<BigInt> &lo,
  const std::optional<BigInt> &hi)
{
  auto it = std::find_if(ranges.begin(), ranges.end(), [&](const auto &r) {
    return r.subject == subject;
  });
  if (it == ranges.end())
    it = ranges.insert(ranges.end(), {subject, {}, {}});
  if (lo && (!it->lo || *it->lo < *lo))
    it->lo = lo;
  if (hi && (!it->hi || *hi < *it->hi))
    it->hi = hi;
}

/* Ranges implied by the conjuncts of cond that bound a subject by constants.
 * Other conjuncts only shrink the set further, so ignoring them is sound. */
void goto_symext::collect_arm_ranges(
  const expr2tc &cond,
  std::unordered_map<expr2tc, size_t, irep2_hash> &subjects,
  std::vector<arm_range> &ranges)
{
  auto index_of = [&subjects](const expr2tc &subject) {
    return subjects.try_emplace(subject, subjects.size()).first->second;
  };
  if (is_and2t(cond))
  {
    collect_arm_ranges(to_and2t(cond).side_1, subjects, ranges);
    collect_arm_ranges(to_and2t(cond).side_2, subjects, ranges);
  }
  else if (is_equality2t(cond))
  {
    const equality2t &eq = to_equality2t(cond);
    const bool rhs_const = is_constant_int2t(eq.side_2);
    if (rhs_const || is_constant_int2t(eq.side_1))
    {
      const BigInt c =
        to_constant_int2t(rhs_const ? eq.side_2 : eq.side_1).value;
      narrow_arm_range(
        ranges, index_of(rhs_const ? eq.side_1 : eq.side_2), c, c + BigInt(1));
    }
  }
  else if (is_lessthan2t(cond) && is_constant_int2t(to_lessthan2t(cond).side_2))
  {
    const lessthan2t &lt = to_lessthan2t(cond);
    narrow_arm_range(
      ranges, index_of(lt.side_1), {}, to_constant_int2t(lt.side_2).value);
  }
  else if (
    is_greaterthanequal2t(cond) &&
    is_constant_int2t(to_greaterthanequal2t(cond).side_2))
  {
    const greaterthanequal2t &ge = to_greaterthanequal2t(cond);
    narrow_arm_range(
      ranges, index_of(ge.side_1), to_constant_int2t(ge.side_2).value, {});
  }
}

bool goto_symext::arm_ranges_disjoint(
  const std::vector<arm_range> &a,
  const std::vector<arm_range> &b)
{
  for (const arm_range &x : a)
    for (const arm_range &y : b)
      if (
        x.subject == y.subject &&
        ((x.hi && y.lo && *x.hi <= *y.lo) || (y.hi && x.lo && *y.hi <= *x.lo)))
        return true;
  return false;
}

std::vector<goto_symext::arm_range> goto_symext::arm_ranges_hull(
  const std::vector<arm_range> &a,
  const std::vector<arm_range> &b)
{
  std::vector<arm_range> hull;
  for (const arm_range &x : a)
    for (const arm_range &y : b)
      if (x.subject == y.subject)
        hull.push_back(
          {x.subject,
           x.lo && y.lo ? std::min(x.lo, y.lo) : std::nullopt,
           x.hi && y.hi ? std::max(x.hi, y.hi) : std::nullopt});
  return hull;
}

void goto_symext::symex_assign_exclusive_if(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // An arm is guarded by its own condition and the negation of each outer
  // arm's, but a negation its condition already implies is left out, so the
  // guards stay linear in the number of arms when their ranges are disjoint.
  std::vector<negated_arm> &negated = member_stores->negated_arms;
  std::vector<negated_arm> outer = std::move(negated);
  const if2t &ifval = to_if2t(lhs);
  const expr2tc cond = ifval.cond;
  expr2tc rhs_copy = rhs;
  guard2tc old_guard(guard);

  auto assign_arm = [&](const expr2tc &arm, expr2tc &value, expr2tc &full) {
    if (is_if2t(arm))
      symex_assign_rec(arm, full_lhs, value, full, guard, hidden);
    else
    {
      for (const negated_arm &n : negated)
        guard.add(n.negation);
      symex_assign_rec(arm, full_lhs, value, full, guard, hidden);
    }
    guard = old_guard;
  };

  std::vector<arm_range> ranges;
  collect_arm_ranges(cond, member_stores->arm_subjects, ranges);
  negated.clear();
  for (auto n = outer.rbegin();
       n != outer.rend() && !arm_ranges_disjoint(ranges, *n->hull);
       ++n)
    if (!arm_ranges_disjoint(ranges, *n->ranges))
      negated.push_back(*n);
  std::reverse(negated.begin(), negated.end());
  guard.add(cond);
  assign_arm(ifval.true_value, rhs, full_rhs);

  negated = std::move(outer);
  std::vector<arm_range> hull =
    negated.empty() ? ranges : arm_ranges_hull(*negated.back().hull, ranges);
  negated.push_back(
    {not2tc(cond),
     std::make_shared<const std::vector<arm_range>>(std::move(ranges)),
     std::make_shared<const std::vector<arm_range>>(std::move(hull))});
  assign_arm(ifval.false_value, rhs_copy, full_rhs);
  negated.pop_back();
}

void goto_symext::symex_assign_if(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // we have (c?a:b)=e;

  if (!member_stores)
  {
    expr2tc base = struct_written_by_arms(lhs);
    if (!is_nil_expr(base))
    {
      symex_assign_member_arms(
        lhs, base, full_lhs, rhs, full_rhs, guard, hidden);
      return;
    }
  }

  if (member_stores)
  {
    symex_assign_exclusive_if(lhs, full_lhs, rhs, full_rhs, guard, hidden);
    return;
  }

  // need to copy rhs -- it gets destroyed
  expr2tc rhs_copy = rhs;
  const if2t &ifval = to_if2t(lhs);

  expr2tc cond = ifval.cond;

  guard2tc old_guard(guard);

  guard.add(cond);
  symex_assign_rec(ifval.true_value, full_lhs, rhs, full_rhs, guard, hidden);
  guard = old_guard;

  expr2tc not_cond = not2tc(cond);
  guard.add(not_cond);
  symex_assign_rec(
    ifval.false_value, full_lhs, rhs_copy, full_rhs, guard, hidden);
  guard = std::move(old_guard);
}

void goto_symext::symex_assign_member_arms(
  const expr2tc &lhs,
  const expr2tc &base,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // Arms that write other objects are assigned before the merged store, so
  // every arm's condition must be read in the state before any of them.
  std::function<void(expr2tc &)> rename_conditions = [&](expr2tc &e) {
    if (!is_if2t(e))
      return;
    if2t &arm = to_if2t(e);
    cur_state->rename(arm.cond);
    rename_conditions(arm.true_value);
    rename_conditions(arm.false_value);
  };
  expr2tc arms = lhs;
  rename_conditions(arms);

  member_store_collector collector{base, {}, {}, {}};
  {
    struct collecting
    {
      member_store_collector *&stores;
      ~collecting()
      {
        stores = nullptr;
      }
    } scope{member_stores};
    member_stores = &collector;
    symex_assign_if(arms, full_lhs, rhs, full_rhs, guard, hidden);
  }

  // The arms of an if are exclusive, so each store reads the members as they
  // were before the assignment, and at most one store's guard holds. Each
  // store's guard already includes the assignment's guard.
  std::vector<const member_store *> stores;
  stores.reserve(collector.stores.size());
  for (const member_store &store : collector.stores)
    stores.push_back(&store);
  expr2tc new_rhs = merge_member_stores(base, 0, stores, true);
  guard2tc unguarded;
  symex_assign_rec(base, full_lhs, new_rhs, full_rhs, unguarded, hidden);
}

void goto_symext::symex_assign_byte_extract(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  // we have byte_extract_X(l, b)=r
  // turn into l=byte_update_X(l, b, r)

  // Grief: multi dimensional arrays.
  const byte_extract2t &extract = to_byte_extract2t(lhs);

  if (is_multi_dimensional_array(extract.source_value))
  {
    const array_type2t &arr_type = to_array_type(extract.source_value->type);
    assert(
      !is_multi_dimensional_array(arr_type.subtype) &&
      "Can't currently byte extract through more than two dimensions of "
      "array right now, sorry");
    expr2tc subtype_sz =
      constant_int2tc(index_type2(), type_byte_size(arr_type.subtype));
    expr2tc div = div2tc(index_type2(), extract.source_offset, subtype_sz);
    expr2tc mod = modulus2tc(index_type2(), extract.source_offset, subtype_sz);
    do_simplify(div);
    do_simplify(mod);

    expr2tc idx = index2tc(arr_type.subtype, extract.source_value, div);
    expr2tc be2 =
      byte_update2tc(arr_type.subtype, idx, mod, rhs, extract.big_endian);
    expr2tc store =
      with2tc(extract.source_value->type, extract.source_value, div, be2);
    symex_assign_rec(
      extract.source_value, full_lhs, store, full_rhs, guard, hidden);
  }
  else
  {
    expr2tc new_rhs = byte_update2tc(
      extract.source_value->type,
      extract.source_value,
      extract.source_offset,
      rhs,
      extract.big_endian);

    symex_assign_rec(
      extract.source_value, full_lhs, new_rhs, full_rhs, guard, hidden);
  }
}

void goto_symext::symex_assign_concat(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &,
  guard2tc &guard,
  const bool hidden)
{
  assert(is_scalar_type(rhs));
  const concat2t &cat = to_concat2t(lhs);

  // A byte assembled from bit-field slices (dereferencet::bit_field_byte):
  // split the value by bits, the low ones going to side_2.
  if (cat.type->get_width() <= config.ansi_c.char_width)
  {
    cur_state->rename(rhs);
    const unsigned int low = cat.side_2->type->get_width();
    const unsigned int width = cat.type->get_width();
    expr2tc high_part = extract2tc(cat.side_1->type, rhs, width - 1, low);
    expr2tc low_part = extract2tc(cat.side_2->type, rhs, low - 1, 0);
    symex_assign_rec(cat.side_2, full_lhs, low_part, rhs, guard, hidden);
    symex_assign_rec(cat.side_1, full_lhs, high_part, rhs, guard, hidden);
    return;
  }

  // Second attempt at this code: byte stitching guarantees that all the concats
  // occur in one large grouping. Produce a list of them.
  std::list<expr2tc> operand_list;
  expr2tc cur_concat = lhs;
  while (is_concat2t(cur_concat) &&
         cur_concat->type->get_width() > config.ansi_c.char_width)
  {
    const concat2t &cat2 = to_concat2t(cur_concat);
    operand_list.push_back(cat2.side_2);
    cur_concat = cat2.side_1;
  }

  // Add final operand to list
  operand_list.push_back(cur_concat);

#ifndef NDEBUG
  for (auto const &foo : operand_list)
    assert(foo->type->get_width() == 8);
#endif
  assert((operand_list.size() * 8) == cat.type->get_width());

  bool is_big_endian =
    (config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN);

  // Pin one set of rhs version numbers: if we assign part of a value to itself,
  // it'll change during the assignment
  cur_state->rename(rhs);

  // Produce a corresponding set of byte extracts from the rhs value.
  // operand_list was built by peeling side_2 first, so it runs in reverse of
  // the concat's left-to-right byte order. stitch_together_from_byte_array
  // nests the two endiannesses in opposite directions: little-endian puts
  // byte 0 last, which that reversal turns back into index i, while
  // big-endian puts byte 0 first, so the index has to be mirrored. Pairing
  // both the same way stored every multi-byte big-endian value byte-reversed
  // against the read that stitched it (#7044).
  std::list<expr2tc> extracts;
  for (unsigned int i = 0; i < operand_list.size(); i++)
  {
    unsigned int byte_idx = is_big_endian ? operand_list.size() - 1 - i : i;
    expr2tc byte = byte_extract2tc(
      get_uint_type(8), rhs, gen_ulong(byte_idx), is_big_endian);
    extracts.push_back(byte);
  }

  // Now proceed to pair them up
  assert(extracts.size() == operand_list.size());
  auto lhs_it = operand_list.begin();
  auto rhs_it = extracts.begin();
  while (lhs_it != operand_list.end())
  {
    expr2tc new_rhs = *rhs_it;
    const type2tc &type = (*lhs_it)->type;
    if (new_rhs->type != type)
      new_rhs = typecast2tc(type, new_rhs);
    symex_assign_rec(*lhs_it, full_lhs, new_rhs, rhs, guard, hidden);
    lhs_it++;
    rhs_it++;
  }
}

void goto_symext::symex_assign_extract(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  const extract2t &ex = to_extract2t(lhs);
  assert(is_bv_type(ex.from));
  assert(is_bv_type(rhs));
  assert(rhs->type->get_width() == lhs->type->get_width());

  // We need to: read the rest of the bitfield and reconstruct it. Extract
  // and concats are probably the best approach for the solver to optimize for.
  unsigned int bitblob_width = ex.from->type->get_width();
  expr2tc top_part;
  if (ex.upper != bitblob_width - 1)
  {
    // Extract from the top of the blob down to the bit above this extract
    type2tc thetype = get_uint_type(bitblob_width - ex.upper - 1);
    top_part = extract2tc(thetype, ex.from, bitblob_width - 1, ex.upper + 1);
  }

  expr2tc bottom_part;
  if (ex.lower != 0)
  {
    type2tc thetype = get_uint_type(ex.lower);
    bottom_part = extract2tc(thetype, ex.from, ex.lower - 1, 0);
  }

  // We now have two or three parts: accumulate them into a bitblob sized lump
  expr2tc accuml = bottom_part;
  if (!is_nil_expr(accuml))
  {
    type2tc thetype =
      get_uint_type(accuml->type->get_width() + rhs->type->get_width());
    accuml = concat2tc(thetype, rhs, bottom_part);
  }
  else
  {
    accuml = rhs;
  }

  if (!is_nil_expr(top_part))
  {
    assert(
      accuml->type->get_width() + top_part->type->get_width() == bitblob_width);
    type2tc thetype = get_uint_type(bitblob_width);
    accuml = concat2tc(thetype, top_part, accuml);
  }
  else
  {
    assert(accuml->type->get_width() == bitblob_width);
  }

  // OK: accuml now has a bitblob sized expression that can be assigned into
  // the relevant field, which may be signed.
  if (accuml->type != ex.from->type)
    accuml = bitcast2tc(ex.from->type, accuml);
  symex_assign_rec(ex.from, full_lhs, accuml, full_rhs, guard, hidden);
}

void goto_symext::symex_assign_bitfield(
  const expr2tc &lhs,
  const expr2tc &full_lhs,
  expr2tc &rhs,
  expr2tc &full_rhs,
  guard2tc &guard,
  const bool hidden)
{
  /* Expect to assign values to bitfields. Bitfield values are constructed
   * by dereferencet::extract_bits_from_byte_array(), thus we handle this case:
   *   lhs := rhs
   * where
   *   lhs = (rtype)(val >> shft) & mask
   *   rtype = rhs->type
   *
   * Translate to
   *   val := new_rhs
   * where
   *   new_rhs  = (vtype)val & neg_mask | rhs_shft
   *   neg_mask = ~((vtype)mask << shft)
   *   rhs_shft = (vtype)rhs << shft
   *   vtype    = (unsignedbv of width matching val->type)
   *
   * The new LHS is either an index, a byte_extract or a concat which can be
   * handled recursively
   */

  assert(is_bitand2t(lhs));
  const expr2tc &cast_expr = to_bitand2t(lhs).side_1;
  assert(is_typecast2t(cast_expr));
  const expr2tc &shft_expr = to_typecast2t(cast_expr).from;
  assert(is_lshr2t(shft_expr));
  const expr2tc &val = to_lshr2t(shft_expr).side_1;
  const expr2tc &shft = to_lshr2t(shft_expr).side_2;
  const expr2tc &mask = to_bitand2t(lhs).side_2;

  expr2tc neg_mask;
  expr2tc rhs_shft;
  expr2tc new_rhs;

  neg_mask = typecast2tc(get_uint_type(val->type->get_width()), mask);
  neg_mask = shl2tc(neg_mask->type, neg_mask, shft);
  neg_mask = bitnot2tc(neg_mask->type, neg_mask);

  rhs_shft = typecast2tc(neg_mask->type, rhs);
  rhs_shft = shl2tc(rhs_shft->type, rhs_shft, shft);

  new_rhs = typecast2tc(neg_mask->type, val);
  new_rhs = bitand2tc(new_rhs->type, new_rhs, neg_mask);
  new_rhs = bitor2tc(new_rhs->type, new_rhs, rhs_shft);
  new_rhs = typecast2tc(val->type, new_rhs);

  symex_assign_rec(val, full_lhs, new_rhs, full_rhs, guard, hidden);
}

void goto_symext::replace_nondet(expr2tc &expr)
{
  if (
    is_sideeffect2t(expr) &&
    to_sideeffect2t(expr).kind == sideeffect2t::allockind::nondet)
  {
    unsigned int &nondet_count = get_nondet_counter();
    expr =
      symbol2tc(expr->type, "nondet$symex::nondet" + i2string(nondet_count++));
  }
  else
  {
    expr->Foreach_operand([this](expr2tc &e) {
      if (!is_nil_expr(e))
        replace_nondet(e);
    });
  }
}
void goto_symext::intrinsic_loop_region_begin(const code_function_call2t &call)
{
  assert(call.operands.size() == 1);
  if (cur_state->guard.is_false() || !is_constant_int2t(call.operands[0]))
    return;

  const BigInt id = to_constant_int2t(call.operands[0]).value;
  unsigned end = 0;
  for (auto it = cur_state->source.pc; !it->is_end_function(); ++it)
  {
    if (!it->is_function_call())
      continue;
    const code_function_call2t &c = to_code_function_call2t(it->code);
    if (
      is_symbol2t(c.function) &&
      to_symbol2t(c.function).thename == "c:@F@__ESBMC_loop_region_end" &&
      c.operands.size() == 1 && is_constant_int2t(c.operands[0]) &&
      to_constant_int2t(c.operands[0]).value == id)
      end = std::max(end, it->location_number);
  }

  const size_t depth = cur_state->call_stack.size() - 1;
  while (!loop_write_regions.empty() &&
         loop_write_regions.back().depth >= depth)
    loop_write_regions.pop_back();
  if (!end)
    return;

  loop_write_regions.push_back(
    {static_cast<unsigned>(id.to_uint64()),
     depth,
     cur_state->top().function_identifier,
     cur_state->source.pc->location_number,
     end,
     {}});
}

const goto_symext::loop_write_regiont *
goto_symext::active_loop_write_region() const
{
  const auto &stack = cur_state->call_stack;
  for (auto it = loop_write_regions.rbegin(); it != loop_write_regions.rend();
       ++it)
  {
    if (it->depth >= stack.size())
      continue;
    if (stack[it->depth].function_identifier != it->function)
      continue;
    // A callee is in the region when its call is.
    const unsigned at =
      it->depth + 1 == stack.size()
        ? cur_state->source.pc->location_number
        : stack[it->depth + 1].calling_location.pc->location_number;
    if (at >= it->begin && at <= it->end)
      return &*it;
  }
  return nullptr;
}

void goto_symext::note_loop_havoc(const expr2tc &l1_sym, const guard2tc &guard)
{
  if (
    loop_write_regions.empty() || !is_symbol2t(l1_sym) ||
    !config.options.get_bool_option("loop-write-check"))
    return;
  loop_write_regiont &region = loop_write_regions.back();
  if (region.depth + 1 != cur_state->call_stack.size())
    return;
  expr2tc under = guard.as_expr();
  cur_state->rename(under);
  expr2tc &entry =
    region.covered[renaming::level2t::name_record(to_symbol2t(l1_sym))];
  entry = is_nil_expr(entry) ? under : or2tc(entry, under);
}

void goto_symext::check_loop_write(const expr2tc &l1_sym, const guard2tc &guard)
{
  if (
    !config.options.get_bool_option("loop-write-check") ||
    !is_symbol2t(l1_sym) || cur_state->guard.is_false())
    return;
  const loop_write_regiont *region = active_loop_write_region();
  if (!region)
    return;

  const renaming::level2t::name_record name(to_symbol2t(l1_sym));
  const auto cover = region->covered.find(name);

  const auto &stack = cur_state->call_stack;
  for (size_t k = region->depth + 1; k < stack.size(); ++k)
    if (stack[k].local_variables.count(name))
      return;

  expr2tc written = guard.as_expr();
  cur_state->rename(written);
  claim(
    cover == region->covered.end() ? not2tc(written)
                                   : or2tc(not2tc(written), cover->second),
    "loop write containment: a write through a pointer reaches storage the "
    "loop-head havoc did not cover");
}
