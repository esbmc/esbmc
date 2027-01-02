#include <cassert>
#include <goto-symex/scheduler/execution_state.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/state/goto_symex_state.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <map>
#include <optional>
#include <sstream>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/base/prefix.h>
#include <irep2/irep2.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <goto-symex/engine/split_structs.h>

goto_symex_statet::goto_symex_statet(
  renaming::level2t &l2,
  value_sett &vs,
  const namespacet &_ns,
  bool no_propagation,
  split_structst &split)
  : no_propagation(no_propagation),
    split_structs(&split),
    level2(l2),
    value_set(vs),
    ns(_ns)
{
  use_value_set = true;
  num_instructions = 0;
  thread_ended = false;
  guard.make_true();
}

goto_symex_statet::goto_symex_statet(
  const goto_symex_statet &state,
  renaming::level2t &l2,
  value_sett &vs)
  : level2(l2), value_set(vs), ns(state.ns)
{
  *this = state;
}

goto_symex_statet &goto_symex_statet::operator=(const goto_symex_statet &state)
{
  num_instructions = state.num_instructions;
  thread_ended = state.thread_ended;
  guard_assumed_false = state.guard_assumed_false;
  guard = state.guard;
  global_guard = state.global_guard;
  source = state.source;
  variable_instance_nums = state.variable_instance_nums;
  spawn_site = state.spawn_site;
  function_unwind = state.function_unwind;
  use_value_set = state.use_value_set;
  no_propagation = state.no_propagation;
  split_structs = state.split_structs;
  call_stack = state.call_stack;
  witness_segs = state.witness_segs;
  witness_locations = state.witness_locations;
  return *this;
}

void goto_symex_statet::initialize(
  const goto_programt::const_targett &start,
  const goto_programt::const_targett &end,
  const goto_programt *prog,
  unsigned int thread_id)
{
  new_frame(thread_id);

  source.is_set = true;
  source.thread_nr = thread_id;
  source.pc = start;
  source.prog = prog;
  top().end_of_function = end;
  top().calling_location = symex_targett::sourcet(top().end_of_function, prog);
}

// True when 'type' and every array nested in it has a statically constant
// size. Propagating an aggregate field update is only sound when fixed-size: a
// concrete-size value inlined into a symbolic-size field yields a
// size-mismatched array typecast the SMT backend cannot lower.
static bool type_has_constant_size(const type2tc &type)
{
  if (is_array_type(type))
  {
    const array_type2t &a = to_array_type(type);
    if (
      a.size_is_infinite || is_nil_expr(a.array_size) ||
      !is_constant_int2t(a.array_size))
      return false;
    return type_has_constant_size(a.subtype);
  }
  if (is_struct_type(type) || is_union_type(type))
  {
    const std::vector<type2tc> &members = is_struct_type(type)
                                            ? to_struct_type(type).members
                                            : to_union_type(type).members;
    for (const type2tc &m : members)
      if (!type_has_constant_size(m))
        return false;
  }
  return true;
}

/* Above this many elements a multi-dimensional array is left symbolic; see
 * constant_propagation() for the measurement behind the number. */
static constexpr unsigned multidim_propagation_bound = 256;

/* Total element count of a possibly nested array type, or nothing when any
 * dimension is not a constant. */
static std::optional<BigInt> array_element_count(const type2tc &t)
{
  const array_type2t &arr = to_array_type(t);
  if (
    arr.size_is_infinite || is_nil_expr(arr.array_size) ||
    !is_constant_int2t(arr.array_size))
    return {};

  BigInt n = to_constant_int2t(arr.array_size).value;
  if (!is_array_type(arr.subtype))
    return n;

  std::optional<BigInt> sub = array_element_count(arr.subtype);
  if (!sub)
    return {};
  return n * *sub;
}

/* Longest chain of writes an infinite array may carry as a propagated value:
 * 16 and 64 leave 30- and 100-element Python string lists unbounded in
 * __ESBMC_list_eq, 256 folds both (#8090). */
static constexpr unsigned inf_array_write_bound = 256;

/* Whether an array value is cheap and well-formed enough to carry as a
 * propagated constant. */
static bool array_may_propagate(const expr2tc &e)
{
  const array_type2t &arr = to_array_type(e->type);

  // An infinite array has no literal value, only its initial symbol and the
  // writes to it; constant_propagation bounds that chain. Only the Python list
  // model's element storage is let through, whose element type_id and size
  // must fold for __ESBMC_list_eq to terminate (#8090).
  if (arr.size_is_infinite)
    return config.language.lid == language_idt::PYTHON;

  if (!is_array_type(arr.subtype))
    return true;

  // Only while it stays small: a read at a symbolic index inlines the
  // whole nested constant, so the cost grows with the element count. The cap
  // is R42's (docs/roadmap/goto-symex-verification-plan.md).
  std::optional<BigInt> elems = array_element_count(e->type);
  return elems && *elems <= multidim_propagation_bound;
}

/// The operand a wrapper node's propagatability is decided by, or null when
/// @p e is not one. sizeof2t folds to its own `value`, which already holds
/// clang's computed byte size, so it propagates exactly when that does -- and
/// declines for a VLA, whose value is a symbolic expression.
static const expr2tc *propagation_passthrough(const expr2tc &e)
{
  if (is_typecast2t(e))
    return &to_typecast2t(e).from;
  if (is_sizeof2t(e))
    return &to_sizeof2t(e).value;
  return nullptr;
}

/// Arithmetic whose result is known once its operands are. Otherwise, under
/// --no-simplify, where do_simplify doesn't fold the division to a literal
/// first, `n = sizeof(a) / sizeof(a[0])` would not be propagated and a loop
/// bounded by n would never exit (#6778). The stored value stays unfolded, so
/// the flag still decides the encoding; branch_decision_guard folds it to
/// decide the exit.
static bool is_const_foldable_arith(const expr2tc &e)
{
  return is_add2t(e) || is_sub2t(e) || is_mul2t(e) || is_div2t(e) ||
         is_modulus2t(e);
}

/// Whether a value of this type may hold a pointer. A carried value is read
/// back through the value set of the object it names, which has moved on by
/// the time a copy is read (#10965).
static bool type_may_hold_pointer(const type2tc &type)
{
  if (is_pointer_type(type))
    return true;
  if (is_array_type(type))
    return type_may_hold_pointer(to_array_type(type).subtype);
  if (is_struct_type(type))
    for (const type2tc &m : to_struct_type(type).members)
      if (type_may_hold_pointer(m))
        return true;
  if (is_union_type(type))
    for (const type2tc &m : to_union_type(type).members)
      if (type_may_hold_pointer(m))
        return true;
  return false;
}

bool same_l1_object(const symbol2t &a, const symbol2t &b)
{
  return a.thename == b.thename && a.level1_num == b.level1_num &&
         a.thread_num == b.thread_num;
}

/// Whether carrying @p value into @p lhs would let a read of one of its pointer
/// members reach an older generation of another object through a struct `with`
/// chain that leaves the member unwritten. value_sett resolves that read
/// against the other object's current points-to set, which has moved on
/// (#10965). A chain over @p lhs itself is safe: only the current generation of
/// an object is ever read, so its own earlier one is never read stale.
static bool exposes_foreign_pointer(const expr2tc &value, const symbol2t &lhs)
{
  if (is_nil_expr(value) || !type_may_hold_pointer(value->type))
    return false;

  if (is_with2t(value) && is_struct_type(value->type))
  {
    std::vector<irep_idt> written;
    const expr2tc *base = &value;
    for (; is_with2t(*base); base = &to_with2t(*base).source_value)
    {
      const with2t &w = to_with2t(*base);
      if (exposes_foreign_pointer(w.update_value, lhs))
        return true;
      written.push_back(to_constant_string2t(w.update_field).value);
    }

    if (is_constant_expr(*base))
      return false;
    if (exposes_foreign_pointer(*base, lhs))
      return true;

    const expr2tc root = whole_object(*base);
    if (is_symbol2t(root) && same_l1_object(to_symbol2t(root), lhs))
      return false;

    const struct_type2t &type = to_struct_type(value->type);
    for (size_t i = 0; i < type.members.size(); ++i)
      if (
        type_may_hold_pointer(type.members[i]) &&
        std::find(written.begin(), written.end(), type.member_names[i]) ==
          written.end())
        return true;
    return false;
  }

  bool found = false;
  value->foreach_operand([&](const expr2tc &op) {
    found = found || exposes_foreign_pointer(op, lhs);
  });
  return found;
}

/// The types a read may be carried at: scalars, and fixed-size struct, union or
/// array aggregates. A read of a whole member denotes it exactly and folds a
/// sibling the same way, which is what a write into an array member needs
/// (#7597). Infinite-size arrays stay out through type_has_constant_size, and
/// oversized nests through array_may_propagate, because a read at a symbolic
/// index inlines the whole constant. A union is admitted as a read only, for
/// the reason given at the return below. A pointer stays out because carrying
/// one resolves a later dereference against the wrong object, a false
/// "Incorrect alignment when accessing data object" on the iterator read in
/// regression/esbmc-cpp/cpp/github_5868_list_iterator_adl.
static bool immutable_read_type(const expr2tc &e)
{
  if (is_number_type(e->type) || is_bool_type(e->type))
    return true;
  if (!type_has_constant_size(e->type))
    return false;
  if (is_array_type(e->type))
    return array_may_propagate(e);
  // A union too, but only as a *read*: member2t::do_simplify never steps past a
  // `with` whose source is a union, and fold_union_member_read projects only
  // out of a constant_union2t. So a read folds no cross-member access, and the
  // aliasing that a carried union literal would expose does not arise. Carrying
  // it keeps the enclosing object's other members foldable.
  return (is_struct_type(e->type) || is_union_type(e->type)) &&
         !type_may_hold_pointer(e->type);
}

/// `&v`, `&v.m` or `&v[i]`, nested, with every index a constant or a level2
/// bitvector symbol under casts: the address of a fixed object at a fixed
/// offset.
static bool is_immutable_address(const expr2tc &e)
{
  if (!is_address_of2t(e))
    return false;
  const expr2tc *obj = &to_address_of2t(e).ptr_obj;
  while (!is_symbol2t(*obj))
  {
    if (is_member2t(*obj))
      obj = &to_member2t(*obj).source_value;
    else if (is_index2t(*obj))
    {
      const expr2tc *idx = &to_index2t(*obj).index;
      while (is_typecast2t(*idx))
        idx = &to_typecast2t(*idx).from;
      if (
        !is_constant_int2t(*idx) &&
        !(is_symbol2t(*idx) && is_bv_type(*idx) &&
          to_symbol2t(*idx).rlevel == symbol_renaming_level::level2))
        return false;
      obj = &to_index2t(*obj).source_value;
    }
    else
      return false;
  }
  return true;
}

/// An immutable address, or an integer or NULL constant, under casts and
/// constant offsets.
static bool is_fixed_address(const expr2tc &e)
{
  const expr2tc b = strip_typecasts(e);
  if (is_add2t(b))
    return is_fixed_address(to_add2t(b).side_1) &&
           is_fixed_address(to_add2t(b).side_2);
  return is_immutable_address(b) || is_constant_int2t(b) ||
         (is_symbol2t(b) && to_symbol2t(b).thename == "NULL");
}

/// `==` or `!=` between level2 symbols and fixed addresses or integers.
static bool is_immutable_comparison(const expr2tc &e)
{
  if (!is_equality2t(e) && !is_notequal2t(e))
    return false;
  const auto is_fixed = [](const expr2tc &side) {
    const expr2tc b = strip_typecasts(side);
    return is_fixed_address(b) ||
           (is_symbol2t(b) &&
            (to_symbol2t(b).rlevel == symbol_renaming_level::level2 ||
             to_symbol2t(b).rlevel == symbol_renaming_level::level2_global));
  };
  return is_fixed(*e->get_sub_expr(0)) && is_fixed(*e->get_sub_expr(1));
}

/// What `&p->m` is for a p that may be NULL (#13307). The arms name their
/// objects, so value_sett consults no moved-on points-to set. A nested
/// conditional is refused, which bounds the carried size.
static bool is_immutable_conditional_address(const expr2tc &e)
{
  if (!is_if2t(e) || !is_pointer_type(e))
    return false;
  const if2t &choice = to_if2t(e);
  return is_immutable_comparison(choice.cond) &&
         is_fixed_address(choice.true_value) &&
         is_fixed_address(choice.false_value);
}
/// A value that can never change once recorded: an immutable address or
/// conditional address, a level2 SSA generation (assigned once), a nondet$ free
/// variable (never assigned; no level2 generation is minted for it), or a
/// member / fixed-index read out of one of the latter two. Unlike
/// constant_propagation's bare-symbol nondet$ exclusion, the value here sits
/// inside a recorded aggregate, so the read folds to the free variable the
/// trace shows anyway.
static bool is_immutable_value(const expr2tc &expr)
{
  const expr2tc *b = &expr;
  while (is_typecast2t(*b))
    b = &to_typecast2t(*b).from;

  if (is_address_of2t(*b))
    return is_immutable_address(*b);

  if (is_immutable_conditional_address(*b))
    return true;

  if (!immutable_read_type(*b))
    return false;

  // A member or fixed-index read is immutable exactly when the object read
  // from is.
  while (!is_symbol2t(*b))
  {
    if (is_member2t(*b))
      b = &to_member2t(*b).source_value;
    else if (is_index2t(*b) && is_constant_int2t(to_index2t(*b).index))
      b = &to_index2t(*b).source_value;
    else
      return false;
  }

  const symbol2t &sym = to_symbol2t(*b);
  if (
    sym.rlevel == symbol_renaming_level::level2 ||
    sym.rlevel == symbol_renaming_level::level2_global)
    return true;
  return has_prefix(sym.thename.as_string(), "nondet$");
}

/* Raising this buys termination: a loop counter held in the aggregate being
 * written (#7597) folds only while the writes stay under the bound. Above it
 * the chain is left symbolic and the next update starts a fresh one, so a loop
 * writing M elements of one aggregate walks O(M * symbolic_chain_bound) nodes,
 * besides inlining the carried chain at every read. On
 * `int a[M]; for (i = 0; i < M; i++) a[i] = nondet();` at M=8192: 0.7s at 128
 * against 4.6s here. Chains whose updates all propagate are not counted, so
 * pre-#7597 folding is unchanged. */
static constexpr unsigned symbolic_chain_bound = 1024;

/// A read out of another object's member or element, as wide as a pointer: it
/// may hold an address round-tripped through an integer, and value_sett
/// resolves it against that object's current points-to set, which has moved on
/// by the time a copy is read (#10981).
static bool is_pointer_width_member_read(const expr2tc &e)
{
  const expr2tc *b = &e;
  while (is_typecast2t(*b))
    b = &to_typecast2t(*b).from;
  return (is_member2t(*b) || is_index2t(*b)) && is_bv_type((*b)->type) &&
         (*b)->type->get_width() >= config.ansi_c.pointer_width();
}

namespace
{
/// constant_propagation verdicts on `with` update values, live for one
/// outermost call. A nested member write `y.t.h = v` stores
/// `y WITH [t := y.t WITH [h := v]]`, where `y.t` folds to the update an
/// earlier write stored, so every later update shares it. Walked as a tree,
/// the chain costs a visit per path through the shared updates: symex time
/// doubled about every two assignments of a nested std::tuple (#13257). Each
/// entry holds its key, so no address is reused while the table is live.
struct update_verdict_memot
{
  std::unordered_map<const expr2t *, std::pair<expr2tc, bool>> by_node;
  unsigned depth = 0;
};
thread_local update_verdict_memot update_verdict_memo;

struct update_verdict_scopet
{
  update_verdict_scopet()
  {
    ++update_verdict_memo.depth;
  }
  ~update_verdict_scopet()
  {
    if (--update_verdict_memo.depth == 0)
      update_verdict_memo.by_node.clear();
  }
};
} // namespace

/// state.constant_propagation(@p value), asked once per `with` node in an
/// outermost call (see update_verdict_memot).
static bool
update_propagates(const goto_symex_statet &state, const expr2tc &value)
{
  if (!is_with2t(value))
    return state.constant_propagation(value);
  const update_verdict_scopet scope;
  auto &memo = update_verdict_memo.by_node;
  if (auto hit = memo.find(value.get()); hit != memo.end())
    return hit->second.second;
  const bool verdict = state.constant_propagation(value);
  memo.emplace(value.get(), std::make_pair(value, verdict));
  return verdict;
}

/// Whether a `with` update value may be carried, counting in @p symbolic the
/// ones only is_immutable_value accepts -- the class #7597 admits, and the one
/// symbolic_chain_bound caps.
static bool update_may_propagate(
  const goto_symex_statet &state,
  const expr2tc &value,
  unsigned &symbolic)
{
  if (is_pointer_width_member_read(value))
    return false;
  if (update_propagates(state, value))
    return true;
  if (!is_immutable_value(value))
    return false;
  if (++symbolic <= symbolic_chain_bound)
    return true;

  // Warn once per process: dropping the chain is otherwise silent, and a loop
  // bounded by a value held in the same object then unwinds forever with
  // nothing in the output to say why.
  static bool warned = false;
  if (!std::exchange(warned, true))
    log_warning(
      "constant propagation gave up on a `with` chain past {} symbolic "
      "updates; a loop bounded by a value held in the same object may not be "
      "unwound to completion",
      symbolic_chain_bound);
  return false;
}

/// The type an aggregate declares for the slot @p field names, or nil where
/// the slot cannot be named. This is what with2t checks its update value
/// against (irep2_expr.cpp assert_consistency).
static type2tc slot_type(const type2tc &aggregate, const expr2tc &field)
{
  if (is_array_type(aggregate))
    return to_array_type(aggregate).subtype;
  if (!is_struct_type(aggregate) || !is_constant_string2t(field))
    return type2tc();
  const auto c = struct_union_get_component_number(
    aggregate, to_constant_string2t(field).value);
  return c.has_value() ? struct_union_members(aggregate)[*c] : type2tc();
}

/// A read of the location a write targets, out of @p l2_lhs -- the name the
/// enclosing assignment has just defined. `member(l2_lhs, f)` after
/// `l2_lhs = with(.., f, v)` denotes v exactly: a later write to the same
/// location overwrites the read and the value alike. level2t::rename returns
/// early on an L2 symbol, so the read neither re-expands nor grows across
/// iterations, unlike a carried copy of v.
static expr2tc read_of_field(const expr2tc &l2_lhs, const expr2tc &field)
{
  // At the slot's declared type, not the refused value's own: an implicit
  // conversion at the write leaves them different, and with2t checks the
  // update value against the declared one (irep2_expr.cpp assert_consistency).
  // with2t admits a pointer-typed index, and only a constant one reads back to
  // an immutable value anyway.
  if (is_array_type(l2_lhs))
    return is_constant_int2t(field)
             ? index2tc(to_array_type(l2_lhs->type).subtype, l2_lhs, field)
             : expr2tc();
  if (is_struct_type(l2_lhs))
  {
    if (!is_constant_string2t(field))
      return expr2tc();
    const irep_idt &name = to_constant_string2t(field).value;
    const auto c = struct_union_get_component_number(l2_lhs->type, name);
    if (!c.has_value())
      return expr2tc();
    return member2tc(struct_union_members(l2_lhs->type)[*c], l2_lhs, name);
  }
  // Nothing else is read back. A `_Complex` updates like a struct but names no
  // members to read its components by. A union is excluded on purpose: its
  // members alias, so member2t::do_simplify will not step past a union `with`,
  // and pinning one would change what propagates without folding any
  // cross-member read.
  return expr2tc();
}

/// Whether @p e may stand in a carried aggregate literal. A whole read of a
/// split object keeps a field's L2 name where its value was refused; an opaque
/// one would carry an object that, unsplit, is read as a symbol (#7521).
static bool
literal_element_may_propagate(const goto_symex_statet &state, const expr2tc &e)
{
  if (is_symbol2t(e) && state.split_structs->is_opaque(e))
    return false;
  return is_immutable_value(e) || state.constant_propagation(e);
}

/// Whether a constant aggregate literal may propagate: every element must
/// itself propagate, or be immutable (#7597).
static bool aggregate_literal_may_propagate(
  const goto_symex_statet &state,
  const expr2tc &expr)
{
  bool noconst = true;

  expr->foreach_operand([&](const expr2tc &e) {
    if (noconst && !literal_element_may_propagate(state, e))
      noconst = false;
  });
  return noconst;
}

/* Whether every update in an array's `with` chain may be carried. An infinite
 * array has no literal value, so its chain must be a bounded run of
 * constant-index writes over its initial symbol (#8090). */
static bool array_with_chain_may_propagate(
  const goto_symex_statet &state,
  const expr2tc &expr)
{
  const bool infinite = to_array_type(expr->type).size_is_infinite;
  unsigned symbolic_updates = 0;
  unsigned writes = 0;
  const expr2tc *current = &expr;

  while (is_with2t(*current))
  {
    const with2t &w = to_with2t(*current);
    if (
      !update_may_propagate(state, w.update_value, symbolic_updates) ||
      (infinite && (!is_constant_int2t(w.update_field) ||
                    ++writes > inf_array_write_bound)))
      return false;
    current = &w.source_value;
  }

  return !infinite || is_symbol2t(*current);
}

/// Whether --incremental-bmc or --k-induction keeps a `with` of @p type from
/// being carried. They unwind from the minimum k whatever the bound, so
/// carrying one mostly costs time (#7597). Python carries all of them. Rust
/// carries structs: an enum is one, and its tag selects the loops that run
/// (#14367).
static bool incremental_strategy_opts_out(const type2tc &type)
{
  const language_idt language = config.language.lid;
  return language != language_idt::PYTHON &&
         !(language == language_idt::RUST && is_struct_type(type)) &&
         (config.options.get_bool_option("incremental-bmc") ||
          config.options.get_bool_option("k-induction"));
}

bool goto_symex_statet::constant_propagation(const expr2tc &expr) const
{
  const update_verdict_scopet memo_scope;
  if (no_propagation)
    return false;

  if (is_array_type(expr) && !array_may_propagate(expr))
    return false;

  // One node however many elements it defines, so carrying it costs nothing.
  if (is_array_lambda2t(expr))
    return true;

  if (is_vector_type(expr))
    return true;

  if (is_member_ref2t(expr))
    return true;

  // It's fine to constant propagate something that's absent.
  if (is_nil_expr(expr))
    return true;

  if (is_symbol2t(expr))
  {
    symbol2t s = to_symbol2t(expr);

    // Null is also essentially a constant.
    if (s.thename == "NULL")
      return true;

    // Propagating nondet symbols would be somewhat faster, but the
    // counterexample would miss a lot of information.
    if (s.thename.as_string().contains("nondet$symex::nondet"))
      return false;
  }

  if (is_address_of2t(expr))
    return constant_propagation_reference(to_address_of2t(expr).ptr_obj);

  if (const expr2tc *inner = propagation_passthrough(expr))
    return constant_propagation(*inner);

  if (is_const_foldable_arith(expr))
  {
    bool noconst = true;

    // Use noconst as a flag to indicate (and short-circuit) when a non
    // constant propagatable expr is found.
    expr->foreach_operand([this, &noconst](const expr2tc &e) {
      if (noconst && !constant_propagation(e))
        noconst = false;
    });

    return noconst;
  }

  if (is_constant_array_of2t(expr))
  {
    const expr2tc &init = to_constant_array_of2t(expr).initializer;
    if (is_constant_expr(init) && !is_bool_type(init))
      return true;
  }

  if (is_with2t(expr))
  {
    if (incremental_strategy_opts_out(expr->type))
      // Carrying a `with` significantly slows these strategies, and they
      // don't heavily rely on constants to find loop bounds: they unwind from
      // the minimum k even if the loop size is known.
      return false;

    // Handle WITH chains for structs where all updates are constants
    if (is_struct_type(expr->type))
    {
      // Check if this is a chain of WITHs with all constant updates.
      // Use constant_propagation (not is_constant_expr) for the update values
      // so a propagatable pointer-typed field update (NULL, &object, a typecast
      // thereof) does not poison the whole struct: otherwise a struct with any
      // pointer field is never propagated, its scalar fields never constant-
      // fold, and data-dependent recursion guards / loop bounds over those
      // fields stay symbolic, exploding the path space
      // (try_catch/nec_ex5-recursive).
      //
      // Aggregate (struct/array/union) fields propagate too, but only when
      // statically fixed-size (see type_has_constant_size). This keeps the
      // link/index scalars of container nodes (e.g. std::list<std::string>
      // node.next_idx) concrete so pool loops fold instead of unrolling to
      // capacity.
      bool all_constant_updates = true;
      unsigned symbolic_updates = 0;
      const expr2tc *current = &expr;

      // Inlining an aggregate value is only sound when the whole enclosing
      // struct is fixed-size. A fixed-size aggregate written into a struct that
      // also carries a dynamic/infinite-sized member (e.g. a Solidity `bytes`
      // field) leaves that member in the propagated constant, and computing its
      // byte size downstream throws array_type2t::inf_sized_array_excp. Scalar
      // updates stay unrestricted, matching pre-aggregate-propagation
      // behaviour.
      const bool struct_is_fixed_size = type_has_constant_size(expr->type);

      while (is_with2t(*current))
      {
        const with2t &w = to_with2t(*current);
        const expr2tc &uv = w.update_value;
        const bool scalar_update = is_number_type(uv->type) ||
                                   is_bool_type(uv->type) ||
                                   is_pointer_type(uv->type);
        const bool aggregate_update =
          (is_struct_type(uv->type) || is_array_type(uv->type) ||
           is_union_type(uv->type)) &&
          type_has_constant_size(uv->type) && struct_is_fixed_size;
        if (
          !(scalar_update || aggregate_update) ||
          !update_may_propagate(*this, uv, symbolic_updates))
        {
          all_constant_updates = false;
          break;
        }
        current = &w.source_value;
      }

      // The chain's base may itself be a member of an unpropagated symbol —
      // that is how a nested member write `x.in.n = 4` spells itself — and the
      // value stays self-contained because the base is already renamed.
      if (all_constant_updates)
        return true;
    }

    // Handle WITH chains for arrays where all updates are constants
    if (
      is_array_type(expr->type) && array_with_chain_may_propagate(*this, expr))
      return true;

    // Handle WITH chains for unions where all updates are constants
    if (is_union_type(expr->type))
    {
      // A chain touching several fields is safe to carry: member2t::do_simplify
      // refuses to step past a `with` whose source is a union, so only a read
      // of the last-written field folds and every aliased read stays symbolic.
      // #7446: an update may also be an immutable symbol, not just a literal --
      // a cross-member read folds through fold_union_member_read only at equal
      // width, and correctly, because the carried value cannot change.
      // A struct-typed update (`u.a.p = 4` writes `u.a WITH [p := 4]`) is
      // gated as the struct arm gates its updates.
      unsigned symbolic_updates = 0;
      for (const expr2tc *current = &expr; is_with2t(*current);
           current = &to_with2t(*current).source_value)
      {
        const expr2tc &update = to_with2t(*current).update_value;
        // A literal's own elements are checked: `{p}` with p a local pointer
        // carries p's L2 name past the frame that owns its value set (#10940).
        const bool literal = is_constant_struct2t(update) ||
                             is_constant_union2t(update) ||
                             is_constant_array2t(update);
        if (
          (literal || !is_constant_expr(update)) &&
          !update_may_propagate(*this, update, symbolic_updates))
          return false;
      }

      return true;
    }

    return false;
  }

  if (
    is_constant_struct2t(expr) || is_constant_union2t(expr) ||
    is_constant_array2t(expr))
    return aggregate_literal_may_propagate(*this, expr);

  if (is_constant_expr(expr))
    return true;

  return false;
}

/* Pinning keeps a handful of sibling locations foldable -- a loop counter, a
 * flag -- which is a small-object phenomenon. Carrying a large array instead
 * pays a rebuild and a re-walk per element write with nothing reading the
 * siblings: on `int a[M]; for (i..) a[i] = x + i;` at M=8192, 0.7s left
 * unpropagated against 46s carried. Above this many elements, leave it
 * unpropagated exactly as before #7597. The aggregates #7597 is about are far
 * smaller -- the reporter's PLC state is four scalars and two 6-element
 * arrays. A `with` chain is walked by its length, so for one the bound counts
 * the symbolic updates: a heap array is an array of bytes, and counts few of
 * its objects per 64 elements (#14464). */
static constexpr unsigned pinned_array_bound = 64;

/// The value to carry for the refused @p value, which @p read denotes: its own
/// updates pinned one level down, which keeps their constant siblings, or
/// @p read whole.
static expr2tc pin_nested(
  const goto_symex_statet &state,
  const expr2tc &value,
  const expr2tc &read)
{
  const expr2tc nested = value->type == read->type
                           ? state.pin_symbolic_updates(value, read)
                           : expr2tc();
  return is_nil_expr(nested) ? read : nested;
}

/// Replace every refused element of @p elems by what pin_nested carries for the
/// read `read_of(i)`. False when nothing was refused, so nothing changed.
template <typename read_oft>
static bool pin_refused_elements(
  const goto_symex_statet &state,
  std::vector<expr2tc> &elems,
  read_oft read_of)
{
  bool pinned_any = false;
  for (size_t i = 0; i < elems.size(); i++)
  {
    if (literal_element_may_propagate(state, elems[i]))
      continue;
    pinned_any = true;
    elems[i] = pin_nested(state, elems[i], read_of(i));
  }
  return pinned_any;
}

/// Pin a struct literal's refused members to reads out of @p l2_lhs.
static expr2tc pin_struct_literal(
  const goto_symex_statet &state,
  const expr2tc &rhs,
  const expr2tc &l2_lhs)
{
  // Guard on l2_lhs, the expression the reads are built from, as read_of_field
  // does: a `_Complex` literal is a constant_struct2t over a type that names no
  // members, and guarding on one expression's type while dereferencing
  // another's is what made a `_Complex` throw here once already.
  if (!is_struct_type(l2_lhs))
    return expr2tc();

  std::vector<expr2tc> elems = to_constant_struct2t(rhs).datatype_members;

  // A literal whose element count disagrees with the object's names no member
  // for some element; do not index past the names to find out.
  const std::vector<irep_idt> names = struct_union_member_names(l2_lhs->type);
  if (names.size() != elems.size())
    return expr2tc();

  const std::vector<type2tc> slots = struct_union_members(l2_lhs->type);
  if (!pin_refused_elements(state, elems, [&](size_t i) {
        return member2tc(slots[i], l2_lhs, names[i]);
      }))
    return expr2tc();

  expr2tc rebuilt = constant_struct2tc(rhs->type, elems);
  return state.constant_propagation(rebuilt) ? rebuilt : expr2tc();
}

/// Pin an array literal's refused elements to reads out of @p l2_lhs.
static expr2tc pin_array_literal(
  const goto_symex_statet &state,
  const expr2tc &rhs,
  const expr2tc &l2_lhs)
{
  if (!is_array_type(l2_lhs))
    return expr2tc();

  std::vector<expr2tc> elems = to_constant_array2t(rhs).datatype_members;

  const type2tc &slot = to_array_type(l2_lhs->type).subtype;
  if (!pin_refused_elements(state, elems, [&](size_t i) {
        return index2tc(slot, l2_lhs, gen_ulong(i));
      }))
    return expr2tc();

  expr2tc rebuilt = constant_array2tc(rhs->type, elems);
  return state.constant_propagation(rebuilt) ? rebuilt : expr2tc();
}

/// Pin the literal's elements. do_simplify folds a `with` over a propagated
/// literal back into a literal, so a refused write reaches assignment() in this
/// shape whenever the object still carried one -- which is exactly the case
/// #7597 turns on. Both shapes occur on the reporter's model.
static expr2tc pin_literal_elements(
  const goto_symex_statet &state,
  const expr2tc &rhs,
  const expr2tc &l2_lhs)
{
  return is_constant_struct2t(rhs) ? pin_struct_literal(state, rhs, l2_lhs)
                                   : pin_array_literal(state, rhs, l2_lhs);
}

/// A whole read of a split object, assigned to the object's own symbol, as
/// `l2_lhs WITH [f := v]` over the members that propagate. A refused pointer
/// member then stays a read of @p l2_lhs inside the base, as an unsplit
/// object's `with` chain keeps it, where pinning it to `l2_lhs.f` is refused
/// (github_5868) and drops its constant siblings with it (#7521).
static expr2tc split_literal_chain(
  const goto_symex_statet &state,
  const expr2tc &rhs,
  const expr2tc &l2_lhs)
{
  if (
    !is_constant_struct2t(rhs) || !is_symbol2t(l2_lhs) ||
    !state.split_structs->fields(to_symbol2t(l2_lhs).thename))
    return expr2tc();

  const std::vector<expr2tc> &elems =
    to_constant_struct2t(rhs).datatype_members;
  const std::vector<irep_idt> names = struct_union_member_names(l2_lhs->type);
  expr2tc chain = l2_lhs;
  for (size_t i = 0; i < elems.size(); i++)
  {
    if (!literal_element_may_propagate(state, elems[i]))
      continue;
    const type2tc str_type =
      array_type2tc(get_uint8_type(), gen_ulong(names[i].size() + 1), false);
    chain = with2tc(
      l2_lhs->type,
      chain,
      constant_string2tc(str_type, names[i], constant_string_kindt::DEFAULT),
      elems[i]);
  }
  return state.constant_propagation(chain) ? chain : expr2tc();
}

/// The `with` nodes of @p value, outermost first.
static std::vector<const with2t *> chain_updates(const expr2tc &value)
{
  std::vector<const with2t *> updates;
  for (const expr2tc *cur = &value; is_with2t(*cur);
       cur = &updates.back()->source_value)
    updates.push_back(&to_with2t(*cur));
  return updates;
}

/// The updates of the struct chain @p value, to carry over the name @p lhs
/// defines instead of the base exposes_foreign_pointer rejects, or none when an
/// update value itself exposes one.
static std::vector<const with2t *>
rebased_updates(const expr2tc &value, const symbol2t &lhs)
{
  if (!is_with2t(value) || !is_struct_type(value->type))
    return {};
  std::vector<const with2t *> updates = chain_updates(value);
  for (const with2t *w : updates)
    if (exposes_foreign_pointer(w->update_value, lhs))
      return {};
  return updates;
}

/// The updates of @p value, outermost first, when it is a split_literal_chain
/// over the L2 name of a split object other than @p lhs; otherwise none.
/// Carried over that name, readers of @p lhs stop reading it and the slicer
/// drops the step that prints it, which the run without the flag keeps (#7521).
static std::vector<const with2t *> split_chain_updates(
  const goto_symex_statet &state,
  const expr2tc &value,
  const expr2tc &lhs)
{
  if (
    state.split_structs->empty() || !is_with2t(value) || !is_struct_type(value))
    return {};

  std::vector<const with2t *> updates = chain_updates(value);
  const expr2tc *base = &updates.back()->source_value;
  if (
    !is_symbol2t(*base) || (*base)->type != lhs->type ||
    to_symbol2t(*base).thename == to_symbol2t(lhs).thename ||
    !state.split_structs->fields(to_symbol2t(*base).thename))
    updates.clear();
  return updates;
}

/// @p updates, outermost first, applied over @p base.
static expr2tc
apply_updates(const std::vector<const with2t *> &updates, const expr2tc &base)
{
  expr2tc chain = base;
  for (auto it = updates.rbegin(); it != updates.rend(); ++it)
    chain =
      with2tc(chain->type, chain, (*it)->update_field, (*it)->update_value);
  return chain;
}

/// The value @p arm holds for member @p name, number @p i of @p arm's type, or
/// nil when the shape does not say. Deliberately not member2tc(..)->simplify():
/// expr2t::simplify walks the operands before applying the projection, so
/// asking a large carried value for one member would cost the size of the whole
/// value, once per member.
static expr2tc
project_member(const expr2tc &arm, size_t i, const irep_idt &name)
{
  const expr2tc *cur = &arm;
  while (is_with2t(*cur) && is_struct_type((*cur)->type))
  {
    const with2t &w = to_with2t(*cur);
    if (!is_constant_string2t(w.update_field))
      return expr2tc();
    if (to_constant_string2t(w.update_field).value == name)
      return w.update_value;
    cur = &w.source_value;
  }
  if (!is_constant_struct2t(*cur))
    return expr2tc();
  // A with2t has its source's type, so the literal has @p arm's type.
  return to_constant_struct2t(*cur).datatype_members[i];
}

/// The value @p arm holds at index @p i, or nil when the shape does not say --
/// a symbolic index on the way down means the chain cannot be read off. Same
/// reason as project_member for not going through the simplifier.
static expr2tc project_index(const expr2tc &arm, size_t i)
{
  const expr2tc *cur = &arm;
  while (is_with2t(*cur))
  {
    const with2t &w = to_with2t(*cur);
    if (!is_constant_int2t(w.update_field))
      return expr2tc();
    if (to_constant_int2t(w.update_field).value == BigInt(i))
      return w.update_value;
    cur = &w.source_value;
  }
  if (!is_constant_array2t(*cur))
    return expr2tc();
  const std::vector<expr2tc> &m = to_constant_array2t(*cur).datatype_members;
  return i < m.size() ? m[i] : expr2tc();
}

/// The number of rows of the array @p t, when it is constant and @p t has at
/// most @p bound elements over all its dimensions.
static std::optional<uint64_t> row_count(const type2tc &t, unsigned bound)
{
  const std::optional<BigInt> elems = array_element_count(t);
  if (!elems || *elems > bound)
    return {};
  return to_constant_int2t(to_array_type(t).array_size).value.to_uint64();
}

/// @p read, an object read out of the name just defined, as a literal of reads
/// of its scalars: a read of a whole aggregate does not propagate. Nil past
/// @p budget scalars, or at a type whose positions cannot be named.
static expr2tc spell_out_read(const expr2tc &read, unsigned &budget)
{
  std::vector<expr2tc> elems;
  if (is_struct_type(read))
  {
    const struct_type2t &st = to_struct_type(read->type);
    for (size_t i = 0; i < st.members.size(); i++)
    {
      elems.push_back(spell_out_read(
        member2tc(st.members[i], read, st.member_names[i]), budget));
      if (is_nil_expr(elems.back()))
        return expr2tc();
    }
    return constant_struct2tc(read->type, elems);
  }
  if (is_array_type(read))
  {
    const std::optional<uint64_t> rows = row_count(read->type, budget);
    if (!rows)
      return expr2tc();
    for (uint64_t i = 0; i < *rows; i++)
    {
      elems.push_back(spell_out_read(
        index2tc(to_array_type(read->type).subtype, read, gen_ulong(i)),
        budget));
      if (is_nil_expr(elems.back()))
        return expr2tc();
    }
    return constant_array2tc(read->type, elems);
  }
  if (budget == 0)
    return expr2tc();
  budget--;
  return read;
}

static expr2tc merge_arms(
  const goto_symex_statet &state,
  const expr2tc &taken,
  const expr2tc &other,
  const expr2tc &read);

/// Decompose a merge into per-position values, or nothing when no position
/// agrees -- a rebuild that names every position folds nothing. @p project
/// reads a position out of one arm, @p read_of names the read a disagreeing
/// position is pinned to, unless a position inside it agrees.
template <typename project_t, typename read_oft>
static std::optional<std::vector<expr2tc>> split_phi(
  const goto_symex_statet &state,
  const expr2tc &true_arm,
  const expr2tc &false_arm,
  size_t count,
  project_t project,
  read_oft read_of)
{
  std::vector<expr2tc> elems;
  elems.reserve(count);
  bool agreed_any = false;
  for (size_t i = 0; i < count; i++)
  {
    const expr2tc taken = project(true_arm, i);
    const expr2tc other = project(false_arm, i);
    if (
      !is_nil_expr(taken) && taken == other &&
      state.constant_propagation(taken))
    {
      agreed_any = true;
      elems.push_back(taken);
      continue;
    }
    const expr2tc read = read_of(i);
    expr2tc value = merge_arms(state, taken, other, read);
    agreed_any |= !is_nil_expr(value);
    if (is_nil_expr(value))
    {
      unsigned budget = pinned_array_bound;
      value = spell_out_read(read, budget);
    }
    elems.push_back(is_nil_expr(value) ? read : value);
  }
  if (!agreed_any)
    return {};
  return elems;
}

/// The object @p read, which holds @p taken after one arm and @p other after
/// the other, rebuilt position by position; nil when no position agrees.
static expr2tc merge_arms(
  const goto_symex_statet &state,
  const expr2tc &taken,
  const expr2tc &other,
  const expr2tc &read)
{
  // The reads are built from all three, so all three must name the same
  // positions; a phi whose arms are not the assigned object is not one of ours.
  if (
    is_nil_expr(taken) || is_nil_expr(other) || taken->type != read->type ||
    other->type != read->type)
    return expr2tc();

  // Rebuilt as a literal, not as a `with` over one arm: the literal is a normal
  // form, so the carried value stays one node per position however many merges
  // the loop makes. A `with` chain accumulates one node per disagreeing
  // position per merge instead, which measures superlinear as the bound rises.
  if (is_struct_type(read))
  {
    const struct_type2t &st = to_struct_type(read->type);
    const auto elems = split_phi(
      state,
      taken,
      other,
      st.members.size(),
      [&](const expr2tc &arm, size_t i) {
        return project_member(arm, i, st.member_names[i]);
      },
      [&](size_t i) {
        return member2tc(st.members[i], read, st.member_names[i]);
      });
    return elems ? constant_struct2tc(read->type, *elems) : expr2tc();
  }
  if (is_array_type(read))
  {
    const array_type2t &at = to_array_type(read->type);
    const std::optional<uint64_t> rows =
      row_count(read->type, pinned_array_bound);
    if (!rows)
      return expr2tc();
    const auto elems = split_phi(
      state,
      taken,
      other,
      *rows,
      [](const expr2tc &arm, size_t i) { return project_index(arm, i); },
      [&](size_t i) { return index2tc(at.subtype, read, gen_ulong(i)); });
    return elems ? constant_array2tc(read->type, *elems) : expr2tc();
  }
  return expr2tc();
}

/// Pin a merge. phi_function spells a branch that wrote one member as
/// `VAR = if(g, then, else)` (symex_goto.cpp), a shape constant_propagation
/// carries at no arm, so a conditional write drops the object -- and the
/// counter beside the written member -- exactly as a refused write did before
/// #7597. Rebuild it position by position: where the two arms agree the value
/// is the branch's regardless of `g` and folds, and where they differ the
/// position becomes a read of the name just defined, which denotes the merged
/// value and cannot grow across iterations. The positions of a nested struct or
/// array decompose the same way, so a constant beside the written one folds at
/// any depth.
static expr2tc pin_phi_members(
  const goto_symex_statet &state,
  const expr2tc &rhs,
  const expr2tc &l2_lhs)
{
  if (!type_has_constant_size(l2_lhs->type))
    return expr2tc();

  const if2t &phi = to_if2t(rhs);
  const expr2tc rebuilt =
    merge_arms(state, phi.true_value, phi.false_value, l2_lhs);
  return !is_nil_expr(rebuilt) && state.constant_propagation(rebuilt)
           ? rebuilt
           : expr2tc();
}

/// Pin the chain's refused updates, rebuilding from the base up. An update to a
/// constant field that a newer one overwrites is never read, so it is dropped:
/// each holds the updates nested in it, and a chain that kept them all would
/// make every write walk the whole history of the object.
static expr2tc pin_chain_updates(
  const goto_symex_statet &state,
  const expr2tc &rhs,
  const expr2tc &l2_lhs)
{
  std::vector<const with2t *> chain;
  std::unordered_set<expr2tc, irep2_hash> overwritten;
  const expr2tc *base = &rhs;
  for (; is_with2t(*base); base = &to_with2t(*base).source_value)
  {
    const with2t &w = to_with2t(*base);
    if (
      !is_constant_expr(w.update_field) ||
      overwritten.insert(w.update_field).second)
      chain.push_back(&w);
  }

  assert(!chain.empty());
  expr2tc rebuilt = *base;
  bool pinned_any = false;
  for (auto it = chain.rbegin(); it != chain.rend(); ++it)
  {
    const with2t &w = **it;
    expr2tc value = w.update_value;
    const type2tc slot = slot_type(rebuilt->type, w.update_field);
    if (is_nil_type(slot))
      return expr2tc();
    if (!state.constant_propagation(value) && !is_immutable_value(value))
    {
      // The read is built from l2_lhs but the `with` names members of
      // rebuilt's type; only equal types make the two agree.
      if (rebuilt->type != l2_lhs->type)
        return expr2tc();
      const expr2tc read = read_of_field(l2_lhs, w.update_field);
      if (is_nil_expr(read))
        return expr2tc();
      value = pin_nested(state, value, read);
      pinned_any = true;
    }
    // A kept value need not match the slot: symex renames a `with`'s operands
    // in place, so one whose source was replaced by a propagated value of
    // another type is never re-checked, and only rebuilding it here would run
    // with2t's constructor assertion over the pair. Leave such an object
    // unpropagated rather than reconstruct an expression the IR rejects.
    else if (value->type != slot)
      return expr2tc();
    rebuilt = with2tc(w.type, rebuilt, w.update_field, value);
  }
  if (!pinned_any)
    return expr2tc();
  return state.constant_propagation(rebuilt) ? rebuilt : expr2tc();
}

/// Whether the array @p l2_lhs is small enough, or the chain @p rhs of updates
/// to it short enough, to carry.
static bool within_pinned_bound(const expr2tc &rhs, const expr2tc &l2_lhs)
{
  const std::optional<BigInt> elems = array_element_count(l2_lhs->type);
  if (!elems || *elems <= pinned_array_bound || !is_with2t(rhs))
    return elems && *elems <= pinned_array_bound;

  unsigned symbolic = 0;
  for (const expr2tc *e = &rhs; is_with2t(*e); e = &to_with2t(*e).source_value)
    if (
      !is_constant_expr(to_with2t(*e).update_value) &&
      ++symbolic > pinned_array_bound)
      return false;
  return true;
}

expr2tc goto_symex_statet::pin_symbolic_updates(
  const expr2tc &rhs,
  const expr2tc &l2_lhs) const
{
  // Shape first: every other assignment -- every scalar one -- leaves here
  // without paying for the option lookups below.
  const bool is_literal = is_constant_struct2t(rhs) || is_constant_array2t(rhs);
  if (!is_literal && !is_with2t(rhs) && !is_if2t(rhs))
    return expr2tc();

  // Redundant -- every path below ends at a constant_propagation that already
  // refuses under it -- but it keeps the walk off the hot path entirely.
  if (no_propagation)
    return expr2tc();

  if (is_array_type(l2_lhs) && !within_pinned_bound(rhs, l2_lhs))
    return expr2tc();

  // The literal branch has no opt-out of its own to inherit, so take it here
  // for both.
  if (incremental_strategy_opts_out(l2_lhs->type))
    return expr2tc();

  // Whether a pinned read is accepted is left to constant_propagation alone: a
  // read it still refuses -- an aggregate member, an array write at a symbolic
  // index -- leaves the object unpropagated, exactly as before.
  if (is_if2t(rhs))
    return pin_phi_members(*this, rhs, l2_lhs);
  if (!is_literal)
    return pin_chain_updates(*this, rhs, l2_lhs);
  expr2tc pinned = pin_literal_elements(*this, rhs, l2_lhs);
  return is_nil_expr(pinned) ? split_literal_chain(*this, rhs, l2_lhs) : pinned;
}

bool goto_symex_statet::constant_propagation_reference(
  const expr2tc &expr) const
{
  if (is_symbol2t(expr))
    return true;
  if (is_index2t(expr))
  {
    const index2t &index = to_index2t(expr);
    return constant_propagation_reference(index.source_value) &&
           constant_propagation(index.index);
  }
  else if (is_member2t(expr))
  {
    return constant_propagation_reference(to_member2t(expr).source_value);
  }
  else if (is_constant_string2t(expr))
    return true;
  // The Python frontend makes a str literal a constant array.
  if (is_constant_array2t(expr))
    return constant_propagation(expr);

  return false;
}

static bool is_carried_pointer_read(const expr2tc &e);

/// Symbols, integer constants and reads of them from a symbol or constant
/// array, combined by casts, arithmetic and bitwise operators.
static bool is_carried_index(const expr2tc &e)
{
  if (is_symbol2t(e) || is_constant_int2t(e))
    return true;
  if (is_index2t(e))
    return is_carried_pointer_read(e);
  if (
    !is_typecast2t(e) && !is_arith_expr(e) && !is_bitand2t(e) &&
    !is_bitor2t(e) && !is_bitxor2t(e) && !is_bitnot2t(e) && !is_shl2t(e) &&
    !is_lshr2t(e) && !is_ashr2t(e))
    return false;
  bool carried = true;
  e->foreach_operand([&carried](const expr2tc &op) {
    carried = carried && is_carried_index(op);
  });
  return carried;
}

/// A symbol, a constant aggregate, or an index or member of one, with an
/// index that is_carried_index accepts.
static bool is_carried_pointer_read(const expr2tc &e)
{
  if (is_symbol2t(e) || is_constant_array2t(e) || is_constant_struct2t(e))
    return true;
  if (is_index2t(e))
    return is_carried_pointer_read(to_index2t(e).source_value) &&
           is_carried_index(to_index2t(e).index);
  if (is_member2t(e))
    return is_carried_pointer_read(to_member2t(e).source_value);
  return false;
}

/// `(uintptr_t)r` for a pointer read `r`, which level2t::rename carries only
/// while every symbol in `r` stays at its generation, so that `(T *)a` folds
/// back to `r`.
static bool is_pointer_width_int_of_pointer_read(const expr2tc &e)
{
  if (!is_typecast2t(e) || !is_scalar_type(e) || is_pointer_type(e))
    return false;
  const expr2tc &from = to_typecast2t(e).from;
  const bool carried =
    is_address_of2t(from)
      ? is_carried_pointer_read(to_address_of2t(from).ptr_obj)
      : is_carried_pointer_read(from);
  return is_pointer_type(from) && carried &&
         config.ansi_c.cheri == configt::ansi_ct::CHERI_OFF &&
         e->type->get_width() == config.ansi_c.pointer_width();
}

/// `table[i]` or `table[i].m` for a small address table, which level2t::rename
/// carries so that `(T *)a` folds to a read of a pointer table. Everything in
/// it is an address or null, so no generation can go stale.
static bool is_address_table_read(const expr2tc &e)
{
  std::optional<unsigned> field;
  const index2t *read = address_table_index_read(e, field);
  if (!read || e->type->get_width() != config.ansi_c.pointer_width())
    return false;
  const std::optional<BigInt> elems =
    array_element_count(read->source_value->type);
  return elems && *elems <= pinned_array_bound &&
         is_address_table(read->source_value, field) &&
         is_carried_index(read->index);
}

/// `c ? x : y` over pointer-width integers whose arms are each `(uintptr_t)`
/// of an address or of a pointer read, or such a choice, so that `(T *)a`
/// folds into the arms.
static bool
is_pointer_width_int_choice(const goto_symex_statet &state, const expr2tc &e)
{
  if (!is_if2t(e))
    return is_pointer_width_int_of_pointer_read(e) ||
           (is_typecast2t(e) && is_pointer_type(to_typecast2t(e).from) &&
            e->type->get_width() == config.ansi_c.pointer_width() &&
            state.constant_propagation(e));
  const if2t &ite = to_if2t(e);
  return is_bv_type(e) && is_pointer_width_int_choice(state, ite.true_value) &&
         is_pointer_width_int_choice(state, ite.false_value);
}

/// The value reads of @p lhs fold to once it is assigned @p rhs, nil for none,
/// with the @p updates to carry over the name it defines instead.
static expr2tc propagated_value(
  const goto_symex_statet &state,
  const expr2tc &lhs,
  const expr2tc &rhs,
  std::vector<const with2t *> &updates)
{
  if (
    (is_pointer_width_int_of_pointer_read(rhs) || is_address_table_read(rhs) ||
     (is_if2t(rhs) && is_pointer_width_int_choice(state, rhs))) &&
    state.propagation_enabled())
    return rhs;
  if (!state.constant_propagation(rhs))
    return expr2tc();
  updates = split_chain_updates(state, rhs, lhs);
  if (updates.empty() && exposes_foreign_pointer(rhs, to_symbol2t(lhs)))
  {
    updates = rebased_updates(rhs, to_symbol2t(lhs));
    if (updates.empty())
      return expr2tc();
  }
  return rhs;
}

/// The node of @p previous to compare operand @p i of @p value with, or nil.
static const expr2tc &
counterpart(const expr2tc &value, const expr2tc &previous, std::size_t i)
{
  static const expr2tc none;
  if (is_nil_expr(previous) || previous->expr_id != value->expr_id)
    return none;
  if (is_with2t(value))
  {
    const with2t &w = to_with2t(value);
    // One more store on top of `previous`.
    if (
      w.source_value.get() == previous.get() ||
      w.update_field != to_with2t(previous).update_field)
      return i == 0 ? previous : none;
  }
  else if (!is_constant_struct2t(value) && !is_constant_array2t(value))
    return none;
  const expr2tc *operand = previous->get_sub_expr(i);
  return operand ? *operand : none;
}

/// Mark the objects other than @p lhs that @p value, just stored for @p lhs,
/// reads. A read of @p lhs itself only ever happens at its current generation.
/// Carried values share operands, so each node is @p visited once. What @p
/// value shares with @p previous, the value @p lhs held before, was walked when
/// that was stored: a store into one element must not walk the others again.
static void carry_foreign_reads(
  value_sett &value_set,
  const expr2tc &value,
  const expr2tc &previous,
  const symbol2t &lhs,
  std::unordered_set<const expr2t *> &visited)
{
  if (
    is_nil_expr(value) || value.get() == previous.get() ||
    !visited.insert(value.get()).second)
    return;

  std::string suffix;
  const expr2tc *root = &value;
  while (is_member2t(*root) || is_index2t(*root))
    if (is_member2t(*root))
    {
      suffix = "." + to_member2t(*root).member.as_string() + suffix;
      root = &to_member2t(*root).source_value;
    }
    else
    {
      suffix = "[]" + suffix;
      root = &to_index2t(*root).source_value;
    }

  if (!is_symbol2t(*root))
  {
    std::size_t i = 0;
    value->foreach_operand([&](const expr2tc &e) {
      carry_foreign_reads(
        value_set, e, counterpart(value, previous, i++), lhs, visited);
    });
    return;
  }

  // A generation with a set of its own is looked up under its own name.
  const symbol2t &sym = to_symbol2t(*root);
  if (same_l1_object(sym, lhs) || value_set.has_generation(sym))
    return;
  expr2tc l1_sym = *root;
  renaming::renaming_levelt::get_original_name(
    l1_sym, symbol_renaming_level::level1);
  value_set.carry(to_symbol2t(l1_sym).get_symbol_name(), value->type, suffix);
}

void goto_symex_statet::assignment(
  expr2tc &lhs,
  const expr2tc &rhs,
  bool update_value_set,
  bool propagate)
{
  assert(is_symbol2t(lhs));
  symbol2t &lhs_sym = to_symbol2t(lhs);

  // The identifier must be l0 or l1; make sure it's l1.

  assert(
    lhs_sym.rlevel != symbol_renaming_level::level2 &&
    lhs_sym.rlevel != symbol_renaming_level::level2_global);

  if (lhs_sym.rlevel == symbol_renaming_level::level0)
    top().level1.get_ident_name(lhs);

  expr2tc l1_lhs = lhs;
  const expr2tc previous =
    level2
      .current_value(
        renaming::level2t::name_record(to_symbol2t(std::as_const(l1_lhs))))
      .constant;

  std::vector<const with2t *> updates;
  expr2tc const_value =
    propagate ? propagated_value(*this, lhs, rhs, updates) : expr2tc();
  level2.make_assignment(lhs, updates.empty() ? const_value : expr2tc(), rhs);
  // The same updates over the name just defined, which they hold on.
  if (!updates.empty())
    level2.set_constant(
      renaming::level2t::name_record(to_symbol2t(std::as_const(l1_lhs))),
      apply_updates(updates, lhs));
  if (
    is_nil_expr(const_value) &&
    split_structs->is_field(to_symbol2t(lhs).thename) &&
    !is_immutable_value(rhs))
    split_structs->mark_opaque(lhs);

  // #7597: propagation is a whole-object decision, so one member written a
  // value it will not carry drops the object and with it a sibling loop
  // counter, and the guard never folds. Re-offer that member as a read of the
  // name just defined -- what the read renames to anyway, and terminal for
  // level2t::rename, so it costs one node and cannot grow across iterations.
  if (is_nil_expr(const_value))
    if (expr2tc pinned = pin_symbolic_updates(rhs, lhs); !is_nil_expr(pinned))
      // Keyed by the L1 name, which name_record distinguishes from the L2 one
      // make_assignment left in `lhs`; as_const so reading it does not detach.
      level2.set_constant(
        renaming::level2t::name_record(to_symbol2t(std::as_const(l1_lhs))),
        pinned);

  const symbol2t &l1_sym = to_symbol2t(std::as_const(l1_lhs));
  std::unordered_set<const expr2t *> visited;
  carry_foreign_reads(
    value_set,
    level2.current_value(renaming::level2t::name_record(l1_sym)).constant,
    previous,
    l1_sym,
    visited);

  // #9785: the rhs of a merged store into a wide struct is Theta(members),
  // and mapping it back to original names would be its third walk.
  if (
    use_value_set && update_value_set &&
    !value_sett::ignores_assignment_to(l1_lhs->type))
  {
    // update value sets
    expr2tc l1_rhs = shallow_array_update(rhs, l1_lhs);
    const auto keep = [this](const symbol2t &sym) {
      return value_set.has_generation(sym);
    };
    const auto to_value_set_name = [&keep](expr2tc &e) {
      renaming::renaming_levelt::get_original_name(
        e, symbol_renaming_level::level1, keep);
    };
    // value_sett::assign reads only the arms of an if, never its condition.
    if (is_if2t(l1_rhs))
    {
      if2t &ite = to_if2t(l1_rhs);
      to_value_set_name(ite.true_value);
      to_value_set_name(ite.false_value);
    }
    else
      to_value_set_name(l1_rhs);

    value_set.assign(l1_lhs, l1_rhs);
    value_set.record_generation(l1_lhs, lhs);
  }
}

static bool has_symbolic_array_size(const type2tc &type)
{
  if (is_pointer_type(type))
    return has_symbolic_array_size(to_pointer_type(type).subtype);

  if (!is_array_type(type))
    return false;

  const array_type2t &arr = to_array_type(type);
  return (!is_nil_expr(arr.array_size) && !is_constant_int2t(arr.array_size)) ||
         has_symbolic_array_size(arr.subtype);
}

/* A propagated array write carries every earlier write to the same object
 * under its top-level `with`. Those earlier values are already in the L1
 * object's value set, so only the newest update is new: re-walking the chain
 * per write made long Python list builds quadratic (#8090). */
expr2tc goto_symex_statet::shallow_array_update(
  const expr2tc &rhs,
  const expr2tc &l1_lhs) const
{
  if (!is_with2t(rhs) || !is_array_type(rhs))
    return rhs;

  const with2t &top_write = to_with2t(rhs);
  const expr2tc *base = &top_write.source_value;
  while (is_with2t(*base))
    base = &to_with2t(*base).source_value;
  if (!is_symbol2t(*base) || is_symbol2t(top_write.source_value))
    return rhs;

  expr2tc l1_base = *base;
  level2.get_original_name(l1_base);
  if (l1_base != l1_lhs)
    return rhs;

  return with2tc(
    rhs->type, l1_lhs, top_write.update_field, top_write.update_value);
}

void goto_symex_statet::rename_type(expr2tc &expr)
{
  if (is_nil_expr(expr))
    return;

  /* Operands first: rebuilding an expression checks invariants such as with2t's
   * type being its source_value's, so the operand must already have its renamed
   * type. */
  expr->Foreach_operand([this](expr2tc &expr) { rename_type(expr); });
  rename_own_type(expr);
}

void goto_symex_statet::rename_own_type(expr2tc &expr)
{
  // expr->type is const; rename symbolic array sizes on a CoW-detached copy
  // and, if it changed, rebuild the expression with the renamed type.
  const type2tc &type = std::as_const(expr)->type;
  if (has_symbolic_array_size(type))
  {
    type2tc renamed = type;
    rename_array_sizes(renamed);
    if (renamed != type)
      expr = expr->with_type(renamed);
  }
}

// Pointer subtypes too: pointer arithmetic over `int (*)[n]` scales by the
// pointee's size, which would otherwise reach the solver as a free symbol.
void goto_symex_statet::rename_array_sizes(type2tc &type)
{
  if (is_pointer_type(type))
  {
    rename_array_sizes(to_pointer_type(type).subtype);
    return;
  }

  if (!is_array_type(type))
    return;

  array_type2t &arr = to_array_type(type);
  if (!is_nil_expr(arr.array_size) && !is_constant_int2t(arr.array_size))
    rename(arr.array_size);
  rename_array_sizes(arr.subtype);
}

void goto_symex_statet::rename_quantified(
  expr2tc &expr,
  const std::set<irep_idt> &bound)
{
  if (is_nil_expr(expr))
    return;

  rename_type(expr);

  if (is_symbol2t(expr))
  {
    if (!bound.contains(to_symbol2t(expr).thename))
    {
      rename(expr);
      return;
    }

    // A bound occurrence denotes the quantified variable, not the program
    // variable of the same name: L2 renaming would substitute the latter's
    // value and collapse the body into a constant (GitHub #7024). Stop at
    // L1, the name rename_address() gives the binder operand, which no SSA
    // definition constrains.
    type2tc origtype = expr->type;
    top().level1.rename(expr);
    fixup_renamed_type(expr, origtype);
    return;
  }

  if (is_forall2t(expr) || is_exists2t(expr))
  {
    const bool forall = is_forall2t(expr);
    expr2tc &binder =
      forall ? to_forall2t(expr).side_1 : to_exists2t(expr).side_1;
    expr2tc &body =
      forall ? to_forall2t(expr).side_2 : to_exists2t(expr).side_2;

    rename(binder);

    std::set<irep_idt> inner = bound;
    if (irep_idt name = quantifier_bound_name(binder); !name.empty())
      inner.insert(name);
    rename_quantified(body, inner);
    return;
  }

  if (is_address_of2t(expr))
  {
    rename_address(to_address_of2t(expr).ptr_obj, bound);
    return;
  }

  expr->Foreach_operand(
    [this, &bound](expr2tc &e) { rename_quantified(e, bound); });
}

void goto_symex_statet::rename(expr2tc &expr)
{
  renamed_exprst renamed;
  rename(expr, renamed);
}

void goto_symex_statet::rename(expr2tc &expr, renamed_exprst &renamed)
{
  // rename all the symbols with their last known value

  if (is_nil_expr(expr))
    return;

  // Rename a shared subexpression once: a tree walk is exponential in the
  // depth of the sharing (#9785). The entry keeps the original alive, so its
  // address is not reused for another node.
  expr2tc original;
  const expr2t *node = std::as_const(expr).get();
  if (!is_symbol2t(expr) && node->refcount.load(std::memory_order_relaxed) > 1)
  {
    auto it = renamed.find(node);
    if (it != renamed.end())
    {
      expr = it->second.second;
      return;
    }
    original = expr;
  }

  if (is_symbol2t(expr))
  {
    rename_own_type(expr);
    type2tc origtype = expr->type;
    top().level1.rename(expr);
    level2.rename(expr);
    fixup_renamed_type(expr, origtype);
  }
  else if (is_address_of2t(expr))
  {
    rename_type(expr);
    address_of2t &addrof = to_address_of2t(expr);
    rename_address(addrof.ptr_obj);
  }
  else if (is_forall2t(expr) || is_exists2t(expr))
  {
    rename_type(expr);
    rename_quantified(expr, {});
  }
  else if (is_array_lambda2t(expr))
  {
    rename_type(expr);
    array_lambda2t &lambda = to_array_lambda2t(expr);
    rename_quantified(lambda.body, {to_symbol2t(lambda.binder).thename});
    top().level1.rename(lambda.binder);
  }
  else
  {
    // Operands first, as in rename_type.
    expr->Foreach_operand([this, &renamed](expr2tc &e) { rename(e, renamed); });
    rename_own_type(expr);
  }

  if (original)
    renamed.emplace(
      std::as_const(original).get(), std::make_pair(original, expr));
}

void goto_symex_statet::rename_address(expr2tc &expr)
{
  static const std::set<irep_idt> nothing_bound;
  rename_address(expr, nothing_bound);
}

void goto_symex_statet::rename_address(
  expr2tc &expr,
  const std::set<irep_idt> &bound)
{
  // rename symbols to their l1 storage names only (no value substitution)

  if (is_nil_expr(expr))
  {
    return;
  }
  if (is_symbol2t(expr))
  {
    // only do L1
    type2tc origtype = expr->type;
    top().level1.rename(expr);
    fixup_renamed_type(expr, origtype);

    // Realloc hacks: The l1 name may need to change slightly when we realloc
    // a pointer, so that l2 renaming still points at the same piece of data,
    // but so that the address compares differently to previous address-of's.
    // Do this by bumping the l2 number in the l1 name, if it's been realloc'd.
    if (realloc_map.contains(expr))
    {
      symbol2t &sym = to_symbol2t(expr);
      sym.level2_num = realloc_map[expr];
    }
  }
  else if (is_index2t(expr))
  {
    index2t &index = to_index2t(expr);
    rename_address(index.source_value, bound);
    rename_quantified(index.index, bound);
  }
  else if (is_if2t(expr))
  {
    // Like an index, the condition is a value that picks the object, as in
    // &(c ? x : y).m, and not part of its address.
    if2t &cond = to_if2t(expr);
    rename_quantified(cond.cond, bound);
    rename_address(cond.true_value, bound);
    rename_address(cond.false_value, bound);
  }
  else
  {
    // do this recursively
    expr->Foreach_operand(
      [this, &bound](expr2tc &e) { rename_address(e, bound); });
  }
}

// The bit width of a pointer's subtype, or none for a symbolic type or an
// array of non-constant size.
static std::optional<unsigned int> pointee_width(const type2tc &subtype)
{
  if (is_empty_type(subtype))
    return 8;

  try
  {
    return subtype->get_width();
  }
  catch (const type2t::symbolic_type_excp &)
  {
    return std::nullopt;
  }
  catch (const array_type2t::array_size_excp &)
  {
    return std::nullopt;
  }
}

void goto_symex_statet::fixup_renamed_type(
  expr2tc &expr,
  const type2tc &orig_type)
{
  if (is_code_type(orig_type) || is_code_type(expr->type))
  {
    return;
  }
  // Empty (void) types have no width; the scalar-vs-scalar width comparison
  // below would otherwise throw symbolic_type_excp from get_width(). No
  // fix-up is meaningful for void values, so bail out.
  if (is_empty_type(orig_type) || is_empty_type(expr->type))
  {
    return;
  }
  if (is_pointer_type(orig_type))
  {
    assert(is_pointer_type(expr));

    // Grab pointer types
    const pointer_type2t &orig = to_pointer_type(orig_type);
    const pointer_type2t &newtype = to_pointer_type(expr->type);

    type2tc origsubtype = orig.subtype;
    type2tc newsubtype = newtype.subtype;

    // Cease caring about anything that points at code types: pointer arithmetic
    // applied to this is already broken.
    if (is_code_type(origsubtype) || is_code_type(newsubtype))
      return;

    if (origsubtype == newsubtype)
      return;

    // Cast if the pointee's width changed, which would break pointer
    // arithmetic, or if either pointee has no width (a symbolic type, or an
    // array of non-constant size), so that the two can't be compared. The
    // latter cast may be needless.
    const std::optional<unsigned int> origsize = pointee_width(origsubtype);
    const std::optional<unsigned int> newsize = pointee_width(newsubtype);
    if (!origsize || !newsize || *origsize != *newsize)
      expr = typecast2tc(orig_type, expr);
  }
  else if (
    (is_scalar_type(orig_type) && is_scalar_type(expr->type)) &&
    (orig_type->get_width() != expr->type->get_width() ||
     (is_bv_type(orig_type) && is_bv_type(expr->type) &&
      orig_type->type_id != expr->type->type_id)))

  // A change of width, or of a bitvector's sign, is likely to cause an SMT
  // problem later on, so cast back.
  {
    expr = typecast2tc(orig_type, expr);
  }
}

void goto_symex_statet::get_original_name(expr2tc &expr) const
{
  if (is_nil_expr(expr))
    return;

  expr->Foreach_operand([this](expr2tc &e) { get_original_name(e); });

  if (is_symbol2t(expr))
  {
    level2.get_original_name(expr);
    top().level1.get_original_name(expr);
  }
}

void goto_symex_statet::print_stack_trace(unsigned int indent, std::ostream &os)
  const
{
  call_stackt::const_reverse_iterator it;
  symex_targett::sourcet src;
  std::string spaces = std::string("");
  unsigned int i;

  for (i = 0; i < indent; i++)
    spaces += ' ';

  // Iterate through each call frame printing func name and location.
  src = source;
  for (it = call_stack.rbegin(); it != call_stack.rend(); ++it)
  {
    if (it->function_identifier.empty())
    { // Top level call
      os << spaces << "init" << "\n";
    }
    else
    {
      os << spaces << it->function_identifier.as_string();
      os << " at " << src.pc->location.get_file();
      os << " line " << src.pc->location.get_line();
      os << "\n";
    }

    src = it->calling_location;
  }

  if (!thread_ended)
  {
    os << spaces << "Next instruction to be executed:" << "\n";
    source.pc->output_instruction(ns, "", os);
  }
}

BigInt goto_symex_statet::loop_unwinds(unsigned loop) const
{
  for (auto frame = call_stack.rbegin(); frame != call_stack.rend(); ++frame)
    if (auto it = frame->unwinds.find(loop); it != frame->unwinds.end())
      return it->second;
  return 0;
}

std::string goto_symex_statet::instance_key() const
{
  // Addresses, not location numbers: --bidirectional renumbers mid-run.
  std::ostringstream key;
  key << spawn_site;
  for (const framet &frame : call_stack)
  {
    // The top-level frame has no call site (see gen_stack_trace()).
    if (!frame.function_identifier.empty() && frame.calling_location.is_set)
      key << '/' << &*frame.calling_location.pc;
    for (const auto &[loop, count] : frame.unwinds)
      key << ' ' << loop << '=' << integer2string(count);
  }
  key << '/' << &*source.pc;
  return key.str();
}

std::vector<stack_framet> goto_symex_statet::gen_stack_trace() const
{
  std::vector<stack_framet> trace;
  call_stackt::const_reverse_iterator it;
  symex_targett::sourcet src;

  // Each stack_framet records one function invocation (name + call source).

  for (it = call_stack.rbegin(); it != call_stack.rend(); ++it)
  {
    src = it->calling_location;

    if (it->function_identifier.empty())
    { // Top level call
      break;
    }
    if (it->function_identifier == "main" && src.pc->location == get_nil_irep())
    {
      trace.emplace_back(it->function_identifier);
    }
    else
    {
      trace.emplace_back(irep_idt(it->function_identifier), src);
    }
  }

  return trace;
}
