/// \file frame_enforcer.cpp
/// \brief Implementation of the observational frame rule.
///
/// This implements the core "Snapshot → Havoc/Call → Assume/Assert(Unchanged ==
/// Snapshot)" mechanism. See frame_enforcer.h for detailed documentation.

#include "frame_enforcer.h"
#include <util/irep/migrate.h>
#include <util/irep/std_expr.h>
#include <util/lang/c_types.h>
#include <irep2/irep2_utils.h>
#include <algorithm>
#include <functional>

frame_enforcert::frame_enforcert(contextt &_context)
  : context(_context), snapshot_counter(0)
{
}

void frame_enforcert::materialize_snapshots(
  const std::vector<expr2tc> &vars_to_snapshot,
  goto_programt &dest,
  const locationt &loc,
  const std::string &scope_prefix)
{
  active_snapshots.clear();
  post_havoc_snapshots.clear();
  pointee_targets.clear();
  iteration_conditions.reset();
  iteration_start.clear();
  snapshot_prefix = scope_prefix;

  for (const auto &var : vars_to_snapshot)
  {
    snapshot_entryt entry;
    entry.original_expr = var;
    entry.snapshot_sym = capture(var, dest, loc, "frame: capture pre-state");
    active_snapshots.push_back(entry);
  }
}

expr2tc frame_enforcert::capture(
  const expr2tc &var,
  goto_programt &dest,
  const locationt &loc,
  const std::string &comment)
{
  expr2tc snap_sym =
    create_snapshot_symbol(var, snapshot_prefix, snapshot_counter++);

  goto_programt::targett decl_inst = dest.add_instruction(DECL);
  decl_inst->code = code_decl2tc(var->type, to_symbol2t(snap_sym).thename);
  decl_inst->location = loc;
  decl_inst->location.comment("frame: snapshot declaration");

  goto_programt::targett assign_inst = dest.add_instruction(ASSIGN);
  assign_inst->code = code_assign2tc(snap_sym, var);
  assign_inst->location = loc;
  assign_inst->location.comment(comment);
  return snap_sym;
}

// Whether \p ptr can be read at entry when \p valid holds, to which it adds the
// validity of every pointer \p ptr goes through.
static bool entry_readable(const expr2tc &ptr, expr2tc &valid)
{
  if (is_symbol2t(ptr))
    return true;
  if (is_typecast2t(ptr))
    return entry_readable(to_typecast2t(ptr).from, valid);
  if (is_member2t(ptr))
    return entry_readable(to_member2t(ptr).source_value, valid);
  if (!is_dereference2t(ptr))
    return false;

  const expr2tc &base = to_dereference2t(ptr).value;
  if (!entry_readable(base, valid))
    return false;
  valid = and2tc(
    valid,
    and2tc(notequal2tc(base, gen_zero(base->type)), valid_object2tc(base)));
  return true;
}

void frame_enforcert::capture_pointee_targets(
  const std::vector<expr2tc> &explicit_assigns,
  goto_programt &dest,
  const locationt &loc)
{
  for (const expr2tc &target : explicit_assigns)
  {
    std::vector<irep_idt> path;
    expr2tc object = strip_typecasts(target);
    while (is_member2t(object))
    {
      path.insert(path.begin(), to_member2t(object).member);
      object = strip_typecasts(to_member2t(object).source_value);
    }
    if (!is_dereference2t(object))
      continue;

    const expr2tc &ptr = to_dereference2t(object).value;
    expr2tc valid = gen_true_expr();
    if (!is_pointer_type(ptr) || !entry_readable(ptr, valid))
      continue;

    const expr2tc at_entry = if2tc(ptr->type, valid, ptr, gen_zero(ptr->type));
    pointee_targets.push_back(
      {ptr,
       capture(at_entry, dest, loc, "frame: capture target pointer"),
       path});
  }
}

// Whether one of two member paths names part of what the other names.
static bool
paths_overlap(const std::vector<irep_idt> &a, const std::vector<irep_idt> &b)
{
  return std::equal(
    a.begin(), a.begin() + std::min(a.size(), b.size()), b.begin());
}

expr2tc frame_enforcert::named_by_pointer(
  const expr2tc &ptr,
  const type2tc &pointee,
  const std::vector<irep_idt> &path,
  const std::function<bool(const expr2tc &)> &excluded) const
{
  const namespacet ns(context);
  expr2tc result = gen_false_expr();
  for (const pointee_targett &t : pointee_targets)
    if (
      !excluded(strip_typecasts(t.ptr)) &&
      (paths_overlap(t.path, path) ||
       ns.follow(to_pointer_type(t.entry_ptr->type).subtype) !=
         ns.follow(pointee)))
      result = or2tc(result, same_object2tc(ptr, t.entry_ptr));
  return result;
}

expr2tc frame_enforcert::frame_baseline(
  const snapshot_entryt &entry,
  frame_modet mode) const
{
  if (mode == frame_modet::ASSERT)
    for (auto it = post_havoc_snapshots.rbegin();
         it != post_havoc_snapshots.rend();
         ++it)
      if (it->original_expr == entry.original_expr)
        return it->snapshot_sym;
  return entry.snapshot_sym;
}

// The pointer a path is rooted at, `o` for `o->sub->a`. Recording it lets the
// per-field check hold every field of `*o` unchanged, `o->sub` too, as the path
// names none of them. The other fields of what `o->sub` points at are held by
// the snapshots of materialize_param_field_pointee_snapshots.
static irep_idt root_pointer(const expr2tc &e)
{
  if (!is_member2t(e))
    return irep_idt();

  // A cast anywhere along the path -- `((Inner *)o->sub)->a` -- must not lose
  // the root, or the target falls back to direct_targets and no obligation is
  // generated at all.
  const expr2tc &src = strip_typecasts(to_member2t(e).source_value);
  if (!is_dereference2t(src))
    return irep_idt();

  const expr2tc &under = strip_typecasts(to_dereference2t(src).value);
  return is_symbol2t(under) ? to_symbol2t(under).thename : root_pointer(under);
}

frame_enforcert::classified_assignst frame_enforcert::classify_assigns_targets(
  const std::vector<expr2tc> &explicit_assigns)
{
  classified_assignst result;

  for (const auto &target : explicit_assigns)
  {
    if (
      is_index2t(target) && is_symbol2t(to_index2t(target).source_value) &&
      is_array_type(to_index2t(target).source_value->type))
    {
      // global[i]: record the index so the assertion can spare that element.
      // As a direct target it matched nothing, and the whole array was asserted
      // unchanged, which the named write itself falsifies (#7056).
      // Tested before the pointer case: an element of an array *of pointers*
      // is pointer-typed, and classing it as a pointer target left the whole
      // array asserted unchanged, so even a body writing only the named
      // element failed.
      const index2t &idx = to_index2t(target);
      result.array_elem_targets[to_symbol2t(idx.source_value).thename]
        .push_back(idx.index);
    }
    else if (is_pointer_type(target) && !is_member2t(target))
    {
      // A bare pointer covers its pointee, so a decayed array parameter
      // names the array. A pointer field `c->p` names the field itself, as
      // `*c->p` reaches here as a dereference (#9000).
      result.pointer_targets.push_back(target);
    }
    else if (is_dereference2t(target))
    {
      // Explicit dereference: extract the pointer operand
      result.pointer_targets.push_back(to_dereference2t(target).value);
    }
    else if (is_member2t(target))
    {
      const member2t &mem = to_member2t(target);
      if (is_symbol2t(mem.source_value))
      {
        // global_struct.field: record for per-field global compliance checking
        irep_idt struct_name = to_symbol2t(mem.source_value).thename;
        result.struct_field_targets[struct_name].insert(mem.member);
      }
      else
      {
        // ptr->a.b names member path {a, b} of *ptr; the per-field check
        // keeps every member off the listed paths unchanged (#11939).
        std::vector<irep_idt> path{mem.member};
        expr2tc inner = target;
        while (is_member2t(strip_typecasts(to_member2t(inner).source_value)))
        {
          inner = strip_typecasts(to_member2t(inner).source_value);
          path.insert(path.begin(), to_member2t(inner).member);
        }
        const expr2tc &src = strip_typecasts(to_member2t(inner).source_value);
        const expr2tc ptr = is_dereference2t(src)
                              ? strip_typecasts(to_dereference2t(src).value)
                              : expr2tc();
        const irep_idt root = root_pointer(inner);
        if (ptr && is_symbol2t(ptr))
          result.ptr_field_targets[to_symbol2t(ptr).thename].insert(path);
        // A path through more than one pointer, e.g. `o->sub->a`. Record the
        // parameter it is rooted at, so the per-field check still holds every
        // field of that parameter unchanged. Left in direct_targets it matched
        // no snapshot and no obligation was generated at all, so a body writing
        // outside its frame verified (#7055).
        else if (!root.empty())
          result.ptr_field_targets[root];
        else
          result.direct_targets.push_back(target);
      }
    }
    else
    {
      result.direct_targets.push_back(target);
    }
  }

  return result;
}

/// Helper: emit a single ASSUME or ASSERT instruction with the given guard.
static void emit_frame_instruction(
  goto_programt &dest,
  const locationt &loc,
  const expr2tc &guard,
  frame_modet mode,
  const std::string &var_name)
{
  goto_program_instruction_typet inst_type =
    (mode == frame_modet::ASSERT) ? ASSERT : ASSUME;
  goto_programt::targett t = dest.add_instruction(inst_type);
  t->guard = guard;
  t->location = loc;
  if (mode == frame_modet::ASSERT)
  {
    t->location.comment(
      "assigns compliance: " + var_name + " not in assigns clause");
    t->location.property("assigns compliance");
  }
  else
  {
    t->location.comment("frame: preserve unassigned variable");
  }
}

// A member the clause names, and the condition under which the object it names
// is the one being compared.
struct excused_membert
{
  std::vector<irep_idt> path;
  expr2tc condition;
};

// One assertion per element costs more than linearly: 256 elements solve in
// 0.6s, 512 in 2.4s, 1000 in 16s, and 10000 does not finish inside the
// regression timeout.
static const unsigned max_elementwise_frame_extent = 256;

// The array equals its snapshot with only the named indices replaced by their
// current values. Exact, and one equality whatever the extent, so it is what
// carries an array too large to hold element by element.
//
// In ASSUME mode the array is assigned that value: Bitwuzla rejects an assumed
// equality over constant arrays ("not fully supported yet"). Its elements are
// arbitrary after the havoc, so the named ones stay so.
//
// It does not replace the element-wise form, for two reasons: it reports the
// array rather than the element that broke the frame, and an element that is
// itself an array fails on every solver -- reading an array-typed rvalue is
// the same gap that stops __ESBMC_old over an array (#7057).
static void emit_array_store_frame(
  goto_programt &dest,
  const locationt &loc,
  frame_modet mode,
  const std::vector<expr2tc> &assigned_indices,
  const expr2tc &var,
  const expr2tc &snap,
  const irep_idt &arr_name)
{
  const array_type2t &atype = to_array_type(var->type);
  expr2tc updated = snap;
  for (const expr2tc &assigned : assigned_indices)
  {
    // An index outside the array excuses nothing, which is what comparing the
    // index against each element gives for free. Fed to a store it would not:
    // the solver's index domain is only as wide as the extent, so an index
    // past the end wraps and spares some unrelated element instead.
    expr2tc in_range = and2tc(
      greaterthanequal2tc(assigned, gen_zero(assigned->type)),
      lessthan2tc(assigned, typecast2tc(assigned->type, atype.array_size)));

    updated = if2tc(
      var->type,
      in_range,
      with2tc(
        var->type, updated, assigned, index2tc(atype.subtype, var, assigned)),
      updated);
  }

  if (mode == frame_modet::ASSUME)
  {
    goto_programt::targett t = dest.add_instruction(ASSIGN);
    t->code = code_assign2tc(var, updated);
    t->location = loc;
    t->location.comment("frame: keep the elements not in the assigns clause");
    t->loop_invariant_havoc = true;
    return;
  }

  emit_frame_instruction(
    dest, loc, equality2tc(var, updated), mode, id2string(arr_name));
}

// Compare the scalar leaves, not whole rows: a row of a multi-dimensional
// array is an array-typed rvalue, which no solver reads correctly (#7057).
static void emit_leaf_equalities(
  goto_programt &dest,
  const locationt &loc,
  frame_modet mode,
  const expr2tc &var_elem,
  const expr2tc &snap_elem,
  const expr2tc &exemption,
  const std::string &label)
{
  if (is_array_type(var_elem->type))
  {
    const array_type2t &at = to_array_type(var_elem->type);
    const BigInt &n = to_constant_int2t(at.array_size).value;
    for (BigInt j = 0; j < n; j += 1)
    {
      expr2tc jc = constant_int2tc(at.array_size->type, j);
      emit_leaf_equalities(
        dest,
        loc,
        mode,
        index2tc(at.subtype, var_elem, jc),
        index2tc(at.subtype, snap_elem, jc),
        exemption,
        label + "[" + integer2string(j) + "]");
    }
    return;
  }

  expr2tc guard = equality2tc(var_elem, snap_elem);
  if (!is_nil_expr(exemption))
    guard = or2tc(guard, exemption);
  emit_frame_instruction(dest, loc, guard, mode, label);
}

// Hold every element the clause did not name unchanged, rather than the array
// as a whole -- which the named write itself falsifies (#7056). A global array
// has a constant extent, so this needs neither a witness index nor a
// quantifier: one assertion per element, each excused at the named indices.
// Returns whether \p var was of that shape and so is now dealt with; what
// neither form covers falls back to the whole-array assertion. \p named_before,
// if set, gives the condition that an earlier iteration named an element.
static bool emit_array_elem_frame(
  goto_programt &dest,
  const locationt &loc,
  frame_modet mode,
  const frame_enforcert::classified_assignst &classified,
  const expr2tc &var,
  const expr2tc &snap,
  const std::function<expr2tc(const expr2tc &)> &named_before)
{
  if (!is_symbol2t(var) || !is_array_type(var->type))
    return false;

  const irep_idt &arr_name = to_symbol2t(var).thename;
  auto ait = classified.array_elem_targets.find(arr_name);
  if (ait == classified.array_elem_targets.end())
    return false;

  const array_type2t &atype = to_array_type(var->type);
  if (!is_constant_int2t(atype.array_size))
    return false;

  const BigInt &n = to_constant_int2t(atype.array_size).value;
  if (n > BigInt(max_elementwise_frame_extent))
  {
    if (named_before || is_array_type(atype.subtype))
      return false;

    emit_array_store_frame(dest, loc, mode, ait->second, var, snap, arr_name);
    return true;
  }

  // Descending to the leaves multiplies the assertion count, so the budget is
  // measured over the leaves, and a nested dimension of unknown extent has
  // none to count.
  BigInt leaves = n;
  for (type2tc sub = atype.subtype; is_array_type(sub);
       sub = to_array_type(sub).subtype)
  {
    const array_type2t &s = to_array_type(sub);
    if (!is_constant_int2t(s.array_size))
      return false;
    leaves = leaves * to_constant_int2t(s.array_size).value;
  }
  if (leaves > BigInt(max_elementwise_frame_extent))
    return false;

  for (BigInt k = 0; k < n; k += 1)
  {
    expr2tc kc = constant_int2tc(atype.array_size->type, k);
    expr2tc exemption = named_before ? named_before(kc) : expr2tc();

    for (const expr2tc &assigned : ait->second)
    {
      expr2tc named = equality2tc(typecast2tc(assigned->type, kc), assigned);
      exemption = is_nil_expr(exemption) ? named : or2tc(exemption, named);
    }

    emit_leaf_equalities(
      dest,
      loc,
      mode,
      index2tc(atype.subtype, var, kc),
      index2tc(atype.subtype, snap, kc),
      exemption,
      id2string(arr_name) + "[" + integer2string(k) + "]");
  }
  return true;
}

// Hold \p var unchanged except for the members \p targets name, each excused
// only by its own condition. \p depth members of every path lead to \p var.
static void emit_member_frame(
  goto_programt &dest,
  const locationt &loc,
  frame_modet mode,
  const expr2tc &var,
  const expr2tc &snap,
  expr2tc exemption,
  const std::vector<excused_membert> &targets,
  size_t depth,
  const std::string &label)
{
  std::vector<excused_membert> deeper;
  for (const excused_membert &target : targets)
    if (target.path.size() > depth)
      deeper.push_back(target);
    else
      exemption = is_nil_expr(exemption) || is_true(target.condition)
                    ? target.condition
                    : or2tc(exemption, target.condition);

  if (!is_nil_expr(exemption) && is_true(exemption))
    return;

  if (deeper.empty() || !is_struct_type(var))
  {
    expr2tc guard = equality2tc(var, snap);
    if (!is_nil_expr(exemption))
      guard = or2tc(guard, exemption);
    emit_frame_instruction(dest, loc, guard, mode, label);
    return;
  }

  const struct_type2t &stype = to_struct_type(var->type);
  for (size_t i = 0; i < stype.member_names.size(); ++i)
  {
    const irep_idt &field = stype.member_names[i];
    std::vector<excused_membert> through;
    for (const excused_membert &target : deeper)
      if (target.path[depth] == field)
        through.push_back(target);

    // IEEE equality misses a -0.0 written over 0.0 and rejects an unchanged
    // NaN; equality of the enclosing struct compares the representation.
    const type2tc &ftype = stype.members[i];
    expr2tc member = member2tc(ftype, var, field);
    expr2tc baseline = member2tc(ftype, snap, field);
    if (is_floatbv_type(ftype))
    {
      const type2tc name_type =
        array_type2tc(get_uint8_type(), gen_ulong(field.size() + 1), false);
      member = with2tc(
        var->type,
        snap,
        constant_string2tc(name_type, field, constant_string_kindt::DEFAULT),
        member);
      baseline = snap;
    }

    emit_member_frame(
      dest,
      loc,
      mode,
      member,
      baseline,
      exemption,
      through,
      depth + 1,
      label + "." + id2string(field));
  }
}

// Whether the whole-object constraint must be withheld because the clause
// named elements of \p var that no encoding above could express.
//
// Asserting the whole array is merely imprecise: it reports the write the
// clause itself permits, a false positive. Assuming it is not. An assumption
// the clause contradicts is a hypothesis stronger than the truth, and anything
// proved under it may be false -- a loop writing an element it was granted
// verified an assertion that element falsifies. Withholding the constraint
// only weakens the hypothesis, which can cost a proof but cannot invent one.
static bool withhold_whole_object_frame(
  frame_modet mode,
  const frame_enforcert::classified_assignst &classified,
  const expr2tc &var)
{
  return mode == frame_modet::ASSUME && is_symbol2t(var) &&
         is_array_type(var->type) &&
         classified.array_elem_targets.contains(to_symbol2t(var).thename);
}

// Whether \p e can be evaluated on any values of its variables: it reads no
// memory and does nothing that is checked, such as an addition that overflows.
static bool is_unchecked(const expr2tc &e)
{
  if (is_symbol2t(e))
    return is_bv_type(e) || is_bool_type(e) || is_struct_type(e);
  if (is_constant_int2t(e) || is_constant_bool2t(e))
    return true;
  if (
    !is_typecast2t(e) && !is_member2t(e) && !is_comp_expr(e) && !is_not2t(e) &&
    !is_and2t(e) && !is_or2t(e) && !is_implies2t(e))
    return false;

  bool unchecked = true;
  e->foreach_operand(
    [&unchecked](const expr2tc &op) { unchecked &= is_unchecked(op); });
  return unchecked;
}

static bool reads_memory(const expr2tc &e)
{
  bool reads = is_dereference2t(e) || is_index2t(e) || is_sideeffect2t(e);
  e->foreach_operand([&reads](const expr2tc &op) {
    reads |= !is_nil_expr(op) && reads_memory(op);
  });
  return reads;
}

void frame_enforcert::iteration_conditionst::add(const expr2tc &condition)
{
  if (is_and2t(condition))
  {
    add(to_and2t(condition).side_1);
    add(to_and2t(condition).side_2);
  }
  else if (is_unchecked(condition))
    usable.push_back(condition);
  else
    complete = false;
}

void frame_enforcert::set_iteration_conditions(
  const std::vector<expr2tc> &conditions,
  bool complete)
{
  iteration_conditions = {{}, complete};
  for (const expr2tc &condition : conditions)
    iteration_conditions->add(condition);
}

static bool
mentions(const expr2tc &e, const frame_enforcert::snapshot_entryt &entry)
{
  return is_symbol2t(entry.original_expr) &&
         mentions_symbol(e, to_symbol2t(entry.original_expr).thename);
}

std::vector<expr2tc> frame_enforcert::take_moving_indices(
  classified_assignst &classified,
  const expr2tc &var) const
{
  std::vector<expr2tc> moving;
  if (!is_symbol2t(var))
    return moving;
  auto targets = classified.array_elem_targets.find(to_symbol2t(var).thename);
  if (targets == classified.array_elem_targets.end())
    return moving;

  std::vector<expr2tc> fixed;
  for (const expr2tc &index : targets->second)
    (in_pre_state(index) == index ? fixed : moving).push_back(index);
  targets->second = fixed;
  return moving;
}

bool frame_enforcert::bounds_named_elements(
  const std::vector<expr2tc> &indices) const
{
  return iteration_conditions &&
         std::all_of(
           indices.begin(), indices.end(), [this](const expr2tc &index) {
             return iteration_conditions->complete ? !reads_memory(index)
                                                   : is_unchecked(index);
           });
}

// Earlier iterations each named an element of their own, so one differs from
// its value before the loop only if an iteration could start in a state where
// the index names it. That state is unknown, and the loop can have changed
// every variable in it.
expr2tc frame_enforcert::named_in_some_iteration(
  const std::vector<expr2tc> &indices,
  const expr2tc &element,
  goto_programt &dest,
  const locationt &loc)
{
  expr2tc named = gen_false_expr();
  for (const expr2tc &index : indices)
    named = or2tc(named, equality2tc(typecast2tc(index->type, element), index));

  expr2tc condition = gen_true_expr();
  for (const expr2tc &holds : iteration_conditions->usable)
    condition = and2tc(condition, holds);
  condition = and2tc(condition, named);

  std::vector<snapshot_entryt> state;
  for (const snapshot_entryt &entry : active_snapshots)
    if (mentions(condition, entry))
      state.push_back(
        {entry.original_expr,
         capture(
           gen_nondet(entry.original_expr->type),
           dest,
           loc,
           "frame: state of an earlier iteration")});
  return with_values(condition, state);
}

void frame_enforcert::start_iteration(
  const expr2tc &var,
  const std::vector<expr2tc> &indices,
  goto_programt &dest,
  const locationt &loc)
{
  post_havoc_snapshots.push_back(
    {var, capture(var, dest, loc, "frame: capture post-havoc state")});
  for (const snapshot_entryt &entry : active_snapshots)
    if (
      std::any_of(
        indices.begin(), indices.end(), [&entry](const expr2tc &index) {
          return mentions(index, entry);
        }))
      iteration_start.push_back(
        {entry.original_expr,
         capture(
           entry.original_expr, dest, loc, "frame: capture post-havoc state")});
}

// A clause names its targets in the pre-state: `__ESBMC_assigns(buf[head])`
// grants the element `head` denoted on entry. The array is snapshotted but the
// index used to be read back after the body, so a body that moved `head` --
// itself in the clause, as the ring-buffer idiom needs -- chose after the fact
// which element it had been granted. An off-by-one write verified while the
// correct body was reported. In a loop, the entry is that of the iteration.
void frame_enforcert::read_indices_at_entry(
  classified_assignst &classified) const
{
  for (auto &[name, indices] : classified.array_elem_targets)
    for (expr2tc &index : indices)
      index = in_pre_state(with_values(index, iteration_start));
}

bool frame_enforcert::frame_named_elements(
  classified_assignst &classified,
  const expr2tc &var,
  const expr2tc &snap,
  frame_modet mode,
  goto_programt &dest,
  const locationt &loc)
{
  std::vector<expr2tc> moving;
  std::function<expr2tc(const expr2tc &)> named_before;
  if (mode == frame_modet::ASSUME)
    moving = take_moving_indices(classified, var);
  if (!moving.empty())
    named_before = [&](const expr2tc &element) {
      return named_in_some_iteration(moving, element, dest, loc);
    };

  const bool framed =
    (moving.empty() || bounds_named_elements(moving)) &&
    emit_array_elem_frame(dest, loc, mode, classified, var, snap, named_before);

  // Where the indices move, earlier iterations may have changed the array, and
  // where the frame is withheld nothing ties it to its entry value. The body's
  // compliance is then judged against its value after the havoc.
  if (
    moving.empty() &&
    (framed || !withhold_whole_object_frame(mode, classified, var)))
    return framed;
  start_iteration(var, moving, dest, loc);
  return true;
}

void frame_enforcert::enforce_frame_rule(
  const std::vector<expr2tc> &explicit_assigns,
  goto_programt &dest,
  const locationt &loc,
  frame_modet mode)
{
  // Classify assigns targets for aliasing analysis
  classified_assignst classified = classify_assigns_targets(explicit_assigns);

  if (mode == frame_modet::ASSERT)
    read_indices_at_entry(classified);

  for (const auto &entry : active_snapshots)
  {
    const expr2tc &var = entry.original_expr;
    const expr2tc snap = frame_baseline(entry, mode);

    // If directly assigned, skip — no constraint needed. A pointer names
    // itself as well as its pointee.
    if (
      std::find(explicit_assigns.begin(), explicit_assigns.end(), var) !=
      explicit_assigns.end())
      continue;

    if (frame_named_elements(classified, var, snap, mode, dest, loc))
      continue;

    std::string var_name = "unknown";
    std::vector<excused_membert> excused;
    if (is_symbol2t(var))
    {
      const irep_idt &name = to_symbol2t(var).thename;
      var_name = id2string(name);
      for (const irep_idt &field : classified.struct_field_targets[name])
        excused.push_back({{field}, gen_true_expr()});
    }

    // In ASSERT mode a pointer target whose pointee type matches var's excuses
    // what it names of var when it aliases it: unchanged OR p == &var.
    if (mode == frame_modet::ASSERT)
    {
      const expr2tc addr_of_var = address_of2tc(var->type, var);
      const bool named_by_field = !excused.empty();
      for (const auto &ptr : classified.pointer_targets)
        if (
          !named_by_field && is_pointer_type(ptr) &&
          to_pointer_type(ptr->type).subtype == var->type)
          excused.push_back({{}, equality2tc(ptr, addr_of_var)});

      const namespacet ns(context);
      for (const auto &target : pointee_targets)
        if (
          ns.follow(to_pointer_type(target.entry_ptr->type).subtype) ==
          ns.follow(var->type))
          excused.push_back(
            {target.path, equality2tc(target.entry_ptr, addr_of_var)});
    }

    emit_member_frame(
      dest, loc, mode, var, snap, expr2tc(), excused, 0, var_name);
  }
}

std::vector<expr2tc>
frame_enforcert::collect_global_variables(const contextt &context)
{
  std::vector<expr2tc> globals;

  context.foreach_operand([&globals](const symbolt &s) {
    // Skip functions, types, and non-lvalue symbols
    if (is_code_type(migrate_symbol_type(s)) || s.is_type || !s.lvalue)
      return;

    // Only process static lifetime variables (globals and static locals).
    // Python module globals carry static_lifetime=false and are recognised
    // by mode and file_local instead, as havoc_static_globals does.
    const bool python_global = s.mode == "Python" && !s.file_local;
    if (!s.static_lifetime && !python_global)
      return;

    // Skip internal ESBMC symbols. Some show only in the id that they are:
    // a summarised loop uses c:@__ESBMC_array_loop$loop_element$1.
    if (
      id2string(s.name).starts_with("__ESBMC_") ||
      id2string(s.id).contains("__ESBMC_"))
      return;

    // Build symbol expression
    type2tc global_type = migrate_symbol_type(s);
    globals.push_back(symbol2tc(global_type, s.id));
  });

  return globals;
}

expr2tc frame_enforcert::in_pre_state(const expr2tc &expr) const
{
  return with_values(expr, active_snapshots);
}

expr2tc frame_enforcert::with_values(
  const expr2tc &expr,
  const std::vector<snapshot_entryt> &values)
{
  if (is_nil_expr(expr))
    return expr;

  if (is_symbol2t(expr))
  {
    const irep_idt &name = to_symbol2t(expr).thename;
    for (const auto &entry : values)
      if (
        is_symbol2t(entry.original_expr) &&
        to_symbol2t(entry.original_expr).thename == name)
        return entry.snapshot_sym;
    return expr;
  }

  expr2tc result = expr->clone();
  bool modified = false;
  result->Foreach_operand([&values, &modified](expr2tc &op) {
    expr2tc replaced = with_values(op, values);
    if (replaced != op)
    {
      op = replaced;
      modified = true;
    }
  });

  return modified ? result : expr;
}

expr2tc frame_enforcert::replace_old_with_snapshots(const expr2tc &expr) const
{
  if (is_nil_expr(expr))
    return expr;

  // If this is a symbol, check if it matches a snapshotted variable
  if (is_symbol2t(expr))
  {
    const symbol2t &sym = to_symbol2t(expr);
    std::string sym_name = id2string(sym.thename);

    // Check for __ESBMC_old pattern (from function contracts old() support)
    if (sym_name.contains("___ESBMC_old"))
    {
      for (const auto &entry : active_snapshots)
      {
        if (is_symbol2t(entry.original_expr))
        {
          const symbol2t &orig_sym = to_symbol2t(entry.original_expr);
          if (sym.thename == orig_sym.thename)
          {
            return entry.snapshot_sym;
          }
        }
      }
    }
  }

  // Recursively process sub-expressions
  expr2tc result = expr->clone();
  bool modified = false;

  result->Foreach_operand([this, &modified](expr2tc &op) {
    expr2tc new_op = replace_old_with_snapshots(op);
    if (new_op != op)
    {
      op = new_op;
      modified = true;
    }
  });

  return modified ? result : expr;
}

expr2tc frame_enforcert::create_snapshot_symbol(
  const expr2tc &original,
  const std::string &prefix,
  size_t index)
{
  // Generate unique snapshot variable name
  std::string snapshot_name =
    "__ESBMC_frame_snap_" + prefix + "_" + std::to_string(index);

  // Create symbol using IRep1 types (symbol table is IRep1-based)
  symbolt snapshot_symbol;
  snapshot_symbol.name = snapshot_name;
  snapshot_symbol.id = snapshot_name;
  set_symbol_type(snapshot_symbol, original->type);
  snapshot_symbol.lvalue = true;
  snapshot_symbol.static_lifetime = false;
  snapshot_symbol.file_local = false;

  // Register in symbol table
  symbolt *added = context.move_symbol_to_context(snapshot_symbol);

  // Return IRep2 symbol expression
  return symbol2tc(original->type, added->id);
}
