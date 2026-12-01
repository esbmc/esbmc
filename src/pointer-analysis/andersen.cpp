#include <pointer-analysis/andersen.h>

#include <irep2/irep2_utils.h>
#include <util/base/prefix.h>
#include <util/lang/c_types.h>

namespace
{
expr2tc strip_casts(const expr2tc &e)
{
  expr2tc cur = e;
  while (is_typecast2t(cur) || is_bitcast2t(cur))
    cur = is_typecast2t(cur) ? to_typecast2t(cur).from : to_bitcast2t(cur).from;
  return cur;
}

/// Reduces an access to the object it reaches into.  The analysis is field-
/// and index-insensitive, so every member, element and byte-level selection
/// folds onto the base object's node.
expr2tc base_object(const expr2tc &e)
{
  expr2tc cur = e;
  while (true)
  {
    if (is_member2t(cur))
      cur = to_member2t(cur).source_value;
    else if (is_index2t(cur))
    {
      const expr2tc &source = to_index2t(cur).source_value;
      // `p[i]` selects from the object p points to, not from p.
      if (is_pointer_type(source->type))
        return dereference2tc(to_pointer_type(source->type).subtype, source);
      cur = source;
    }
    else if (is_byte_extract2t(cur))
      cur = to_byte_extract2t(cur).source_value;
    else if (is_typecast2t(cur))
      cur = to_typecast2t(cur).from;
    else if (is_bitcast2t(cur))
      cur = to_bitcast2t(cur).from;
    else
      return cur;
  }
}

/// Whether a value of this type can hold an address.  Field insensitivity
/// means a whole-struct copy still moves the pointers buried inside it.
bool may_carry_pointer(const type2tc &t)
{
  if (is_nil_type(t))
    return false;
  if (is_pointer_type(t))
    return true;
  // An unresolved symbolic type could be anything; skipping the assignment
  // would under-approximate, so assume the worst and let it widen to TOP.
  if (is_symbol_type(t))
    return true;
  if (is_array_type(t))
    return may_carry_pointer(to_array_type(t).subtype);

  if (is_struct_type(t) || is_union_type(t))
  {
    const std::vector<type2tc> &members =
      is_struct_type(t) ? to_struct_type(t).members : to_union_type(t).members;
    for (const type2tc &m : members)
      if (may_carry_pointer(m))
        return true;
  }
  return false;
}

/// Whether an object of this type can hold an address: anything that can hold
/// a pointer, and an integer, which CIL-style code uses for every field access
/// (`*(T *)((unsigned long)p + off)`), including inside an aggregate. A
/// floating-point value converts back to the address it was built from too.
bool may_hold_address(const type2tc &t)
{
  if (is_nil_type(t))
    return false;
  if (
    may_carry_pointer(t) || is_bv_type(t) || is_bool_type(t) ||
    is_fractional_type(t))
    return true;
  if (is_array_type(t))
    return may_hold_address(to_array_type(t).subtype);
  if (is_vector_type(t))
    return may_hold_address(to_vector_type(t).subtype);
  if (is_struct_type(t) || is_union_type(t))
  {
    const std::vector<type2tc> &members =
      is_struct_type(t) ? to_struct_type(t).members : to_union_type(t).members;
    for (const type2tc &m : members)
      if (may_hold_address(m))
        return true;
  }
  return false;
}

/// Whether \p e reads a variadic argument.
bool mentions_va_arg(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (
    is_sideeffect2t(e) &&
    to_sideeffect2t(e).kind == sideeffect2t::allockind::va_arg)
    return true;
  bool found = false;
  e->foreach_operand(
    [&found](const expr2tc &op) { found = found || mentions_va_arg(op); });
  return found;
}

/// Whether \p e or any operand of it is a pointer: a value this model cannot
/// track (a float, say) may still hide the address one of them holds.
bool mentions_pointer(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (may_carry_pointer(e->type))
    return true;
  bool found = false;
  e->foreach_operand(
    [&found](const expr2tc &op) { found = found || mentions_pointer(op); });
  return found;
}

expr2tc top_source_expr()
{
  return symbol2tc(pointer_type2(), "andersen::top_source");
}

expr2tc nondet_object_expr()
{
  return symbol2tc(pointer_type2(), andersent::nondet_object_name);
}

/// Whether \p function reads an argument passed beyond its signature.
bool mentions_va_arg(const goto_functiont &function)
{
  bool found = false;
  forall_goto_program_instructions (i, function.body)
    for (const expr2tc &e : {i->code, i->guard})
      found = found || mentions_va_arg(e);
  return found;
}

expr2tc return_symbol(const irep_idt &fn)
{
  return symbol2tc(pointer_type2(), "andersen::return::" + fn.as_string());
}

using namest = std::unordered_set<irep_idt, irep_id_hash>;

/// Whether \p e passes on the value of a symbol in \p names, rather than
/// only comparing it.
bool passes_on(const expr2tc &e, const namest &names)
{
  if (is_nil_expr(e) || is_bool_type(e->type))
    return false;
  if (is_symbol2t(e))
    return names.count(to_symbol2t(e).thename) != 0;
  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || passes_on(op, names); });
  return found;
}

namest locals_of(const goto_functiont &function)
{
  namest locals;
  if (is_code_type(function.type))
    for (const irep_idt &arg : to_code_type(function.type).argument_names)
      locals.insert(arg);
  forall_goto_program_instructions (it, function.body)
    if (it->is_decl())
      locals.insert(to_code_decl2t(it->code).value);
  return locals;
}

/// Whether \p function lets the values of \p tracked reach nothing but its
/// own locals, comparisons, the callees that do the same, and, if
/// \p returns, its result.
bool keeps(
  const goto_functionst &goto_functions,
  const irep_idt &function,
  namest tracked,
  bool returns,
  namest &visiting)
{
  const auto it = goto_functions.function_map.find(function);
  if (
    it == goto_functions.function_map.end() || !it->second.body_available ||
    !visiting.insert(function).second)
    return false;
  const goto_functiont &f = it->second;
  const namest locals = locals_of(f);

  bool kept = true;
  for (bool grew = true; grew && kept;)
  {
    grew = false;
    forall_goto_program_instructions (i, f.body)
    {
      if (i->is_assign())
      {
        const code_assign2t &assign = to_code_assign2t(i->code);
        // Overwriting a whole local passes nothing on.
        if (!is_symbol2t(assign.target) && passes_on(assign.target, tracked))
          kept = false;
        else if (passes_on(assign.source, tracked))
        {
          if (
            !is_symbol2t(assign.target) ||
            !locals.count(to_symbol2t(assign.target).thename))
            kept = false;
          else
            grew |= tracked.insert(to_symbol2t(assign.target).thename).second;
        }
      }
      else if (i->is_return())
        kept &=
          returns || !passes_on(to_code_return2t(i->code).operand, tracked);
      else if (i->is_function_call())
      {
        const code_function_call2t &call = to_code_function_call2t(i->code);
        if (
          (!is_nil_expr(call.ret) && !is_symbol2t(call.ret) &&
           passes_on(call.ret, tracked)) ||
          passes_on(call.function, tracked))
          kept = false;
        for (std::size_t n = 0; kept && n < call.operands.size(); ++n)
        {
          if (!passes_on(call.operands[n], tracked))
            continue;
          const auto callee = goto_functions.function_map.find(
            is_symbol2t(call.function) ? to_symbol2t(call.function).thename
                                       : irep_idt());
          const auto &names =
            callee == goto_functions.function_map.end() ||
                !is_code_type(callee->second.type)
              ? std::vector<irep_idt>()
              : to_code_type(callee->second.type).argument_names;
          kept =
            n < names.size() && !names[n].empty() &&
            keeps(goto_functions, callee->first, {names[n]}, false, visiting);
        }
      }
      else if (!i->is_decl() && i->type != DEAD)
        kept &= !passes_on(i->code, tracked);
      kept &= !passes_on(i->guard, tracked);
    }
  }
  visiting.erase(function);
  return kept;
}

/// Whether \p e, stripped of casts, is NULL, an unconstrained value or an
/// object it allocates afresh.
bool fresh_value(const expr2tc &e)
{
  const expr2tc v = strip_casts(e);
  if (
    is_null_object2t(v) ||
    (is_symbol2t(v) && to_symbol2t(v).thename == "NULL") ||
    (is_constant_int2t(v) && to_constant_int2t(v).value.is_zero()))
    return true;
  if (!is_sideeffect2t(v))
    return false;
  switch (to_sideeffect2t(v).kind)
  {
  case sideeffect2t::allockind::malloc:
  case sideeffect2t::allockind::alloca:
  case sideeffect2t::allockind::cpp_new:
  case sideeffect2t::allockind::cpp_new_arr:
  case sideeffect2t::allockind::nondet:
    return true;
  default:
    return false;
  }
}

/// The functions each call of which returns NULL or an object of its own:
/// they return only locals holding what they allocate, or what another such
/// function returns, and let it reach nothing else (see keeps). Nothing in the
/// call sets the object's contents, so each call can be its own allocation.
namest find_allocators(const goto_functionst &goto_functions)
{
  namest allocators;
  for (bool grew = true; grew;)
  {
    grew = false;
    forall_goto_functions (it, goto_functions)
    {
      const goto_functiont &f = it->second;
      if (
        allocators.count(it->first) || !f.body_available ||
        !is_code_type(f.type) ||
        !is_pointer_type(to_code_type(f.type).ret_type))
        continue;

      // The locals every whole assignment of which is fresh.
      namest fresh;
      forall_goto_program_instructions (i, f.body)
        if (i->is_decl())
          fresh.insert(to_code_decl2t(i->code).value);
      for (bool shrank = true; shrank;)
      {
        shrank = false;
        forall_goto_program_instructions (i, f.body)
        {
          expr2tc target;
          bool ok = false;
          if (i->is_assign())
          {
            target = to_code_assign2t(i->code).target;
            const expr2tc source =
              strip_casts(to_code_assign2t(i->code).source);
            ok =
              fresh_value(source) ||
              (is_symbol2t(source) && fresh.count(to_symbol2t(source).thename));
          }
          else if (i->is_function_call())
          {
            const code_function_call2t &call = to_code_function_call2t(i->code);
            target = call.ret;
            ok = is_symbol2t(call.function) &&
                 allocators.count(to_symbol2t(call.function).thename);
          }
          if (
            !ok && !is_nil_expr(target) && is_symbol2t(target) &&
            fresh.erase(to_symbol2t(target).thename))
            shrank = true;
        }
      }

      bool returns_fresh = true;
      bool allocates = false;
      forall_goto_program_instructions (i, f.body)
        if (i->is_return())
        {
          const expr2tc v = strip_casts(to_code_return2t(i->code).operand);
          const bool local =
            is_symbol2t(v) && fresh.count(to_symbol2t(v).thename);
          returns_fresh &= local || fresh_value(v);
          allocates |= local;
        }

      namest visiting;
      if (
        returns_fresh && allocates &&
        keeps(goto_functions, it->first, fresh, true, visiting))
      {
        allocators.insert(it->first);
        grew = true;
      }
    }
  }
  return allocators;
}
} // namespace

bool andersent::symex_input(const irep_idt &function)
{
  return function == "c:@F@scanf" || function == "c:@F@sscanf" ||
         function == "c:@F@fscanf";
}

bool andersent::symex_runs(const irep_idt &function)
{
  // Keep in step with goto_symext::symex_step's FUNCTION_CALL case.
  const std::string &name = function.as_string();
  return has_prefix(name, "c:@F@__ESBMC") ||
         has_prefix(name, "c:@F@__CPROVER") ||
         has_prefix(name, "c:@F@__builtin") || symex_input(function);
}

andersent::andersent()
{
  // Reserve node 0 as TOP ("may point anywhere").  It owns a slot in every
  // node-indexed vector but is never handed out by get_node, so real program
  // nodes are numbered from 1.  See the soundness contract in andersen.h.
  node_to_expr.push_back(unknown2tc(pointer_type2()));
  ensure_node(TOP);
}

void andersent::ensure_node(node_id n)
{
  if (n >= pts.size())
  {
    pts.resize(n + 1);
    copy_edges.resize(n + 1);
  }
}

andersent::node_id andersent::fresh_node()
{
  return get_node(
    symbol2tc(pointer_type2(), "andersen::tmp" + std::to_string(tmp_count++)));
}

bool andersent::join(node_id dst, node_id src)
{
  if (dst == src)
    return false;

  const std::size_t before = pts[dst].size();
  pts[dst].insert(pts[src].begin(), pts[src].end());
  return pts[dst].size() != before;
}

bool andersent::add_copy_edge(node_id from, node_id to)
{
  copy_edges[from].insert(to);
  return join(to, from);
}

void andersent::points_to_top(node_id n)
{
  ensure_node(n);
  pts[n].insert(TOP);
}

const andersent::node_id *andersent::find_node(const expr2tc &e) const
{
  if (is_symbol2t(e))
  {
    auto it = symbol_to_node.find(to_symbol2t(e).thename);
    return it == symbol_to_node.end() ? nullptr : &it->second;
  }

  auto it = expr_to_node.find(e);
  return it == expr_to_node.end() ? nullptr : &it->second;
}

andersent::node_id andersent::get_node(const expr2tc &e)
{
  if (const node_id *existing = find_node(e))
    return *existing;

  const node_id n = node_to_expr.size();
  // A formal parameter is interned from the callee's signature at the call
  // site and from the body's own symbol inside it; keying on the identifier
  // is what makes those the same node even when the two types differ.
  if (is_symbol2t(e))
    symbol_to_node.emplace(to_symbol2t(e).thename, n);
  else
    expr_to_node.emplace(e, n);
  node_to_expr.push_back(e);
  ensure_node(n);
  return n;
}

void andersent::add_constraint(constraint_kindt kind, node_id lhs, node_id rhs)
{
  ensure_node(lhs);
  ensure_node(rhs);
  constraints.push_back(constraintt{kind, lhs, rhs});
  solved = false;
}

void andersent::solve()
{
  // Dynamic (load/store) constraints are indexed by the node they dereference,
  // so a work-list pop costs O(uses of that pointer) rather than a scan of
  // every constraint.
  std::vector<std::vector<node_id>> loads(pts.size());  // loads[q]:  p = *q
  std::vector<std::vector<node_id>> stores(pts.size()); // stores[p]: *p = q

  // pts is deliberately not cleared: points_to_top() writes into it directly
  // and is not backed by a constraint.  Re-seeding on top of a previous
  // fixpoint is sound regardless, since sets only ever grow.
  for (auto &edges : copy_edges)
    edges.clear();

  for (const constraintt &c : constraints)
    switch (c.kind)
    {
    case constraint_kindt::ADDRESS_OF:
      pts[c.lhs].insert(c.rhs);
      break;
    case constraint_kindt::COPY:
      copy_edges[c.rhs].insert(c.lhs);
      break;
    case constraint_kindt::LOAD:
      loads[c.rhs].push_back(c.lhs);
      break;
    case constraint_kindt::STORE:
      stores[c.lhs].push_back(c.rhs);
      break;
    }

  std::vector<bool> queued(pts.size(), false);
  std::vector<node_id> worklist;
  const auto enqueue = [&queued, &worklist](node_id n) {
    if (!queued[n])
    {
      queued[n] = true;
      worklist.push_back(n);
    }
  };

  for (node_id n = 0; n < pts.size(); ++n)
    if (!pts[n].empty())
      enqueue(n);

  // The nondet sentinel is inert; see nondet_object_name.
  const node_id *found = find_node(nondet_object_expr());
  const node_id nondet = found ? *found : TOP;
  std::vector<bool> addressed(pts.size(), false);

  while (!worklist.empty())
  {
    const node_id n = worklist.back();
    worklist.pop_back();
    queued[n] = false;

    // Snapshot: resolving a dereference through n can grow pts[n] itself.
    const std::unordered_set<node_id> targets = pts[n];

    // A pointer that may point anywhere reaches every object whose address
    // the program forms, so each one holds what is stored through it.
    for (node_id o : targets)
      if (o != TOP && o != nondet && !addressed[o])
      {
        addressed[o] = true;
        if (add_copy_edge(TOP, o))
          enqueue(o);
      }

    for (node_id p : loads[n]) // p = *n
      propagate_load(p, targets, nondet, enqueue);

    for (node_id q : stores[n]) // *n = q
      propagate_store(q, targets, nondet, enqueue);

    for (node_id m : copy_edges[n])
      if (join(m, n))
        enqueue(m);
  }

  solved = true;
}

void andersent::propagate_load(
  node_id p,
  const std::unordered_set<node_id> &targets,
  node_id nondet,
  const std::function<void(node_id)> &enqueue)
{
  // There are no nameable objects "inside" TOP to draw an edge from, so a
  // load through a may-point-anywhere pointer yields an unknown value.
  if (targets.count(TOP) && pts[p].insert(TOP).second)
    enqueue(p);

  for (node_id o : targets)
    if (o == nondet)
    {
      if (pts[p].insert(o).second)
        enqueue(p);
    }
    else if (o != TOP && add_copy_edge(o, p))
      enqueue(p);
}

void andersent::propagate_store(
  node_id q,
  const std::unordered_set<node_id> &targets,
  node_id nondet,
  const std::function<void(node_id)> &enqueue)
{
  // A store through such a pointer writes to an unknown object: pts[TOP]
  // collects it for the objects that may be addressed through it.
  if (targets.count(TOP) && join(TOP, q))
    enqueue(TOP);

  for (node_id o : targets)
    if (o != TOP && o != nondet && add_copy_edge(q, o))
      enqueue(o);
}

const std::unordered_set<andersent::node_id> &
andersent::points_to(node_id n) const
{
  static const std::unordered_set<node_id> empty;
  if (n >= pts.size())
    return empty;
  return pts[n];
}

bool andersent::may_point_to(node_id a, node_id b) const
{
  const auto &s = points_to(a);
  return s.find(b) != s.end();
}

andersent::node_id andersent::top_source()
{
  node_id n = get_node(top_source_expr());
  points_to_top(n);
  return n;
}

andersent::node_id andersent::return_node(const irep_idt &fn)
{
  return get_node(return_symbol(fn));
}

andersent::node_id andersent::allocation(const type2tc &type, unsigned loc)
{
  const node_id t = fresh_node();
  add_constraint(
    constraint_kindt::ADDRESS_OF,
    t,
    get_node(dynamic_object2tc(type, gen_ulong(loc), false, false)));
  return t;
}

andersent::node_id
andersent::eval_address_of(const address_of2t &rhs, unsigned loc)
{
  const expr2tc obj = base_object(rhs.ptr_obj);
  // &*q and &q->f point into whatever q points to.
  if (is_dereference2t(obj))
    return eval_rhs(to_dereference2t(obj).value, loc);
  const node_id t = fresh_node();
  add_constraint(constraint_kindt::ADDRESS_OF, t, get_node(obj));
  return t;
}

std::optional<andersent::node_id>
andersent::eval_sideeffect(const sideeffect2t &side, unsigned loc)
{
  switch (side.kind)
  {
  case sideeffect2t::allockind::malloc:
  case sideeffect2t::allockind::realloc:
  case sideeffect2t::allockind::alloca:
  case sideeffect2t::allockind::cpp_new:
  case sideeffect2t::allockind::cpp_new_arr:
  {
    // One node per allocation site, so every object a loop allocates shares
    // a single abstraction.  Keyed like value_sett's dynamic objects.
    const node_id t = allocation(
      is_pointer_type(side.type) ? to_pointer_type(side.type).subtype
                                 : side.alloctype,
      loc);
    if (
      side.kind != sideeffect2t::allockind::realloc ||
      is_nil_expr(side.operand))
      return t;
    return eval_realloc(t, side.operand, loc);
  }

  case sideeffect2t::allockind::nondet:
    // Symbolic execution resolves a dereference of an unconstrained pointer
    // (an uninitialised local, a bodyless call's result) to an invalid
    // object, never a named one, even under an assumption equating it with
    // an address. It points at a sentinel rather than nothing, so a
    // consumer can tell it apart from a set no constraint ever reached.
    return unconstrained();

  default:
    return std::nullopt;
  }
}

andersent::node_id
andersent::eval_realloc(node_id fresh, const expr2tc &old_ptr, unsigned loc)
{
  // realloc copies the old object into the new one, and on failure
  // returns the old pointer (goto_symext::symex_realloc).
  const node_id old = eval_rhs(old_ptr, loc);
  const node_id contents = fresh_node();
  add_constraint(constraint_kindt::LOAD, contents, old);
  add_constraint(constraint_kindt::STORE, fresh, contents);
  const node_id result = fresh_node();
  add_constraint(constraint_kindt::COPY, result, fresh);
  add_constraint(constraint_kindt::COPY, result, old);
  return result;
}

std::optional<andersent::node_id>
andersent::eval_pointer_arithmetic(const expr2tc &r, unsigned loc)
{
  // Pointer arithmetic keeps pointing into the same object: this analysis is
  // offset-insensitive, so it is a plain copy of the pointer operand.
  if (!is_add2t(r) && !is_sub2t(r))
    return std::nullopt;
  const expr2tc &lhs = *r->get_sub_expr(0);
  const expr2tc &rhs_op = *r->get_sub_expr(1);
  if (is_pointer_type(lhs->type))
    return eval_rhs(lhs, loc);
  if (is_pointer_type(rhs_op->type))
    return eval_rhs(rhs_op, loc);
  return std::nullopt;
}

andersent::node_id andersent::eval_integer(const expr2tc &r, unsigned loc)
{
  // An integer carries the addresses it is computed from: `(long)p + 44`
  // still points into p's object. A constant operand is an offset and carries
  // none.
  std::vector<node_id> carried;
  r->foreach_operand([this, &carried, loc](const expr2tc &op) {
    if (!is_nil_expr(op) && !is_constant_int2t(strip_casts(op)))
      carried.push_back(eval_rhs(op, loc));
  });
  // `(long)p + 44` reaches what p does: share its node rather than build a
  // chain of copies, which CIL emits for every field access.
  if (carried.size() == 1)
    return carried.front();
  const node_id t = fresh_node();
  for (node_id c : carried)
    add_constraint(constraint_kindt::COPY, t, c);
  return t;
}

andersent::node_id
andersent::eval_constant_aggregate(const expr2tc &r, unsigned loc)
{
  const node_id t = fresh_node();
  r->foreach_operand([this, &t, loc](const expr2tc &op) {
    if (!is_nil_expr(op) && may_hold_address(op->type))
      add_constraint(constraint_kindt::COPY, t, eval_rhs(op, loc));
  });
  return t;
}

andersent::node_id andersent::eval_branch(const if2t &branch, unsigned loc)
{
  const node_id t = fresh_node();
  add_constraint(constraint_kindt::COPY, t, eval_rhs(branch.true_value, loc));
  add_constraint(constraint_kindt::COPY, t, eval_rhs(branch.false_value, loc));
  return t;
}

andersent::node_id andersent::eval_value(const expr2tc &r, unsigned loc)
{
  // NULL names no object, so an empty set is exact. Symex resolves any other
  // integer constant used as a pointer to an invalid object
  // (value_sett::get_value_set_rec), just as it does an unconstrained one.
  if (
    is_null_object2t(r) ||
    (is_constant_int2t(r) && to_constant_int2t(r).value.is_zero()))
    return fresh_node();
  if (is_constant_int2t(r))
    return unconstrained();

  // A nameable l-value read as a value: its own node already holds its targets.
  if (const expr2tc base = base_object(r);
      is_symbol2t(base) || is_dynamic_object2t(base))
    return get_node(base);

  if (
    is_bv_type(r->type) || is_bool_type(r->type) || is_fractional_type(r->type))
    return eval_integer(r, loc);

  if (
    is_constant_struct2t(r) || is_constant_union2t(r) ||
    is_constant_array2t(r) || is_constant_array_of2t(r))
    return eval_constant_aggregate(r, loc);

  return opaque(r, loc);
}

andersent::node_id andersent::opaque(const expr2tc &r, unsigned loc)
{
  // A value this frontend does not model.  Leaving the set empty would be an
  // unsound under-approximation; TOP is the safe answer.  The addresses its
  // operands hold still enter the set, so a store through TOP reaches them.
  const node_id t = fresh_node();
  points_to_top(t);
  r->foreach_operand([this, t, loc](const expr2tc &op) {
    if (!is_nil_expr(op))
      add_constraint(constraint_kindt::COPY, t, eval_rhs(op, loc));
  });
  return t;
}

andersent::node_id andersent::eval_rhs(const expr2tc &rhs, unsigned loc)
{
  const expr2tc r = strip_casts(rhs);

  if (is_address_of2t(r))
    return eval_address_of(to_address_of2t(r), loc);

  if (const expr2tc base = base_object(r); is_dereference2t(base))
  {
    const node_id t = fresh_node();
    add_constraint(
      constraint_kindt::LOAD, t, eval_rhs(to_dereference2t(base).value, loc));
    return t;
  }

  if (is_sideeffect2t(r))
    if (const auto t = eval_sideeffect(to_sideeffect2t(r), loc))
      return *t;

  if (is_if2t(r))
    return eval_branch(to_if2t(r), loc);

  if (const auto t = eval_pointer_arithmetic(r, loc))
    return *t;

  return eval_value(r, loc);
}

andersent::node_id andersent::unconstrained()
{
  const node_id t = fresh_node();
  add_constraint(
    constraint_kindt::ADDRESS_OF, t, get_node(nondet_object_expr()));
  return t;
}

void andersent::assign_node(const expr2tc &lhs, node_id src, unsigned loc)
{
  // Field- and index-insensitivity means the destination of `s.f = q` and
  // `p->f = q` is decided entirely by the base object.
  const expr2tc target = base_object(lhs);

  if (is_if2t(target))
  {
    assign_node(to_if2t(target).true_value, src, loc);
    assign_node(to_if2t(target).false_value, src, loc);
  }
  else if (is_dereference2t(target))
    add_constraint(
      constraint_kindt::STORE,
      eval_rhs(to_dereference2t(target).value, loc),
      src);
  else
    add_constraint(constraint_kindt::COPY, get_node(target), src);
}

void andersent::assign_top(const expr2tc &lhs, unsigned loc)
{
  assign_node(lhs, top_source(), loc);
}

void andersent::handle_assign(
  const expr2tc &lhs,
  const expr2tc &rhs,
  unsigned loc)
{
  if (is_nil_expr(lhs))
    return;

  // A nil source is an unconstrained value, so route the target to TOP rather
  // than dropping the assignment.
  if (is_nil_expr(rhs))
  {
    assign_top(lhs, loc);
    return;
  }

  const expr2tc r = strip_casts(rhs);

  // An integer holds no address unless it is computed from one; a value this
  // model does not track at all may still hide the one it was built from.
  if (!may_hold_address(lhs->type))
  {
    if (mentions_pointer(r))
      assign_node(lhs, opaque(r, loc), loc);
    return;
  }
  if (!may_carry_pointer(lhs->type) && is_constant_int2t(r))
    return;

  assign_node(lhs, eval_rhs(rhs, loc), loc);
}

void andersent::widen_call(
  const expr2tc &ret,
  const std::vector<expr2tc> &arguments,
  unsigned loc)
{
  if (!is_nil_expr(ret) && may_hold_address(ret->type))
    assign_top(ret, loc);

  for (const expr2tc &arg : arguments)
    if (!is_nil_expr(arg) && may_hold_address(arg->type))
      add_constraint(constraint_kindt::STORE, eval_rhs(arg, loc), top_source());
}

void andersent::bind_call(
  const irep_idt &callee_name,
  const goto_functiont &callee,
  const expr2tc &ret,
  const std::vector<expr2tc> &arguments,
  unsigned loc)
{
  // One node per formal, shared by every call site (context insensitivity).
  // get_node keys symbols by identifier, so the node built here from the
  // signature is the very one the callee's body uses even when the two carry
  // different spellings of the parameter's type.
  const code_type2t &ftype = to_code_type(callee.type);
  const std::size_t argc = std::min(
    {ftype.arguments.size(), ftype.argument_names.size(), arguments.size()});

  // Arguments no formal can be bound to: a nameless parameter, or one passed
  // beyond the signature (varargs, mismatched prototype) and read back out
  // with va_arg.  They reach the callee by a route this frontend cannot see.
  // Symex reads the latter only through a va_arg in the callee's own frame
  // (goto_symext::symex_va_arg).
  std::vector<expr2tc> unbound;
  const auto reads = reads_varargs.try_emplace(callee_name, false);
  if (reads.second)
    reads.first->second = mentions_va_arg(callee);
  if (reads.first->second)
    unbound.assign(arguments.begin() + argc, arguments.end());

  for (std::size_t i = 0; i < argc; ++i)
  {
    if (!may_hold_address(ftype.arguments[i]))
      continue;

    if (ftype.argument_names[i].empty())
    {
      unbound.push_back(arguments[i]);
      continue;
    }

    const node_id formal =
      get_node(symbol2tc(ftype.arguments[i], ftype.argument_names[i]));

    // An entry-point call synthesised by --func passes nil for every argument,
    // leaving the formal unconstrained: it may hold any address.
    if (is_nil_expr(arguments[i]))
      points_to_top(formal);
    else
      add_constraint(
        constraint_kindt::COPY, formal, eval_rhs(arguments[i], loc));
  }

  if (!unbound.empty())
    widen_call(expr2tc(), unbound, loc);

  if (is_nil_expr(ret) || !may_hold_address(ret->type))
    return;
  if (allocators.count(callee_name))
    assign_node(
      ret, allocation(to_pointer_type(ftype.ret_type).subtype, loc), loc);
  else
    handle_assign(ret, return_symbol(callee_name), loc);
}

void andersent::handle_function_call(
  const code_function_call2t &call,
  const goto_functionst &goto_functions,
  unsigned loc)
{
  if (is_symbol2t(call.function))
  {
    const irep_idt callee_name = to_symbol2t(call.function).thename;
    auto it = goto_functions.function_map.find(callee_name);
    if (symex_input(callee_name))
      widen_call(call.ret, call.operands, loc);
    else if (
      it != goto_functions.function_map.end() && it->second.body_available)
      bind_call(callee_name, it->second, call.ret, call.operands, loc);
    else if (symex_runs(callee_name))
      widen_call(call.ret, call.operands, loc);
    // Symex gives a call to any other function without a body a fresh
    // result and writes through none of its arguments
    // (goto_symext::symex_function_call_code).
    else if (!is_nil_expr(call.ret) && may_hold_address(call.ret->type))
      assign_node(call.ret, unconstrained(), loc);
    return;
  }

  // A call through a function pointer.  Which functions it reaches depends on
  // the very sets being computed, so defer it to resolve_indirect_calls rather
  // than widening to TOP here and throwing that precision away.
  if (is_dereference2t(call.function))
  {
    indirect_callt deferred;
    deferred.function = eval_rhs(to_dereference2t(call.function).value, loc);
    deferred.ret = call.ret;
    deferred.arguments = call.operands;
    deferred.location_number = loc;
    indirect_calls.push_back(std::move(deferred));
    return;
  }

  widen_call(call.ret, call.operands, loc);
}

bool andersent::resolve_indirect_calls(const goto_functionst &goto_functions)
{
  bool changed = false;

  for (indirect_callt &call : indirect_calls)
  {
    // By value: binding a call interns nodes, which can reallocate pts.
    const std::unordered_set<node_id> targets = points_to(call.function);

    const auto widen_once = [&]() {
      if (call.widened)
        return;
      widen_call(call.ret, call.arguments, call.location_number);
      call.widened = true;
      changed = true;
    };

    // No target known, or the pointer may point anywhere: there is no set of
    // callees to bind, so fall back to the conservative treatment.
    if (targets.empty() || targets.count(TOP))
    {
      widen_once();
      continue;
    }

    for (node_id t : targets)
    {
      const expr2tc &target = node_to_expr[t];
      auto it = goto_functions.function_map.end();
      if (is_symbol2t(target))
        it = goto_functions.function_map.find(to_symbol2t(target).thename);

      // A target that is not a function we can see through is unmodelled.
      if (it == goto_functions.function_map.end() || !it->second.body_available)
      {
        widen_once();
        continue;
      }

      if (!call.bound.insert(it->first).second)
        continue;

      bind_call(
        it->first, it->second, call.ret, call.arguments, call.location_number);
      changed = true;
    }
  }

  return changed;
}

void andersent::handle_other(const expr2tc &code, unsigned loc)
{
  // These only read through their operands (compare goto_symext::symex_other),
  // so they create no points-to facts.
  if (is_code_expression2t(code) || is_code_free2t(code))
    return;

  // Inline asm keeps only its source string in IREP2 -- the operands it may
  // write through are not in the IR at all, so there is nothing to widen per
  // object and the whole result has to degrade to TOP.  ESBMC's C frontend
  // lowers asm to a SKIP, so this is reachable only from a goto binary.
  if (is_code_asm2t(code))
  {
    everything_escapes = true;
    return;
  }

  // Anything else may write through the pointers it is handed: a delete
  // running a destructor this walk never sees, or an asprintf() storing a
  // freshly allocated buffer into its argument.  Same treatment as a call to
  // a function without a body.
  std::vector<expr2tc> args;
  code->foreach_operand([&args](const expr2tc &op) { args.push_back(op); });
  widen_call(expr2tc(), args, loc);
}

/// Symex assigns `p = &obj` from an assumed `p == &obj`
/// (goto_symext::propagate_assume_equality), so read the equality as a store.
/// Keep in step with which equalities that pins.
void andersent::handle_assume(const expr2tc &guard, unsigned loc)
{
  expr2tc c = guard;
  while (is_typecast2t(c))
    c = to_typecast2t(c).from;
  if (!is_equality2t(c))
    return;
  const auto strip = [](expr2tc e) {
    while (is_typecast2t(e) && to_typecast2t(e).from->type == e->type)
      e = to_typecast2t(e).from;
    return e;
  };
  const expr2tc lhs = strip(to_equality2t(c).side_1);
  const expr2tc rhs = strip(to_equality2t(c).side_2);
  // Symex dereferences and splits the pointer side first, so `*pp` and `s.p`
  // are pinned too.
  if (is_address_of2t(rhs) && is_pointer_type(lhs->type))
    handle_assign(lhs, rhs, loc);
  else if (is_address_of2t(lhs) && is_pointer_type(rhs->type))
    handle_assign(rhs, lhs, loc);
}

void andersent::collect_constraints(const goto_functionst &goto_functions)
{
  // Code the entry point never reaches cannot write anything; a linked model
  // such as pthread_lib.c would otherwise store through TOP in every program.
  // Without an entry point every body counts.
  const bool has_entry =
    goto_functions.function_map.count(goto_functions.main_id()) != 0;
  const auto reachable = has_entry
                           ? reachable_functions(goto_functions)
                           : std::unordered_set<irep_idt, irep_id_hash>();

  forall_goto_functions (f_it, goto_functions)
  {
    if (
      !f_it->second.body_available ||
      (has_entry && !reachable.count(f_it->first)))
      continue;

    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      const unsigned loc = i_it->location_number;
      if (i_it->is_assume())
        handle_assume(i_it->guard, loc);
      if (is_nil_expr(i_it->code))
        continue;

      if (i_it->is_assign())
      {
        const code_assign2t &assign = to_code_assign2t(i_it->code);
        handle_assign(assign.target, assign.source, loc);
      }
      else if (i_it->is_return())
      {
        const expr2tc &value = to_code_return2t(i_it->code).operand;
        if (!is_nil_expr(value) && may_hold_address(value->type))
          add_constraint(
            constraint_kindt::COPY,
            return_node(f_it->first),
            eval_rhs(value, loc));
      }
      else if (i_it->is_function_call())
      {
        handle_function_call(
          to_code_function_call2t(i_it->code), goto_functions, loc);
      }
      else if (i_it->is_other())
      {
        handle_other(i_it->code, loc);
      }
    }
  }
}

void andersent::operator()(const goto_functionst &goto_functions)
{
  allocators = find_allocators(goto_functions);
  collect_constraints(goto_functions);
  solve();

  // A call through a function pointer can only be lowered once that pointer's
  // set is known, and binding its arguments can in turn grow other sets (and
  // so reach further call targets).  Alternate until a round adds nothing;
  // this terminates because each site binds a given callee at most once.
  while (resolve_indirect_calls(goto_functions))
    solve();
}

void andersent::to_object_descriptors(node_id n, valuest &dest) const
{
  const auto &set = points_to(n);

  // TOP subsumes everything: report a single unnameable target so consumers
  // (is_object_descriptor2t checks) abstain / havoc conservatively.
  if (everything_escapes || set.count(TOP))
  {
    dest.push_back(unknown2tc(pointer_type2()));
    return;
  }

  for (node_id pointee : set)
  {
    const expr2tc &obj = node_to_expr[pointee];
    dest.push_back(
      object_descriptor2tc(obj->type, obj, gen_zero(index_type2()), 0));
  }
}

void andersent::get_values(locationt l, const expr2tc &expr, valuest &dest)
{
  // Offset-insensitive: `p + i` holds whatever `p` does.
  expr2tc e = strip_casts(expr);
  while (is_add2t(e) || is_sub2t(e))
  {
    const expr2tc &lhs = *e->get_sub_expr(0);
    const expr2tc &rhs = *e->get_sub_expr(1);
    if (is_pointer_type(lhs->type))
      e = strip_casts(lhs);
    else if (is_add2t(e) && is_pointer_type(rhs->type))
      e = strip_casts(rhs);
    else
      break;
  }

  if (is_address_of2t(e))
  {
    const expr2tc obj = base_object(to_address_of2t(e).ptr_obj);
    if (is_dereference2t(obj))
      get_values(l, to_dereference2t(obj).value, dest);
    else
      dest.push_back(
        object_descriptor2tc(obj->type, obj, gen_zero(index_type2()), 0));
    return;
  }

  // A load `*q` has no node of its own: it holds what the objects q points to
  // hold, as the LOAD rule in solve() gives it.
  if (const expr2tc base = base_object(e); is_dereference2t(base))
  {
    valuest objects;
    get_values(l, to_dereference2t(base).value, objects);
    for (const expr2tc &v : objects)
    {
      const expr2tc object = is_object_descriptor2t(v)
                               ? to_object_descriptor2t(v).object
                               : expr2tc();
      if (is_nil_expr(object))
        dest.push_back(unknown2tc(pointer_type2()));
      else if (is_nondet_object(object))
        dest.push_back(v);
      else
        get_values(l, object, dest);
    }
    return;
  }

  const node_id *n = find_node(base_object(e));
  if (n == nullptr)
  {
    dest.push_back(unknown2tc(pointer_type2()));
    return;
  }

  to_object_descriptors(*n, dest);
}

void andersent::get_reference_set(locationt, const expr2tc &expr, valuest &dest)
{
  // The objects `*p`, `p->f` and `p[i]` refer to are exactly pts[p], so reduce
  // to the base access first and then step through the dereference.
  expr2tc pointer = base_object(expr);
  if (is_dereference2t(pointer))
    pointer = base_object(to_dereference2t(pointer).value);

  const node_id *n = find_node(pointer);
  if (n == nullptr)
  {
    // An expression with no node -- a nested dereference such as `(*q)->f`,
    // say -- was never constrained, so nothing is known about it. Returning
    // an empty set here would read as "refers to no object at all" and let
    // consumers keep facts this access invalidates.
    dest.push_back(unknown2tc(pointer_type2()));
    return;
  }

  to_object_descriptors(*n, dest);
}

std::vector<expr2tc> andersent::addressed_objects() const
{
  std::unordered_set<node_id> seen;
  std::vector<expr2tc> objects;
  for (const constraintt &c : constraints)
    if (
      c.kind == constraint_kindt::ADDRESS_OF && seen.insert(c.rhs).second &&
      !is_nondet_object(node_to_expr[c.rhs]))
      objects.push_back(node_to_expr[c.rhs]);
  return objects;
}

bool andersent::carries_address(const expr2tc &e) const
{
  if (is_nil_expr(e) || is_constant_number(e))
    return false;
  if (everything_escapes || is_address_of2t(e))
    return true;
  // An unconstrained value names no object; any other side effect allocates.
  if (is_sideeffect2t(e))
    return to_sideeffect2t(e).kind != sideeffect2t::allockind::nondet;

  const expr2tc base = base_object(e);
  if (is_dereference2t(base))
    return true;
  if (is_symbol2t(base) || is_dynamic_object2t(base))
  {
    const node_id *n = find_node(base);
    if (n == nullptr)
      return false;
    for (node_id pointee : points_to(*n))
      if (pointee == TOP || !is_nondet_object(node_to_expr[pointee]))
        return true;
    return false;
  }

  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || carries_address(op); });
  return found;
}
