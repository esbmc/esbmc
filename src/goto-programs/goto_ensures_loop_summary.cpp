#include <goto-programs/contracts/contracts.h>
#include <goto-programs/goto_array_loop_summary.h>
#include <goto-programs/goto_ensures_loop_summary.h>
#include <irep2/irep2_utils.h>
#include <util/symtab/symbol_generator.h>
#include <functional>
#include <map>
#include <set>

namespace
{
using targett = goto_programt::targett;

expr2tc strip_casts(expr2tc e)
{
  while (is_typecast2t(e))
    e = to_typecast2t(e).from;
  return e;
}

bool mentions(const expr2tc &e, const expr2tc &sym)
{
  if (is_nil_expr(e))
    return false;
  if (e == sym)
    return true;
  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || mentions(op, sym); });
  return found;
}

/// Whether e reads `array` only as array[x] with x the variable `at`, up to
/// casts, and never takes its address.
bool reads_only_at(const expr2tc &e, const expr2tc &array, const expr2tc &at)
{
  if (is_nil_expr(e))
    return true;
  if (is_index2t(e) && to_index2t(e).source_value == array)
    return strip_casts(to_index2t(e).index) == at;
  if (e == array)
    return false;
  bool ok = true;
  e->foreach_operand(
    [&](const expr2tc &op) { ok = ok && reads_only_at(op, array, at); });
  return ok;
}

bool has_sideeffect(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (is_sideeffect2t(e))
    return true;
  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || has_sideeffect(op); });
  return found;
}

void replace(expr2tc &e, const expr2tc &from, const expr2tc &to)
{
  if (is_nil_expr(e))
    return;
  if (e == from)
  {
    e = to;
    return;
  }
  e->Foreach_operand([&](expr2tc &op) { replace(op, from, to); });
}

/// `forall q. R(q)` conjuncts of the ensures that speak about `array`, read
/// it only at q, and depend on nothing but the state at the end.
std::vector<expr2tc>
element_clauses(const expr2tc &ensures, const expr2tc &array)
{
  std::vector<expr2tc> todo{ensures}, found;
  while (!todo.empty())
  {
    expr2tc e = todo.back();
    todo.pop_back();
    if (is_and2t(e))
    {
      todo.push_back(to_and2t(e).side_1);
      todo.push_back(to_and2t(e).side_2);
      continue;
    }
    if (!is_forall2t(e) || has_sideeffect(e))
      continue;
    const expr2tc &binder = to_forall2t(e).side_1;
    const expr2tc q = is_address_of2t(strip_casts(binder))
                        ? to_address_of2t(strip_casts(binder)).ptr_obj
                        : expr2tc();
    const expr2tc &pred = to_forall2t(e).side_2;
    if (
      is_symbol2t(q) && is_bv_type(q) && mentions(pred, array) &&
      reads_only_at(pred, array, q))
      found.push_back(e);
  }
  return found;
}

/// A loop `head: IF !(i < hi) GOTO exit; body; i = i + 1; GOTO head` that
/// writes only array[i] and locals, as the last thing its function does.
struct loopt
{
  targett head, incr, back;
  expr2tc i, hi, array, index;
};

/// `head: IF !(i < hi) GOTO exit` right after `back: GOTO head`.
bool match_head(targett back, loopt &loop)
{
  if (!is_true(back->guard) || back->targets.size() != 1)
    return false;
  loop.back = back;
  loop.head = back->targets.front();
  if (
    loop.head == back || !loop.head->is_goto() ||
    loop.head->targets.size() != 1 ||
    loop.head->targets.front() != std::next(back) ||
    !is_not2t(loop.head->guard) ||
    !is_lessthan2t(to_not2t(loop.head->guard).value))
    return false;
  const lessthan2t &test = to_lessthan2t(to_not2t(loop.head->guard).value);
  loop.i = test.side_1;
  loop.hi = test.side_2;
  return is_symbol2t(loop.i) && is_bv_type(loop.i);
}

/// `incr: i = i + 1` right before the back edge.
bool match_step(loopt &loop)
{
  loop.incr = std::prev(loop.back);
  if (loop.incr == loop.head || !loop.incr->is_assign())
    return false;
  const code_assign2t &step = to_code_assign2t(loop.incr->code);
  return step.target == loop.i && is_add2t(step.source) &&
         to_add2t(step.source).side_1 == loop.i &&
         is_constant_int2t(to_add2t(step.source).side_2) &&
         to_constant_int2t(to_add2t(step.source).side_2).value == 1;
}

/// Nothing but scope ends follows: the ensures speaks about the state the
/// loop leaves.
bool only_scope_ends_from(targett it)
{
  for (; !it->is_end_function(); ++it)
    if (!(it->type == DEAD || it->is_skip() || it->is_location()))
      return false;
  return true;
}

/// What one iteration writes and reads.
struct iterationt
{
  loopt &loop;
  const goto_functionst &goto_functions;
  const contextt &context;
  std::set<irep_idt> locals;
  std::vector<expr2tc> reads;

  bool write(const expr2tc &target)
  {
    if (is_symbol2t(target))
      return locals.count(to_symbol2t(target).thename) != 0;
    if (!is_index2t(target) || strip_casts(to_index2t(target).index) != loop.i)
      return false;
    const expr2tc &array = to_index2t(target).source_value;
    if (is_nil_expr(loop.array))
    {
      loop.array = array;
      loop.index = to_index2t(target).index;
    }
    return array == loop.array && to_index2t(target).index == loop.index;
  }

  /// Forward, and not out of the iteration.
  bool jump(targett it)
  {
    bool inside = false;
    for (targett t = std::next(it); t != std::next(loop.incr) && !inside; ++t)
      inside = t == it->targets.front();
    reads.push_back(it->guard);
    return it->targets.size() == 1 && inside;
  }

  bool assign(const code_assign2t &assign)
  {
    if (!write(assign.target))
      return false;
    reads.push_back(assign.source);
    if (is_index2t(assign.target))
      reads.push_back(to_index2t(assign.target).index);
    return true;
  }

  bool call(const code_function_call2t &call)
  {
    if (
      !is_symbol2t(call.function) ||
      !keeps_state(to_symbol2t(call.function).thename, goto_functions, context))
      return false;
    if (!is_nil_expr(call.ret) && !write(call.ret))
      return false;
    for (const expr2tc &arg : call.operands)
      reads.push_back(arg);
    return true;
  }

  bool step(targett it)
  {
    if (it->is_location() || it->is_skip() || it->type == DEAD)
      return true;
    if (it->is_decl())
    {
      locals.insert(to_code_decl2t(it->code).value);
      return true;
    }
    if (it->is_assert() || it->is_assume())
    {
      reads.push_back(it->guard);
      return true;
    }
    if (it->is_goto())
      return jump(it);
    if (it->is_assign())
      return assign(to_code_assign2t(it->code));
    if (it->is_function_call())
      return call(to_code_function_call2t(it->code));
    return false;
  }
};

bool mentions_name(const expr2tc &e, const irep_idt &name)
{
  if (is_nil_expr(e))
    return false;
  if (is_symbol2t(e) && to_symbol2t(e).thename == name)
    return true;
  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || mentions_name(op, name); });
  return found;
}

/// The array, its bound and the loop bound name nothing the loop changes.
bool fixed_by_the_loop(const iterationt &iteration)
{
  const loopt &loop = iteration.loop;
  for (const expr2tc &e : {loop.array, loop.hi})
  {
    if (mentions(e, loop.i))
      return false;
    for (const irep_idt &l : iteration.locals)
      if (mentions_name(e, l))
        return false;
  }
  if (mentions(loop.hi, loop.array))
    return false;
  for (const expr2tc &e : iteration.reads)
    if (!reads_only_at(e, loop.array, loop.i))
      return false;
  return true;
}

/// Nothing outside the loop jumps into it past the head.
bool entered_only_at_head(const goto_programt &body, const loopt &loop)
{
  const targett exit = std::next(loop.back);
  for (const auto &ins : body.instructions)
    for (const auto &t : ins.targets)
    {
      bool target_inside = false, from_inside = false;
      for (targett it = std::next(loop.head); it != exit; ++it)
      {
        target_inside = target_inside || it == t;
        from_inside = from_inside || &*it == &ins;
      }
      if (target_inside && !from_inside)
        return false;
    }
  return true;
}

bool match(
  const goto_programt &body,
  targett back,
  const goto_functionst &goto_functions,
  const contextt &context,
  loopt &loop)
{
  if (
    !match_head(back, loop) || !match_step(loop) ||
    !only_scope_ends_from(std::next(back)))
    return false;
  iterationt iteration{loop, goto_functions, context, {}, {}};
  for (targett it = std::next(loop.head); it != loop.incr; ++it)
    if (!iteration.step(it))
      return false;
  return !is_nil_expr(loop.array) && is_array_type(loop.array) &&
         fixed_by_the_loop(iteration) && entered_only_at_head(body, loop);
}

unsigned lambdas = 0;

void summarise(
  goto_programt &body,
  const loopt &loop,
  const std::vector<expr2tc> &clauses,
  contextt &context,
  symbol_generator &names)
{
  auto fresh = [&](const type2tc &type, const char *name) {
    // Named __ESBMC_*, so the frame check of an enforced contract does not
    // take them for globals the function writes.
    symbolt &s =
      names.new_symbol(context, type, std::string("__ESBMC_ensures_") + name);
    s.static_lifetime = true;
    return symbol2tc(type, s.id);
  };
  auto nondet = [](const type2tc &type) {
    return sideeffect2tc(
      type,
      expr2tc(),
      expr2tc(),
      std::vector<expr2tc>(),
      type2tc(),
      sideeffect2t::allockind::nondet);
  };
  const goto_programt::instructiont proto = *loop.head;
  goto_programt code;
  auto add = [&](goto_program_instruction_typet type) {
    targett t = code.add_instruction(type);
    t->location = proto.location;
    t->function = proto.function;
    return t;
  };
  auto assign = [&](const expr2tc &to, const expr2tc &from) {
    add(ASSIGN)->code = code_assign2tc(to, from);
  };
  const array_type2t &array_type = to_array_type(loop.array->type);
  const type2tc &index_type = loop.index->type;
  auto as_index = [&](const expr2tc &x) {
    return x->type == index_type ? x : typecast2tc(index_type, x);
  };
  // lo <= x < hi, compared in the type of the index the body writes at.
  const expr2tc lo = fresh(loop.i->type, "loop_entry$");
  auto in_range = [&](const expr2tc &x) {
    return and2tc(
      lessthanequal2tc(as_index(lo), as_index(x)),
      lessthan2tc(as_index(x), as_index(loop.hi)));
  };
  assign(lo, loop.i);

  // One iteration at k from the state on entry, then the two claims.
  const expr2tc k = fresh(loop.i->type, "loop_index$");
  const expr2tc j = fresh(index_type, "loop_other$");
  const expr2tc kept = fresh(array_type.subtype, "loop_kept$");
  const expr2tc check = fresh(get_bool_type(), "loop_check$");
  assign(k, nondet(k->type));
  assign(j, nondet(j->type));
  assign(check, nondet(check->type));
  const targett skip_check = add(GOTO);
  skip_check->guard = not2tc(check);
  add(ASSUME)->guard = in_range(k);
  expr2tc other = and2tc(
    notequal2tc(j, as_index(k)), lessthanequal2tc(gen_zero(index_type), j));
  if (!array_type.size_is_infinite)
    other = and2tc(other, lessthan2tc(j, as_index(array_type.array_size)));
  add(ASSUME)->guard = other;
  assign(kept, index2tc(array_type.subtype, loop.array, j));
  assign(loop.i, k);
  std::map<const goto_programt::instructiont *, targett> copies;
  std::vector<std::pair<targett, targett>> jumps;
  for (targett it = std::next(loop.head); it != loop.incr; ++it)
  {
    targett c = code.add_instruction(*it);
    copies[&*it] = c;
    if (it->is_goto())
      jumps.emplace_back(c, it->targets.front());
  }
  const targett frame = add(ASSERT);
  frame->guard = equality2tc(index2tc(array_type.subtype, loop.array, j), kept);
  frame->location.property("assertion");
  frame->location.comment(
    "loop summary: an iteration writes no element but its own");
  copies[&*loop.incr] = frame;
  for (auto &[c, original] : jumps)
  {
    c->targets.clear();
    c->targets.push_back(copies.at(&*original));
  }
  for (const expr2tc &clause : clauses)
  {
    const expr2tc q =
      to_address_of2t(strip_casts(to_forall2t(clause).side_1)).ptr_obj;
    expr2tc at_k = to_forall2t(clause).side_2;
    replace(at_k, q, typecast2tc(q->type, k));
    const targett claim = add(ASSERT);
    claim->guard = at_k;
    claim->location.property("assertion");
    claim->location.comment(
      "loop summary: the ensures holds for the element an iteration writes");
  }
  add(ASSUME)->guard = gen_false_expr();

  // Every element in [lo, hi) is something R allows, the rest is unchanged.
  const targett summary = add(ASSIGN);
  skip_check->targets.push_back(summary);
  const expr2tc values = fresh(loop.array->type, "loop_values$");
  summary->code = code_assign2tc(values, nondet(values->type));
  // The lambda reads a copy: a read of loop.array itself at an unconstrained
  // index would draw a bounds check when the array sits behind a pointer.
  const expr2tc before = fresh(loop.array->type, "loop_before$");
  assign(before, loop.array);
  const expr2tc x = symbol2tc(
    index_type, fmt::format("__ESBMC_ensures_loop_index${}", lambdas++));
  assign(
    loop.array,
    array_lambda2tc(
      loop.array->type,
      x,
      if2tc(
        array_type.subtype,
        in_range(x),
        index2tc(array_type.subtype, values, x),
        index2tc(array_type.subtype, before, x))));
  for (const expr2tc &clause : clauses)
  {
    const expr2tc q =
      to_address_of2t(strip_casts(to_forall2t(clause).side_1)).ptr_obj;
    add(ASSUME)->guard = forall2tc(
      get_bool_type(),
      to_forall2t(clause).side_1,
      implies2tc(in_range(q), to_forall2t(clause).side_2));
  }
  assign(loop.i, if2tc(loop.i->type, lessthan2tc(lo, loop.hi), loop.hi, lo));

  const targett exit = std::next(loop.back);
  loop.head->make_skip();
  body.instructions.erase(std::next(loop.head), exit);
  body.destructive_insert(exit, code);
}
} // namespace

unsigned
goto_ensures_loop_summary(goto_functionst &goto_functions, contextt &context)
{
  namespacet ns(context);
  code_contractst contracts(goto_functions, context, ns);
  symbol_generator names("c:@");
  unsigned summarised = 0;
  Forall_goto_functions (f, goto_functions)
  {
    if (!f->second.body_available)
      continue;
    goto_programt &body = f->second.body;
    const expr2tc ensures = contracts.extract_ensures_from_body(body);
    if (is_true(ensures))
      continue;
    for (targett it = body.instructions.begin(); it != body.instructions.end();
         ++it)
    {
      loopt loop;
      if (
        !it->is_backwards_goto() ||
        !match(body, it, goto_functions, context, loop))
        continue;
      const std::vector<expr2tc> clauses = element_clauses(ensures, loop.array);
      if (clauses.empty())
        continue;
      summarise(body, loop, clauses, context, names);
      ++summarised;
      break;
    }
  }
  if (summarised)
  {
    goto_functions.update();
    log_status(
      "Summarised {} loop(s) from their function's ensures", summarised);
  }
  return summarised;
}
