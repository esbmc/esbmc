#include <goto-programs/goto_program.h>
#include <irep2/irep2_expr.h>
#include <irep2/irep2_type.h>
#include <pointer-analysis/value_sets.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <goto-programs/abstract-interpretation/gcse.h>
#include <ostream>
#include <sstream>
#include <util/base/prefix.h>
#include <util/expr/type_byte_size.h>
#include <fmt/format.h>
// TODO: Do an points-to abstract interpreter
std::shared_ptr<value_setst> cse_domaint::vsa = nullptr;

/// The body of a quantifier is never shared with the code around it: its bound
/// variable has the symbol of a program variable, but not its value.
static bool is_quantifier(const expr2tc &e)
{
  return is_forall2t(e) || is_exists2t(e);
}

static void collect_reallocs(const expr2tc &e, std::vector<expr2tc> &dest)
{
  if (!e)
    return;
  if (
    is_sideeffect2t(e) &&
    to_sideeffect2t(e).kind == sideeffect2t::allockind::realloc)
    dest.push_back(e);
  e->foreach_operand(
    [&dest](const expr2tc &op) { collect_reallocs(op, dest); });
}

void cse_domaint::transform(
  goto_programt::const_targett from,
  goto_programt::const_targett to,
  ai_baset &,
  const namespacet &)
{
  const goto_programt::instructiont &instruction = *from;
  switch (instruction.type)
  {
  case ASSIGN:
  {
    const code_assign2t &code = to_code_assign2t(instruction.code);
    // realloc deallocates the old object (C11 7.22.3.5p2).
    std::vector<expr2tc> reallocs;
    collect_reallocs(code.source, reallocs);
    for (const expr2tc &r : reallocs)
      havoc_pointee(to_sideeffect2t(r).operand, to);
    havoc_printf(code.source, to);
    make_expression_available(code.source);
    // Expressions that contain the target will need to be recomputed
    havoc_expr(code.target, to);
    // Target may be an expression as well
    // TODO: skip recursive definitions only. For example, x = x + 1 should be
    // skipped as 'x' isn't available.
    // make_expression_available(code.target);
  }
  break;

  case GOTO:
  case ASSERT:
  case ASSUME:
    make_expression_available(instruction.guard);
    break;
  case DECL:
    havoc_symbol(to_code_decl2t(instruction.code).value);
    break;
  case DEAD:
  {
    // Readers through a pointer to the dead variable must be recomputed too.
    const code_dead2t &dead = to_code_dead2t(instruction.code);
    havoc_symbol(dead.value);
    havoc_expr(symbol2tc(dead.type, dead.value), to);
    break;
  }
  case RETURN:
  {
    const code_return2t &cr = to_code_return2t(instruction.code);
    make_expression_available(cr.operand);
    break;
  }
  case OTHER:
    // A read of the freed object must be recomputed so that its dereference
    // check still runs (#8006).
    if (is_code_free2t(instruction.code))
      havoc_pointee(to_code_free2t(instruction.code).operand, to);
    havoc_printf(instruction.code, to);
    break;
  case FUNCTION_CALL:
  {
    const code_function_call2t &func =
      to_code_function_call2t(instruction.code);

    // each operand should be available now (unless someone is doing a
    // sideeffect)
#if 0
    // Skip functions for now, the abstract interpreter is not context-aware
    // so it can't deal with function parameters properly.
    // Problematic benchmark: https://gitlab.com/sosy-lab/benchmarking/sv-benchmarks/-/raw/main/c/reducercommutativity/sum05-2.yml
    for(const expr2tc &e : func.operands)
      make_expression_available(e);
#endif
    if (func.ret)
    {
      havoc_expr(func.ret, to);
      make_expression_available(func.ret);
    }

    break;
  }
  default:;
  }
}

void cse_domaint::output(std::ostream &out) const
{
  if (is_bottom())
  {
    out << "BOTTOM\n";
    return;
  }

  out << "{";
  for (const auto &e : available_expressions)
  {
    out << e->pretty(0) << "\n";
  }
  out << "}";
}

bool cse_domaint::merge(
  const cse_domaint &b,
  goto_programt::const_targett from,
  goto_programt::const_targett to)
{
  /* This analysis is supposed to be used for CFGs.
   * Since we do not have a CFG GOTO abstract interpreter we
   * simulate one by just passing through common instructions
   * and only doing intersections at target destinations */

  // Nothing flows out of an unreachable predecessor.
  if (b.is_bottom())
    return false;

  if (is_bottom())
  {
    available_expressions = b.available_expressions;
    bottom = false;
    return true;
  }

  // Every RETURN reaches END_FUNCTION, which is not marked as a target.
  if (!(to->is_target() || to->is_end_function() || from->is_function_call()))
  {
    bool changed = available_expressions != b.available_expressions;
    available_expressions = b.available_expressions;
    return changed;
  }

  size_t size_before_intersection = available_expressions.size();
  for (auto it = available_expressions.begin();
       it != available_expressions.end();)
  {
    if (b.available_expressions.contains(*it))
      ++it;
    else
      it = available_expressions.erase(it);
  }

  return size_before_intersection != available_expressions.size();
}

void cse_domaint::make_expression_available(const expr2tc &E)
{
  if (!E)
    return;

  // Logical expressions can be short-circuited
  // So, only the first operand will be available
  if (is_and2t(E) || is_or2t(E))
  {
    make_expression_available(*E->get_sub_expr(0));
    return;
  }

  // ESBMC requires that an overflow2t contains an operator as a sub-expression.
  // This means that we can't cache the sub-expressions into an intermediate
  // var.
  // However, we can do the GCSE in the operands of the nested operator.
  if (is_overflow2t(E))
  {
    expr2tc operand = to_overflow2t(E).operand;
    operand->Foreach_operand(
      [this](expr2tc &op) { make_expression_available(op); });
    return;
  }

  if (is_if2t(E))
  {
    make_expression_available(to_if2t(E).cond);
    return;
  }
  // Skip sideeffects
  if (is_sideeffect2t(E) || is_code_printf2t(E))
    return;

  // TODO: I hate floats
  if (is_floatbv_type(E))
    return;

  auto added = available_expressions.insert(E);
  // Did we check it already?
  if (!added.second || is_quantifier(E))
    return;
  // Let's recursively make it available!
  E->foreach_operand(
    [this](const expr2tc &e) { make_expression_available(e); });

  // TODO: LHS members should always be recomputed
  if (is_with2t(E) || is_member2t(E) || is_dereference2t(E) || is_index2t(E))
    available_expressions.erase(E);
}

bool cse_domaint::should_remove_expr(const expr2tc &taint, const expr2tc &E)
  const
{
  if (!taint)
    return false;

  if (taint == E)
    return true;

  if (!E) // not sure when this can happen
    return false;

  bool result = false;
  E->foreach_operand([this, &result, &taint](const expr2tc &e) {
    result |= should_remove_expr(taint, e);
  });
  return result;
}

bool cse_domaint::should_remove_expr(const irep_idt &sym, const expr2tc &E)
  const
{
  if (!E)
    return false;

  if (is_symbol2t(E) && to_symbol2t(E).thename == sym)
    return true;

  bool result = false;
  E->foreach_operand([this, &result, &sym](const expr2tc &e) {
    result |= should_remove_expr(sym, e);
  });
  return result;
}

void cse_domaint::havoc_symbol(const irep_idt &sym)
{
  std::erase_if(available_expressions, [&](const expr2tc &x) {
    return should_remove_expr(sym, x);
  });
}

static void collect_dereferences(const expr2tc &e, std::vector<expr2tc> &dest)
{
  if (!e)
    return;

  if (is_dereference2t(e))
  {
    dest.push_back(e);
    return;
  }

  e->foreach_operand(
    [&dest](const expr2tc &op) { collect_dereferences(op, dest); });
}

/// The objects a store to `lhs` may write: variables, and the heap objects the
/// points-to analysis names. `c ? x : y` over-approximates to both arms; stores
/// through a pointer are resolved with referenced_objects instead.
static void
collect_written_objects(const expr2tc &lhs, std::vector<expr2tc> &dest)
{
  if (is_dereference2t(lhs))
    return;

  if (is_symbol2t(lhs) || is_dynamic_object2t(lhs))
  {
    dest.push_back(lhs);
    return;
  }

  if (is_index2t(lhs))
  {
    collect_written_objects(to_index2t(lhs).source_value, dest);
    return;
  }

  lhs->foreach_operand(
    [&dest](const expr2tc &op) { collect_written_objects(op, dest); });
}

/// Adds the objects `deref` may refer to into `dest`. Returns false when the
/// points-to analysis cannot name them, i.e. it may refer to anything.
static bool referenced_objects(
  const expr2tc &deref,
  const goto_programt::const_targett &i_it,
  std::vector<expr2tc> &dest)
{
  value_setst::valuest refs;
  cse_domaint::vsa->get_reference_set(i_it, deref, refs);
  for (const auto &x : refs)
  {
    if (!is_object_descriptor2t(x))
      return false;

    // A target built around a dereference is not a nameable object.
    const expr2tc &object = to_object_descriptor2t(x).object;
    std::vector<expr2tc> inner;
    collect_dereferences(object, inner);
    if (!inner.empty())
      return false;

    collect_written_objects(object, dest);
  }
  return true;
}

static bool same_object(const expr2tc &a, const expr2tc &b)
{
  if (is_symbol2t(a) && is_symbol2t(b))
    return to_symbol2t(a).thename == to_symbol2t(b).thename;
  return a == b;
}

/// Whether a dereference in `e` may read one of the `written` objects.
static bool may_read_through_pointer(
  const expr2tc &e,
  const std::vector<expr2tc> &written,
  const goto_programt::const_targett &i_it)
{
  std::vector<expr2tc> dereferences;
  collect_dereferences(e, dereferences);

  for (const expr2tc &deref : dereferences)
  {
    std::vector<expr2tc> objects;
    if (!referenced_objects(deref, i_it, objects))
      return true;

    for (const expr2tc &object : objects)
      for (const expr2tc &w : written)
        if (same_object(object, w))
          return true;
  }
  return false;
}

void cse_domaint::havoc_expr(
  const expr2tc &target,
  const goto_programt::const_targett &i_it)
{
  // `a[i] = v` also writes `a[j]` when i == j, and `(int)b = v` writes `b`:
  // an exact match on the target misses both (#7992).
  std::vector<expr2tc> written;
  collect_written_objects(target, written);

  if (vsa != nullptr)
  {
    // A store through `p->f` or `(*p)[i]` writes whatever `p` points to, but
    // the dereference is nested inside the lvalue rather than being it, so
    // every dereference in the target has to be resolved -- not just a
    // top-level one.
    std::vector<expr2tc> dereferences;
    collect_dereferences(target, dereferences);

    for (const expr2tc &deref : dereferences)
    {
      // An unnameable target could be any object at all, so nothing stays
      // available. Keeping the set here would let CSE reuse a value this
      // store just invalidated.
      if (!referenced_objects(deref, i_it, written))
      {
        available_expressions.clear();
        return;
      }
    }
  }

  for (const expr2tc &w : written)
    if (is_symbol2t(w))
      havoc_symbol(to_symbol2t(w).thename);

  // `*q + 1` reads x when q may point to x, whether x was written directly or
  // through another pointer (#7992).
  std::erase_if(available_expressions, [&](const expr2tc &x) {
    return should_remove_expr(target, x) ||
           (vsa != nullptr && may_read_through_pointer(x, written, i_it));
  });
}

void cse_domaint::havoc_pointee(
  expr2tc ptr,
  const goto_programt::const_targett &i_it)
{
  while (is_typecast2t(ptr) && is_pointer_type(to_typecast2t(ptr).from->type))
    ptr = to_typecast2t(ptr).from;

  if (!is_pointer_type(ptr->type))
  {
    available_expressions.clear();
    return;
  }

  havoc_expr(dereference2tc(to_pointer_type(ptr->type).subtype, ptr), i_it);
}

void cse_domaint::havoc_printf(
  const expr2tc &code,
  const goto_programt::const_targett &i_it)
{
  if (!is_code_printf2t(code))
    return;

  for (const expr2tc &operand : to_code_printf2t(code).operands)
    if (
      is_pointer_type(operand) &&
      !is_constant_string2t(get_base_object(operand)))
      havoc_pointee(operand, i_it);
}

bool goto_cse::runOnProgram(goto_functionst &F)
{
  // Initialization for the abstract analysis.
  const namespacet ns(context);
  log_status("{}", "[CSE] Computing Available Expressions for program");
  available_expressions(F, ns);
  log_status("{}", "[CSE] Finished computing AE for program");
  // Let's release the reference. TODO: create the "VSA aware" abstract
  // interpreter
  cse_domaint::vsa = nullptr;
  return false;
}

expr2tc
goto_cse::obtain_max_sub_expr(const expr2tc &e, const cse_domaint &state) const
{
  if (!e)
    return expr2tc();

  // No need to add primitives

  if (is_constant(e) || is_symbol2t(e))
    return expr2tc();

  // TODO
  if (is_array_type(e->type))
    return expr2tc();

  if (state.available_expressions.contains(e))
    return e;

  if (is_quantifier(e))
    return expr2tc();

  expr2tc result = expr2tc();
  e->foreach_operand([this, &result, &state](const expr2tc &e_inner) {
    if (!result && e_inner)
      result = obtain_max_sub_expr(e_inner, state);
  });
  return result;
}

void goto_cse::replace_max_sub_expr(
  expr2tc &e,
  const std::unordered_map<expr2tc, expr2tc, irep2_hash> &expr2symbol,
  const goto_programt::const_targett &to,
  std::unordered_set<expr2tc, irep2_hash> &matched_expressions) const
{
  if (!e)
    return;

  // No need to add primitives
  if (is_constant(e) || is_symbol2t(e))
    return;

  // NOTE: See `make_expression_available`.
  if (is_overflow2t(e))
  {
    expr2tc operand = to_overflow2t(e).operand;
    operand->Foreach_operand(
      [this, &expr2symbol, &to, &matched_expressions](expr2tc &op) {
        replace_max_sub_expr(op, expr2symbol, to, matched_expressions);
      });
    return;
  }

  auto common = expr2symbol.find(e);
  if (common != expr2symbol.end())
  {
    matched_expressions.emplace(e);
    e = common->second;
    return;
  }

  if (is_quantifier(e))
    return;

  e->Foreach_operand(
    [this, &expr2symbol, &to, &matched_expressions](expr2tc &e0) {
      replace_max_sub_expr(e0, expr2symbol, to, matched_expressions);
    });
}

void goto_cse::replace_in_lvalue(
  expr2tc &lhs,
  const std::unordered_map<expr2tc, expr2tc, irep2_hash> &expr2symbol,
  const goto_programt::const_targett &to,
  std::unordered_set<expr2tc, irep2_hash> &matched_expressions) const
{
  // `(__ESBMC_forall(...) ? x : y) = v' is an lvalue in C++.
  if (is_quantifier(lhs))
    return;

  if (is_dereference2t(lhs))
  {
    replace_max_sub_expr(
      to_dereference2t(lhs).value, expr2symbol, to, matched_expressions);
    return;
  }

  if (is_index2t(lhs))
  {
    replace_in_lvalue(
      to_index2t(lhs).source_value, expr2symbol, to, matched_expressions);
    replace_max_sub_expr(
      to_index2t(lhs).index, expr2symbol, to, matched_expressions);
    return;
  }

  // Any other node (symbol, member, typecast, ...) names the storage being
  // written, so replacing it with a CSE symbol would drop the store (#7992).
  lhs->Foreach_operand(
    [this, &expr2symbol, &to, &matched_expressions](expr2tc &op) {
      replace_in_lvalue(op, expr2symbol, to, matched_expressions);
    });
}

/// `initialized` follows program order, so it says nothing at a join or after
/// a call (@p restart). Elsewhere a symbol holds its expression only until the
/// expression is killed: a guard or a call target may make it available again
/// without assigning the symbol (#7992).
static void forget_stale_symbols(
  std::unordered_set<expr2tc, irep2_hash> &initialized,
  const cse_domaint &state,
  bool restart)
{
  if (restart)
    initialized.clear();
  else
    std::erase_if(initialized, [&state](const expr2tc &e) {
      return !state.available_expressions.contains(e);
    });
}

bool goto_cse::runOnFunction(std::pair<const irep_idt, goto_functiont> &F)
{
  if (!F.second.body_available)
    return false;

  // 1. Let's count expressions, the idea is to go through all program
  // statements
  //    and check if any sub-expr is already available
  std::unordered_set<expr2tc, irep2_hash> expressions_set;
  for (auto it = F.second.body.instructions.begin();
       it != F.second.body.instructions.end();
       ++it)
  {
    const cse_domaint &state = available_expressions[it];
    const expr2tc max_sub = obtain_max_sub_expr(it->code, state);

    if (!max_sub)
      continue;

    expressions_set.insert(max_sub);
  }

  // 2. Instrument new tmp symbols at the start of the function
  std::unordered_map<expr2tc, expr2tc, irep2_hash> expr2symbol;
  auto it = F.second.body.instructions.begin();
  const cse_domaint &state = available_expressions[it];
  for (const expr2tc &e : expressions_set)
  {
    symbolt symbol = create_cse_symbol(e->type, it);
    symbolt *symbol_in_context = context.move_symbol_to_context(symbol);
    const expr2tc &symbol_as_expr = symbol2tc(e->type, symbol_in_context->id);

    if (state.available_expressions.contains(e))
    {
      // TMP_SYMBOL = e;
      goto_programt::instructiont init;
      init.make_assignment();
      init.code = code_assign2tc(symbol_as_expr, e);
      init.location = it->location;
      init.function = it->function;
      F.second.body.insert_swap(it, init);
    }
    // TYPE TMP_SYMBOL;
    goto_programt::instructiont decl;
    decl.make_decl();
    decl.code = code_decl2tc(e->type, symbol_in_context->id);
    decl.location = it->location;
    F.second.body.insert_swap(it, decl);

    expr2symbol[e] = symbol_as_expr;
  }

  std::unordered_set<expr2tc, irep2_hash> initialized;
  bool after_call = false;
  // 3. Final step, let's initialize the symbols and replace the expressions!
  for (auto it = F.second.body.instructions.begin();
       it != F.second.body.instructions.end();
       ++it)
  {
    if (!available_expressions.target_is_mapped(it))
      continue;

    const cse_domaint &state = available_expressions[it];
    // Most symbols are early initialized:
    // X = A + B ===> tmp = A + B; X = tmp;
    // However, when changing dereferences we need to them posterior
    // a[i] = &addr; *a[i] = 42 ===> a[i] = &addr; tmp = a[i]; *tmp = 42;

    forget_stale_symbols(initialized, state, it->is_target() || after_call);
    after_call = it->is_function_call();
    std::unordered_set<expr2tc, irep2_hash> matched_pre_expressions;
    std::unordered_set<expr2tc, irep2_hash> matched_post_expressions;
    switch (it->type)
    {
    case GOTO:
      // A loop guard is left alone. goto_k_induction rewrites the loop head
      // into `havoc the loop variables; assume(entry condition)', and it takes
      // that entry condition from this guard -- so a symbol standing in for
      // `i < len' lands in the assume while its defining assignment stays
      // below, past the havoc. The assume then constrains the value the
      // symbol held before the havoc and says nothing about the fresh `i',
      // leaving the body free to run with the loop guard violated.
      //
      // Nothing is lost by skipping these: step 1 collects candidates from
      // `code' only, so a guard is only ever a replacement site, never the
      // reason an expression became a candidate.
      break;

    case ASSUME:
    case ASSERT:
      replace_max_sub_expr(it->guard, expr2symbol, it, matched_pre_expressions);
      break;
    case FUNCTION_CALL:
      replace_max_sub_expr(
        to_code_function_call2t(it->code).function,
        expr2symbol,
        it,
        matched_pre_expressions);
      break;
    case RETURN:
      replace_max_sub_expr(it->code, expr2symbol, it, matched_pre_expressions);
      break;
    case ASSIGN:
      replace_max_sub_expr(
        to_code_assign2t(it->code).source,
        expr2symbol,
        it,
        matched_pre_expressions);
      replace_in_lvalue(
        to_code_assign2t(it->code).target,
        expr2symbol,
        it,
        matched_post_expressions);
      break;
    default:
      continue;
    }

    std::unordered_set<expr2tc, irep2_hash> local_initialized;
    for (const auto &x : matched_pre_expressions)
    {
      if (!state.available_expressions.contains(x) || !initialized.contains(x))
      {
        goto_programt::instructiont instruction;
        instruction.make_assignment();
        instruction.code = code_assign2tc(expr2symbol[x], x);
        instruction.location = it->location;
        instruction.function = it->function;
        F.second.body.insert_swap(it, instruction);
        initialized.insert(x);
        local_initialized.insert(x);
      }
    }

    if (matched_post_expressions.empty())
      continue;

    // So far, only assignments are supported
    for (const auto &x : matched_post_expressions)
    {
      // First time seeing the expr
      if (!state.available_expressions.contains(x) || !initialized.contains(x))
      {
        goto_programt::instructiont instruction;
        instruction.make_assignment();
        instruction.code = code_assign2tc(expr2symbol[x], x);
        instruction.location = it->location;
        instruction.function = it->function;

        if (!local_initialized.contains(x))
        {
          F.second.body.insert_swap(it, instruction);
          initialized.insert(x);
        }
      }
    }
  }
  return true;
}

inline symbolt goto_cse::create_cse_symbol(
  const type2tc &t,
  const goto_programt::const_targett &to)
{
  symbolt symbol;
  set_symbol_type(symbol, t);
  symbol.id = fmt::format("{}${}", prefix, symbol_counter++);
  symbol.name = symbol.id;
  symbol.mode = "C";
  symbol.location = to->location;
  return symbol;
}
