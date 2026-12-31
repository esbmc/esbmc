#include <algorithm>
#include <cassert>
#include <tuple>
#include <goto-programs/destructor.h>
#include <goto-programs/goto_convert_functions.h>
#include <goto-programs/goto_inline.h>
#include <goto-programs/lower_longjmp.h>
#include <goto-programs/remove_no_op.h>
#include <util/irep/migrate.h>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/expr/expr_util.h>
#include <util/lang/c_types.h>
#include <util/base/i2string.h>
#include <util/base/prefix.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/expr/type_byte_size.h>

goto_convert_functionst::goto_convert_functionst(
  contextt &_context,
  optionst &_options,
  goto_functionst &_functions)
  : goto_convertt(_context, _options), functions(_functions)
{
}

void goto_convert_functionst::goto_convert()
{
  // warning! hash-table iterators are not stable

  symbol_listt symbol_list;
  context.Foreach_operand_in_order([&symbol_list](symbolt &s) {
    if (!s.is_type && is_code_type(migrate_symbol_type(s)))
      symbol_list.push_back(&s);
  });

  for (auto &it : symbol_list)
  {
    convert_function(*it);
    migrate_type_back_cache_clear();
  }

  add_allocator_bodies();
  functions.compute_location_numbers();
}

static bool names_symbol(const expr2tc &expr, const irep_idt &id)
{
  if (is_nil_expr(expr))
    return false;
  if (is_symbol2t(expr) && to_symbol2t(expr).thename == id)
    return true;
  bool found = false;
  expr->foreach_operand([&found, &id](const expr2tc &op) {
    found = found || names_symbol(op, id);
  });
  return found;
}

// Calls by name are already lowered, so a body that still names an allocator
// takes its address.
static bool
is_address_taken(const goto_functionst &functions, const irep_idt &id)
{
  forall_goto_functions (it, functions)
    for (const auto &instruction : it->second.body.instructions)
      if (
        names_symbol(instruction.code, id) ||
        names_symbol(instruction.guard, id))
        return true;
  return false;
}

void goto_convert_functionst::add_allocator_bodies()
{
  // The C that --goto2c prints links the C library's allocators.
  if (options.get_bool_option("goto2c"))
    return;

  using type_ids = std::vector<type2t::type_ids>;
  static const std::vector<std::tuple<irep_idt, type2t::type_ids, type_ids>>
    allocators = {
      {"c:@F@malloc", type2t::pointer_id, {type2t::unsignedbv_id}},
      {"c:@F@realloc",
       type2t::pointer_id,
       {type2t::pointer_id, type2t::unsignedbv_id}},
      {"c:@F@free", type2t::empty_id, {type2t::pointer_id}}};

  for (const auto &[id, return_id, parameter_ids] : allocators)
  {
    const auto entry = functions.function_map.find(id);
    if (entry == functions.function_map.end() || entry->second.body_available)
      continue;

    goto_functiont &f = entry->second;
    code_type2t type = to_code_type(f.type);
    if (
      type.ret_type->type_id != return_id ||
      !std::equal(
        type.arguments.begin(),
        type.arguments.end(),
        parameter_ids.begin(),
        parameter_ids.end(),
        [](const type2tc &t, type2t::type_ids i) { return t->type_id == i; }) ||
      !is_address_taken(functions, id))
      continue;

    symbolt &symbol = *context.find_symbol(id);
    tmp_symbol = symbol_generator(id2string(id) + "::");

    // A prototype's parameters have no symbols.
    exprt::operandst arguments;
    for (std::size_t i = 0; i < type.arguments.size(); ++i)
    {
      const symbolt &parameter =
        tmp_symbol.new_symbol(context, type.arguments[i], "arg");
      type.argument_names[i] = parameter.id;
      arguments.push_back(symbol_expr(parameter));
    }
    f.type = type2tc(type.clone());
    // A goto binary keeps the signature on the symbol only.
    symbol.set_type(f.type);

    locationt location = symbol.location;
    location.function(symbol.name);
    exprt function = symbol_expr(symbol);
    function.location() = location;
    exprt result = nil_exprt();
    if (!is_empty_type(type.ret_type))
    {
      result = symbol_expr(
        tmp_symbol.new_symbol(context, type.ret_type, "return_value$"));
      code_declt declaration(result);
      declaration.location() = location;
      copy(declaration, DECL, f.body);
    }

    do_function_call_symbol(result, function, arguments, f.body);

    if (result.is_not_nil())
    {
      goto_programt::targett t = f.body.add_instruction();
      t->make_return();
      t->location = location;
      expr2tc value;
      migrate_expr(result, value);
      t->code = code_return2tc(value);
    }

    goto_programt::targett end = f.body.add_instruction(END_FUNCTION);
    end->location = location;
    f.update_instructions_function(id);
    f.body.update();
    f.body.hide = true;
    f.body_available = true;
  }
}

bool goto_convert_functionst::hide(const goto_programt &goto_program)
{
  for (const auto &instruction : goto_program.instructions)
  {
    for (const auto &label : instruction.labels)
    {
      if (label == "__ESBMC_HIDE")
        return true;
    }
  }

  return false;
}

void goto_convert_functionst::add_return(
  goto_functiont &f,
  const irep_idt &identifier,
  const locationt &location)
{
  if (!f.body.instructions.empty() && f.body.instructions.back().is_return())
    return; // not needed, we have one already

  // see if we have an unconditional goto at the end
  if (
    !f.body.instructions.empty() && f.body.instructions.back().is_goto() &&
    is_true(f.body.instructions.back().guard))
    return;

  goto_programt::targett t = f.body.add_instruction();
  t->make_return();
  t->location = location;

  type2tc ret_type = ns.follow(to_code_type(f.type).ret_type);

  // C11 §5.1.2.2.3p1: reaching the } that terminates main returns 0. Synthesize
  // the standard-mandated implicit `return 0` instead of a nondet value so that
  // main's return value is modelled correctly (e.g. when a contract's ensures
  // clause refers to __ESBMC_return_value).
  const std::string &id = id2string(identifier);
  if (id == "c:@F@main" || has_prefix(id, "c:@F@main#"))
  {
    t->code = code_return2tc(gen_zero(ret_type));
    return;
  }

  // Build a nondet side-effect of the function's return type directly on
  // the irep2 side. Followed through symbol-typed aliases as the legacy
  // path did.
  expr2tc nondet = sideeffect2tc(
    ret_type,
    expr2tc(),
    expr2tc(),
    std::vector<expr2tc>(),
    type2tc(),
    sideeffect2t::allockind::nondet);
  t->code = code_return2tc(nondet);
}

// Stamp `loc` onto every value-level sub-expression of `expr` that lacks a
// source location (used by restore_value_locations below).
/// Whether convert_decl must handle a declaration of type \p t: code, an
/// array, or a pointer to an array (#11094).
static bool decl_needs_legacy_type(const typet &t)
{
  const typet *pointee = &t;
  while (pointee->is_pointer())
    pointee = &pointee->subtype();
  return t.is_code() || pointee->is_array();
}

static void stamp_value_locations(exprt &expr, const locationt &loc)
{
  // Read this node's OWN location (const overload, non-recursive); the mutable
  // overload would materialise an empty #location, and find_location() would
  // descend into operands and report a child's location for this node.
  const locationt &own = static_cast<const exprt &>(expr).location();
  if (own.is_nil() || own.get_file().empty())
    expr.location() = loc;

  Forall_operands (it, expr)
    stamp_value_locations(*it, loc);
}

// convert_expression() restores the statement's own location onto a
// round-trip-stripped side effect before lowering it (goto_convert.cpp). The
// mutable read materialises an empty #location, which the assignment then
// replaces with the statement's -- nil included, and that is what
// remove_function_call copies onto the FUNCTION_CALL it emits. Skipping it left
// a generated call carrying an empty-but-present location where the round-trip
// leaves it nil (esbmc/esbmc#6759).
static void restore_sideeffect_location(exprt &op, const locationt &stmt)
{
  if (op.id() == "sideeffect" && op.location().get_file().empty())
    op.location() = stmt;
}

// IREP2 value-level expressions carry no source location (only the
// structured-CF code kinds got the V.4.1/V.4.5 non-reflected `location` field).
// The clang frontends stamp every sub-expression of a statement with that
// statement's #location, but the legacy->IREP2->legacy body round-trip drops it
// from the value operands. goto_convert then generates instructions from those
// operands (e.g. the tmp/GOTO sequence a `&&`/`||` short-circuit lowers to,
// whose location is read from the operand at goto_sideeffects.cpp) with an
// empty location -- breaking any pass keyed on instruction location, e.g.
// --condition-coverage skips conditions whose file is not the source file
// (goto_coverage.cpp), reporting 0 conditions and a spurious SUCCESSFUL.
// Restore the frontend invariant by pushing each statement's location down onto
// its location-less value operands. Each nested statement governs its subtree.
static void restore_value_locations(exprt &code, const locationt &inherited)
{
  // This statement's own location (non-recursive const read); falls back to the
  // enclosing statement's when the round-trip left this node location-less.
  const locationt &own = static_cast<const exprt &>(code).location();
  const locationt &here =
    (own.is_not_nil() && !own.get_file().empty()) ? own : inherited;

  // Keep descending even with nothing to propagate: a nested statement may
  // carry its own location and govern its own subtree. __ESBMC_main's
  // synthesised block is the case that matters -- static_lifetime_init builds
  // an unlocated code_blockt whose child assignments are located from their
  // symbols (clang_c_main.cpp:25), so returning here left every global
  // initializer's value operands bare, and a side-effecting one
  // (`int A = nondet_int();`) lowered to an unlocated ASSIGN.
  const bool have_location = !here.get_file().empty();

  Forall_operands (it, code)
  {
    if (it->is_code())
      restore_value_locations(*it, here);
    else if (have_location)
      stamp_value_locations(*it, here);
  }
}

// The location restore_value_locations would propagate into `code`'s value
// operands: the statement's own when it has one, otherwise whatever the
// enclosing statement passed down. An empty result means that helper's
// `if (here.get_file().empty()) return;` fired, i.e. nothing in this subtree is
// stamped at all -- not even a statement that does carry its own location.
static const locationt &
effective_location(const locationt &own, const locationt &inherited)
{
  return (own.is_not_nil() && !own.get_file().empty()) ? own : inherited;
}

// The IREP2 half of restore_value_locations. `if2t` is the one value-level kind
// with a location field (irep2_expr.h:786), so it is also the only one whose
// stamping survives migrate_expr -- meaning a native arm that stores `code2`
// verbatim loses a ternary's location where the round-trip keeps it. Python's
// floor-division lowering builds exactly that shape.
//
// The guard mirrors stamp_value_locations above: a location the frontend
// supplied wins, because that is the `?` position witness branching reads.
// Every caller has already excluded code-typed operands, so unlike
// restore_value_locations this walk never has to re-root on a nested statement.
static void stamp_ternary_locations(expr2tc &expr, const locationt &loc)
{
  if (is_nil_expr(expr))
    return;

  if (is_if2t(expr))
  {
    if2t &ite = to_if2t(expr);
    if (ite.location.is_nil() || ite.location.get_file().empty())
      ite.location = loc;
  }

  expr->Foreach_operand(
    [&loc](expr2tc &op) { stamp_ternary_locations(op, loc); });
}

static bool has_unlocated_ternary(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return false;

  if (is_if2t(expr))
  {
    const locationt &loc = to_if2t(expr).location;
    if (loc.is_nil() || loc.get_file().empty())
      return true;
  }

  bool found = false;
  expr->foreach_operand([&found](const expr2tc &op) {
    if (!found)
      found = has_unlocated_ternary(op);
  });
  return found;
}

// The symbol-table type for a level0 symbol expression, or nil when the node
// already carries it (or is not such a symbol). migrate_expr normalises to this
// type (sym_name_to_symbol, migrate.cpp), so a verbatim store must too -- see
// esbmc/esbmc#4715 and docs/roadmap/frontends-to-irep2.md §22 for why
// convert_decl's mid-body VLA retype makes this a soundness matter.
static type2tc stale_symbol_type(const expr2tc &expr, const namespacet &ns)
{
  if (!is_symbol2t(expr))
    return type2tc();

  const symbol2t &sym = to_symbol2t(expr);
  if (sym.rlevel != symbol2t::renaming_level::level0)
    return type2tc();

  const symbolt *s = ns.lookup(sym.thename);
  if (s == nullptr)
    return type2tc();

  type2tc stored = migrate_symbol_type(*s);
  return stored == expr->type ? type2tc() : stored;
}

static bool has_stale_symbol_type(const expr2tc &expr, const namespacet &ns)
{
  if (is_nil_expr(expr))
    return false;

  if (!is_nil_type(stale_symbol_type(expr, ns)))
    return true;

  bool found = false;
  expr->foreach_operand([&found, &ns](const expr2tc &op) {
    if (!found)
      found = has_stale_symbol_type(op, ns);
  });
  return found;
}

static void refresh_symbol_types(expr2tc &expr, const namespacet &ns)
{
  if (is_nil_expr(expr))
    return;

  type2tc stored = stale_symbol_type(expr, ns);
  if (!is_nil_type(stored))
  {
    // Rebuilt exactly as sym_name_to_symbol builds a level0 symbol.
    expr = symbol2tc(stored, to_symbol2t(expr).thename);
    return;
  }

  expr->Foreach_operand([&ns](expr2tc &op) { refresh_symbol_types(op, ns); });
}

// `code2` as migrate_expr would have produced it from the legacy statement the
// fallback path converts: ternaries located, level0 symbols carrying the
// symbol-table type. Each pre-scan keeps the common case free -- the mutating
// walks detach every node they descend through, so running them unconditionally
// would deep-copy each statement's expression tree.
static expr2tc normalise_native_code(
  const expr2tc &code2,
  const locationt &loc,
  const namespacet &ns)
{
  const bool stamp = !loc.get_file().empty() && has_unlocated_ternary(code2);
  const bool refresh = has_stale_symbol_type(code2, ns);
  if (!stamp && !refresh)
    return code2;

  expr2tc normalised = code2;
  if (stamp)
    stamp_ternary_locations(normalised, loc);
  if (refresh)
    refresh_symbol_types(normalised, ns);
  return normalised;
}

// The condition-coverage family, all of which suppress convert_ifthenelse's
// remove_sideeffects call, so the native if-arm has to delegate under any of
// them.
static bool condition_coverage_enabled(const optionst &options)
{
  return options.get_bool_option("condition-coverage") ||
         options.get_bool_option("condition-coverage-claims") ||
         options.get_bool_option("condition-coverage-rm") ||
         options.get_bool_option("condition-coverage-claims-rm");
}

// remove_sideeffects' entry condition names a top-level ternary; a nil operand
// is not one, and is_if2t would dereference the empty container.
static bool is_ternary(const expr2tc &e)
{
  return !is_nil_expr(e) && is_if2t(e);
}

enum class assert_foldt
{
  none,    // no fold applies; emit the general shape
  emitted, // the statement is fully converted
  defer,   // a fold fires but legacy would then re-enter with the branches
           // swapped, which is not reproduced here
};

// Reproduce generate_ifthenelse's assert-folds (goto_convert.cpp): a branch
// that reduces to a lone `assert(false)` collapses into the guard instead of
// emitting a conditional GOTO. A labelled assert is excluded throughout --
// the label is a jump target, so the branch cannot collapse.
static bool is_lone_false_assert(const goto_programt &p)
{
  return p.instructions.size() == 1 && p.instructions.back().is_assert() &&
         is_false(p.instructions.back().guard) &&
         p.instructions.back().labels.empty();
}

// The `(void)((cond) || (assert(0),0))` idiom C libraries use. Legacy gates it
// on the else-branch being observationally empty, not on there being no else.
// The fold discards the trailing `0`, so it must be a no-op: code after a
// failed assertion still runs when later claims are checked (#7900).
static bool
is_or_idiom(const goto_programt &then_p, const goto_programt &else_p)
{
  return is_no_op_program(else_p) && then_p.instructions.size() == 2 &&
         then_p.instructions.front().is_assert() &&
         is_false(then_p.instructions.front().guard) &&
         then_p.instructions.front().labels.empty() &&
         is_no_op(then_p, std::prev(then_p.instructions.end()));
}

static assert_foldt fold_assert_branches(
  goto_programt &then_p,
  goto_programt &else_p,
  const expr2tc &cond,
  goto_programt &dest)
{
  const bool fold_then = is_lone_false_assert(then_p);
  const bool fold_else = is_lone_false_assert(else_p);
  const bool fold_or_idiom = is_or_idiom(then_p, else_p);

  if (!fold_then && !fold_else && !fold_or_idiom)
    return assert_foldt::none;

  // boolean_negate's IREP2 twin: peels one `not`, folds a bool constant.
  expr2tc negated_cond = cond;
  make_not(negated_cond);

  if (fold_then && fold_else)
  {
    // Both folds fire; generate_ifthenelse returns after the second because
    // the first left the then-branch empty.
    then_p.instructions.back().guard = negated_cond;
    else_p.instructions.back().guard = cond;
    dest.destructive_append(then_p);
    dest.destructive_append(else_p);
    return assert_foldt::emitted;
  }
  if (fold_then && is_no_op_program(else_p))
  {
    then_p.instructions.back().guard = negated_cond;
    dest.destructive_append(then_p);
    return assert_foldt::emitted;
  }
  if (fold_else && is_no_op_program(then_p))
  {
    else_p.instructions.back().guard = cond;
    dest.destructive_append(else_p);
    return assert_foldt::emitted;
  }
  if (fold_or_idiom)
  {
    then_p.instructions.front().guard = negated_cond;
    then_p.instructions.erase(--then_p.instructions.end());
    dest.destructive_append(then_p);
    return assert_foldt::emitted;
  }
  return assert_foldt::defer;
}

// The location the legacy path stamps on an instruction it emits for `own`: it
// reads the round-tripped codet through the *non-const* exprt::location(),
// which materialises an empty -- and so not nil -- "#location" when the
// statement carries none. Reproduce that rather than pass a nil location2t
// through, which renders "no location" where the round-trip renders blank.
static locationt emitted_location(const locationt &own)
{
  return own.is_nil() ? locationt() : own;
}

// A statement's own location field, i.e. exactly what migrate_expr_back writes
// into the legacy `#location` the legacy path then reads back. Only the kinds
// convert_native_rec supports are listed; anything else cannot reach a caller.
static const locationt &statement_location(const expr2tc &code2)
{
  switch (code2->expr_id)
  {
  case expr2t::code_block_id:
    return to_code_block2t(code2).location;
  case expr2t::code_skip_id:
    return to_code_skip2t(code2).location;
  case expr2t::code_assign_id:
    return to_code_assign2t(code2).location;
  case expr2t::code_expression_id:
    return to_code_expression2t(code2).location;
  case expr2t::code_decl_id:
    return to_code_decl2t(code2).location;
  case expr2t::code_return_id:
    return to_code_return2t(code2).location;
  case expr2t::code_ifthenelse_id:
    return to_code_ifthenelse2t(code2).location;
  case expr2t::code_while_id:
    return to_code_while2t(code2).location;
  case expr2t::code_dowhile_id:
    return to_code_dowhile2t(code2).location;
  case expr2t::code_for_id:
    return to_code_for2t(code2).location;
  case expr2t::code_switch_id:
    return to_code_switch2t(code2).location;
  case expr2t::code_switch_case_id:
    return to_code_switch_case2t(code2).location;
  case expr2t::code_break_id:
    return to_code_break2t(code2).location;
  case expr2t::code_continue_id:
    return to_code_continue2t(code2).location;
  case expr2t::code_assert_id:
    return to_code_assert2t(code2).location;
  case expr2t::code_assume_id:
    return to_code_assume2t(code2).location;
  case expr2t::code_function_call_id:
    return to_code_function_call2t(code2).location;
  case expr2t::code_goto_id:
    return to_code_goto2t(code2).location;
  case expr2t::code_label_id:
    return to_code_label2t(code2).location;
  case expr2t::code_cpp_throw_id:
    return to_code_cpp_throw2t(code2).location;
  case expr2t::code_cpp_catch_id:
    return to_code_cpp_catch2t(code2).location;
  case expr2t::code_dead_id:
    return to_code_dead2t(code2).location;
  case expr2t::code_printf_id:
    return to_code_printf2t(code2).location;
  case expr2t::code_free_id:
    return to_code_free2t(code2).location;
  case expr2t::code_asm_id:
    return to_code_asm2t(code2).location;
  case expr2t::code_cpp_delete_id:
    return to_code_cpp_delete2t(code2).location;
  case expr2t::code_cpp_del_array_id:
    return to_code_cpp_del_array2t(code2).location;
  default:
    return static_cast<const locationt &>(get_nil_irep());
  }
}

// W1-loc spike Phase C (esbmc/esbmc#4715): consume one IREP2 statement `code2`
// natively (design D3), appending to `dest`, and recurse into nested blocks.
// Returns false the instant an unsupported kind (or a shape whose native
// emission would not be byte-identical) appears — the caller discards the
// partial `dest`, so a failed walk never corrupts the fallback body. So far:
// the structural leaves (block/skip), the single-instruction value statements
// (assign/expression) that reduce to one ASSIGN/OTHER with nothing to lower,
// trivial-type declarations (DECL + optional side-effect-free ASSIGN +
// scope-exit DEAD, the block managing the destructor stack as convert_block
// does; a declaration whose type has a destructor or whose initializer needs
// lowering is instead delegated to convert_decl via convert(), so a local
// object no longer forces a whole-function fallback), a value return (RETURN +
// unconditional GOTO to the function's end), a side-effect-free `if`/`if-else`
// whose branches convert natively (the general, unfolded branch shape only —
// see the assert-fold guard below), a side-effecting expression statement of
// any shape (assignment, compound assignment, `++`/`--`, discarded call result
// — all delegated to the inherited remove_sideeffects after the statement
// location is stamped onto the operand), a side-effect-free `while` whose body
// converts natively (`v: if(!c) goto z; x: P; y: goto v; z: ;`), its
// `do`/`while` counterpart (`w: P; y: if(c) goto w; z: ;`), the `for` loop that
// `while` shape desugars from (init, then the same shape with the iteration
// statement at the continue target), a side-effect-free `switch` whose body
// converts natively (the LOCATION node, the case-guard chain, the arms, and the
// trailing break target), and `break`/`continue` (an unconditional GOTO to the
// nearest enclosing loop's break/continue target, preceded by
// unwind_destructor_stack's DEAD instructions for whatever was pushed since
// that loop was entered — the inherited goto_convertt method is called
// directly, already stack-neutral by design), and a bare "foo();" call
// statement to a plain named symbol with a body and side-effect-free
// arguments (a single FUNCTION_CALL; the return-unused requirement means
// do_function_call's temp-symbol machinery is never entered, so this kind
// carries no shared-counter byte-identity risk), an expression statement whose
// operand is code (in practice a cpp-throw, `throw ...;`), which is delegated
// to the legacy convert() exactly as convert_expression's is_code branch does
// so it no longer forces a whole-function fallback, a throw in statement
// position (code_cpp_throw2t), delegated the same way, and a source-level
// try/catch (code_cpp_catch2t), delegated to the legacy convert()/convert_catch
// so the statements around it convert natively. Each reads its own code_*2t
// fields directly (no legacy round-trip) and carries the statement's own
// location, matching goto_convertt::convert() byte-for-byte on this subset.
// convert()'s postamble: a statement that emitted nothing into a still-empty
// program leaves a SKIP at its own location (goto_convert.cpp). Only
// code_assert2t under --no-assertions emits nothing here, and a block already
// carries its own SKIP, so `stmt` is always a kind statement_location knows.
static void ensure_nonempty(goto_programt &p, const expr2tc &stmt)
{
  if (!p.instructions.empty())
    return;

  p.add_instruction(SKIP);
  p.instructions.back().code = expr2tc();
  p.instructions.back().location = statement_location(stmt);
}

bool goto_convert_functionst::convert_native_full_expression(
  const expr2tc &code2,
  goto_programt &dest,
  const locationt &inherited)
{
  const std::size_t stack_size = targets.destructor_stack.size();
  if (!convert_native_rec(code2, dest, inherited))
    return false;
  if (is_code_expression2t(code2))
    destroy_full_expression_temporaries(
      stack_size, to_code_expression2t(code2).location, dest);
  return true;
}

// Statements convert_native_rec has no arm for and hands to convert(), which
// copies as DEAD/OTHER. A cpp delete statement is already in its post-convert
// form here: convert_cpp_delete re-emits it as the same OTHER instruction.
static bool is_delegated_code(const expr2tc &code2)
{
  switch (code2->expr_id)
  {
  case expr2t::code_dead_id:
  case expr2t::code_printf_id:
  case expr2t::code_free_id:
  case expr2t::code_asm_id:
  case expr2t::code_cpp_delete_id:
  case expr2t::code_cpp_del_array_id:
    return true;
  default:
    return false;
  }
}

bool goto_convert_functionst::convert_native_rec(
  const expr2tc &code2,
  goto_programt &dest,
  const locationt &inherited)
{
  if (is_code_block2t(code2))
  {
    const code_block2t &block = to_code_block2t(code2);

    // Mirror convert_block(): save the destructor stack, convert the children
    // (a code_decl2t pushes a scope-exit code_dead, as does an atomic
    // assignment statement via convert_assign_atomic), then emit those
    // destructors at the block's end_location and restore the stack. A
    // decl-free block leaves the stack untouched, so the unwind and restore are
    // both no-ops and this stays byte-identical to the pre-decl handler for the
    // block/skip/ assign/expression subset.
    destructor_stackt old_stack = targets.destructor_stack;
    const size_t before = dest.instructions.size();
    const locationt &here = effective_location(block.location, inherited);

    for (const expr2tc &stmt : block.operands)
      if (!convert_native_full_expression(stmt, dest, here))
      {
        // Fallback: undo any code_dead this partial walk pushed, so the
        // caller's goto_convert_rec re-converts against a clean destructor
        // stack.
        targets.destructor_stack = old_stack;
        return false;
      }

    // Mirror convert_block's unreachable guard: a code_return2t emits a
    // trailing unconditional goto (to the end-of-function target), after which
    // the block's destructors are dead code and convert_block skips them.
    // Reproduce the exact test so the emitted DEADs match byte-for-byte; for
    // the block/skip/assign/ expression/decl subset (no trailing goto) this is
    // always the else branch, identical to the prior unconditional unwind.
    if (
      !dest.instructions.empty() && dest.instructions.back().is_goto() &&
      is_true(dest.instructions.back().guard))
    {
      // unreachable -> skip destructors, exactly as convert_block does
    }
    else
      unwind_destructor_stack(block.end_location, old_stack.size(), dest);
    targets.destructor_stack = old_stack;
    mark_longjmp_block(context, dest, before, ++block_count);

    // Mirror the tail of convert(): a statement that emitted no instruction
    // leaves an empty program, which must carry a SKIP at the block location.
    // Only an (recursively) empty block reaches here; a skip always emits.
    if (dest.instructions.empty())
      dest.add_instruction(SKIP)->location = block.location;
    return true;
  }

  if (is_code_skip2t(code2))
  {
    goto_programt::targett t = dest.add_instruction(SKIP);
    t->location = to_code_skip2t(code2).location;
    // code_skip2t is only ever built with an empty type (migrate.cpp), so this
    // node equals convert_skip()'s migrate_expr(skip) result — reuse it here
    // instead of round-tripping.
    t->code = code2;
    return true;
  }

  if (is_code_assign2t(code2))
  {
    const code_assign2t &assign = to_code_assign2t(code2);

    // Every shape below that this handler does not emit natively is delegated
    // to convert_assign, which owns the side-effect lowering, the ternary peel
    // and the convert_assign_atomic dispatch. On the fallback path that same
    // function converted the statement anyway, so the instructions are
    // unchanged; delegating keeps the rest of the function native.
    auto delegate_to_legacy = [&]() {
      exprt op = migrate_expr_back(code2);
      restore_value_locations(
        op, effective_location(assign.location, inherited));
      convert(to_code(op), dest);
      return true;
    };

    if (has_sideeffect(assign.target) || is_if2t(assign.target))
      return delegate_to_legacy();

    // convert_assign()'s function-call special case (goto_convert.cpp)
    // dispatches a call-valued rhs straight to do_function_call(), bypassing
    // the atomic checks the generic path below applies — a call result
    // assigned to a C11 _Atomic lhs is NOT wrapped atomically in legacy
    // either, so this branch must not add an is_atomic_symbol(lhs) guard:
    // legacy itself doesn't apply one here. Delegate to the real
    // do_function_call() (not a reimplementation) so `has_next =
    // ESBMC_range_has_next_(...)` — the statement a desugared Python `for`
    // loop's preprocessor hoists the call into (see
    // docs/roadmap/spike-v1k-w1loc.md) — converts natively. Narrow slice:
    // callee and arguments must be side-effect-free *and* not top-level
    // ternaries — remove_sideeffects' own entry condition — so
    // do_function_call's calls on them are the no-ops we skip issuing;
    // convert_function's tmp_symbol/context rollback (above) still protects the
    // temp do_function_call allocates if a later statement in this body is
    // unsupported and forces a fallback.
    if (
      is_sideeffect2t(assign.source) &&
      to_sideeffect2t(assign.source).kind ==
        sideeffect2t::allockind::function_call)
    {
      if (options.get_bool_option("validate-violation-witness"))
        return delegate_to_legacy();

      const sideeffect2t &se = to_sideeffect2t(assign.source);
      if (has_sideeffect(se.operand) || is_ternary(se.operand))
        return delegate_to_legacy();
      for (const expr2tc &arg : se.arguments)
        if (has_sideeffect(arg) || is_ternary(arg))
          return delegate_to_legacy();

      exprt function_legacy = migrate_expr_back(se.operand);
      exprt::operandst args_legacy;
      for (const expr2tc &arg : se.arguments)
        args_legacy.push_back(migrate_expr_back(arg));

      exprt lhs = migrate_expr_back(assign.target);
      do_function_call(
        lhs, function_legacy, args_legacy, assign.location, dest);
      return true;
    }

    // convert_assign() collapses to a single ASSIGN instruction only when there
    // is nothing to lower: no side effect in either operand (so
    // goto_sideeffects never runs, and the value operand locations
    // restore_value_locations would stamp are dropped again by the final
    // migrate_expr anyway), the source is not a code-typed statement, and
    // neither side touches a C11 _Atomic object (which would take the
    // convert_assign_atomic path). Decide with the exact predicates
    // convert_assign uses, applied to the IREP2 operands; any
    // richer shape falls back so flag-on stays byte-identical to flag-off.
    //
    // A top-level ternary is the one non-side-effect shape remove_sideeffects
    // still enters (goto_sideeffects.cpp early-returns only on
    // `!has_side_effect(e) && e.id() != "if"`): under
    // --validate-violation-witness it lowers `c ? a : b` to a DECL/IF/GOTO
    // branch, which a single ASSIGN would not reproduce. Mirror that exact
    // entry condition so we fall back on it.
    if (
      has_sideeffect(assign.source) || is_if2t(assign.source) ||
      is_code_type(assign.source->type) ||
      is_atomic_symbol(assign.target, ns) || has_atomic_read(assign.source, ns))
      return delegate_to_legacy();

    // For side-effect-free operands the instruction convert_assign emits is
    // migrate_expr(code_assignt(lhs, rhs)) located at the statement — which
    // round-trips back to `code2` itself once the ternary stamping that
    // survives migrate_expr is applied. Emit it directly, no round-trip,
    // carrying the statement's own location, exactly as copy(new_assign,
    // ASSIGN) would.
    goto_programt::targett t = dest.add_instruction(ASSIGN);
    t->code = normalise_native_code(
      code2, effective_location(assign.location, inherited), ns);
    t->location = assign.location;
    return true;
  }

  if (is_code_expression2t(code2))
  {
    const code_expression2t &expr_stmt = to_code_expression2t(code2);

    // Reproduce convert_expression() (goto_convert.cpp) verbatim on its
    // emitting branches. A top-level ternary is peeled unconditionally into
    // convert_ifthenelse before remove_sideeffects runs, and a nil operand has
    // no native form; delegate the statement to convert_expression, which owns
    // both, rather than failing the walk.
    exprt op = migrate_expr_back(expr_stmt.operand);
    if (op.is_nil() || op.id() == "if")
    {
      exprt stmt = migrate_expr_back(code2);
      restore_value_locations(
        stmt, effective_location(expr_stmt.location, inherited));
      convert(to_code(stmt), dest);
      return true;
    }

    // convert_expression re-dispatches a code-typed operand, of any statement
    // kind, straight through the legacy convert(); do the same. The common
    // case is the --irep2-bodies round-trip lowering an expression-position
    // side_effect_exprt("cpp-throw") to its code form codet("cpp-throw")
    // (migrate.cpp), where convert()'s convert_throw owns the C++ stack unwind
    // and the throw-object side-effect lowering. The codet's own location
    // comes from migrate_expr_back; what the round-trip drops is the location
    // on its value operands. Run the same restore_value_locations pass the
    // legacy path applies to the round-tripped body: on that path the pass
    // reaches this operand with this statement's effective location.
    if (op.is_code())
    {
      restore_value_locations(
        op, effective_location(expr_stmt.location, inherited));
      convert(to_code(op), dest);
      return true;
    }

    if (has_side_effect(op))
    {
      // remove_sideeffects reads the location for each instruction it emits off
      // the operand being lowered, and IREP2 values carry none, so the operand
      // needs the same stamping restore_value_locations gave the legacy path --
      // with the same location, which is why `inherited` is threaded down: a
      // located statement inside an unlocated block is stamped by neither.
      const locationt &stamp =
        effective_location(expr_stmt.location, inherited);
      if (!stamp.get_file().empty())
        stamp_value_locations(op, stamp);

      restore_sideeffect_location(op, expr_stmt.location);

      // convert_expression hands a side-effecting operand to remove_sideeffects
      // with result_is_used false, then emits an OTHER only if anything is left
      // (a lowered assignment nils itself, so most shapes emit nothing here).
      // Call the inherited helper rather than reimplementing any of it, so each
      // sub-case -- convert_assign for `=`, remove_assignment's synthesized rhs
      // for `+=`, remove_pre/remove_post, do_function_call -- stays
      // byte-identical, including the temp symbols they allocate (rolled back
      // by convert_function if a later statement forces a fallback).
      remove_sideeffects(op, dest, false);
      if (op.is_not_nil())
      {
        code_expressiont other(op);
        other.location() = op.location();
        copy(other, OTHER, dest);
      }
      return true;
    }

    // The OTHER carries the statement location directly; without a usable one
    // the legacy path locates it differently, so hand the statement to
    // convert_expression rather than guess -- and delegate rather than fail the
    // walk, as the shapes above do. Python reaches this: a bare `print(expr)`
    // whose argument is compound arrives unlocated (esbmc/esbmc#4715, §30).
    if (expr_stmt.location.is_nil() || expr_stmt.location.get_file().empty())
    {
      exprt stmt = migrate_expr_back(code2);
      restore_value_locations(
        stmt, effective_location(expr_stmt.location, inherited));
      convert(to_code(stmt), dest);
      return true;
    }

    goto_programt::targett t = dest.add_instruction(OTHER);
    t->code = normalise_native_code(
      code2, effective_location(expr_stmt.location, inherited), ns);
    t->location = expr_stmt.location;
    return true;
  }

  if (is_code_decl2t(code2))
  {
    const code_decl2t &decl = to_code_decl2t(code2);

    symbolt *s = context.find_symbol(decl.value);
    if (s == nullptr)
    {
      log_error("decl of `{}' has no symbol", id2string(decl.value));
      abort();
    }

    auto delegate_to_legacy = [&]() {
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(decl.location, inherited));
      convert(to_code(op), dest);
      return true;
    };

    // Delegate the convert_decl shapes this handler does not reproduce
    // natively:
    //  - a static-lifetime or code-typed symbol is a no-op SKIP,
    //  - an array type may be a VLA needing rewrite_vla_decl / a dynamic-size
    //    generator — exclude all arrays conservatively,
    //  - a pointer to an array may point to a VLA, whose bounds convert_decl
    //    checks.
    // A destructible type or an initializer needing lowering is delegated the
    // same way just below; everything else is convert_decl's plain path
    // (a DECL, an optional side-effect-free ASSIGN, and one scope-exit
    // code_dead) reproduced natively after that.
    if (s->static_lifetime || decl_needs_legacy_type(s->get_type()))
      return delegate_to_legacy();

    exprt initializer = is_nil_expr(decl.init) ? static_cast<exprt>(nil_exprt())
                                               : migrate_expr_back(decl.init);

    // convert_decl handles two shapes the plain native path below does not: a
    // type with a destructor (it pushes a scope-exit destructor FUNCTION_CALL
    // in addition to the code_dead) and an initializer it lowers specially -- a
    // temporary_object constructing in place / a call returning by value, plus
    // any side effect and its full-expression temporary drain, and a top-level
    // ternary (which remove_sideeffects lowers to a DECL/IF/GOTO branch under
    // --validate-violation-witness). Delegate those to the legacy convert()
    // rather than fall back the whole function: convert_decl emits the DECL,
    // lowers the initializer and pushes the scope-exit entries (code_dead, and
    // the destructor for a destructible type) onto targets.destructor_stack,
    // which the native block handler unwinds at scope exit exactly as
    // convert_block does. Any temps it allocates and any gotos/labels an
    // initializer registers in `targets` are covered by convert_function's
    // snapshot/restore on a later fallback. Restore the initializer's
    // value-operand locations first, as the legacy body round-trip does.
    // A top-level temporary_object is itself a side effect, so has_side_effect
    // already subsumes it (as the assign handler above relies on); only the
    // side-effect-free top-level ternary needs the extra id() == "if" test.
    code_function_callt destructor;
    const bool needs_convert_decl =
      get_destructor(ns, s->get_type(), destructor) ||
      (initializer.is_not_nil() &&
       (has_side_effect(initializer) || initializer.id() == "if"));
    if (needs_convert_decl)
      return delegate_to_legacy();

    // Emit exactly as convert_decl does: copy() migrates the freshly-built
    // legacy node, so the DECL/ASSIGN instructions match byte-for-byte. Build
    // the DECL/ASSIGN symbol from the decl operand type
    // (migrate_type_back(decl.type), what convert_decl uses via
    // new_code.op0()); the scope-exit code_dead uses the symbol-table type
    // (s->get_type()), also matching convert_decl — the two sources coincide
    // today but are kept distinct so a stale symbol-table type cannot silently
    // diverge the DECL bytes.
    const symbol_exprt var(s->id, migrate_type_back(decl.type));

    code_declt decl_code(var);
    decl_code.location() = decl.location;
    copy(decl_code, DECL, dest);

    if (initializer.is_not_nil())
    {
      code_assignt assign(var, initializer);
      // Nil stays nil: convert_decl_initializer reads it via a const codet.
      assign.location() = decl.location;
      copy(assign, ASSIGN, dest);
    }

    end_lifetime_with_scope(symbol_exprt(s->id, s->get_type()), decl.location);
    return true;
  }

  if (is_code_return2t(code2))
  {
    const code_return2t &ret = to_code_return2t(code2);

    // convert_return (goto_convert.cpp) emits, for the plain case, a RETURN
    // instruction (only when the function returns a value) followed by an
    // unconditional GOTO to the end-of-function target. Reproduce that exactly,
    // and delegate every shape convert_return transforms, deciding with the
    // same predicates on a throwaway legacy view of the return value:
    //  - a side-effect value (remove_sideeffects lowers it into extra instrs),
    //  - a cpp-throw return value (converted as a statement, no RETURN),
    //  - a top-level ternary (remove_sideeffects lowers `c ? a : b`),
    //  - a missing value in a value-returning function (nondet replacement),
    //  - a value returned from a void function (a diagnostic convert_return
    //    emits; C/C++ reject that shape, Solidity does not).
    // When the destructor stack holds a destructor FUNCTION_CALL,
    // convert_return runs an unwind-before-RETURN (C++ [stmt.return]: capture
    // the value into a temp, run the destructors, then return the temp; a
    // constant value takes a simpler sub-path). Reproducing that natively would
    // allocate a $tmp::tmp$ temp from the shared tmp_symbol counter -- the
    // byte-identity hazard this dispatcher avoids -- so delegate the whole
    // return statement to the legacy convert()/convert_return rather than fall
    // back the entire function. convert_return leaves the destructor stack
    // unchanged (its unwind is non-destructive and any return-temp entries are
    // resized away) and emits a trailing unconditional goto, so the enclosing
    // block handler's unreachable guard skips the scope-exit unwind and no
    // destructor runs twice. Any temp it allocates is covered by
    // convert_function's snapshot/restore on a later fallback; restore the
    // value-operand locations first as the legacy body round-trip does.
    auto delegate_to_legacy = [&]() {
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(ret.location, inherited));
      convert(to_code(op), dest);
      return true;
    };

    for (const codet &d : targets.destructor_stack)
      if (d.get_statement() == "function_call")
        return delegate_to_legacy();

    exprt val = is_nil_expr(ret.operand) ? static_cast<exprt>(nil_exprt())
                                         : migrate_expr_back(ret.operand);
    if (
      val.is_not_nil() &&
      (has_side_effect(val) || val.is_code() || val.id() == "if"))
      return delegate_to_legacy();

    if (targets.has_return_value)
    {
      // convert_return replaces a missing value with nondet
      if (val.is_nil())
        return delegate_to_legacy();
      // The RETURN instruction convert_return emits is
      // migrate_expr(code_returnt) located at the statement, which round-trips
      // to code2 itself once the ternary stamping is applied. Emit it directly,
      // exactly as the assign/expression handlers do.
      goto_programt::targett r = dest.add_instruction();
      r->make_return();
      r->code = normalise_native_code(
        code2, effective_location(ret.location, inherited), ns);
      r->location = emitted_location(ret.location);
    }
    else if (val.is_not_nil() && val.type().id() != "empty")
      return delegate_to_legacy();

    goto_programt::targett g = dest.add_instruction();
    g->make_goto(targets.return_target, gen_true_expr());
    g->location = emitted_location(ret.location);
    return true;
  }

  if (is_code_ifthenelse2t(code2))
  {
    const code_ifthenelse2t &ite = to_code_ifthenelse2t(code2);

    // A side-effecting guard needs remove_sideeffects (goto_convert.cpp),
    // which this kind doesn't reproduce; the condition-coverage options
    // suppress that call regardless, so delegate on those too. Delegating the
    // whole if-statement to convert_ifthenelse (rather than failing the walk)
    // keeps the statements around it native; the branches convert legacy-side,
    // and any labels/cases/temps they register ride the shared `targets` and
    // convert_function's snapshot exactly as the try/catch delegation does.
    if (
      has_sideeffect(ite.cond) || is_ternary(ite.cond) ||
      condition_coverage_enabled(options))
    {
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(ite.location, inherited));
      convert(to_code(op), dest);
      return true;
    }

    // A branch that does not convert natively, or that leaks a scope-exit
    // code_dead (a non-block branch such as `if (c) int x = 1;` has no
    // enclosing block to unwind it), is delegated to convert_ifthenelse rather
    // than failing the walk. The partial native attempt may already have
    // allocated temps from the shared tmp_symbol counter, so roll that back
    // first -- exactly as convert_function does on a whole-function fallback --
    // or the delegated conversion numbers its temps from where the abandoned
    // attempt left off and the output stops being byte-identical.
    unsigned tmp_before = tmp_symbol.counter;
    irep_idt ctx_before = context.mark();
    targetst targets_before = targets;
    auto delegate_to_legacy = [&]() {
      tmp_symbol.counter = tmp_before;
      context.erase_since(ctx_before);
      targets = targets_before;
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(ite.location, inherited));
      convert(to_code(op), dest);
      return true;
    };

    bool has_else = !is_nil_expr(ite.else_case);

    destructor_stackt stack_before_then = targets.destructor_stack;
    goto_programt tmp_op1;
    if (!convert_native_rec(
          ite.then_case, tmp_op1, effective_location(ite.location, inherited)))
      return delegate_to_legacy();
    if (targets.destructor_stack.size() != stack_before_then.size())
      return delegate_to_legacy();

    goto_programt tmp_op2;
    if (has_else)
    {
      destructor_stackt stack_before_else = targets.destructor_stack;
      if (!convert_native_rec(
            ite.else_case,
            tmp_op2,
            effective_location(ite.location, inherited)))
        return delegate_to_legacy();
      if (targets.destructor_stack.size() != stack_before_else.size())
        return delegate_to_legacy();
    }

    const locationt &location = ite.location;
    const expr2tc cond = normalise_native_code(ite.cond, location, ns);

    // generate_ifthenelse (goto_convert.cpp) folds a branch that reduces to a
    // lone `assert(false)` directly into the guard instead of emitting the
    // general shape below. --validate-violation-witness disables the fold
    // because witness branching waypoints need the conditional GOTO to steer
    // the path, so the general shape is correct under that flag.
    if (!options.get_bool_option("validate-violation-witness"))
    {
      switch (fold_assert_branches(tmp_op1, tmp_op2, cond, dest))
      {
      case assert_foldt::emitted:
        return true;
      case assert_foldt::defer:
        return delegate_to_legacy();
      case assert_foldt::none:
        break;
      }
    }

    // convert() appends a SKIP for a statement that emits nothing, so legacy
    // never sees an empty branch and asserts as much before reading the
    // then-branch's last location; convert_native_rec guarantees that only for
    // a block, so the useless-branch and branch-flip shapes generate_ifthenelse
    // has for an empty branch stay legacy-side. The else-branch needs the same
    // guard: an empty one makes instructions.begin() == end(), i.e. a GOTO
    // whose target has no target_number, which trips compute_target_numbers.
    // `assert` under --no-assertions is the one native kind that emits nothing.
    if (
      tmp_op1.instructions.empty() ||
      (has_else && tmp_op2.instructions.empty()))
      return delegate_to_legacy();

    // v: if(!c) goto y/z; w: P; x: goto z; (else only) y: Q; (else only) z: ;
    goto_programt tmp_z;
    goto_programt::targett z = tmp_z.add_instruction();
    z->make_skip();
    z->location = location;

    goto_programt tmp_y;
    goto_programt::targett y;
    if (has_else)
    {
      tmp_y.swap(tmp_op2);
      y = tmp_y.instructions.begin();
    }

    goto_programt tmp_v;
    goto_programt::targett v = tmp_v.add_instruction();
    v->make_goto(has_else ? y : z, not2tc(cond));
    v->location = location;

    goto_programt tmp_w;
    tmp_w.swap(tmp_op1);

    goto_programt tmp_x;
    if (has_else)
    {
      goto_programt::targett x = tmp_x.add_instruction();
      x->make_goto(z);
      x->location = tmp_w.instructions.back().location;
    }

    dest.destructive_append(tmp_v);
    dest.destructive_append(tmp_w);
    if (has_else)
    {
      dest.destructive_append(tmp_x);
      dest.destructive_append(tmp_y);
    }
    dest.destructive_append(tmp_z);
    return true;
  }

  if (is_code_while2t(code2))
  {
    const code_while2t &w = to_code_while2t(code2);
    const locationt &location = w.location;

    // Snapshot before anything is lowered: a side-effecting condition already
    // allocates temps through generate_conditional_branch, so a snapshot taken
    // after it would leave those in place and the delegated convert_while would
    // number its own temps one past them.
    unsigned tmp_before = tmp_symbol.counter;
    irep_idt ctx_before = context.mark();
    targetst targets_before = targets;

    // convert_while saves/restores the break/continue targets around the
    // body regardless of whether the body ends up using them; do the same so
    // the code_break2t/code_continue2t arms below (which read
    // targets.break_target/break_stack_size etc.) resolve to this loop's
    // targets for anything in the body, and a nested loop's own
    // set_break/set_continue correctly shadows them for its own body.
    break_continue_targetst old_break_continue(targets);

    //    while(c) P;
    //--------------------
    // v: if(!c) goto z0;
    //    DEADs of c's temporaries
    // x: P;
    // y: goto v;          <-- continue target
    // z0: DEADs of c's temporaries
    // z: ;                <-- break target
    goto_programt tmp_z;
    goto_programt::targett z = tmp_z.add_instruction();
    z->make_skip();
    z->location = location;

    goto_programt tmp_branch;
    if (has_sideeffect(w.cond))
    {
      // convert_while (goto_convert.cpp) builds this branch via the
      // shared generate_conditional_branch helper, which itself decomposes
      // &&/||/not and calls remove_sideeffects() at the leaf. Delegate to
      // that helper verbatim instead of reimplementing it, so a direct call
      // in the condition (`while (has_more()) ...`) gets identical
      // temp-symbol numbering to the legacy path (the per-function
      // tmp_symbol counter is rolled back on a later fallback — see the
      // rollback note in convert_function, above). Note this is NOT what a
      // desugared Python `for`/`while <call>` loop produces: the
      // preprocessor always rewrites those into an explicit `while True: if
      // not <call>(): break` before goto_convert ever sees them (confirmed
      // empirically — see docs/roadmap/spike-v1k-w1loc.md), so this path is
      // reached by a C/C++ `while` whose condition is directly a call.
      // generate_conditional_branch/remove_sideeffects read the location for
      // each instruction they emit off the *operand* being lowered, not off the
      // statement. IREP2 value expressions carry no location, so the
      // back-migrated condition arrives unlocated and those instructions come
      // out unlocated too; the legacy path avoids this because
      // restore_value_locations has already pushed the enclosing statement's
      // location onto the round-tripped body's value operands. Do the same with
      // the same helper, so the decrement `while (t--)` lowers to stays located
      // (instruction locations gate --condition-coverage and witness matching).
      exprt cond_legacy = migrate_expr_back(w.cond);
      const locationt &stamp = effective_location(w.location, inherited);
      if (!stamp.get_file().empty())
        stamp_value_locations(cond_legacy, stamp);
      const std::size_t stack_size = targets.destructor_stack.size();
      generate_conditional_branch(
        boolean_negate(cond_legacy), z, location, tmp_branch);
      kill_condition_temporaries(stack_size, location, tmp_branch, tmp_z);
    }
    else
    {
      goto_programt::targett t = tmp_branch.add_instruction();
      t->make_goto(z, not2tc(normalise_native_code(w.cond, location, ns)));
      t->location = location;
    }
    goto_programt::targett v = tmp_branch.instructions.begin();
    const bool operand = v->location.is_short_circuit_operand();
    v->location = location;
    v->location.set_short_circuit_operand(operand);

    goto_programt tmp_y;
    goto_programt::targett y = tmp_y.add_instruction();

    targets.set_break(z);
    targets.set_continue(y);

    // Same defensive check as the if/else branches: a body that isn't itself
    // a code_block2t could in principle leak a scope-exit code_dead with no
    // enclosing block to unwind it. Either way the whole loop is delegated to
    // convert_while rather than failing the enclosing walk -- rolling back what
    // the abandoned attempt allocated first, or the delegated conversion
    // numbers its temps from where that attempt stopped.
    destructor_stackt stack_before_body = targets.destructor_stack;
    goto_programt tmp_x;
    bool body_ok = convert_native_rec(
      w.body, tmp_x, effective_location(w.location, inherited));

    old_break_continue.restore(targets);

    if (!body_ok || targets.destructor_stack.size() != stack_before_body.size())
    {
      tmp_symbol.counter = tmp_before;
      context.erase_since(ctx_before);
      targets = std::move(targets_before);
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(w.location, inherited));
      convert(to_code(op), dest);
      return true;
    }

    y->make_goto(v);
    y->guard = gen_true_expr();
    y->location = location;
    // pragma_unroll_count defaults to 0 both here and on a fresh instruction
    // (see goto_program.h), so an unconditional assignment is the exact
    // equivalent of convert_while's `if (!"#pragma_unroll".empty()) ...` —
    // absent and explicit-zero are indistinguishable either way.
    y->pragma_unroll_count = w.pragma_unroll_count;

    dest.destructive_append(tmp_branch);
    dest.destructive_append(tmp_x);
    dest.destructive_append(tmp_y);
    dest.destructive_append(tmp_z);
    return true;
  }

  if (is_code_dowhile2t(code2))
  {
    const code_dowhile2t &dw = to_code_dowhile2t(code2);

    const locationt &here = effective_location(dw.location, inherited);

    // A body that does not convert natively, or an empty or scope-leaking one,
    // delegates the loop to convert_dowhile, as the while arm does.
    unsigned tmp_before = tmp_symbol.counter;
    irep_idt ctx_before = context.mark();
    targetst targets_before = targets;

    // convert_dowhile lowers the condition with remove_sideeffects before it
    // saves the break/continue targets, and makes the first instruction that
    // emits the continue target. Keep both: the lowering may allocate from the
    // shared tmp_symbol counter, whose numbering is observable.
    goto_programt sideeffects;
    expr2tc guard = normalise_native_code(dw.cond, here, ns);
    if (has_sideeffect(dw.cond) || is_ternary(dw.cond))
    {
      exprt cond = migrate_expr_back(dw.cond);
      if (!here.get_file().empty())
        stamp_value_locations(cond, here);
      remove_condition_sideeffects(cond, sideeffects);
      migrate_expr(cond, guard);
    }

    break_continue_targetst old_break_continue(targets);

    //    do P while(c);
    //--------------------
    // w: P;
    // x: sideeffects in c  <-- continue target, collapsing onto y when empty
    // y: if(c) goto w;
    // z: ;                 <-- break target
    goto_programt tmp_y;
    goto_programt::targett y = tmp_y.add_instruction();

    goto_programt tmp_z;
    goto_programt::targett z = tmp_z.add_instruction();
    z->make_skip();
    z->location = dw.location;

    targets.set_break(z);
    targets.set_continue(
      sideeffects.instructions.empty() ? y : sideeffects.instructions.begin());

    // As in the if/while arms: a body that is not itself a code_block2t could
    // leak a scope-exit code_dead with no enclosing block to unwind it.
    destructor_stackt stack_before_body = targets.destructor_stack;
    goto_programt tmp_w;
    bool body_ok = convert_native_rec(dw.body, tmp_w, here);

    old_break_continue.restore(targets);

    // convert_dowhile takes `w` as tmp_w.instructions.begin(); every kind
    // supported so far emits at least one instruction per statement, but an
    // empty body would make that target dangling rather than merely wrong.
    if (
      !body_ok || tmp_w.instructions.empty() ||
      targets.destructor_stack.size() != stack_before_body.size())
    {
      tmp_symbol.counter = tmp_before;
      context.erase_since(ctx_before);
      targets = std::move(targets_before);
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, here);
      convert(to_code(op), dest);
      return true;
    }

    y->make_goto(tmp_w.instructions.begin());
    y->guard = guard;
    // convert_dowhile reads the condition's location off the operand
    // (code.op0().find_location()), which restore_value_locations has stamped
    // with the governing statement location on the legacy path -- except where
    // the operand already carries one, which stamp_value_locations leaves
    // alone. `if2t` is the only value kind that does (irep2_expr.h:786), so a
    // ternary condition reports the `?` column, not the statement's. Where the
    // top-down walk skips an unlocated subtree the operand stays location-less
    // and find_location() reports the *nil* irep — distinct from a
    // default-constructed, empty-id locationt (the nil-vs-empty distinction of
    // #6176), so reproduce that explicitly too.
    if (is_ternary(dw.cond) && to_if2t(dw.cond).location.is_not_nil())
      y->location = to_if2t(dw.cond).location;
    else
      y->location = here.get_file().empty()
                      ? static_cast<const locationt &>(get_nil_irep())
                      : here;
    y->pragma_unroll_count = dw.pragma_unroll_count;

    dest.destructive_append(tmp_w);
    dest.destructive_append(sideeffects);
    dest.destructive_append(tmp_y);
    dest.destructive_append(tmp_z);
    return true;
  }

  if (is_code_for2t(code2))
  {
    const code_for2t &f = to_code_for2t(code2);

    // Every frontend gives `for(;;)` a true condition. convert_for would
    // migrate a nil one into an `IF !nil` guard that later passes dereference
    // (docs/roadmap/frontends-to-irep2.md §85).
    if (is_nil_expr(f.cond))
    {
      log_error("for without condition");
      abort();
    }

    const locationt &here = effective_location(f.location, inherited);
    // As for the while body: any sub-conversion that fails delegates the whole
    // loop to convert_for, after rolling back what the abandoned attempt
    // allocated from the shared tmp_symbol counter.
    unsigned tmp_before = tmp_symbol.counter;
    irep_idt ctx_before = context.mark();
    targetst targets_before = targets;
    destructor_stackt stack_before = targets.destructor_stack;

    //    for(A; c; B) P;
    //--------------------
    //    A;
    // u: sideeffects in c  <-- back-edge target, collapsing onto v when empty
    // v: if(!c) goto z0;
    //    DEADs of c's temporaries
    // w: P;
    // x: B;                <-- continue target
    // y: goto u;
    // z0: DEADs of c's temporaries
    // z: ;                 <-- break target

    // convert_for emits the init straight into dest, before it saves the
    // break/continue targets, and leaves any scope-exit code_dead a
    // declaration pushes for the enclosing block to unwind.
    if (!is_nil_expr(f.init) && !convert_native_rec(f.init, dest, here))
    {
      targets.destructor_stack = stack_before;
      return false;
    }

    // convert_for lowers the condition before it saves the break/continue
    // targets and before it converts the iteration statement; the lowering may
    // allocate from the shared tmp_symbol counter, whose numbering is
    // observable, so the order is kept.
    goto_programt sideeffects;
    expr2tc guard = normalise_native_code(f.cond, here, ns);
    const std::size_t stack_size = targets.destructor_stack.size();
    if (has_sideeffect(f.cond) || is_ternary(f.cond))
    {
      exprt cond = migrate_expr_back(f.cond);
      if (!here.get_file().empty())
        stamp_value_locations(cond, here);
      remove_condition_sideeffects(cond, sideeffects);
      migrate_expr(cond, guard);
    }

    break_continue_targetst old_break_continue(targets);

    goto_programt tmp_v;
    goto_programt::targett v = tmp_v.add_instruction();

    goto_programt tmp_z;
    goto_programt::targett z = tmp_z.add_instruction(SKIP);
    z->location = f.location;

    // before B is converted, which pushes its own temporaries
    v->make_goto(z);
    kill_condition_temporaries(stack_size, f.location, tmp_v, tmp_z);

    // convert_for converts the iteration statement *before* the body and
    // before installing the loop targets. Keep that order: both may allocate
    // from the shared tmp_symbol counter, and the numbering is observable.
    // A missing iteration statement still emits a SKIP (which is what the
    // continue target then points at), not nothing.
    //
    // Scope-exit state the iteration leaks is *not* a reason to bail: like the
    // init above, convert_for leaves it for the enclosing block to unwind and
    // never restores it itself. A call with a side-effecting argument leaks one
    // -- remove_sideeffects' temp is declared, and convert_decl pushes its
    // code_dead -- which is the only shape in the C/C++ corpus that reached
    // this fallback (esbmc/esbmc#4715, docs §28).
    goto_programt tmp_x;
    bool iter_ok = true;
    if (is_nil_expr(f.iter))
    {
      tmp_x.add_instruction(SKIP);
      tmp_x.instructions.back().location = f.location;
    }
    else
      iter_ok = convert_native_full_expression(f.iter, tmp_x, here);

    if (!iter_ok || tmp_x.instructions.empty())
    {
      // Delegate the whole loop rather than failing the walk, as the body leg
      // below does; the surrounding statements stay native either way.
      tmp_symbol.counter = tmp_before;
      context.erase_since(ctx_before);
      targets = std::move(targets_before);
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(f.location, inherited));
      convert(to_code(op), dest);
      return true;
    }

    targets.set_break(z);
    targets.set_continue(tmp_x.instructions.begin());

    v->guard = not2tc(guard);
    v->location = f.location;

    destructor_stackt stack_before_body = targets.destructor_stack;
    goto_programt tmp_w;
    bool body_ok = convert_native_rec(f.body, tmp_w, here);

    old_break_continue.restore(targets);

    if (!body_ok || targets.destructor_stack.size() != stack_before_body.size())
    {
      tmp_symbol.counter = tmp_before;
      context.erase_since(ctx_before);
      targets = std::move(targets_before);
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(f.location, inherited));
      convert(to_code(op), dest);
      return true;
    }

    goto_programt tmp_y;
    goto_programt::targett y = tmp_y.add_instruction();
    y->make_goto(
      sideeffects.instructions.empty() ? v : sideeffects.instructions.begin());
    y->guard = gen_true_expr();
    y->location = f.location;
    y->pragma_unroll_count = f.pragma_unroll_count;

    dest.destructive_append(sideeffects);
    dest.destructive_append(tmp_v);
    dest.destructive_append(tmp_w);
    dest.destructive_append(tmp_x);
    dest.destructive_append(tmp_y);
    dest.destructive_append(tmp_z);
    return true;
  }

  if (is_code_switch2t(code2))
  {
    const code_switch2t &sw = to_code_switch2t(code2);

    const locationt &here = effective_location(sw.location, inherited);

    //    switch(v) { case x: Px; case y: Py; default: Pd; }
    // --------------------
    //    <LOCATION>          <-- the switch statement itself
    //    sideeffects in v
    //    if(v==x) goto X;
    //    if(v==y) goto Y;
    //    goto d;
    // X: Px;
    // Y: Py;
    // d: Pd;
    // z: ;                   <-- break target, and default when there is none

    // A body that does not convert natively, or leaks a scope-exit entry,
    // delegates the switch to convert_switch, as the do-while arm does.
    unsigned tmp_before = tmp_symbol.counter;
    irep_idt ctx_before = context.mark();
    targetst targets_before = targets;

    // convert_switch lowers the value with remove_sideeffects before it saves
    // the break/default/case targets, and the guards then compare against the
    // *lowered* value. Keep both: the lowering may allocate from the shared
    // tmp_symbol counter, whose numbering is observable.
    exprt argument = migrate_expr_back(sw.value);
    goto_programt sideeffects;
    if (has_sideeffect(sw.value) || is_ternary(sw.value))
    {
      if (!here.get_file().empty())
        stamp_value_locations(argument, here);
      remove_condition_sideeffects(argument, sideeffects);
    }

    break_switch_targetst old_targets(targets);
    destructor_stackt stack_before = targets.destructor_stack;

    goto_programt tmp_z;
    goto_programt::targett z = tmp_z.add_instruction(SKIP);
    z->location = sw.location;

    // convert_switch clears `cases` but deliberately not `cases_map`; both are
    // saved and restored by old_targets, so a nested switch behaves as it does
    // on the legacy path.
    targets.set_break(z);
    targets.set_default(z);
    targets.cases.clear();
    targets.case_stacks.clear();

    goto_programt tmp;
    bool body_ok = convert_native_rec(sw.body, tmp, here);

    if (!body_ok || targets.destructor_stack.size() != stack_before.size())
    {
      tmp_symbol.counter = tmp_before;
      context.erase_since(ctx_before);
      targets = std::move(targets_before);
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, here);
      convert(to_code(op), dest);
      return true;
    }

    goto_programt tmp_cases, stubs;
    for (auto &it : targets.cases)
    {
      exprt guard_expr;
      case_guard(argument, it.second, guard_expr);

      goto_programt::targett x = tmp_cases.add_instruction();
      x->make_goto(
        case_entry(it.first, stack_before.size(), sw.location, stubs));
      migrate_expr(guard_expr, x->guard);
      x->location = sw.location;
      if (
        options.get_bool_option("validate-violation-witness") ||
        options.get_option("witness-output-yaml") != "")
        for (const auto &op : it.second)
        {
          BigInt val;
          if (!to_integer(op.id() == "case_range" ? op.op0() : op, val))
            x->switch_case_ids.push_back(integer2string(val));
        }
    }

    evaluate_unguarded_switch_value(argument, sw.location, tmp_cases);

    goto_programt::targett d_jump = tmp_cases.add_instruction();
    d_jump->make_goto(case_entry(
      targets.default_target, stack_before.size(), sw.location, stubs));
    d_jump->location = targets.default_target->location;

    dest.add_instruction()->make_location(sw.location);
    dest.destructive_append(sideeffects);
    dest.destructive_append(tmp_cases);
    dest.destructive_append(stubs);
    dest.destructive_append(tmp);
    dest.destructive_append(tmp_z);

    old_targets.restore(targets);
    return true;
  }

  if (is_code_switch_case2t(code2))
  {
    const code_switch_case2t &sc = to_code_switch_case2t(code2);

    const destructor_stackt stack = targets.destructor_stack;
    goto_programt tmp;
    if (!convert_native_full_expression(
          sc.code, tmp, effective_location(sc.location, inherited)))
      return false;

    ensure_nonempty(tmp, sc.code);

    goto_programt::targett target = tmp.insert(tmp.instructions.begin());
    target->make_skip();
    target->location = statement_location(sc.code);
    dest.destructive_append(tmp);
    targets.case_stacks[target] = stack;

    if (sc.is_default)
    {
      targets.set_default(target);
      return true;
    }

    // Consecutive labels on one statement (`case 1: case 2: P;`) share a
    // target, so the arm accumulates its case operands into one entry.
    cases_mapt::iterator entry = targets.cases_map.find(target);
    if (entry == targets.cases_map.end())
    {
      targets.cases.emplace_back(target, caset());
      entry =
        targets.cases_map.insert(std::make_pair(target, --targets.cases.end()))
          .first;
    }
    entry->second->second.push_back(case_label(
      migrate_expr_back(sc.case_op), migrate_expr_back(sc.case_op_hi)));
    return true;
  }

  if (is_code_break2t(code2))
  {
    const code_break2t &b = to_code_break2t(code2);

    if (!targets.break_set)
    {
      log_error("break without target");
      abort();
    }

    // unwind_destructor_stack emits the exit DEADs into `dest` then restores
    // targets.destructor_stack to its pre-call state — a break is one exit
    // path among several, so the entries stay live for the rest of the
    // block's normal flow. The inherited goto_convertt method already does
    // this exactly; no reimplementation needed.
    unwind_destructor_stack(b.location, targets.break_stack_size, dest);

    goto_programt::targett t = dest.add_instruction();
    t->make_goto(targets.break_target);
    t->location = b.location;
    return true;
  }

  if (is_code_continue2t(code2))
  {
    const code_continue2t &c = to_code_continue2t(code2);

    if (!targets.continue_set)
    {
      log_error("continue without target");
      abort();
    }

    unwind_destructor_stack(c.location, targets.continue_stack_size, dest);

    goto_programt::targett t = dest.add_instruction();
    t->make_goto(targets.continue_target);
    t->location = c.location;
    return true;
  }

  if (is_code_assert2t(code2))
  {
    const code_assert2t &a = to_code_assert2t(code2);

    // convert_assert (goto_convert.cpp) hands the guard to remove_sideeffects,
    // which owns the temp-symbol machinery this dispatcher does not reproduce.
    // Delegate the statement rather than failing the walk, so the rest of the
    // body stays native. The `is_ternary` disjunct mirrors remove_sideeffects'
    // own entry condition, which every arm whose legacy counterpart calls it
    // unconditionally has to carry: a top-level ternary is entered even with no
    // side effect, and under --validate-violation-witness it lowers to
    // DECL/IF/GOTO so the `?` column reaches the branching waypoint.
    if (has_sideeffect(a.guard) || is_ternary(a.guard))
    {
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(a.location, inherited));
      convert(to_code(op), dest);
      return true;
    }

    const expr2tc guard = normalise_native_code(
      a.guard, effective_location(a.location, inherited), ns);

    // Match convert_assert, which removes side effects (a no-op here) and
    // emits the ASSERT only when emits_assert says so.
    if (emits_assert(a.location))
    {
      goto_programt::targett t = dest.add_instruction(ASSERT);
      t->guard = guard;
      t->location = a.location;
      t->location.property("assertion");
      t->location.user_provided(true);
    }
    assume_if_ends_path(guard, a.location, dest);
    return true;
  }

  if (is_code_assume2t(code2))
  {
    const code_assume2t &a = to_code_assume2t(code2);

    // Same delegation and the same remove_sideeffects entry condition as the
    // assert arm above.
    if (has_sideeffect(a.guard) || is_ternary(a.guard))
    {
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(a.location, inherited));
      convert(to_code(op), dest);
      return true;
    }

    goto_programt::targett t = dest.add_instruction(ASSUME);
    t->guard = normalise_native_code(
      a.guard, effective_location(a.location, inherited), ns);
    t->location = a.location;
    return true;
  }

  if (is_code_function_call2t(code2))
  {
    const code_function_call2t &f = to_code_function_call2t(code2);

    auto delegate_to_legacy = [&]() {
      exprt op = migrate_expr_back(code2);
      restore_value_locations(op, effective_location(f.location, inherited));
      convert(to_code(op), dest);
      return true;
    };

    // Native slice: a bare "foo();" statement (return value unused, so no
    // do_function_call temp-symbol machinery is ever entered) calling a
    // plain named symbol (not the dereference/if/typecast-callee shapes
    // do_function_call dispatches separately) with side-effect-free
    // arguments (so its remove_sideeffects preamble is a no-op). Everything
    // else is delegated to convert_function_call, which owns the temp-symbol
    // machinery and every builtin name do_function_call_symbol special-cases
    // (assume/assert/loop_invariant/etc.) — those are reached only when the
    // callee symbol has no body, the same condition this handler excludes on
    // below. Any temp it allocates is covered by convert_function's
    // snapshot/restore, exactly as for the return and declaration handlers.
    if (!is_nil_expr(f.ret) || !is_symbol2t(f.function))
      return delegate_to_legacy();

    for (const expr2tc &arg : f.operands)
      if (has_sideeffect(arg) || is_ternary(arg))
        return delegate_to_legacy();

    const symbol2t &fsym = to_symbol2t(f.function);
    symbolt *s = context.find_symbol(fsym.thename);
    if (!s || !is_code_type(migrate_symbol_type(*s)))
      return delegate_to_legacy();

    bool skip_body =
      options.get_bool_option("enable-unreachability-intrinsic") &&
      (s->name == "reach_error" || s->name == "__VERIFIER_error");
    if (s->get_value().is_nil() || !s->get_value().has_operands() || skip_body)
      return delegate_to_legacy();

    goto_programt::targett t = dest.add_instruction();
    t->make_function_call(normalise_native_code(
      code2, effective_location(f.location, inherited), ns));
    t->location = f.location;
    record_exception_unwind(*t);
    return true;
  }

  if (is_code_goto2t(code2))
  {
    const code_goto2t &g = to_code_goto2t(code2);

    // convert_goto stores migrate_expr(code) -- which round-trips back to
    // code2 -- and defers the target to finish_gotos, recording the destructor
    // stack as it stands here so the jump can unwind down to the label's depth.
    // try_convert_body_native already calls finish_gotos over the native
    // program, and both paths resolve against the same targets.labels, so a
    // native goto/label pair resolves exactly as the legacy one does.
    goto_programt::targett t = dest.add_instruction();
    t->make_goto();
    t->location = g.location;
    t->code = code2;
    targets.gotos.emplace_back(t, targets.destructor_stack);
    return true;
  }

  if (is_code_label2t(code2))
  {
    const code_label2t &l = to_code_label2t(code2);

    goto_programt tmp;
    if (!convert_native_full_expression(
          l.code, tmp, effective_location(l.location, inherited)))
      return false;

    // convert_label turns a label matching --error-label into an ASSERT(false)
    // carrying property/comment/user_provided metadata, and makes *that* the
    // label's target so a goto to it lands on the assertion. The label
    // statement's own location is read through codet's const accessor, so a nil
    // one stays nil -- unlike the RETURN case, no empty is materialised.
    const std::string &error_label = options.get_option("error-label");
    goto_programt::targett target;
    if (!error_label.empty() && id2string(l.label) == error_label)
    {
      target = dest.add_instruction(ASSERT);
      target->guard = gen_false_expr();
      target->location = l.location;
      target->location.property("error label");
      target->location.comment("error label");
      target->location.user_provided(true);
      dest.destructive_append(tmp);
    }
    else
    {
      // On the error-label branch above the assertion is the target, so an
      // empty tmp is fine there; here the label needs an instruction to sit on.
      ensure_nonempty(tmp, l.code);

      target = tmp.instructions.begin();
      dest.destructive_append(tmp);
    }

    targets.labels.insert({l.label, {target, targets.destructor_stack}});
    target->labels.push_front(l.label);
    return true;
  }

  if (is_code_cpp_throw2t(code2))
  {
    const code_cpp_throw2t &t = to_code_cpp_throw2t(code2);

    // Jimple emits a throw unwrapped (jimple_statement.cpp:368 builds a bare
    // codet("cpp-throw"), its value deliberately unattached); the
    // code_expression arm above is this same delegation for the C++ frontend's
    // expression-statement spelling. restore_value_locations is inert while
    // that operand is nil, but convert_throw reads it once a value is attached.
    exprt op = migrate_expr_back(code2);
    restore_value_locations(op, effective_location(t.location, inherited));
    convert(to_code(op), dest);
    return true;
  }

  if (is_code_cpp_catch2t(code2))
  {
    const code_cpp_catch2t &c = to_code_cpp_catch2t(code2);

    // A source-level try/catch (operands[0] is the try block, operands[1..N]
    // the handlers). Delegate the whole statement to the legacy convert():
    // convert_catch (goto_convert.cpp) owns the CATCH push/pop
    // markers, the per-handler target weave, the end-target gotos and the
    // throw_stack_size save/restore around the try body -- machinery this
    // dispatcher does not reproduce natively. The only reason a try/catch
    // reaches here at all (rather than forcing a whole-function fallback) is to
    // let the statements around it convert natively. Any gotos/labels/cases the
    // try body registers in `targets`, and any temp symbols it allocates, are
    // covered by convert_function's snapshot/restore if a later statement
    // forces a fallback. The round-trip drops the value-operand locations
    // inside the blocks, so run the same restore_value_locations pass the
    // legacy body gets. The bodyless CATCH marker form never appears in a
    // function body (it is synthesised into the goto program by convert_catch),
    // so a source-level cpp-catch here always carries its try block plus >=1
    // handler -- which is what convert_catch's assert(operands >= 2) requires.
    exprt op = migrate_expr_back(code2);
    restore_value_locations(op, effective_location(c.location, inherited));
    convert(to_code(op), dest);
    return true;
  }

  // convert() copies these kinds as DEAD/OTHER, so delegate the statement as
  // the cpp-throw arm does instead of declining the whole body.
  if (is_delegated_code(code2))
  {
    exprt op = migrate_expr_back(code2);
    restore_value_locations(
      op, effective_location(statement_location(code2), inherited));
    convert(to_code(op), dest);
    return true;
  }

  // Only a non-code expression in a statement slot reaches here. convert_block
  // aborts on it and the other slots pass it to to_code, so no legacy path
  // gives it a meaning to fall back to.
  log_error(
    "goto_convert: non-code expression in a statement position:\n{}\n",
    is_nil_expr(code2) ? std::string("nil") : code2->pretty());
  abort();
}

bool goto_convert_functionst::try_convert_body_native(
  const expr2tc &body2,
  goto_programt &dest)
{
  goto_programt native;
  if (!convert_native_rec(body2, native, locationt()))
    return false; // dest untouched; caller falls back to goto_convert_rec

  // Mirror goto_convert_rec()'s post-passes. finish_gotos resolves the *named*
  // (labelled) gotos code_goto2t records in targets.gotos against the labels
  // code_label2t registers, emitting the scope-exit DEADs a jump out of a block
  // needs; a code_return2t's goto targets the end-of-function iterator
  // directly, not a label, so it is untouched by this pass.
  // optimize_guarded_gotos runs identically here and in the legacy path over
  // the same instruction sequence, so the folded output matches regardless.
  finish_gotos(native);
  optimize_guarded_gotos(native);
  dest.destructive_append(native);
  return true;
}

/// A function destroys the classes it takes by value when it returns
/// ([expr.call]/6); see goto_convertt::transfer_arguments for the caller.
void goto_convert_functionst::schedule_parameter_destructors(
  const code_typet &type)
{
  for (const code_typet::argumentt &parameter : type.arguments())
  {
    const irep_idt &id = parameter.get_identifier();
    const symbolt *s = id.empty() ? nullptr : context.find_symbol(id);
    code_function_callt destructor;
    if (!s || !get_destructor(ns, s->get_type(), destructor))
      continue;
    destructor.arguments().push_back(
      address_of_exprt(symbol_exprt(s->id, s->get_type())));
    targets.destructor_stack.push_back(destructor);
  }
}

/// Destroy the parameters where control reaches the end of \p body. A `return`
/// there has destroyed them already.
void goto_convert_functionst::destroy_parameters(
  const locationt &end_location,
  goto_programt &body)
{
  if (
    body.instructions.empty() || !body.instructions.back().is_goto() ||
    !is_true(body.instructions.back().guard))
    unwind_destructor_stack(end_location, 0, body);
}

void goto_convert_functionst::convert_function(symbolt &symbol)
{
  irep_idt identifier = symbol.id;

  // Apply a SFINAE test: discard unused C++ templates.
  // Note: can be removed probably? as the new clang-cpp-frontend should've
  // done a pretty good job at resolving template overloading
  if (
    symbol.get_value().get("#speculative_template") == "1" &&
    symbol.get_value().get("#template_in_use") != "1")
    return;

  // make tmp variables local to function
  tmp_symbol = symbol_generator(id2string(symbol.id) + "::$tmp::");

  auto it = functions.function_map.find(identifier);
  if (it == functions.function_map.end())
    functions.function_map.emplace(identifier, goto_functiont());

  goto_functiont &f = functions.function_map.at(identifier);
  f.type = migrate_symbol_type(symbol);
  f.exception_spec = exception_specificationt::from_type(symbol.get_type());
  f.body_available = symbol.get_value().is_not_nil();

  if (!f.body_available)
    return;

  if (!symbol.get_value().is_code())
  {
    log_error("got invalid code for function `{}'", id2string(identifier));
    abort();
  }

  // The closing-brace location is the END_FUNCTION instruction's location; for
  // an empty function body it is the *only* located instruction, so losing it
  // leaves the whole function unlocated and passes keyed on instruction
  // location skip it (e.g. --branch-function-coverage stops counting the
  // function entry point). code_block2t carries it (W1, esbmc/esbmc#4715).
  const expr2tc &body2 = symbol.get_value2();
  locationt end_location;
  if (is_code_block2t(body2))
    end_location = to_code_block2t(body2).end_location;
  else
    end_location.make_nil();

  // add "end of function"
  goto_programt tmp_end_function;
  goto_programt::targett end_function = tmp_end_function.add_instruction();
  end_function->type = END_FUNCTION;
  end_function->location = end_location;

  targets = targetst();
  targets.set_return(end_function);
  // constructor/destructor return types migrate to empty_type (see
  // util/migrate.cpp), so the legacy three-way id check collapses to this.
  targets.has_return_value =
    to_code_type(f.type).ret_type->type_id != type2t::empty_id;

  schedule_parameter_destructors(to_code_type(symbol.get_type()));

  // W1-loc keystone (esbmc/esbmc#4715): the body goes through the IREP2-native
  // dispatcher, which consumes code_*2t directly and inherits statement
  // locations onto value operands. The dispatcher aborts on a construct it
  // cannot convert (docs/roadmap/frontends-to-irep2.md §93), so
  // there is no whole-body fallback to goto_convert_rec.
  if (!try_convert_body_native(body2, f.body))
  {
    log_error(
      "goto_convert: native body conversion declined `{}'",
      id2string(identifier));
    abort();
  }

  destroy_parameters(end_location, f.body);

  // add non-det return value, if needed
  if (targets.has_return_value)
    add_return(f, identifier, end_location);

  // Wrap the body of functions name __VERIFIER_atomic_* with atomic_begin
  // and atomic_end
  if (
    !f.body.instructions.empty() &&
    has_prefix(id2string(identifier), "c:@F@__VERIFIER_atomic_"))
  {
    goto_programt::instructiont a_begin;
    a_begin.make_atomic_begin();
    a_begin.location = f.body.instructions.front().location;
    f.body.insert_swap(f.body.instructions.begin(), a_begin);

    goto_programt::targett a_end = f.body.add_instruction();
    a_end->make_atomic_end();
    a_end->location = end_location;

    Forall_goto_program_instructions (i_it, f.body)
    {
      if (i_it->is_goto() && i_it->targets.front()->is_end_function())
      {
        i_it->targets.clear();
        i_it->targets.push_back(a_end);
      }
    }
  }

  // add "end of function"
  f.body.destructive_append(tmp_end_function);

  // do function tags (they are empty at this point)
  f.update_instructions_function(identifier);

  f.body.update();

  if (config.ansi_c.cheri)
  {
    // Hide the cheri ptr compressed and decompressed traces
    const irep_idt &n = symbol.location.get_file();
    if (has_suffix(n, "cheri_compressed_cap_common.h"))
      f.body.hide = true;
  }

  if (hide(f.body))
    f.body.hide = true;
}

void goto_convert(
  contextt &context,
  optionst &options,
  goto_functionst &functions)
{
  goto_convert_functionst goto_convert_functions(context, options, functions);

  goto_convert_functions.thrash_type_symbols();
  goto_convert_functions.goto_convert();
}

void goto_convert_functionst::collect_type(
  const irept &type,
  typename_sett &deps)
{
  if (type.id() == "pointer")
    return;

  if (type.id() == "symbol")
  {
    assert(type.identifier() != "");
    deps.insert(type.identifier());
    return;
  }

  collect_expr(type, deps);
}

static bool denotes_thrashable_subtype(const irep_idt &id)
{
  return id == "type" || id == "subtype";
}

void goto_convert_functionst::collect_expr(
  const irept &expr,
  typename_sett &deps)
{
  if (expr.id() == "pointer")
    return;

  forall_irep (it, expr.get_sub())
  {
    collect_expr(*it, deps);
  }

  forall_named_irep (it, expr.get_named_sub())
  {
    if (denotes_thrashable_subtype(it->first))
      collect_type(it->second, deps);
    else
      collect_expr(it->second, deps);
  }

  forall_named_irep (it, expr.get_comments())
  {
    if (denotes_thrashable_subtype(it->first))
      collect_type(it->second, deps);
    else
      collect_expr(it->second, deps);
  }
}

// Read-only twin of rename_types: does this type subtree contain a
// `symbol`-id node (other than the recursive `sname` self-reference)
// that rename_types would rewrite? Walks with const accessors so it
// never detaches.
bool goto_convert_functionst::type_needs_rename(
  const irept &type,
  const irep_idt &sname) const
{
  if (type.id() == "pointer")
    return false;

  if (type.id() == "symbol")
    // rename_types replaces every symbol type except the self-recursive
    // sname guard. A non-sname symbol type is always rewritten.
    return type.identifier() != sname;

  return expr_needs_rename(type, sname);
}

// Read-only twin of rename_exprs.
bool goto_convert_functionst::expr_needs_rename(
  const irept &expr,
  const irep_idt &sname) const
{
  if (expr.id() == "pointer")
    return false;

  forall_irep (it, expr.get_sub())
    if (expr_needs_rename(*it, sname))
      return true;

  forall_named_irep (it, expr.get_named_sub())
  {
    if (denotes_thrashable_subtype(it->first))
    {
      if (type_needs_rename(it->second, sname))
        return true;
    }
    else if (expr_needs_rename(it->second, sname))
      return true;
  }

  forall_named_irep (it, expr.get_comments())
    if (expr_needs_rename(it->second, sname))
      return true;

  return false;
}

void goto_convert_functionst::rename_types(
  irept &type,
  const symbolt &cur_name_sym,
  const irep_idt &sname)
{
  if (type.id() == "pointer")
    return;

  // Some type symbols aren't entirely correct. This is because (in the current
  // 27_exStbFb test) some type symbols get the module name inserted into the
  // name -- so int32_t becomes main::int32_t.
  //
  // Now this makes entire sense, because int32_t could be something else in
  // some other file. However, because type symbols aren't squashed at type
  // checking time (which, you know, might make sense) we now don't know what
  // type symbol to link "int32_t" up to. So; instead we test to see whether
  // a type symbol is linked correctly, and if it isn't we look up what module
  // the current block of code came from and try to guess what type symbol it
  // should have.

  typet type2;
  if (type.id() == "symbol")
  {
    if (type.identifier() == sname)
    {
      // A recursive symbol -- the symbol we're about to link to is in fact the
      // one that initiated this chain of renames. This leads to either infinite
      // loops or segfaults, depending on the phase of the moon.
      // It should also never happen, but with C++ code it does, because methods
      // are part of the type, and methods can take a full struct/object as a
      // parameter, not just a reference/pointer. So, that's a legitimate place
      // where we have this recursive symbol dependency situation.
      // The workaround to this is to just ignore it, and hope that it doesn't
      // become a problem in the future.
      return;
    }

    if (ns.lookup(type.identifier()))
    {
      // If we can just look up the current type symbol, use that.
      type2 = ns.follow((typet &)type);
    }
    else
    {
      // Otherwise, try to guess the namespaced type symbol
      std::string ident =
        cur_name_sym.module.as_string() + type.identifier().as_string();

      // Try looking that up.
      if (ns.lookup(irep_idt(ident)))
      {
        irept tmptype = type;
        tmptype.identifier(irep_idt(ident));
        type2 = ns.follow((typet &)tmptype);
      }
      else
      {
        // And if we fail
        log_error(
          "Can't resolve type symbol {} at symbol squashing time", ident);
        abort();
      }
    }

    /* An alignment specifier written at the declaration lives on this symbol
     * type, while type2 carries only the tag's own alignment. Substituting
     * wholesale would drop it, so keep the stricter of the two: a specifier
     * "shall not specify an alignment that is less strict than the alignment
     * that would otherwise be required" (C11 6.7.5). */
    const irept &decl_alignment = type.find("alignment");
    if (
      decl_alignment.is_not_nil() &&
      alignment(static_cast<const typet &>(type), ns) > alignment(type2, ns))
      type2.set("alignment", decl_alignment);

    // Likewise _Atomic, which qualifies the declaration, not the tag.
    if (type.get_bool("#atomic"))
      type2.set("#atomic", true);

    type = type2;
    return;
  }

  rename_exprs(type, cur_name_sym, sname);
}

void goto_convert_functionst::rename_exprs(
  irept &expr,
  const symbolt &cur_name_sym,
  const irep_idt &sname)
{
  if (expr.id() == "pointer")
    return;

  // Walk children, but only descend mutably into a child that actually
  // contains something to rename. The const probe (expr_needs_rename /
  // type_needs_rename) reads without detaching; the mutable Forall_*
  // path below detaches every node it touches (a COW deep-copy under
  // sharing). On eca-rers-style inputs the expression trees are
  // massively shared and carry few or no renamable type symbols, so
  // gating each child on the probe prunes nearly all of the detaches
  // that dominated peak memory. Each child is probed once, then walked
  // mutably end-to-end, so the probe is not re-run as we recurse.
  Forall_irep (it, expr.get_sub())
    if (expr_needs_rename(*it, sname))
      rename_exprs(*it, cur_name_sym, sname);

  Forall_named_irep (it, expr.get_named_sub())
  {
    if (denotes_thrashable_subtype(it->first))
    {
      if (type_needs_rename(it->second, sname))
        rename_types(it->second, cur_name_sym, sname);
    }
    else if (expr_needs_rename(it->second, sname))
    {
      rename_exprs(it->second, cur_name_sym, sname);
    }
  }

  Forall_named_irep (it, expr.get_comments())
    if (expr_needs_rename(it->second, sname))
      rename_exprs(it->second, cur_name_sym, sname);
}

void goto_convert_functionst::wallop_type(
  irep_idt name,
  typename_mapt &typenames,
  const irep_idt &sname)
{
  std::set<irep_idt> in_progress;
  wallop_type_impl(name, typenames, sname, in_progress);
}

// Internal implementation with cycle detection
void goto_convert_functionst::wallop_type_impl(
  irep_idt name,
  typename_mapt &typenames,
  const irep_idt &sname,
  std::set<irep_idt> &in_progress)
{
  // Check if this type exists in the typenames map
  typename_mapt::iterator it = typenames.find(name);
  if (it == typenames.end())
  {
    // Type not found in map - might be a built-in type or already processed
    return;
  }

  std::set<irep_idt> &deps = it->second;

  // If this type doesn't depend on anything, no need to rename anything.
  if (deps.size() == 0)
    return;

  // Check if we're already processing this type (cycle detection)
  if (in_progress.find(name) != in_progress.end())
  {
    // We have a cycle - just return without processing to break the cycle
    // Don't clear dependencies as the original type processing will handle that
    return;
  }

  // Mark this type as being processed
  in_progress.insert(name);

  // Create a copy of dependencies to avoid modification during iteration
  std::set<irep_idt> deps_copy = deps;

  // Iterate over our dependencies ensuring they're resolved.
  for (const auto &dep : deps_copy)
    wallop_type_impl(dep, typenames, sname, in_progress);

  // And finally perform renaming.
  symbolt *s = context.find_symbol(name);
  if (s != nullptr)
  {
    typet t = s->get_type();
    rename_types(t, *s, sname);
    s->set_type(std::move(t));
  }

  deps.clear();

  // Remove from in_progress set as we're done processing this type
  in_progress.erase(name);
}

void goto_convert_functionst::thrash_type_symbols()
{
  // This function has one purpose: remove as many type symbols as possible.
  // This is easy enough by just following each type symbol that occurs and
  // replacing it with the value of the type name. However, if we have a pointer
  // in a struct to itself, this breaks down. Therefore, don't rename types of
  // pointers; they have a type already; they're pointers.

  // Collect a list of all type names. This is required before this entire
  // thing has no types, and there's no way (in C++ converted code at least)
  // to decide what name is a type or not.
  typename_sett names;
  context.foreach_operand([this, &names](const symbolt &s) {
    collect_expr(s.get_value(), names);
    collect_type(s.get_type(), names);
  });

  // No type symbols anywhere → nothing to thrash. The Clang C/C++
  // frontends expand user types eagerly, so `names` is empty or holds
  // only a handful of (self-referential) struct/union tags; bail out
  // before the dependency computation and the whole-context rename
  // walk when there's nothing to do.
  if (names.empty())
    return;

  // Try to compute their dependencies.

  typename_mapt typenames;
  context.foreach_operand([this, &names, &typenames](const symbolt &s) {
    if (names.find(s.id) != names.end())
    {
      typename_sett list;
      collect_expr(s.get_value(), list);
      collect_type(s.get_type(), list);
      typenames[s.id] = list;
    }
  });

  for (auto &it : typenames)
    it.second.erase(it.first);

  // Now, repeatedly rename all types. When we encounter a type that contains
  // unresolved symbols, resolve it first, then include it into this type.
  // This means that we recurse to whatever depth of nested types the user
  // has. With at least a meg of stack, I doubt that's really a problem.
  std::map<irep_idt, std::set<irep_idt>>::iterator it;
  for (it = typenames.begin(); it != typenames.end(); it++)
    wallop_type(it->first, typenames, it->first);

  // And now all the types have a fixed form, rename types in all existing code.
  // Probe each symbol's type/value with the read-only checks first; only
  // copy-out / rename / copy-back when there is actually a symbol type to
  // rewrite. The copy-out itself (get_type/get_value return by value) plus
  // the mutable rename walk are what detach the shared irep trees, so
  // skipping them for symbols with nothing to rename is the bulk of the win.
  context.Foreach_operand([this](symbolt &s) {
    if (type_needs_rename(s.get_type(), s.id))
    {
      typet t = s.get_type();
      rename_types(t, s, s.id);
      s.set_type(std::move(t));
    }
    if (expr_needs_rename(s.get_value(), s.id))
    {
      exprt v = s.get_value();
      rename_exprs(v, s, s.id);
      s.set_value(std::move(v));
    }
  });
}
