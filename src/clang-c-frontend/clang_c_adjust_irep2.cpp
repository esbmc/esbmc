#include <clang-c-frontend/clang_c_adjust.h>
#include <clang-c-frontend/clang_c_adjust_guards.h>
#include <clang-c-frontend/clang_c_adjust_irep2.h>
#include <clang-c-frontend/padding.h>
#include <clang-c-frontend/builtin_names.h>
#include <clang-c-frontend/clang_c_base_layout.h>
#include <util/irep/migrate.h>
#include <util/lang/c_typecast.h>
#include <util/lang/c_types.h>
#include <irep2/irep2_utils.h>
#include <util/config/config.h>
#include <util/symtab/namespace.h>
#include <util/symtab/pretty.h>
#include <util/symtab/cprover_prefix.h>
#include <optional>
#include <utility>

/// A whole initialiser that is a function designator, as in
/// `int (*p)(int) = g;`, has no parent for adjust_function_designators to decay
/// it from, so it gets the &g sugar here, as clang_c_adjust::adjust_symbol
/// gives it. A function's own value is its body and is left alone.
static void decay_designator_initialiser(const symbolt &s, expr2tc &value)
{
  if (
    !s.get_type().is_code() && is_symbol2t(value) && is_code_type(value->type))
    value = address_of2tc(value->type, value, true);
}

bool clang_c_adjust_irep2::adjust()
{
  // migrate_expr resolves a symbol's type through this thread-local namespace.
  // typecheck builds into its own context and c_link merges into the global one
  // afterwards, so the namespace language_ui installed does not contain these
  // symbols yet: every lookup would miss and fall through to
  // sym_name_to_symbol's renaming parser, which warns once per symbol. Point it
  // at the context being built, as dereferencet does for the same reason.
  namespacet ns(context);
  const namespacet *old_ns = std::exchange(migrate_namespace_lookup, &ns);

  // Hash-table iterators are not stable across mutation, so snapshot the
  // symbol pointers first (mirrors clang_c_adjust::adjust()).
  std::vector<symbolt *> symbol_list;
  context.Foreach_operand_in_order(
    [&symbol_list](symbolt &s) { symbol_list.push_back(&s); });

  // Types first, in a pass of their own: a value's initialiser is built from
  // its type, so padding a type after a value that uses it leaves the value
  // short a component. clang_c_adjust::adjust() splits the walk for the same
  // reason ("so that symbolic-type resolution always receives fixed up types").
  if (sole_adjuster)
    for (symbolt *s : symbol_list)
      if (s->is_type)
        pad_type_symbol(*s);

  for (symbolt *s : symbol_list)
  {
    if (
      sole_adjuster && s->get_type().is_code() &&
      has_prefix(s->id.as_string(), "c:@F@main"))
      declare_argc_argv(context, *s);

    if (sole_adjuster)
      adjust_symbol_type(*s);

    if (!s->is_type && s->get_value().is_not_nil())
    {
      gen_symbol_code(*s);

      const expr2tc before = s->get_value2();
      expr2tc value = before;
      adjust_expr(value);
      if (sole_adjuster)
        decay_designator_initialiser(*s, value);
      // Only write back a value this pass actually changed, so symbols it does
      // not touch never make the round trip (python_adjust takes the same care,
      // for the bitfield and alignment losses migrate_type cannot carry).
      // writeback_all defeats the gate for diagnosis only: an unchanged body
      // otherwise keeps its converter tree, which is not what this pass built
      // (§135).
      if (writeback_all || value != before)
        s->set_value(value);
    }
  }

  migrate_namespace_lookup = old_ns;
  return false;
}

/// add_padding on a complete struct or union, which is the half of
/// clang_c_adjust::adjust_type that the corpus shows is load-bearing here. The
/// function is shared (clang-c-frontend/padding.h) and idempotent --
/// adjust_type asserts that re-padding is a no-op -- so this reuses it rather
/// than reimplementing a layout algorithm over type2tc.
void clang_c_adjust_irep2::pad_type_symbol(symbolt &symbol)
{
  typet t = symbol.get_type();
  if ((!t.is_struct() && !t.is_union()) || t.incomplete())
    return;

  add_padding(t, ns);
  symbol.set_type(std::move(t));
}

namespace
{
/// A call decoded to interior pointers into the live node. IREP2 spells a call
/// two ways -- a code_function_call2t (callee in `.function`, arguments in
/// `.operands`) and a sideeffect2t of kind function_call (callee in `.operand`,
/// arguments in `.arguments`) -- and this is the one place that knows which.
/// The pointers give a caller both a read and an in-place write of the callee
/// (`*callee = x`) and of the argument vector, from a single decode.
///
/// It deliberately carries no location: a code_function_call2t has its own, a
/// sideeffect2t borrows the enclosing statement's, and the two are recovered
/// inconsistently per site, so that stays with each caller.
///
/// A borrow: the pointers are valid only while `expr` keeps its current node. A
/// callee write-back keeps them valid -- it reassigns the member, not the node;
/// rebinding the whole node (`expr = <other>`) invalidates them. No caller here
/// does the latter while a view is live.
struct call_view
{
  expr2tc *callee;
  std::vector<expr2tc> *arguments;
};

struct const_call_view
{
  const expr2tc *callee;
  const std::vector<expr2tc> *arguments;
};

/// nullopt when `expr` is not a call -- a sideeffect2t of any other kind, or a
/// node of neither shape. The per-site is_nil_expr / is_symbol2t checks on the
/// callee stay with the callers.
std::optional<call_view> as_call(expr2tc &expr)
{
  if (is_code_function_call2t(expr))
  {
    code_function_call2t &c = to_code_function_call2t(expr);
    return call_view{&c.function, &c.operands};
  }
  if (is_sideeffect2t(expr))
  {
    sideeffect2t &s = to_sideeffect2t(expr);
    if (s.kind == sideeffect_allockind::function_call)
      return call_view{&s.operand, &s.arguments};
  }
  return std::nullopt;
}

/// The const overload for a read-only caller. It uses the non-detaching const
/// accessor, so a site holding a `const expr2tc &` stays read-only and pays no
/// copy-on-write clone.
std::optional<const_call_view> as_call(const expr2tc &expr)
{
  if (is_code_function_call2t(expr))
  {
    const code_function_call2t &c = to_code_function_call2t(expr);
    return const_call_view{&c.function, &c.operands};
  }
  if (is_sideeffect2t(expr))
  {
    const sideeffect2t &s = to_sideeffect2t(expr);
    if (s.kind == sideeffect_allockind::function_call)
      return const_call_view{&s.operand, &s.arguments};
  }
  return std::nullopt;
}
} // namespace

/// The source location of `expr` when it is a statement that can hold a call
/// in a sub-expression, empty otherwise. sideeffect2t carries none of its own,
/// so a call in one takes the enclosing statement's -- which is what
/// clang_c_adjust reads off the side_effect_expr_function_callt it is handed
/// (§130.3). Every kind whose operands can be an expression is listed: a
/// condition is as much a call site as an assignment's right-hand side, and
/// omitting one leaves the counterexample with no file and line 0.
static locationt statement_location(const expr2tc &expr)
{
  switch (expr->expr_id)
  {
  case expr2t::code_expression_id:
    return to_code_expression2t(expr).location;
  case expr2t::code_assign_id:
    return to_code_assign2t(expr).location;
  case expr2t::code_decl_id:
    return to_code_decl2t(expr).location;
  case expr2t::code_return_id:
    return to_code_return2t(expr).location;
  case expr2t::code_function_call_id:
    return to_code_function_call2t(expr).location;
  case expr2t::code_ifthenelse_id:
    return to_code_ifthenelse2t(expr).location;
  case expr2t::code_while_id:
    return to_code_while2t(expr).location;
  case expr2t::code_dowhile_id:
    return to_code_dowhile2t(expr).location;
  case expr2t::code_for_id:
    return to_code_for2t(expr).location;
  case expr2t::code_switch_id:
    return to_code_switch2t(expr).location;
  case expr2t::code_assert_id:
    return to_code_assert2t(expr).location;
  case expr2t::code_assume_id:
    return to_code_assume2t(expr).location;
  case expr2t::code_printf_id:
    return to_code_printf2t(expr).location;
  default:
    return locationt();
  }
}

void clang_c_adjust_irep2::adjust_expr(expr2tc &expr)
{
  if (is_nil_expr(expr))
    return;

  // A call reached below a statement takes that statement's location; a
  // sideeffect2t has none of its own.
  const locationt saved_location = enclosing_location;
  if (const locationt l = statement_location(expr); !l.get_line().empty())
    enclosing_location = l;

  if (sole_adjuster)
    adjust_before_operands(expr);

  expr->Foreach_operand([this](expr2tc &op) { adjust_expr(op); });

  if (is_index2t(expr))
    adjust_index(expr);
  else if (is_member2t(expr))
    adjust_member(expr);
  else if (sole_adjuster && is_call_site(expr))
  {
    // Before declare_implicit_callee: the polymorphic name is repointed at the
    // concrete instance here, and it is that symbol the callee check must see.
    // Before adjust_function_designators too, which wraps a code-typed callee
    // in an address_of2t that the symbol test below would then reject.
    declare_polymorphic_builtin(expr);
    declare_implicit_callee(expr);
  }

  if (sole_adjuster)
    adjust_sole_arms(expr);

  enclosing_location = saved_location;
}

void clang_c_adjust_irep2::adjust_comma_type(expr2tc &expr)
{
  const code_comma2t &c = to_code_comma2t(expr);
  if (expr->type != c.side_2->type)
    expr = code_comma2tc(c.side_2->type, c.side_1, c.side_2);
}

/// Name and member from one token, so the string the ordering test matches on
/// and the member it names cannot drift apart.
#define ARM(member)                                                            \
  #member, +[](clang_c_adjust_irep2 &self, expr2tc &expr) { self.member(expr); }

/// The arms that run when this pass is the sole adjuster, in application order.
///
/// The order is load-bearing wherever a comment below says so; everywhere else
/// the guards are disjoint by expr_id and the row order is free. Each guard is
/// re-evaluated against the current node, so an arm that rewrites a node into
/// another kind hands it to that kind's arm below -- which is how
/// adjust_index's `p[i]` becomes a dereference the dereference arm then sees.
const clang_c_adjust_irep2::arm clang_c_adjust_irep2::arms[] = {
  // First: the sugar has to be in place before adjust_call_callee decides
  // whether this call is direct, since that is what it reads. It is offered
  // every node and guards itself on an address_of2t.
  {ARM(adjust_function_designators), nullptr},
  {ARM(adjust_boolean_operands), is_short_circuit},
  {ARM(adjust_call_callee), is_call_site},
  // Before adjust_call_arguments: the parameter types it converts against come
  // from the callee's type, which this row is what repairs.
  {ARM(adjust_call_signature), is_call_site},
  {ARM(adjust_call_arguments), is_call_site},
  {ARM(adjust_if_expr), is_if2t},
  {ARM(adjust_complex_arith), is_binary_arith},
  {ARM(adjust_vector_float_arith), is_binary_arith},
  /* Before the hoist: hoist_for_init rewrites a code_for2t into a block, and a
   * block is not a statement-with-condition, so the loop's guard would never
   * reach the conversion. */
  {ARM(adjust_statement_condition), is_statement_with_condition},
  {ARM(hoist_for_init), is_code_for2t},
  {ARM(adjust_expression_statement), is_code_expression2t},
  {ARM(adjust_comma_type), is_code_comma2t},
  {ARM(adjust_struct), is_constant_struct2t},
  {ARM(adjust_union), is_constant_union2t},
  {ARM(adjust_array_subtype), is_constant_array2t},
  {ARM(adjust_decl_init), is_code_decl2t},
  {ARM(adjust_ptr_mem), is_ptr_mem2t},
  {ARM(adjust_dereference), is_dereference2t},
  {ARM(adjust_complex_unary), is_complex_unary},
  {ARM(promote_unary_bool_operand), is_promotable_unary},
  {ARM(adjust_relational), is_relational},
  {ARM(adjust_increment_reference), is_increment_sideeffect},
  {ARM(adjust_special_functions), is_sideeffect2t},
  {ARM(adjust_binary_arith_operands), is_arith_or_bitwise},
  {ARM(adjust_shift_operands), is_shift},
  {ARM(adjust_plain_assignment), is_sideeffect_assign2t},
  {ARM(adjust_compound_assignment), is_sideeffect_assign2t},
  {ARM(adjust_derived_to_base), is_derived_to_base_cast},
  {ARM(adjust_base_to_derived), is_base_to_derived_cast},
  // Ran after the chain returned; as the last row it runs at the same point,
  // and under !sole_adjuster the table is never entered either way.
  {ARM(adjust_address_of), is_address_of2t},
};

#undef ARM

std::vector<clang_c_adjust_irep2::arm_info> clang_c_adjust_irep2::arm_order()
{
  std::vector<arm_info> order;
  order.reserve(std::size(arms));
  for (const arm &a : arms)
    order.push_back({a.name, a.when});
  return order;
}

void clang_c_adjust_irep2::adjust_sole_arms(expr2tc &expr)
{
  run_adjust_arms(*this, arms, expr);
}

/// One of a family of spellings differing only by the argument's width:
/// `__builtin_popcount`, `...l`, `...ll` and the type-generic `...g`. The
/// lowering is the same node for all of them, so the suffix carries no
/// information here.
static bool is_width_suffixed(const std::string &name, const std::string &stem)
{
  if (!name.starts_with(stem))
    return false;
  const std::string suffix = name.substr(stem.size());
  return suffix.empty() || suffix == "l" || suffix == "ll" || suffix == "g";
}

/// The ordered-comparison builtins, which differ from the plain operators only
/// in being defined when an operand is NaN.
static void fold_comparison_builtin(
  const std::string &name,
  const expr2tc &l,
  const expr2tc &r,
  expr2tc &expr)
{
  if (name == "__builtin_isgreater")
    expr = greaterthan2tc(l, r);
  else if (name == "__builtin_isgreaterequal")
    expr = greaterthanequal2tc(l, r);
  else if (name == "__builtin_isless")
    expr = lessthan2tc(l, r);
  else if (name == "__builtin_islessequal")
    expr = lessthanequal2tc(l, r);
  else if (name == "__builtin_islessgreater")
    expr = or2tc(lessthan2tc(l, r), greaterthan2tc(l, r));
  else if (name == "__builtin_isunordered")
    expr = or2tc(isnan2tc(l), isnan2tc(r));
}

/// The one-argument builtins that lower to a single IREP2 node.
static void
fold_unary_builtin(const std::string &name, const expr2tc &arg, expr2tc &expr)
{
  if (
    is_width_suffixed(name, "__builtin_popcount") || name == "__popcnt" ||
    name == "__popcnt16" || name == "__popcnt64")
    expr = popcount2tc(arg);
  else if (is_width_suffixed(name, "__builtin_parity"))
    // parity(x) = popcount(x) & 1.
    expr = bitand2tc(
      get_int32_type(), popcount2tc(arg), constant_int2tc(get_int32_type(), 1));
  else if (
    name == "__builtin_bswap16" || name == "__builtin_bswap32" ||
    name == "__builtin_bswap64")
    expr = bswap2tc(expr->type, arg);
}

/// The three pointer intrinsics `do_special_functions` matches by their
/// `__ESBMC_` name rather than a `__builtin_` prefix. Each lowers to a node the
/// backend evaluates in place; left as a call the symbol is bodyless and
/// `goto_check`'s "non-intrinsic prefixed with __ESBMC" rejects the program.
/// Returns true when \p expr was rewritten.
static bool fold_pointer_intrinsic(
  const std::string &name,
  const std::vector<expr2tc> &args,
  expr2tc &expr)
{
  if (name == CPROVER_PREFIX "same_object" && args.size() == 2)
  {
    expr = same_object2tc(args[0], args[1]);
    return true;
  }

  if (args.size() != 1)
    return false;

  if (name == CPROVER_PREFIX "POINTER_OBJECT")
  {
    expr = pointer_object2tc(expr->type, args[0]);
    return true;
  }

  // pointer_offset2t admits only an address-width signedbv. The declared
  // return type is __PTRDIFF_TYPE__, which is exactly that on every supported
  // target; decline rather than assert if a target ever disagrees.
  if (
    name == CPROVER_PREFIX "POINTER_OFFSET" && is_signedbv_type(expr->type) &&
    expr->type->get_width() == config.ansi_c.address_width)
  {
    expr = pointer_offset2tc(expr->type, args[0]);
    return true;
  }

  return false;
}

/// The lowerings `do_special_functions` selects by base name rather than by a
/// reserved `__builtin_` prefix. Returns true when `expr` was rewritten.
///
/// `sqrt`'s legacy arm additionally skips a `py:`-prefixed callee; this pass is
/// constructed only from `clang_c_languaget::typecheck`, so no Python symbol
/// can reach it and the guard has nothing to test.
/// The argument-less float constants. `handled` distinguishes "not one of
/// these" from "one of these, but declined".
static bool
fold_float_constant(expr2tc &expr, const irep_idt &name, bool &handled)
{
  const bool is_inf = compare_unscore_builtin(name, "inf") ||
                      compare_unscore_builtin(name, "huge_val");
  const bool is_nan = name != "nan" && compare_unscore_builtin(name, "nan");

  handled = is_inf || is_nan;
  if (!handled)
    return false;

  // The fixed-point spelling is a bit pattern built off bv_width rather than
  // an ieee_floatt, and has no constant_floatbv2t to land on. Decline instead
  // of guessing: the call stays where this mode already had it.
  if (config.ansi_c.use_fixed_for_float || !is_floatbv_type(expr->type))
    return false;

  const ieee_float_spect spec(to_floatbv_type(expr->type));
  expr = constant_floatbv2tc(
    is_inf ? ieee_floatt::plus_infinity(spec) : ieee_floatt::NaN(spec));
  return true;
}

/// C17 7.12.10.2: remainder() is IEEE 754 remainder, exactly SMT-LIB's fp.rem.
/// Lower only when the call is shaped like the C library function.
///
/// Legacy exempts the model build from the shape test, where its own
/// remainder() calls are what put ieee_rem into the model. That is not ported:
/// `clang-c-irep2-adjust-only` is not one of c2goto's options
/// (src/c2goto/c2goto.cpp), so this pass never runs under `building-c-library`.
static bool lower_float_library_call(
  expr2tc &expr,
  const irep_idt &name,
  const std::vector<expr2tc> &args)
{
  if (!is_floatbv_type(expr->type))
    return false;

  // Each node is homogeneous in its own type, which every C17 spelling of these
  // functions is. Legacy tests floatbv-ness alone and builds a width-mismatched
  // node for a declaration that mixes widths, which the solver rejects.
  for (const expr2tc &arg : args)
    if (arg->type != expr->type)
      return false;

  const expr2tc rm = symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode");

  // The arity is part of the match: these kinds are fixed-arity, where legacy
  // splices whatever arguments the call has into the node's operands.
  switch (ieee_float_builtin_of(name))
  {
  case ieee_float_builtin::nearbyint:
    if (args.size() != 1)
      return false;
    expr = nearbyint2tc(expr->type, args[0], rm);
    return true;

  case ieee_float_builtin::remainder:
    if (args.size() != 2)
      return false;
    expr = ieee_rem2tc(expr->type, args[0], args[1], rm);
    return true;

  case ieee_float_builtin::fma:
    if (args.size() != 3)
      return false;
    expr = ieee_fma2tc(expr->type, args[0], args[1], args[2], rm);
    return true;

  case ieee_float_builtin::none:
    return false;
  }

  return false;
}

/// `sqrt`'s legacy arm additionally skips a `py:`-prefixed callee; this pass is
/// constructed only from `clang_c_languaget::typecheck`, so no Python symbol
/// can reach it and the guard has nothing to test.
bool clang_c_adjust_irep2::adjust_float_builtin(
  expr2tc &expr,
  const irep_idt &name,
  const std::vector<expr2tc> &args)
{
  bool handled = false;
  if (const bool folded = fold_float_constant(expr, name, handled); handled)
    return folded;

  if (lower_float_library_call(expr, name, args))
    return true;

  if (args.size() != 1)
    return false;

  const expr2tc &arg = args[0];

  if (compare_unscore_builtin(name, "isnan"))
    expr = isnan2tc(arg);
  else if (compare_unscore_builtin(name, "isinf"))
    expr = isinf2tc(arg);
  else if (compare_unscore_builtin(name, "isnormal"))
    expr = isnormal2tc(arg);
  else if (is_signbit_name(name))
    expr = signbit2tc(arg);
  // Exact spelling: `isinf_sign` is reserved, and compare_unscore_builtin's
  // "isinf" arm above matches a base name a program may reuse. Left as a call
  // the symbol is bodyless, so the result is nondet rather than differently
  // shaped -- the flag turns a provable comparison into an unprovable one.
  else if (name == "__builtin_isinf_sign")
    expr = if2tc(
      expr->type,
      isinf2tc(arg),
      if2tc(
        expr->type,
        typecast2tc(get_bool_type(), signbit2tc(arg)),
        constant_int2tc(expr->type, BigInt(-1)),
        constant_int2tc(expr->type, BigInt(1))),
      gen_zero(expr->type));
  else if (
    compare_float_suffix(name, "finite") ||
    compare_unscore_builtin(name, "isfinite") ||
    compare_unscore_builtin(name, "finite"))
    expr = isfinite2tc(arg);
  else if (
    compare_float_suffix(name, "sqrt") && !config.ansi_c.use_fixed_for_float)
    // The legacy node carries no rounding_mode attribute, so migrate_expr
    // synthesises this symbol for it -- the same one adjust_complex_arith
    // names.
    expr = ieee_sqrt2tc(
      expr->type, arg, symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode"));
  else if (is_abs_builtin_name(name))
  {
    // `abs` lowers to `(x >= 0) ? x : -x`, ill-typed for anything else.
    if (!is_number_type(arg->type))
      return false;
    expr = abs2tc(expr->type, arg);
  }
  else
    return false;

  return true;
}

void clang_c_adjust_irep2::adjust_special_functions(expr2tc &expr)
{
  const sideeffect2t &se = to_sideeffect2t(expr);
  if (
    se.kind != sideeffect_allockind::function_call || is_nil_expr(se.operand) ||
    !is_symbol2t(se.operand))
    return;

  // symbol2t carries the linkage identifier (`c:@F@__builtin_expect`), not the
  // base name do_special_functions matches on; the symbol table holds both, and
  // builtin_functions.cpp reads the base name the same way.
  const symbolt *s = context.find_symbol(to_symbol2t(se.operand).thename);
  if (s == nullptr)
    return;

  const std::string name = id2string(s->name);
  const std::vector<expr2tc> &args = se.arguments;

  // A branch-prediction hint evaluates to its first argument. Left as a call it
  // is bodyless, so its result is nondet -- and Darwin's assert.h expands
  // assert(e) through it, which makes every such assertion nondet rather than
  // merely differently-shaped (§90).
  if (name == "__builtin_expect" && args.size() == 2)
  {
    expr = args[0];
    return;
  }

  // A name-matched spelling the program defines itself keeps its call (#6904).
  if (builtin_shadows_user_definition(context, s->name, s->id))
    return;

  // Before the arity check: inf/huge_val/nan take no argument at all.
  if (adjust_float_builtin(expr, s->name, args))
    return;

  if (fold_pointer_intrinsic(name, args, expr))
    return;

  if (args.size() == 2)
  {
    fold_comparison_builtin(name, args[0], args[1], expr);
    return;
  }

  if (args.size() == 1)
    fold_unary_builtin(name, args[0], expr);
}

/// IREP2 form of clang_c_adjust::adjust_address_of's array decay: `&a` on an
/// array is `&a[0]`, and the pointer's subtype follows the element.
///
/// The conditional distribution the legacy arm also does -- `&(c ? a : b)` into
/// `c ? &a : &b`, which #6291 needs for the pointer analysis to resolve either
/// arm -- is not ported: no corpus input reaches it under this flag, and an arm
/// no test executes is the trap §90.4 records.
namespace
{
bool has_side_effect(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return false;
  if (is_sideeffect2t(expr))
    return true;

  bool found = false;
  expr->foreach_operand(
    [&found](const expr2tc &op) { found = found || has_side_effect(op); });
  return found;
}

/// The marker is consumed whether or not a displacement is owed, exactly as
/// clang_c_adjust removes it before dispatching. A wrapper -- the identity cast
/// migrate_expr builds for a marker on a non-cast node -- disappears with it.
void drop_derived_to_base(expr2tc &expr)
{
  const typecast2t cast = to_typecast2t(expr);
  // One cast can carry both markers (clang_cpp_convert_vft.cpp builds exactly
  // that for a dynamic_cast), so the surviving one has to be forwarded onto
  // the rebuilt node.
  expr = cast.type == cast.from->type && !cast.base_to_derived
           ? cast.from
           : typecast2tc(
               cast.type,
               cast.from,
               cast.rounding_mode,
               irep_idt(),
               cast.base_to_derived);
}
} // namespace

void clang_c_adjust_irep2::adjust_derived_to_base(expr2tc &expr)
{
  const irep_idt base_id = to_typecast2t(expr).derived_to_base;
  drop_derived_to_base(expr);

  // clang_c_adjust reaches this arm by re-entering adjust_expr on the
  // marker-stripped node, so a cast carrying both markers is re-based off its
  // own base subobject first and displaced onto base_id afterwards -- and the
  // displacement applies to what that left behind, not to the cast's operand.
  if (is_base_to_derived_cast(expr))
    adjust_base_to_derived(expr);

  // Pointer form: (Base *)derived_ptr. Value form: the derived lvalue itself,
  // which clang leaves in place for an implicit object argument.
  const bool ptr_mode = is_pointer_type(expr->type);
  const type2tc derived =
    ptr_mode ? to_pointer_type(expr->type).subtype : expr->type;

  // A symbol-name conversion, not a body migration: `derived` is a
  // symbol_type2t at every observed site (§140), and the layout walk reads
  // #base_owner from the namespace, which no IREP2 type models.
  BigInt offset = 0;
  if (
    !base_displacement(ns, migrate_type_back(derived), base_id, offset) ||
    offset == 0)
    return;

  // The null guard below names the operand twice, and side effects are not
  // lifted out until remove_sideeffects; displacing `f()` would call f twice.
  if (has_side_effect(expr))
  {
    log_debug(
      "c++",
      "derived-to-base displacement onto {} skipped: side-effecting operand",
      base_id);
    return;
  }

  const type2tc base_ptr = migrate_type(pointer_typet(symbol_typet(base_id)));
  const type2tc char_ptr = migrate_type(pointer_typet(char_type()));

  const expr2tc src = ptr_mode ? expr : expr2tc(address_of2tc(derived, expr));
  expr2tc adjusted = typecast2tc(char_ptr, src);
  adjusted = add2tc(
    char_ptr, adjusted, constant_int2tc(migrate_type(index_type()), offset));
  adjusted = typecast2tc(base_ptr, adjusted);

  // [conv.ptr]/3: a null pointer operand converts to a null pointer, so the
  // displacement must not be applied to it. A value-form operand is an lvalue
  // and can never be null, so only the pointer form needs the guard.
  if (ptr_mode)
  {
    expr = if2tc(
      base_ptr,
      equality2tc(src, gen_zero(src->type)),
      gen_zero(base_ptr),
      adjusted);
    return;
  }

  expr = dereference2tc(to_pointer_type(base_ptr).subtype, adjusted);
}

void clang_c_adjust_irep2::adjust_base_to_derived(expr2tc &expr)
{
  const typecast2t cast = to_typecast2t(expr);
  expr = typecast2tc(
    cast.type, cast.from, cast.rounding_mode, cast.derived_to_base, false);

  const expr2tc &src = cast.from;
  if (!is_pointer_type(src->type) || !is_pointer_type(cast.type))
    return;

  // By-name, as the legacy arm requires: a resolved struct never reaches here
  // (14672 of 14672 over regression/esbmc-cpp are symbol-typed), and accepting
  // one would displace where the legacy pass declines.
  const type2tc &base_t = to_pointer_type(src->type).subtype;
  if (!is_symbol_type(base_t))
    return;

  const irep_idt base_id = to_symbol_type(base_t).symbol_name;
  const type2tc derived = to_pointer_type(cast.type).subtype;

  // As in adjust_derived_to_base: a symbol-name conversion (§140).
  BigInt offset = 0;
  if (!base_displacement(ns, migrate_type_back(derived), base_id, offset))
  {
    // Neither layout places the base at a single fixed displacement -- a
    // virtual base shared by two sibling bases has none. Left as a plain
    // typecast the result keeps pointing at the base subobject, which is only
    // exact when the two coincide.
    log_debug(
      "c++",
      "base-to-derived cast left unadjusted: no fixed displacement for {} in "
      "ESBMC's layout",
      base_id);
    return;
  }
  if (offset == 0)
    return;

  const type2tc char_ptr = migrate_type(pointer_typet(char_type()));
  expr2tc adjusted = typecast2tc(char_ptr, src);
  adjusted = sub2tc(
    char_ptr, adjusted, constant_int2tc(migrate_type(index_type()), offset));
  adjusted = typecast2tc(cast.type, adjusted);

  // [expr.static.cast]/11: a null pointer operand yields a null pointer, so
  // the displacement must not be applied to it. Without the guard the
  // check-then-downcast idiom dereferences a non-null (char *)0 - offset.
  expr = if2tc(
    cast.type,
    equality2tc(src, gen_zero(src->type)),
    gen_zero(cast.type),
    adjusted);
}

/// The address of one arm of a conditional operand. An arm that already binds
/// a plain lvalue to the reference type is address_of(lvalue); taking its
/// address again would address a pointer value (#11183).
expr2tc
clang_c_adjust_irep2::conditional_arm_address(const expr2tc &arm, bool implicit)
{
  const bool is_ref_ptr =
    is_pointer_type(arm->type) &&
    to_pointer_type(arm->type).ref_kind != pointer_ref_kindt::NONE;
  if (is_ref_ptr && is_address_of2t(arm))
    return address_of2tc(
      to_pointer_type(arm->type).subtype,
      to_address_of2t(arm).ptr_obj,
      to_address_of2t(arm).implicit);

  // The converter binds a plain lvalue arm with a cast to the reference
  // type; the address is that of the lvalue, not of its value cast.
  if (
    is_ref_ptr && is_typecast2t(arm) && !is_nil_expr(to_typecast2t(arm).from) &&
    !is_pointer_type(to_typecast2t(arm).from->type) &&
    ns.follow(to_pointer_type(arm->type).subtype)->type_id ==
      to_typecast2t(arm).from->type->type_id)
  {
    const expr2tc &lvalue = to_typecast2t(arm).from;
    return address_of2tc(lvalue->type, lvalue, implicit);
  }

  expr2tc addr = address_of2tc(arm->type, arm, implicit);
  adjust_address_of(addr);
  return addr;
}

/// &(cond ? x : y) is (cond ? &x : &y), as clang_c_adjust::adjust_address_of
/// distributes it. Returns false, leaving expr alone, when the arms are absent
/// or differ in type.
bool clang_c_adjust_irep2::distribute_address_of_conditional(expr2tc &expr)
{
  const address_of2t &a = to_address_of2t(expr);
  const if2t &i = to_if2t(a.ptr_obj);
  if (
    is_nil_expr(i.true_value) || is_nil_expr(i.false_value) ||
    i.true_value->type != i.false_value->type)
    return false;

  const expr2tc addr_true = conditional_arm_address(i.true_value, a.implicit);
  const expr2tc addr_false = conditional_arm_address(i.false_value, a.implicit);
  expr = if2tc(addr_true->type, i.cond, addr_true, addr_false, i.location);
  return true;
}

void clang_c_adjust_irep2::adjust_address_of(expr2tc &expr)
{
  const address_of2t &a = to_address_of2t(expr);
  if (is_nil_expr(a.ptr_obj))
    return;

  if (is_if2t(a.ptr_obj) && distribute_address_of_conditional(expr))
    return;

  // A call returning T& or T&&, or a reference member, is a pointer flagged as
  // a reference. Its address is that of the referenced object, not of the
  // pointer value (#11179). A named reference already arrives dereferenced.
  if (
    is_pointer_type(a.ptr_obj->type) &&
    to_pointer_type(a.ptr_obj->type).ref_kind != pointer_ref_kindt::NONE &&
    !is_dereference2t(a.ptr_obj))
  {
    const type2tc &referent = to_pointer_type(a.ptr_obj->type).subtype;
    const expr2tc deref = dereference2tc(referent, a.ptr_obj);
    expr = address_of2tc(referent, deref, a.implicit);
    return;
  }

  // Test the operand's own type rather than ns.follow's resolution of it:
  // migrate_type lowers an incomplete struct to an infinitely sized uint8
  // array, so following decays `&s` on an incomplete-typed object to `&s[0]`,
  // an index legacy never builds -- and there is no element to index, C11
  // 6.5.3.2p3 giving the address the operand's own type. A vector does not
  // decay either (#7907).
  if (!is_array_type(a.ptr_obj->type))
    return;

  // `&row`, where `row` is a row of a 2-D array, has type `S (*)[2]`: an
  // explicit address-of an array-typed *element* is not a decay, and decaying
  // it walks the pointer arithmetic by an element instead of a row
  // (docs/roadmap/scope-clang-cpp-irep2.md §8.4). The legacy arm never fires
  // here because its converter leaves such an index typed as the element.
  if (is_index2t(a.ptr_obj))
    return;

  const type2tc &elem = to_array_type(a.ptr_obj->type).subtype;
  const expr2tc idx =
    index2tc(elem, a.ptr_obj, gen_zero(migrate_type(index_type())));
  expr = address_of2tc(elem, idx, a.implicit);
}

/// IREP2 form of clang_c_adjust::adjust_struct's insertion loop. A struct
/// literal reaches this pass with an operand per *declared* member, while
/// add_padding has given the type its synthetic ones; unpadded, the value is
/// short a component and a downstream member read resolves by position onto the
/// wrong field. pad_struct_operands is the shared helper the Python adjuster
/// already uses for the same job (irep2/irep2_utils.h).
void clang_c_adjust_irep2::adjust_struct(expr2tc &expr)
{
  // The literal's own type is an inline copy the converter recorded before
  // add_padding ran, so ns.follow leaves it short the synthetic members. The
  // padded layout lives on the tag symbol; resolve by name to reach it. Legacy
  // adjust_struct needs no such step -- there the value's type is a
  // symbol_typet, which follow resolves for it.
  const type2tc t = ns.follow(expr->type);
  if (!is_struct_type(t))
    return;

  // The tag symbol's own layout first: it is already padded, and reaching it
  // needs no round trip through the seam -- which matters, because migrate_type
  // carries neither a member's `#bitfield` flag nor its underlying type, so
  // add_padding applied to a back-migrated type sees plain narrow integers and
  // inserts no bit-field pad (scope-clang-cpp-irep2.md §8.3).
  type2tc padded;
  const std::string tag = "tag-" + to_struct_type(t).name.as_string();
  if (
    const symbolt *s = ns.lookup(irep_idt(tag));
    s != nullptr && s->get_type().is_struct())
    padded = s->get_type2();

  // No tag symbol under that name: a struct declared inside a Solidity contract
  // has the qualified tag "tag-struct Base.Book" while the literal's type names
  // it "struct Book", so the lookup misses and the layout is computed from the
  // type itself (scope-solidity-irep2.md §7.37). add_padding is the same
  // function that gave the tag its layout and is idempotent, so a type that
  // already carries its pads is unchanged.
  if (is_nil_type(padded))
  {
    typet legacy = migrate_type_back(t);
    add_padding(legacy, ns);
    padded = migrate_type(legacy);
  }

  if (!is_struct_type(padded))
    return;

  const struct_type2t &st = to_struct_type(padded);
  std::vector<expr2tc> ops = to_constant_struct2t(expr).datatype_members;
  if (ops.size() == st.members.size())
  {
    // The operands were walked first, so a nested literal is already padded
    // while this one still names the converter's inline type, whose member
    // types are the unpadded ones; retype it to the tag's layout.
    if (expr->type != padded)
      expr = constant_struct2tc(padded, ops);
    return;
  }

  ops = pad_struct_operands(st, ops);
  // A residual mismatch is not this pass's to guess at: leave the literal as
  // it stands rather than build one the type cannot describe.
  if (ops.size() == st.members.size())
    expr = constant_struct2tc(padded, ops);
}

/// A union literal names the converter's inline type, recorded before
/// add_padding gave the tag its `union_pad#` member. Retype it to the tag's
/// layout so it is as wide as the variable it initialises.
void clang_c_adjust_irep2::adjust_union(expr2tc &expr)
{
  const type2tc t = ns.follow(expr->type);
  if (!is_union_type(t))
    return;

  const symbolt *s =
    ns.lookup(irep_idt("tag-" + to_union_type(t).name.as_string()));
  if (s == nullptr || !s->get_type().is_union())
    return;

  const type2tc padded = s->get_type2();
  if (expr->type == padded)
    return;

  const constant_union2t &cu = to_constant_union2t(expr);
  expr = constant_union2tc(padded, cu.init_field, cu.datatype_members);
}

/// adjust_struct retypes an element to its tag's padded layout, which leaves
/// an enclosing array literal still naming the unpadded element type. The
/// operands are walked before the node itself, so the retyped elements are
/// already in place here; value_sett::assign's base_type_eq rejects the pair
/// otherwise.
void clang_c_adjust_irep2::adjust_array_subtype(expr2tc &expr)
{
  const constant_array2t &a = to_constant_array2t(expr);
  if (a.datatype_members.empty())
    return;

  const array_type2t &at = to_array_type(expr->type);
  const type2tc &elem = a.datatype_members.front()->type;
  if (
    !is_struct_type(at.subtype) || !is_struct_type(elem) || at.subtype == elem)
    return;

  expr = constant_array2tc(
    array_type2tc(elem, at.array_size, at.size_is_infinite),
    a.datatype_members);
}

/// IREP2 form of clang_c_adjust::adjust_decl's trailing `gen_typecast`: a
/// declaration's initialiser converts to the declared type. Distinct from
/// adjust_plain_assignment, which handles the *expression* form
/// (`sideeffect_assign2t`). Without it a narrower declared type keeps the
/// promoted operand type -- `_ExtInt(10) z = x + y` initialises from an `int`
/// -- and the solver is handed mismatching sorts.
void clang_c_adjust_irep2::adjust_decl_init(expr2tc &expr)
{
  const code_decl2t &d = to_code_decl2t(expr);
  if (is_nil_expr(d.init))
    return;

  expr2tc init = d.init;
  c_implicit_typecast(init, expr->type, ns);

  if (init != d.init)
    expr = code_decl2tc(expr->type, d.value, init, d.location);
}

void clang_c_adjust_irep2::hoist_for_init(expr2tc &expr)
{
  const code_for2t &f = to_code_for2t(expr);
  if (is_nil_expr(f.init))
    return;

  // A default-constructed locationt is empty but not nil, and migrate_expr_back
  // guards only on nil: left default it reaches convert_block, which stamps it
  // on every destructor it unwinds. Same idiom as goto_convert_functions.cpp.
  locationt end_location;
  if (!is_nil_expr(f.body) && is_code_block2t(f.body))
    end_location = to_code_block2t(f.body).end_location;
  else
    end_location.make_nil();

  // pragma_unroll_count is excluded from code_for2t::fields, so it does not
  // participate in equality and a rebuild that drops it compares equal to one
  // that keeps it. Every loop rebuild in this pass has to carry it explicitly.
  const expr2tc bare = code_for2tc(
    expr2tc(), f.cond, f.iter, f.body, f.location, f.pragma_unroll_count);

  // Splice a block-shaped init rather than nesting it: an inner block would end
  // the declaration's scope at its own closing brace, so the variable would be
  // DEAD before the loop that reads it. clang_c_adjust moves the init operand
  // itself, which is why the legacy hoist puts the declaration directly in the
  // wrapper.
  std::vector<expr2tc> ops;
  if (is_code_block2t(f.init))
    for (const expr2tc &op : to_code_block2t(f.init).operands)
      ops.push_back(op);
  else
    ops.push_back(f.init);
  ops.push_back(bare);

  expr = code_block2tc(ops, f.location, end_location);
}

void clang_c_adjust_irep2::adjust_binary_arith_operands(expr2tc &expr)
{
  expr2tc op0 = *expr->get_sub_expr(0);
  expr2tc op1 = *expr->get_sub_expr(1);
  if (is_nil_expr(op0) || is_nil_expr(op1))
    return;

  // A complex operand is adjust_complex_arith's, and it decomposes the node
  // rather than converting it.
  if (is_complex_type(op0->type) || is_complex_type(op1->type))
    return;

  const expr2tc before0 = op0;
  const expr2tc before1 = op1;
  c_implicit_typecast_arithmetic(op0, op1, ns);

  if (op0 != before0 || op1 != before1)
  {
    unsigned i = 0;
    expr->Foreach_operand(
      [&i, &op0, &op1](expr2tc &o) { o = i++ ? op1 : op0; });
  }

  // adjust_expr_binary_arithmetic re-types the node once the operands agree.
  // Not folded into the branch above: the operands can already agree with each
  // other and still disagree with the node.
  if (
    op0->type == op1->type && is_number_type(op0->type) &&
    expr->type != op0->type)
    expr = expr->with_type(op0->type);
}

/// IREP2 form of clang_c_adjust::adjust_expr_shifts. C11 6.5.7p3 performs the
/// integer promotions on each operand separately -- not the usual arithmetic
/// conversions -- and 6.5.7p4 gives the result the promoted left operand's
/// type. A `_Bool` left operand left unpromoted reaches bitwuzla as a
/// one-bit sort where the shift wants a bitvector, and aborts it.
///
/// The `shr` to `lshr`/`ashr` selection legacy also does here has no IREP2
/// counterpart: there is no `shr2t`, so the migration has already chosen.
void clang_c_adjust_irep2::adjust_shift_operands(expr2tc &expr)
{
  expr2tc op0 = *expr->get_sub_expr(0);
  expr2tc op1 = *expr->get_sub_expr(1);
  if (is_nil_expr(op0) || is_nil_expr(op1))
    return;

  const expr2tc before0 = op0;
  const expr2tc before1 = op1;
  c_typecastt c_typecast(ns);
  c_typecast.implicit_typecast_arithmetic(op0);
  c_typecast.implicit_typecast_arithmetic(op1);

  if (op0 != before0 || op1 != before1)
  {
    unsigned i = 0;
    expr->Foreach_operand(
      [&i, &op0, &op1](expr2tc &o) { o = i++ ? op1 : op0; });
  }

  if (
    is_number_type(op0->type) && is_number_type(op1->type) &&
    expr->type != op0->type)
    expr = expr->with_type(op0->type);
}

/// IREP2 form of clang_c_adjust::adjust_side_effect_assignment's "assign" case:
/// the node takes the target's type and the source converts to it. The compound
/// operators ("assign+", ...) are a larger arm carrying a complex lowering of
/// their own, and are left where this mode already had them.
void clang_c_adjust_irep2::adjust_plain_assignment(expr2tc &expr)
{
  adjust_reference(expr);
  const sideeffect_assign2t &a = to_sideeffect_assign2t(expr);
  if (a.op != "assign" || is_nil_expr(a.lhs) || is_nil_expr(a.rhs))
    return;

  const type2tc target = a.lhs->type;
  expr2tc rhs = a.rhs;
  c_implicit_typecast(rhs, target, ns);

  if (rhs != a.rhs || expr->type != target)
    expr =
      sideeffect_assign2tc(target, a.op, a.lhs, rhs, a.location, a.member_init);
}

/// The shift spellings clang_c_adjust promotes operand by operand (C11 6.5.7p3)
/// instead of applying the usual arithmetic conversions.
static bool is_shift_assignment(const irep_idt &op)
{
  return op == "assign_shl" || op == "assign_shr" || op == "assign_lshr" ||
         op == "assign_ashr";
}

/// An E1 wider than int with no rank (rank_integer) misses the usual
/// conversions; the C converter already cast E2 to the computation type
/// (#10135).
static void promote_to_computation_type(expr2tc &lhs, const expr2tc &rhs)
{
  if (
    is_bv_type(lhs) && lhs->type != rhs->type &&
    (is_fractional_type(rhs->type) ||
     (is_bv_type(rhs) && rhs->type->get_width() >= lhs->type->get_width())))
    lhs = typecast2tc(rhs->type, lhs);
}

void clang_c_adjust_irep2::adjust_compound_assignment(expr2tc &expr)
{
  const sideeffect_assign2t &a = to_sideeffect_assign2t(expr);

  // `>>=` arrives kind-less from the Solidity converter, and remove_sideeffects
  // handles only the resolved spellings (goto_sideeffects.cpp) -- it aborts
  // with "cannot remove side effect (assign_shr)" otherwise. clang_c_adjust
  // keeps the same rewrite for the same reason; the C converter picks the kind
  // itself.
  if (a.op == "assign_shr" && is_number_type(a.rhs->type))
  {
    if (is_unsignedbv_type(a.lhs->type) || is_signedbv_type(a.lhs->type))
    {
      const irep_idt kind =
        is_unsignedbv_type(a.lhs->type) ? "assign_lshr" : "assign_ashr";
      expr = sideeffect_assign2tc(expr->type, kind, a.lhs, a.rhs, a.location);
      return;
    }
  }

  if (a.op == "assign" || is_nil_expr(a.lhs) || is_nil_expr(a.rhs))
    return;

  if (is_shift_assignment(a.op))
  {
    // The converter already promoted the count; promote E1 too (#9436).
    expr2tc lhs = a.lhs;
    c_typecastt(ns).implicit_typecast_arithmetic(lhs);
    if (lhs != a.lhs)
      expr = sideeffect_assign2tc(
        expr->type, a.op, lhs, a.rhs, a.location, a.member_init);
    return;
  }

  if (is_complex_type(a.lhs->type) || is_complex_type(a.rhs->type))
  {
    lower_complex_compound_assignment(expr);
    return;
  }

  const type2tc target = a.lhs->type;
  expr2tc lhs = a.lhs;
  expr2tc rhs = a.rhs;
  c_implicit_typecast_arithmetic(lhs, rhs, ns);

  promote_to_computation_type(lhs, rhs);

  if (lhs != a.lhs || rhs != a.rhs || expr->type != target)
    expr =
      sideeffect_assign2tc(target, a.op, lhs, rhs, a.location, a.member_init);
}

/// IREP2 form of the `gen_typecast_bool` each of adjust_ifthenelse,
/// adjust_while and adjust_for applies to its controlling expression.
/// goto_convert's branch lowering rejects a non-boolean guard, so this is the
/// statement-level counterpart of adjust_if_expr's operand half.
void clang_c_adjust_irep2::adjust_statement_condition(expr2tc &expr)
{
  expr2tc cond;
  if (is_code_ifthenelse2t(expr))
    cond = to_code_ifthenelse2t(expr).cond;
  else if (is_code_while2t(expr))
    cond = to_code_while2t(expr).cond;
  else if (is_code_dowhile2t(expr))
    cond = to_code_dowhile2t(expr).cond;
  else
    cond = to_code_for2t(expr).cond;

  // A `for` may omit its condition entirely.
  if (is_nil_expr(cond) || is_bool_type(cond->type))
    return;

  const expr2tc before = cond;
  c_implicit_typecast(cond, get_bool_type(), ns);
  if (cond == before)
    return;

  if (is_code_ifthenelse2t(expr))
  {
    const code_ifthenelse2t &i = to_code_ifthenelse2t(expr);
    expr = code_ifthenelse2tc(cond, i.then_case, i.else_case, i.location);
  }
  else if (is_code_while2t(expr))
  {
    const code_while2t &w = to_code_while2t(expr);
    expr = code_while2tc(cond, w.body, w.location, w.pragma_unroll_count);
  }
  else if (is_code_dowhile2t(expr))
  {
    const code_dowhile2t &w = to_code_dowhile2t(expr);
    expr = code_dowhile2tc(cond, w.body, w.location, w.pragma_unroll_count);
  }
  else
  {
    const code_for2t &f = to_code_for2t(expr);
    expr = code_for2tc(
      f.init, cond, f.iter, f.body, f.location, f.pragma_unroll_count);
  }
}

void clang_c_adjust_irep2::adjust_increment_reference(expr2tc &expr)
{
  adjust_reference(expr);
}

void clang_c_adjust_irep2::adjust_relational(expr2tc &expr)
{
  expr2tc op0 = *expr->get_sub_expr(0);
  expr2tc op1 = *expr->get_sub_expr(1);
  if (is_nil_expr(op0) || is_nil_expr(op1))
    return;

  if (is_complex_type(op0->type) || is_complex_type(op1->type))
  {
    adjust_complex_equality(expr);
    return;
  }

  const expr2tc before0 = op0;
  const expr2tc before1 = op1;
  c_implicit_typecast_arithmetic(op0, op1, ns);

  if (op0 != before0 || op1 != before1)
  {
    // In-place operand surgery: never round-trip a resolved subtree through
    // migrate_expr_back (docs/roadmap/frontends-to-irep2.md §38.3).
    unsigned i = 0;
    expr->Foreach_operand(
      [&i, &op0, &op1](expr2tc &o) { o = i++ ? op1 : op0; });
  }

  // Unconditionally, and after the conversion -- the order clang_c_adjust uses
  // here, unlike the assignment arm, which dereferences first or it casts the
  // source to the reference type. Behind the early return above it never ran:
  // a comparison whose operands already agree returns before reaching it, which
  // is most of them (scope-clang-cpp-irep2.md §3.16).
  adjust_reference(expr);
}

void clang_c_adjust_irep2::adjust_if_expr(expr2tc &expr)
{
  const if2t &i = to_if2t(expr);
  expr2tc cond = i.cond;
  expr2tc tv = i.true_value;
  expr2tc fv = i.false_value;

  if (!is_nil_expr(cond) && !is_bool_type(cond->type))
    c_implicit_typecast(cond, get_bool_type(), ns);

  if (!is_nil_expr(tv) && tv->type != expr->type)
    c_implicit_typecast(tv, expr->type, ns);
  if (!is_nil_expr(fv) && fv->type != expr->type)
    c_implicit_typecast(fv, expr->type, ns);

  if (cond != i.cond || tv != i.true_value || fv != i.false_value)
    expr = if2tc(expr->type, cond, tv, fv, i.location);
}

/// A function designator used as a value is sugar for `&f`
/// (clang_c_adjust::adjust_symbol). Applied from the parent rather than at the
/// symbol itself: `address_of2t` asserts its operand is not another address_of,
/// so a user-written `&f` must not be wrapped again -- where the legacy pass
/// builds `&(&f)` and collapses it in adjust_address_of, this never builds it.
void clang_c_adjust_irep2::adjust_function_designators(expr2tc &expr)
{
  if (is_address_of2t(expr))
    return;

  // Not into an allocation side effect's carriage: wrapping a replaced
  // operator delete in the `&f` sugar leaves goto_convert's convert_cpp_delete
  // reading a pointer where it wants a code type, and it then indexes an empty
  // argument list (github #6494).
  if (is_alloc_sideeffect(expr))
    return;

  expr->Foreach_operand([](expr2tc &op) {
    if (!is_nil_expr(op) && is_symbol2t(op) && is_code_type(op->type))
      op = address_of2tc(op->type, op, true);
  });
}

void clang_c_adjust_irep2::adjust_call_callee(expr2tc &expr)
{
  const std::optional<call_view> call = as_call(expr);
  if (!call)
    return;

  // A local copy of the callee, as the original kept, independent of the slot
  // the write-backs below overwrite.
  const expr2tc callee = *call->callee;
  if (is_nil_expr(callee))
    return;

  // `f(x)` arrives as a call through the &f sugar adjust_symbol inserted; strip
  // it back off so goto_convert sees a direct call. A user-written `(&f)(x)`
  // carries the same shape and is told apart only by the implicit bit (§100).
  if (is_address_of2t(callee) && to_address_of2t(callee).implicit)
  {
    *call->callee = to_address_of2t(callee).ptr_obj;
    return;
  }

  if (!is_pointer_type(callee->type))
    return;

  *call->callee = dereference2tc(to_pointer_type(callee->type).subtype, callee);
}

/// True when \p arg is bound to parameter \p i of \p callee rather than
/// converted to its type -- `va_start(ap, n)` hands the callee `&ap`.
///
/// `pointer_type2t` has no field for the `#reference` bit
/// `clang_c_convertert::get_type` sets, so `migrate_type` drops it and the rule
/// `c_typecastt::implicit_typecast_followed` applies on the legacy path cannot
/// be stated against the IREP2 types. It survives on the symbol's legacy
/// `typet`, which is what this reads -- the same route the implicit-callee arm
/// above already takes to recover a base name. The rest of the conjunction is
/// legacy's own precondition, kept whole so the two paths decide alike.
///
/// Whether a parameter is a reference is a property of the target, not of the
/// callee's name: clang's `A` builtin-type code is an lvalue reference where
/// `__builtin_va_list` is a pointer or a struct, and an already-decayed
/// pointer where it is an array (x86-64 Linux). Reading the bit follows the
/// target; a name test would take the address on both.
/// \p rk receives the reference kind the legacy declaration spells, which the
/// IREP2 parameter type need not carry -- that asymmetry is why the check below
/// reads the declaration at all.
static bool binds_by_reference(
  const expr2tc &callee,
  const expr2tc &arg,
  const type2tc &param,
  std::size_t i,
  const contextt &context,
  const namespacet &ns,
  pointer_ref_kindt &rk)
{
  // address_of2t asserts its operand is not another address_of, so a caller
  // that already took the address is left alone.
  if (is_address_of2t(arg) || !is_pointer_type(param) || arg->type == param)
    return false;

  // Both sides are followed: a `struct __va_list` va_list (aarch64) reaches
  // here as a symbol type on the argument and a struct type under the
  // parameter, and comparing them unfollowed misses the binding.
  if (
    ns.follow(to_pointer_type(param).subtype)->type_id !=
    ns.follow(arg->type)->type_id)
    return false;

  if (!is_symbol2t(callee))
    return false;

  const symbolt *s = context.find_symbol(to_symbol2t(callee).thename);
  if (s == nullptr || !s->get_type().is_code())
    return false;

  const code_typet::argumentst &decl = to_code_type(s->get_type()).arguments();
  if (i >= decl.size() || !is_lvalue_or_rvalue_reference(decl[i].type()))
    return false;

  rk = is_rvalue_reference(decl[i].type()) ? pointer_ref_kindt::RVALUE
                                           : pointer_ref_kindt::LVALUE;
  return true;
}

/// IREP2 form of the callee refresh in
/// clang_c_adjust::adjust_side_effect_function_call: a converter can leave the
/// callee's type incomplete -- the Solidity frontend emits a call whose callee
/// has no `code` type at all -- and legacy repairs it by rebuilding the symbol
/// expression from the table. Aligning the call's *own* type to the callee's
/// return type is C++'s, not C's (align_se_function_call_return_type is empty
/// in clang_c_adjust), so that half is a hook.
void clang_c_adjust_irep2::adjust_call_signature(expr2tc &expr)
{
  const symbolt *callee_symbol = nullptr;

  {
    const std::optional<call_view> call = as_call(expr);
    if (!call)
      return;

    const expr2tc &callee = *call->callee;
    if (is_nil_expr(callee) || !is_symbol2t(callee))
      return;

    const symbol2t &sym = to_symbol2t(callee);
    callee_symbol = context.find_symbol(sym.thename);
    if (callee_symbol == nullptr)
      return;

    const type2tc table_type = migrate_symbol_type(*callee_symbol);
    if (!is_code_type(table_type))
      return;

    if (callee->type != table_type)
      *call->callee = symbol2tc(
        table_type,
        sym.thename,
        sym.rlevel,
        sym.level1_num,
        sym.level2_num,
        sym.thread_num,
        sym.node_num);
  }

  // The view is dead here on purpose: the hook may rebind `expr`.
  align_call_return_type(expr, *callee_symbol);
}

void clang_c_adjust_irep2::adjust_call_arguments(expr2tc &expr)
{
  const std::optional<call_view> call = as_call(expr);
  if (!call)
    return;

  const expr2tc &callee = *call->callee;
  if (is_nil_expr(callee))
    return;

  std::vector<expr2tc> &args = *call->arguments;

  type2tc ct = callee->type;
  if (is_pointer_type(ct))
    ct = to_pointer_type(ct).subtype;
  if (!is_code_type(ct))
    return;

  const std::vector<type2tc> &params = to_code_type(ct).arguments;

  for (std::size_t i = 0; i < args.size(); i++)
  {
    expr2tc &arg = args[i];
    if (is_nil_expr(arg))
      continue;

    if (i < params.size())
    {
      // Two function-pointer types differing only in argument_names denote the
      // same type (C11 6.7.6.3p15); casting between them is a divergence, not a
      // conversion (§100.1).
      if (same_function_pointer_ignoring_argument_names(arg->type, params[i]))
        continue;

      // Converted instead of bound, `va_start` gets the va_list's own value
      // and the callee initialises whatever that value happens to point at.
      // Not a plain address_of: the binding has to distribute over a
      // conditional and keep the reference kind, or the legacy pipeline reading
      // the written-back tree no longer sees a reference and takes the pointer
      // conversion instead (docs/roadmap/scope-clang-cpp-irep2.md §3.20).
      pointer_ref_kindt rk = pointer_ref_kindt::LVALUE;
      if (binds_by_reference(callee, arg, params[i], i, context, ns, rk))
      {
        take_reference_address(arg, rk);
        continue;
      }

      c_implicit_typecast(arg, params[i], ns);
    }
    else if (is_array_type(ns.follow(arg->type)))
      // A variadic argument has no parameter type to convert against; only the
      // array decay is owed.
      c_implicit_typecast(arg, pointer_type2tc(get_empty_type()), ns);
  }
}

void clang_c_adjust_irep2::adjust_boolean_operands(expr2tc &expr)
{
  expr->Foreach_operand([this](expr2tc &op) {
    if (!is_nil_expr(op) && !is_bool_type(op->type))
      c_implicit_typecast(op, get_bool_type(), ns);
  });
}

/// An expression statement whose value has array type -- `y->ss;` where `y`
/// points at a struct with an array member -- is rewritten to `&y->ss[0]`.
/// clang_c_adjust does this because the dereference code does not assume such
/// an object exists; the statement's value is unused, so taking the first
/// element's address is free (clang_c_adjust_code.cpp:57-74).
///
/// An assignment operand is exempt there and here: the array is the assignment
/// target, not a value being discarded.
void clang_c_adjust_irep2::adjust_expression_statement(expr2tc &expr)
{
  const code_expression2t &stmt = to_code_expression2t(expr);
  const expr2tc &op = stmt.operand;
  if (is_nil_expr(op) || is_sideeffect_assign2t(op) || is_code_assign2t(op))
    return;

  /* Only an array decays (C11 6.3.2.1p3); a vector is a value, and the last
   * statement of a statement expression is used (#7906). */
  const type2tc t = ns.follow(op->type);
  if (!is_array_type(t))
    return;

  const type2tc &elem = to_array_type(t).subtype;
  expr = code_expression2tc(
    address_of2tc(
      elem, index2tc(elem, op, gen_zero(migrate_type(index_type())))),
    stmt.location);
}

/// `*a` on an array is `a[0]` (C11 6.5.3.2p4 through the 6.3.2.1p3 decay), and
/// clang_c_adjust::adjust_dereference rewrites it to that index. Left as a
/// dereference the node reaches the encoder as a pointer built from an array
/// rather than a named element, and it aborts there: `Unexpected type in
/// int/ptr typecast`.
///
/// Legacy tests `is_array_like`, which also admits a vector; clang rejects
/// `*v` on one ("indirection requires pointer operand"), so no input reaches
/// that half and it is not reproduced here. Incomplete arrays need no arm of
/// their own -- migrate_type gives them array_type2t with size_is_infinite.
/// Not every shape aborts: `*"abc"` returned a wrong verdict instead.
///
/// Then: dereferencing a pointer to a function yields a function designator,
/// which converts straight back to a pointer (C11 6.3.2.1p4) -- so `*f` is `f`,
/// and `******f` too. Left bare, the code-typed dereference reaches a consumer
/// that wants a pointer.
///
/// Legacy's remaining arm retypes the node to the pointer's subtype; the
/// migration already builds that type, so no corpus input distinguishes it.
void clang_c_adjust_irep2::adjust_ptr_mem(expr2tc &expr)
{
  const ptr_mem2t &pm = to_ptr_mem2t(expr);
  if (is_nil_expr(pm.source_value) || is_nil_expr(pm.member_pointer))
    return;

  expr2tc base = pm.source_value;
  if (is_pointer_type(base->type))
    base = dereference2tc(to_pointer_type(base->type).subtype, base);

  // A pointer to *data* member carries the member's own type; only the bound
  // member function is the placeholder legacy replaces.
  if (!is_empty_type(expr->type))
  {
    if (base != pm.source_value)
      expr = ptr_mem2tc(expr->type, base, pm.member_pointer);
    return;
  }

  const expr2tc &func = pm.member_pointer;
  if (!is_pointer_type(func->type))
    return;

  const type2tc &pointee = to_pointer_type(func->type).subtype;
  if (!is_code_type(pointee))
    return;

  // Legacy prepends the *type* of `&base` and leaves the argument itself to the
  // call site; kept identical so both paths hand goto_convert the same callee.
  const code_type2t &ct = to_code_type(pointee);
  std::vector<type2tc> args{pointer_type2tc(base->type)};
  args.insert(args.end(), ct.arguments.begin(), ct.arguments.end());
  std::vector<irep_idt> names{irep_idt()};
  names.insert(names.end(), ct.argument_names.begin(), ct.argument_names.end());

  expr = func->with_type(
    pointer_type2tc(code_type2tc(args, ct.ret_type, names, ct.ellipsis)));
}

void clang_c_adjust_irep2::adjust_dereference(expr2tc &expr)
{
  const expr2tc pointer = to_dereference2t(expr).value;
  const type2tc op_type = ns.follow(pointer->type);

  if (is_array_type(op_type))
    expr = index2tc(
      to_array_type(op_type).subtype,
      pointer,
      gen_zero(migrate_type(index_type())));
  else if (is_pointer_type(op_type))
    // The C++ converter leaves `*this` typed empty for the adjust pass to
    // fill in. Kept empty, every member offset resolved below it is taken
    // against the wrong struct and the base subobject reads the derived
    // object's leading storage.
    expr = dereference2tc(to_pointer_type(op_type).subtype, pointer);

  if (!is_code_type(expr->type))
    return;

  expr = address_of2tc(expr->type, expr, true);
}

/// IREP2 form of clang_c_adjust::lower_complex_compound_assignment. `a op= b`
/// over a complex operand becomes `a = a op b`, with the binary node handed to
/// adjust_complex_arith for the component-level decomposition. goto_convert's
/// remove_assignment rebuilds the compound form long after adjustment, so a
/// node left here reaches the SMT layer as a raw complex operator and the
/// backend faults on it (#6713).
void clang_c_adjust_irep2::lower_complex_compound_assignment(expr2tc &expr)
{
  const sideeffect_assign2t &a = to_sideeffect_assign2t(expr);

  // adjust_complex_arith reads each operand twice, once per component, so a
  // side-effecting target would be evaluated twice. Same decline as there.
  if (contains_sideeffect(a.lhs))
    return;

  const type2tc &ct = a.lhs->type;

  // `a *= 2.0f` leaves the scalar as-is, and the arithmetic node's consistency
  // check rejects an operand narrower than its type before adjust_complex_arith
  // gets to promote it. Promote here, the same way that function does.
  expr2tc rhs = a.rhs;
  if (!is_complex_type(rhs->type))
    rhs = constant_struct2tc(
      ct, std::vector<expr2tc>{rhs, gen_zero(to_complex_type(ct).subtype)});

  expr2tc binop;
  if (a.op == "assign+")
    binop = add2tc(ct, a.lhs, rhs);
  else if (a.op == "assign-")
    binop = sub2tc(ct, a.lhs, rhs);
  else if (a.op == "assign*")
    binop = mul2tc(ct, a.lhs, rhs);
  else if (a.op == "assign_div")
    binop = div2tc(ct, a.lhs, rhs);
  else
    return;

  const expr2tc before = binop;
  adjust_complex_arith(binop);
  // It declines on a side-effecting operand; leave the node rather than emit a
  // plain assignment of an undecomposed complex operator.
  if (binop == before)
    return;

  expr =
    sideeffect_assign2tc(ct, "assign", a.lhs, binop, a.location, a.member_init);
}

/// clang emits `ieee_*` for scalar float arithmetic itself, but hands over a
/// plain `+`/`-`/`*`/`/` when the operands are vectors of float and leaves
/// clang_c_adjust::adjust_float_arith to promote it. Unpromoted, the backend is
/// handed a bitvector operator over a floating-point vector and aborts.
///
/// The legacy arm returns before attaching a rounding mode for a vector ("BUG:
/// setting rounding_mode breaks migration"), and migrate_rounding_mode then
/// synthesises the default symbol for the attribute-less node -- so the node
/// the default path produces carries that symbol, and this builds the same one.
void clang_c_adjust_irep2::adjust_vector_float_arith(expr2tc &expr)
{
  const type2tc t = ns.follow(expr->type);
  if (!is_vector_type(t) || !is_floatbv_type(to_vector_type(t).subtype))
    return;

  const expr2tc &l = *expr->get_sub_expr(0);
  const expr2tc &r = *expr->get_sub_expr(1);
  if (is_nil_expr(l) || is_nil_expr(r))
    return;

  const expr2tc rm = symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode");

  if (is_add2t(expr))
    expr = ieee_add2tc(expr->type, l, r, rm);
  else if (is_sub2t(expr))
    expr = ieee_sub2tc(expr->type, l, r, rm);
  else if (is_mul2t(expr))
    expr = ieee_mul2tc(expr->type, l, r, rm);
  else if (is_div2t(expr))
    expr = ieee_div2tc(expr->type, l, r, rm);
}

void clang_c_adjust_irep2::bind_sideeffect_operand(
  expr2tc &op,
  std::vector<expr2tc> &block)
{
  if (!contains_sideeffect(op))
    return;

  // file_local with a module, so that c_link renames a clash across TUs.
  const std::string path = enclosing_location.file().as_string();
  const std::string file = path.substr(path.find_last_of("/\\") + 1);
  symbolt &tmp = tmp_symbol.new_symbol(
    context,
    op->type,
    path + ":" + enclosing_location.get_line().as_string() + "$complex$");
  tmp.mode = "C";
  tmp.module = file.substr(0, file.find_last_of('.'));
  tmp.file_local = true;
  tmp.location = enclosing_location;

  block.push_back(code_decl2tc(op->type, tmp.id, op, enclosing_location));
  op = symbol2tc(op->type, tmp.id);
}

void clang_c_adjust_irep2::finish_complex_lowering(
  expr2tc &expr,
  const expr2tc &result,
  std::vector<expr2tc> &block)
{
  if (block.empty())
  {
    expr = result;
    return;
  }

  // Nil rather than default-constructed: see hoist_for_init.
  locationt end_location;
  end_location.make_nil();

  block.push_back(code_expression2tc(result, enclosing_location));
  expr = sideeffect2tc(
    result->type,
    code_block2tc(block, enclosing_location, end_location),
    expr2tc(),
    std::vector<expr2tc>(),
    type2tc(),
    sideeffect_allockind::statement_expression,
    enclosing_location);
}

void clang_c_adjust_irep2::adjust_complex_arith(expr2tc &expr)
{
  expr2tc op0 = *expr->get_sub_expr(0);
  expr2tc op1 = *expr->get_sub_expr(1);

  if (
    is_nil_expr(op0) || is_nil_expr(op1) ||
    (!is_complex_type(op0->type) && !is_complex_type(op1->type)))
    return;

  // Each operand is read twice below, once per component, so lowering one that
  // performs a side effect would evaluate it twice. bind_sideeffect_operand
  // would avoid that, but the C17 Annex G rules of lower_real_complex and
  // recover_complex_infinities are unported: declining leaves the node where
  // this mode already had it, where lowering could prove a false assertion.
  if (contains_sideeffect(op0) || contains_sideeffect(op1))
    return;

  const type2tc ct = is_complex_type(op0->type) ? op0->type : op1->type;
  const type2tc et = to_complex_type(ct).subtype;

  auto promote = [&ct, &et](expr2tc &e) {
    if (!is_complex_type(e->type))
      e = constant_struct2tc(ct, std::vector<expr2tc>{e, gen_zero(et)});
  };
  promote(op0);
  promote(op1);

  // migrate_expr synthesises the same rounding-mode symbol for a legacy
  // ieee_* node that carries none, which is what clang_c_adjust emits here.
  const expr2tc rm = symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode");
  const bool fp = is_floatbv_type(et);

  auto mk = [&et, &rm, fp](char op, const expr2tc &l, const expr2tc &r) {
    switch (op)
    {
    case '+':
      return fp ? expr2tc(ieee_add2tc(et, l, r, rm))
                : expr2tc(add2tc(et, l, r));
    case '-':
      return fp ? expr2tc(ieee_sub2tc(et, l, r, rm))
                : expr2tc(sub2tc(et, l, r));
    case '*':
      return fp ? expr2tc(ieee_mul2tc(et, l, r, rm))
                : expr2tc(mul2tc(et, l, r));
    default:
      return fp ? expr2tc(ieee_div2tc(et, l, r, rm))
                : expr2tc(div2tc(et, l, r));
    }
  };

  const expr2tc ar = member2tc(et, op0, "real");
  const expr2tc ai = member2tc(et, op0, "imag");
  const expr2tc br = member2tc(et, op1, "real");
  const expr2tc bi = member2tc(et, op1, "imag");

  expr2tc re;
  expr2tc im;
  switch (expr->expr_id)
  {
  case expr2t::add_id:
    re = mk('+', ar, br);
    im = mk('+', ai, bi);
    break;

  case expr2t::sub_id:
    re = mk('-', ar, br);
    im = mk('-', ai, bi);
    break;

  case expr2t::mul_id:
    re = mk('-', mk('*', ar, br), mk('*', ai, bi));
    im = mk('+', mk('*', ar, bi), mk('*', ai, br));
    break;

  default:
  {
    assert(is_div2t(expr));
    const expr2tc denom = mk('+', mk('*', br, br), mk('*', bi, bi));
    re = mk('/', mk('+', mk('*', ar, br), mk('*', ai, bi)), denom);
    im = mk('/', mk('-', mk('*', ai, br), mk('*', ar, bi)), denom);
    break;
  }
  }

  expr = constant_struct2tc(ct, std::vector<expr2tc>{re, im});
}

/// IREP2 form of clang_c_adjust::lower_complex_equality (C17 6.5.9p4).
void clang_c_adjust_irep2::adjust_complex_equality(expr2tc &expr)
{
  if (!is_equality2t(expr) && !is_notequal2t(expr))
    return;

  expr2tc op0 = *expr->get_sub_expr(0);
  expr2tc op1 = *expr->get_sub_expr(1);

  std::vector<expr2tc> bindings;
  bind_sideeffect_operand(op0, bindings);
  bind_sideeffect_operand(op1, bindings);

  auto part = [](const expr2tc &e, const irep_idt &name) -> expr2tc {
    if (is_complex_type(e->type))
      return member2tc(to_complex_type(e->type).subtype, e, name);
    return name == "imag" ? gen_zero(e->type) : e;
  };

  auto part_equal = [&](const irep_idt &name) -> expr2tc {
    expr2tc l = part(op0, name);
    expr2tc r = part(op1, name);
    c_implicit_typecast_arithmetic(l, r, ns);
    return equality2tc(l, r);
  };

  const expr2tc eq = and2tc(part_equal("real"), part_equal("imag"));
  finish_complex_lowering(
    expr, is_notequal2t(expr) ? expr2tc(not2tc(eq)) : eq, bindings);
}

/// C11 6.5.3.3: the operand of unary `-` and `~` undergoes integer promotion,
/// so a boolean one -- a comparison, `||` or `&&` -- becomes int. Left boolean
/// it reaches the solver where a bitvector is wanted (#4078).
void clang_c_adjust_irep2::promote_unary_bool_operand(expr2tc &expr)
{
  const expr2tc &op = *expr->get_sub_expr(0);
  if (is_nil_expr(op) || !is_bool_type(op->type) || is_bool_type(expr->type))
    return;

  expr2tc promoted = op;
  c_implicit_typecast(promoted, expr->type, ns);
  if (promoted == op)
    return;

  expr = is_neg2t(expr) ? expr2tc(neg2tc(expr->type, promoted))
                        : expr2tc(bitnot2tc(expr->type, promoted));
}

void clang_c_adjust_irep2::adjust_complex_unary(expr2tc &expr)
{
  expr2tc op = *expr->get_sub_expr(0);
  std::vector<expr2tc> bindings;
  bind_sideeffect_operand(op, bindings);

  const type2tc ct = expr->type;
  const type2tc et = to_complex_type(ct).subtype;

  // No ieee_ form is needed here, unlike the binary operators: negation is a
  // sign-bit flip, exact and independent of the rounding mode.
  expr2tc re = member2tc(et, op, "real");
  if (is_neg2t(expr))
    re = neg2tc(et, re);
  const expr2tc im = neg2tc(et, member2tc(et, op, "imag"));

  finish_complex_lowering(
    expr, constant_struct2tc(ct, std::vector<expr2tc>{re, im}), bindings);
}

void clang_c_adjust_irep2::declare_polymorphic_builtin(expr2tc &expr)
{
  const std::optional<call_view> call = as_call(expr);
  if (!call)
    return;

  const expr2tc callee = *call->callee;
  if (is_nil_expr(callee) || !is_symbol2t(callee))
    return;

  // Location stays per site, not in the call view: both spellings carry one of
  // their own; enclosing_location is the fallback for a sideeffect2t built
  // without one (§136).
  locationt loc = enclosing_location;
  if (is_code_function_call2t(expr))
    loc = to_code_function_call2t(expr).location;
  else if (const locationt &l = to_sideeffect2t(expr).location; l.is_not_nil())
    loc = l;

  // Every arm of the matcher selects on argument *types* alone -- the first for
  // the atomic/sync builtins, the last for the overflow and carry ones -- so
  // the values need not cross the seam. A future arm that reads a value gets a
  // nil operand and fails visibly rather than silently selecting wrong.
  exprt::operandst arg_types;
  arg_types.reserve(call->arguments->size());
  for (const expr2tc &arg : *call->arguments)
  {
    if (is_nil_expr(arg))
      return;
    arg_types.emplace_back("nil", migrate_type_back(arg->type));
  }

  const irep_idt id = to_symbol2t(callee).thename;

  symbol_exprt legacy_callee(id, migrate_type_back(callee->type));
  legacy_callee.name(get_pretty_name(id2string(id)));
  legacy_callee.location() = loc;

  const exprt poly = clang_c_adjust::declare_gcc_polymorphic_builtin(
    legacy_callee, arg_types, loc, context);
  if (poly.is_nil())
    return;

  expr2tc target;
  migrate_expr(poly, target);
  *call->callee = target;
}

void clang_c_adjust_irep2::declare_implicit_callee(const expr2tc &expr)
{
  // A bare `f(x);` statement is a sideeffect2t of kind function_call, not a
  // code_function_call2t; both spellings reach here. The const overload keeps
  // this a read-only, non-detaching decode.
  const std::optional<const_call_view> call = as_call(expr);
  if (!call)
    return;

  const expr2tc &callee = *call->callee;
  if (is_nil_expr(callee) || !is_symbol2t(callee))
    return;

  // Location stays per site: both spellings carry one of their own since §136,
  // which is what made the caller's statement-location fallback redundant
  // (§141). A statement location would name the statement rather than the
  // callee -- `int x = f(1);` would report the column of `int`.
  locationt loc;
  if (is_code_function_call2t(expr))
    loc = to_code_function_call2t(expr).location;
  else if (const locationt &l = to_sideeffect2t(expr).location; l.is_not_nil())
    loc = l;

  const irep_idt id = to_symbol2t(callee).thename;
  if (context.find_symbol(id) != nullptr)
    return;

  // symbol2t carries only the linkage identifier, so the base name
  // clang_c_adjust copies off the symbol expression (`f_op.name()`) has to be
  // recovered from it. do_function_call_symbol matches
  // `assert`/`__ESBMC_assume` and the rest on the base name, so leaving the
  // identifier here leaves an assert as a plain FUNCTION_CALL (§90.2).
  symbolt sym;
  sym.id = id;
  sym.name = get_pretty_name(id2string(id));
  sym.location = std::move(loc);
  // The callee's type is already IREP2 here, so store it: the back-migration
  // this replaced discarded it and the lazy legacy derivation reproduces the
  // same typet on demand (docs/roadmap/scope-clang-c-irep2.md §147).
  sym.set_type(callee->type);
  sym.mode = "C";
  context.add(sym);
}

void adjust_comma_at_dispatch(exprt &expr, const namespacet &ns)
{
  const namespacet *old_ns = std::exchange(migrate_namespace_lookup, &ns);

  expr2tc e;
  migrate_expr(expr, e);
  const code_comma2t &c = to_code_comma2t(e);
  expr = migrate_expr_back(code_comma2tc(c.side_2->type, c.side_1, c.side_2));

  migrate_namespace_lookup = old_ns;
}

void clang_c_adjust_irep2::adjust_member(expr2tc &expr)
{
  const member2t &m = to_member2t(expr);
  expr2tc base = m.source_value;

  if (is_pointer_type(base->type))
    base = dereference2tc(to_pointer_type(base->type).subtype, base);
  else if (is_array_type(base->type))
    base = index2tc(
      to_array_type(base->type).subtype,
      base,
      gen_zero(migrate_type(index_type())));
  else
    return;

  expr = member2tc(expr->type, base, m.member);
}

void clang_c_adjust_irep2::adjust_index(expr2tc &expr)
{
  const index2t &idx = to_index2t(expr);
  expr2tc array_expr = idx.source_value;
  expr2tc index_expr = idx.index;

  // The operands may be the other way round: `i[a]` is legal C.
  if (
    const type2tc a = ns.follow(array_expr->type),
    i = ns.follow(index_expr->type);
    !is_array_type(a) && !is_pointer_type(a) &&
    (is_array_type(i) || is_pointer_type(i)))
    std::swap(array_expr, index_expr);

  // migrate_type(index_type()), not index_type2(): despite the name they are
  // different types -- index_type() is signed_size_type(), index_type2() is
  // get_int_type(config.ansi_c.address_width) -- so the latter leaves a
  // non-constant subscript uncast where the legacy arm casts it.
  c_implicit_typecast(index_expr, migrate_type(index_type()), ns);

  const type2tc final_array_type = ns.follow(array_expr->type);

  // p[i] is syntactic sugar for *(p+i).
  if (is_pointer_type(final_array_type))
  {
    expr = dereference2tc(
      expr->type, add2tc(array_expr->type, array_expr, index_expr));
    return;
  }

  if (!is_array_type(final_array_type) && !is_vector_type(final_array_type))
  {
    // The base is neither array, vector nor pointer -- typically a struct that
    // appears in array context because two TUs declared the same external
    // symbol with conflicting types. Rewrite `base[i]` as `*((T*)&base + i)`.
    const type2tc elem_type = expr->type;
    const type2tc ptr_type = pointer_type2tc(elem_type);

    expr2tc addr_of =
      address_of2tc(pointer_type2tc(array_expr->type), array_expr);
    c_implicit_typecast(addr_of, ptr_type, ns);

    expr = dereference2tc(elem_type, add2tc(ptr_type, addr_of, index_expr));
    return;
  }

  expr = index2tc(expr->type, array_expr, index_expr);
}
