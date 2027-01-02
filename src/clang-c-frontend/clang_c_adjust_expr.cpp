#include <clang-c-frontend/clang_c_adjust.h>
#include <clang-c-frontend/clang_c_base_layout.h>
#include <clang-c-frontend/clang_c_adjust_irep2.h>
#include <clang-c-frontend/builtin_names.h>
#include <clang-c-frontend/padding.h>
#include <clang-c-frontend/typecast.h>
#include <util/arith/arith_tools.h>
#include <util/arith/bitvector.h>
#include <util/lang/c_types.h>
#include <util/lang/c_sizeof.h>
#include <util/symtab/base_subobject.h>
#include <util/symtab/cprover_prefix.h>
#include <util/expr/expr_util.h>
#include <util/arith/ieee_float.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/base/prefix.h>
#include <util/irep/std_code.h>
#include <util/expr/type_byte_size.h>
#include <irep2/irep2_expr.h>
#include <unordered_set>

clang_c_adjust::clang_c_adjust(contextt &_context)
  : context(_context), ns(namespacet(context))
{
}

bool clang_c_adjust::adjust()
{
  // migrate_expr and migrate_type resolve a symbol through this thread-local
  // namespace, and the one language_ui installed does not see the context this
  // pass adjusts. A miss there is silent: sym_name_to_symbol parses the
  // unresolvable name as an SSA-renamed one, and a clang USR contains `#` and
  // `&`, so the id is truncated (docs/roadmap/frontends-to-irep2.md §52).
  // clang_c_adjust_irep2::adjust() does the same for the same reason.
  const namespacet *old_ns = std::exchange(migrate_namespace_lookup, &ns);
  struct ns_restoret
  {
    const namespacet *old;
    ~ns_restoret()
    {
      migrate_namespace_lookup = old;
    }
  } ns_restore{old_ns};

  // warning! hash-table iterators are not stable

  symbol_listt symbol_list;
  context.Foreach_operand_in_order(
    [&symbol_list](symbolt &s) { symbol_list.push_back(&s); });

  // Adjust types first, so that symbolic-type resolution always receives
  // fixed up types.
  Forall_symbol_list(it, symbol_list)
  {
    symbolt &symbol = **it;
    if (symbol.is_type)
    {
      typet t = symbol.get_type();
      adjust_type(t);
      symbol.set_type(std::move(t));
    }
  }

  Forall_symbol_list(it, symbol_list)
  {
    symbolt &symbol = **it;
    if (symbol.is_type)
      continue;

    adjust_symbol(symbol);
  }

  return false;
}

void clang_c_adjust::adjust_symbol(symbolt &symbol)
{
  if (!symbol.get_value().is_nil())
  {
    exprt v = symbol.get_value();
    adjust_expr(v);
    symbol.set_value(std::move(v));
  }

  if (
    symbol.get_type().is_code() &&
    has_prefix(symbol.id.as_string(), "c:@F@main"))
    declare_argc_argv(context, symbol);

  {
    typet t = symbol.get_type();
    adjust_type(t);
    symbol.set_type(std::move(t));
  }
}

/// The four shift ids the adjuster handles together: the C-level `shl`/`shr`
/// the parser still emits, and the signed/unsigned `ashr`/`lshr` this
/// conversion now produces.
static bool is_shift_id(const irep_idt &id)
{
  return id == "shl" || id == "shr" || id == "ashr" || id == "lshr";
}

void clang_c_adjust::adjust_expr(exprt &expr)
{
  // A derived->base conversion the frontend could not route through a
  // "@base@" component; the displacement is only computable once the layout
  // is padded, which is here. See clang_c_convertert::get_cast_expr (#7025).
  const irep_idt dtb_base = expr.get("#derived_to_base");
  if (!dtb_base.empty())
  {
    expr.remove("#derived_to_base");
    adjust_expr(expr);
    adjust_derived_to_base(expr, dtb_base);
    return;
  }

  adjust_type(expr.type());

  if (expr.id() == "sideeffect")
  {
    adjust_side_effect(to_side_effect_expr(expr));
  }
  else if (expr.id() == "symbol")
  {
    adjust_symbol(expr);
  }
  else if (expr.id() == "not")
  {
    adjust_expr_unary_boolean(expr);
  }
  else if (expr.is_and() || expr.is_or())
  {
    adjust_expr_binary_boolean(expr);
  }
  else if (expr.is_address_of())
  {
    adjust_address_of(expr);
  }
  else if (expr.is_dereference())
  {
    adjust_dereference(expr);
  }
  else if (expr.is_member())
  {
    adjust_member(to_member_expr(expr));
  }
  else if (
    expr.id() == "=" || expr.id() == "notequal" || expr.id() == "<" ||
    expr.id() == "<=" || expr.id() == ">" || expr.id() == ">=")
  {
    adjust_expr_rel(expr);
    adjust_reference(expr);
  }
  else if (expr.is_index())
  {
    adjust_index(to_index_expr(expr));
  }
  else if (expr.id() == "sizeof")
  {
    adjust_sizeof(expr);
  }
  else if (
    expr.id() == "+" || expr.id() == "-" || expr.id() == "*" ||
    expr.id() == "/" || expr.id() == "mod" || expr.id() == "bitand" ||
    expr.id() == "bitxor" || expr.id() == "bitor")
  {
    adjust_expr_binary_arithmetic(expr);
    adjust_reference(expr);
  }
  else if (
    (expr.id() == "unary-" || expr.id() == "bitnot") &&
    expr.type().id() == "complex")
  {
    adjust_expr_unary_complex(expr);
    adjust_reference(expr);
  }
  else if (expr.id() == "unary-" || expr.id() == "bitnot")
  {
    adjust_operands(expr);

    // C11 6.5.3.3: the operand undergoes integer promotion, so a boolean one
    // -- a comparison, || or && -- becomes int. Left boolean, it reaches the
    // solver where a bitvector is wanted (issue #4078).
    if (
      expr.operands().size() == 1 && expr.op0().type().id() == "bool" &&
      expr.type().id() != "bool")
      gen_typecast(ns, expr.op0(), expr.type());
  }
  else if (is_shift_id(expr.id()))
  {
    adjust_expr_shifts(expr);
  }
  else if (expr.id() == "comma")
  {
    adjust_comma(expr);
  }
  else if (expr.id() == "if")
  {
    adjust_if(expr);
  }
  else if (expr.id() == "builtin_va_arg")
  {
    adjust_builtin_va_arg(expr);
  }
  else if (expr.is_code())
  {
    adjust_code(to_code(expr));
  }
  else if (expr.is_struct())
  {
    adjust_struct(expr);
  }
  else if (expr.id() == "ptr_mem")
  {
    adjust_ptr_mem(expr);
  }
  else
  {
    // Just check operands of everything else
    adjust_operands(expr);
    adjust_base_to_derived(expr);
    adjust_row_pointer_elements(expr);
  }
}

void clang_c_adjust::adjust_struct(exprt &expr)
{
  const typet &t = ns.follow(expr.type());
  /* can't be an initializer of an incomplete type, it's not allowed by C */
  assert(!t.incomplete());
  const struct_union_typet::componentst &new_comp =
    to_struct_union_type(t).components();
  exprt::operandst &ops = expr.operands();
  /* Only insert padding operands if the expression doesn't already have
   * them.  The Solidity frontend creates struct expressions via
   * gen_zero(get_complete_type()), which resolves padding before this
   * pass, whereas the C frontend relies on this pass to add them. */
  const bool already_padded = (ops.size() == new_comp.size());
  for (size_t i = 0; i < new_comp.size(); i++)
  {
    const struct_union_typet::componentt &c = new_comp[i];
    if (c.get_is_padding() && !already_padded)
    {
      // TODO: should we initialize pads with nondet values?
      ops.insert(ops.begin() + i, gen_zero(c.type()));
    }
    adjust_expr(ops[i]);
  }
  assert(new_comp.size() == ops.size());
}

void clang_c_adjust::adjust_ptr_mem(exprt &expr)
{
  adjust_operands(expr);

  exprt &base = expr.op0();
  if (base.type().is_pointer())
  {
    exprt deref("dereference");
    deref.type() = base.type().subtype();
    deref.move_to_operands(base);
    base.swap(deref);
  }

  if (expr.type().id() == "ptrmem")
  {
    exprt func = expr.op1();
    code_typet &code_type = to_code_type(func.type().subtype());
    exprt arg0 = address_of_exprt(expr.op0());
    // `this` is the first parameter; appending its type at the back instead
    // shifted every explicit argument by one (#6293).
    code_type.arguments().insert(
      code_type.arguments().begin(), code_typet::argumentt(arg0.type()));
    expr.swap(func);
  }
}

// Displace a derived->base pointer onto the base subobject under the legacy
// flattened layout. See the marker set in clang_c_convertert::get_cast_expr
// (#7025).
void clang_c_adjust::adjust_derived_to_base(
  exprt &expr,
  const irep_idt &base_id)
{
  // Pointer form: (Base *)derived_ptr. Value form: the derived lvalue itself,
  // which clang leaves in place for an implicit object argument.
  const bool ptr_mode = expr.type().is_pointer();
  const typet derived = ptr_mode ? expr.type().subtype() : expr.type();

  BigInt offset = 0;
  if (!base_displacement(ns, derived, base_id, offset) || offset == 0)
    return;

  // [conv.ptr]/3: a null pointer operand converts to a null pointer, so the
  // displacement must not be applied to it. An address (of a materialized
  // temporary, say) and a value-form operand, an lvalue, are never null.
  const bool guard = ptr_mode && !expr.is_address_of();

  // The guard names the operand twice, and side effects are not lifted out
  // until remove_sideeffects, so a side-effecting operand (`f()`, `new C`,
  // `p++`) is evaluated once into a temporary (#9373). A value-form operand
  // is named once, but binding it would copy the object; decline.
  const bool side_effect = has_side_effect(expr);
  if (side_effect && !ptr_mode)
  {
    log_debug(
      "c++",
      "derived-to-base displacement onto {} skipped: side-effecting operand",
      base_id);
    return;
  }

  const typet base_ptr = pointer_typet(symbol_typet(base_id));
  code_blockt block;
  exprt src = expr;
  if (side_effect && guard)
  {
    // A reference-typed temporary would be read as its referent, not as the
    // address it holds.
    if (is_lvalue_or_rvalue_reference(src.type()))
      src = typecast_exprt(src, pointer_typet(src.type().subtype()));
    bind_to_temporary(src, block, "$derived_to_base$");
  }
  else if (!ptr_mode)
    src = address_of_exprt(expr);

  typet char_ptr = pointer_typet(char_type());
  exprt adjusted = src;
  gen_typecast(ns, adjusted, char_ptr);
  // plus_exprt leaves the node's type nil, so set it before casting back.
  adjusted = plus_exprt(adjusted, from_integer(offset, index_type()));
  adjusted.type() = std::move(char_ptr);
  gen_typecast(ns, adjusted, base_ptr);

  if (guard)
  {
    exprt guarded = if_exprt(
      equality_exprt(src, gen_zero(src.type())), gen_zero(base_ptr), adjusted);
    guarded.location() = expr.location();
    finish_complex_lowering(expr, guarded, block);
    return;
  }

  if (ptr_mode)
  {
    adjusted.location() = expr.location();
    expr = std::move(adjusted);
    return;
  }

  // dereference_exprt takes the pointer type and uses its subtype.
  dereference_exprt deref(adjusted, base_ptr);
  deref.location() = expr.location();
  expr = std::move(deref);
}

void clang_c_adjust::adjust_base_to_derived(exprt &expr)
{
  if (!expr.get_bool("#base_to_derived"))
    return;
  expr.remove("#base_to_derived");

  if (expr.operands().size() != 1)
    return;

  const exprt &src = expr.op0();
  if (!src.type().is_pointer() || !expr.type().is_pointer())
    return;
  if (src.type().subtype().id() != "symbol")
    return;

  const irep_idt base_id = src.type().subtype().identifier();
  BigInt offset = 0;
  if (!base_displacement(ns, expr.type().subtype(), base_id, offset))
  {
    // Neither layout places the base at a single fixed displacement -- a
    // virtual base shared by two sibling bases has none. Left as a plain
    // typecast the result keeps pointing at the base subobject, which is only
    // exact when the two coincide.
    log_debug(
      "c++",
      "base-to-derived cast to {} left unadjusted: no fixed displacement for "
      "{} in ESBMC's layout",
      expr.type().subtype().identifier(),
      base_id);
    return;
  }
  if (offset == 0)
    return; // base starts at the derived object; nothing to re-base

  typet char_ptr = pointer_typet(char_type());
  exprt adjusted = src;
  gen_typecast(ns, adjusted, char_ptr);
  // minus_exprt leaves the node's type nil, so set it before casting back.
  adjusted = minus_exprt(adjusted, from_integer(offset, index_type()));
  adjusted.type() = std::move(char_ptr);
  gen_typecast(ns, adjusted, expr.type());

  // [expr.static.cast]/11: a null pointer operand yields a null pointer, so
  // the displacement must not be applied to it. Without the guard the
  // check-then-downcast idiom dereferences a non-null (char *)0 - offset.
  exprt guarded = if_exprt(
    equality_exprt(src, gen_zero(src.type())), gen_zero(expr.type()), adjusted);
  guarded.location() = expr.location();
  expr = std::move(guarded);
}

void clang_c_adjust::adjust_symbol(exprt &expr)
{
  const irep_idt &identifier = expr.identifier();

  // look it up
  symbolt *s = context.find_symbol(identifier);

  if (s == nullptr)
    return;

  // found it
  const symbolt &symbol = *s;

  // save location
  locationt location = expr.location();

  if (symbol.is_macro)
  {
    expr = symbol.get_value();

    // put it back
    expr.location() = std::move(location);
  }
  else
  {
    expr = symbol_expr(symbol);

    // put it back
    expr.location() = std::move(location);

    if (expr.type().is_code()) // function designator
    {
      // special case: this is sugar for &f
      address_of_exprt tmp(expr);
      tmp.implicit(true);
      tmp.location() = expr.location();
      expr.swap(tmp);
    }
  }
}

void clang_c_adjust::adjust_side_effect(side_effect_exprt &expr)
{
  const irep_idt &statement = expr.get_statement();

  if (statement == "function_call")
    adjust_side_effect_function_call(to_side_effect_expr_function_call(expr));
  else
  {
    adjust_operands(expr);

    if (
      statement == "preincrement" || statement == "predecrement" ||
      statement == "postincrement" || statement == "postdecrement")
    {
      adjust_reference(expr);
    }
    else if (has_prefix(id2string(statement), "assign"))
    {
      // _First_ adjust references. Otherwise, for
      // `i.c = 20.0f;` where `c` is a reference, we would try to cast `20.0f`
      // to a reference type. This would only be possible if we would take the
      // address of `20.0f` and assign it to `i.c`, which is not what we want.
      // Instead, after adjustment, we will get `*(i.c) = 20.0f;` which works.
      adjust_reference(expr);
      adjust_side_effect_assignment(expr);
    }
    else if (statement == "statement_expression")
      adjust_side_effect_statement_expression(expr);
    else if (statement == "gcc_conditional_expression")
    {
      gen_typecast(ns, expr.op0(), expr.type());
      gen_typecast(ns, expr.op1(), expr.type());
    }
    else if (statement == "nondet")
    {
      /* Bypassing side effects with `nondet` as a statement since
       * the goto layer can handle it. */
    }
    else
    {
      log_error("unknown side effect: {} at {}", statement, expr.location());
      abort();
    }
  }
}

void clang_c_adjust::adjust_member(member_exprt &expr)
{
  adjust_operands(expr);

  if (irep2_owns_arms)
    return;

  exprt &base = expr.struct_op();
  if (base.type().is_pointer())
  {
    exprt deref("dereference");
    deref.type() = base.type().subtype();
    deref.move_to_operands(base);
    base.swap(deref);
  }
  else if (base.type().is_array())
  {
    exprt index("index");
    index.type() = base.type().subtype();
    index.move_to_operands(base);
    index.copy_to_operands(gen_zero(index_type()));
    base.swap(index);
  }
}

/// C23 6.3.1.1p2: the integer promotions do not apply to a bit-precise
/// integer.
static bool is_bit_precise(const typet &type, const namespacet &ns)
{
  const typet &t = ns.follow(type);
  return (t.is_signedbv() || t.is_unsignedbv()) && t.get_bool("#extint");
}

/// An operation clang typed as _BitInt(N) on _BitInt(N) operands runs at N
/// bits. Promoting it to int moves the boundary --overflow-check tests (#7363).
static bool is_bit_precise_operation(
  const typet &type,
  const exprt &op0,
  const exprt &op1,
  const namespacet &ns)
{
  const typet &t = ns.follow(type);
  return is_bit_precise(t, ns) && ns.follow(op0.type()) == t &&
         ns.follow(op1.type()) == t;
}

/// C11 6.5.7p3: each operand is promoted on its own (#9436). The count of a
/// bit-precise shift is still promoted: that keeps its value, and a narrow
/// _BitInt count could not hold the width the shift checks compare it with.
/// `type` is the type clang gave the shift: folding a constant cast drops
/// #extint from the operand itself.
static void promote_shift_operands(
  const namespacet &ns,
  const typet &type,
  exprt &value,
  exprt &count)
{
  if (!is_bit_precise(type, ns))
    gen_typecast_arithmetic(ns, value);
  gen_typecast_arithmetic(ns, count);
}

void clang_c_adjust::adjust_expr_shifts(exprt &expr)
{
  assert(is_shift_id(expr.id()));

  adjust_operands(expr);

  exprt &op0 = expr.op0();
  exprt &op1 = expr.op1();

  const typet type0 = ns.follow(op0.type());
  const typet type1 = ns.follow(op1.type());

  promote_shift_operands(ns, expr.type(), op0, op1);

  if (is_number(op0.type()) && is_number(op1.type()))
  {
    expr.type() = op0.type();

    if (expr.id() == "shr") // shifting operation depends on types
    {
      const typet &op0_type = op0.type();

      if (op0_type.id() == "unsignedbv")
      {
        expr.id("lshr");
        return;
      }

      if (op0_type.id() == "signedbv")
      {
        expr.id("ashr");
        return;
      }
    }
  }
}

static bool contains_sideeffect(const exprt &expr)
{
  if (expr.id() == "sideeffect")
    return true;
  forall_operands (it, expr)
    if (contains_sideeffect(*it))
      return true;
  return false;
}

// The complex lowerings below copy each operand into several component
// (member) accesses. A side-effectful operand (e.g. a function call) must not
// be copied -- goto-convert hoists every copy separately, evaluating the
// effect more than once, a wrong verdict on a valid program. Bind each such
// operand to a fresh temporary declared in `block` and replace it with the
// temporary; finish_complex_lowering then wraps the lowered result and the
// bindings in a statement expression, whose goto conversion
// (remove_statement_expression) evaluates the block exactly once and declares
// the temporaries per frame (so recursion is safe too). With `bind_compound`,
// every operand but a symbol or a constant is bound too: the Annex G recovery
// of * and / copies each operand some thirty times, so a chain of them would
// otherwise grow exponentially.
void clang_c_adjust::bind_sideeffect_operands(
  exprt &expr,
  code_blockt &block,
  bool bind_compound)
{
  Forall_operands (it, expr)
  {
    exprt &op = *it;
    const bool compound = bind_compound && !op.is_symbol() && !op.is_constant();
    if (compound || contains_sideeffect(op))
      bind_to_temporary(op, block, "$complex$");
  }
}

void clang_c_adjust::bind_to_temporary(
  exprt &op,
  code_blockt &block,
  const char *suffix)
{
  // Embed file:line in the name and mark the symbol file_local with a
  // module, like the compound-literal symbols (clang_c_convert.cpp): each
  // TU is adjusted in an isolated context and merged by c_link, which only
  // renames clashing symbols that are file_local with a module -- a bare
  // "complex$1" would collide across TUs.
  const std::string path = op.location().file().as_string();
  const std::string file = path.substr(path.find_last_of("/\\") + 1);
  symbolt &tmp = tmp_symbol.new_symbol(
    context,
    op.type(),
    path + ":" + op.location().get_line().as_string() + suffix);
  tmp.mode = "C";
  tmp.module = file.substr(0, file.find_last_of('.'));
  tmp.file_local = true;
  tmp.location = op.location();
  code_declt decl(symbol_expr(tmp), op);
  decl.location() = op.location();
  block.operands().push_back(decl);
  op = symbol_expr(tmp);
}

void clang_c_adjust::finish_complex_lowering(
  exprt &expr,
  exprt &result,
  code_blockt &block)
{
  if (block.operands().empty())
  {
    expr.swap(result);
    return;
  }
  block.operands().push_back(code_expressiont(result));
  side_effect_exprt stmt_expr("statement_expression", result.type());
  stmt_expr.copy_to_operands(block);
  stmt_expr.location() = expr.location();
  expr.swap(stmt_expr);
}

// A component-level binary expr, mapped to the ieee op for a floatbv.
static exprt complex_part_op(
  const irep_idt &id,
  const exprt &lhs,
  const exprt &rhs,
  const typet &elem_t)
{
  static const std::map<irep_idt, irep_idt> ieee_ops = {
    {"+", "ieee_add"}, {"-", "ieee_sub"}, {"*", "ieee_mul"}, {"/", "ieee_div"}};
  exprt e(elem_t.is_floatbv() ? ieee_ops.at(id) : id, elem_t);
  e.copy_to_operands(lhs, rhs);
  return e;
}

// C17 G.5.1p2-3 and G.5.2p2: the real operand x applies to each part of z,
// on the left of `op` when `x_first`.
static std::pair<exprt, exprt> lower_real_complex(
  const irep_idt &op,
  const exprt &x,
  const exprt &z,
  bool x_first,
  const typet &elem_t)
{
  const exprt zr = member_exprt(z, "real", elem_t);
  const exprt zi = member_exprt(z, "imag", elem_t);
  auto apply = [&](const exprt &part) {
    return x_first ? complex_part_op(op, x, part, elem_t)
                   : complex_part_op(op, part, x, elem_t);
  };
  if (op == "*" || op == "/")
    return {apply(zr), apply(zi)};
  if (x_first && op == "-")
  {
    exprt neg("unary-", elem_t);
    neg.copy_to_operands(zi);
    return {apply(zr), neg};
  }
  return {apply(zr), zi};
}

// C17 G.5.1p4: where the usual formulas give NaN + NaN i, recover the
// infinity or zero that * and / must yield, as the informative _Cmultd and
// _Cdivd of G.5.1 do. The zero-divisor test is on the parts rather than on
// br^2 + bi^2, which underflows to zero for tiny parts that _Cdivd's scaling
// keeps nonzero.
static void recover_complex_infinities(
  const irep_idt &op,
  const exprt &a,
  const exprt &b,
  const exprt &c,
  const exprt &d,
  std::pair<exprt, exprt> &parts,
  const typet &elem_t)
{
  auto make_op = [&elem_t](const irep_idt &id, const exprt &l, const exprt &r) {
    return complex_part_op(id, l, r, elem_t);
  };
  auto pred = [](const irep_idt &id, const exprt &v) {
    exprt e(id, bool_type());
    e.copy_to_operands(v);
    return e;
  };
  const ieee_float_spect spec(to_floatbv_type(elem_t));
  auto constant = [&spec](int v) {
    ieee_floatt f(spec);
    f.from_integer(v);
    return f.to_expr();
  };
  const exprt inf = ieee_floatt::plus_infinity(spec).to_expr();
  auto is_negative = [](const exprt &v) {
    exprt signbit("signbit", int_type());
    signbit.copy_to_operands(v);
    exprt e("notequal", bool_type());
    e.copy_to_operands(signbit, gen_zero(int_type()));
    return e;
  };
  auto copysign = [&](const exprt &magnitude, const exprt &sign) {
    exprt negated("unary-", elem_t);
    negated.copy_to_operands(magnitude);
    return if_exprt(is_negative(sign), negated, magnitude);
  };
  auto box = [&](const exprt &v) {
    return copysign(if_exprt(pred("isinf", v), constant(1), constant(0)), v);
  };
  auto nan_to_zero = [&](const exprt &v) {
    return if_exprt(pred("isnan", v), copysign(constant(0), v), v);
  };
  const exprt z_inf = or_exprt(pred("isinf", a), pred("isinf", b));
  const exprt w_inf = or_exprt(pred("isinf", c), pred("isinf", d));
  const exprt both_nan =
    and_exprt(pred("isnan", parts.first), pred("isnan", parts.second));
  auto recover = [&](const exprt &cond, const exprt &re, const exprt &im) {
    parts.first = if_exprt(and_exprt(both_nan, cond), re, parts.first);
    parts.second = if_exprt(and_exprt(both_nan, cond), im, parts.second);
  };

  if (op == "*")
  {
    const exprt overflow = or_exprt(
      or_exprt(
        pred("isinf", make_op("*", a, c)), pred("isinf", make_op("*", b, d))),
      or_exprt(
        pred("isinf", make_op("*", a, d)), pred("isinf", make_op("*", b, c))));
    const exprt a1 = if_exprt(z_inf, box(a), nan_to_zero(a));
    const exprt b1 = if_exprt(z_inf, box(b), nan_to_zero(b));
    const exprt c1 = if_exprt(w_inf, box(c), nan_to_zero(c));
    const exprt d1 = if_exprt(w_inf, box(d), nan_to_zero(d));
    recover(
      or_exprt(or_exprt(z_inf, w_inf), overflow),
      make_op(
        "*", inf, make_op("-", make_op("*", a1, c1), make_op("*", b1, d1))),
      make_op(
        "*", inf, make_op("+", make_op("*", a1, d1), make_op("*", b1, c1))));
    return;
  }

  auto is_zero = [&](const exprt &v) {
    exprt e("=", bool_type());
    e.copy_to_operands(v, constant(0));
    return e;
  };
  auto finite = [&](const exprt &x, const exprt &y) {
    return and_exprt(pred("isfinite", x), pred("isfinite", y));
  };
  // Applied in reverse of _Cdivd's if / else if order, so the first case wins.
  const exprt c1 = box(c);
  const exprt d1 = box(d);
  recover(
    and_exprt(w_inf, finite(a, b)),
    make_op(
      "*", constant(0), make_op("+", make_op("*", a, c1), make_op("*", b, d1))),
    make_op(
      "*",
      constant(0),
      make_op("-", make_op("*", b, c1), make_op("*", a, d1))));
  const exprt a1 = box(a);
  const exprt b1 = box(b);
  recover(
    and_exprt(z_inf, finite(c, d)),
    make_op("*", inf, make_op("+", make_op("*", a1, c), make_op("*", b1, d))),
    make_op("*", inf, make_op("-", make_op("*", b1, c), make_op("*", a1, d))));
  const exprt signed_inf = copysign(inf, c);
  recover(
    and_exprt(
      and_exprt(is_zero(c), is_zero(d)),
      or_exprt(not_exprt(pred("isnan", a)), not_exprt(pred("isnan", b)))),
    make_op("*", signed_inf, a),
    make_op("*", signed_inf, b));
}

// (ar + ai i) op (br + bi i) by the usual formulas, with the Annex G
// recovery for floating parts.
static std::pair<exprt, exprt> lower_complex_complex(
  const irep_idt &op,
  const exprt &a,
  const exprt &b,
  const typet &elem_t)
{
  auto make_op = [&elem_t](const irep_idt &id, const exprt &l, const exprt &r) {
    return complex_part_op(id, l, r, elem_t);
  };
  exprt ar = member_exprt(a, "real", elem_t);
  exprt ai = member_exprt(a, "imag", elem_t);
  exprt br = member_exprt(b, "real", elem_t);
  exprt bi = member_exprt(b, "imag", elem_t);

  if (op == "+" || op == "-")
    return {make_op(op, ar, br), make_op(op, ai, bi)};
  std::pair<exprt, exprt> parts;
  if (op == "*")
    // (ar*br - ai*bi) + (ar*bi + ai*br)i
    parts = {
      make_op("-", make_op("*", ar, br), make_op("*", ai, bi)),
      make_op("+", make_op("*", ar, bi), make_op("*", ai, br))};
  else
  {
    // denom = br^2 + bi^2
    exprt denom = make_op("+", make_op("*", br, br), make_op("*", bi, bi));
    // real = (ar*br + ai*bi) / denom, imag = (ai*br - ar*bi) / denom
    parts = {
      make_op(
        "/", make_op("+", make_op("*", ar, br), make_op("*", ai, bi)), denom),
      make_op(
        "/", make_op("-", make_op("*", ai, br), make_op("*", ar, bi)), denom)};
  }
  if (elem_t.is_floatbv())
    recover_complex_infinities(op, ar, ai, br, bi, parts, elem_t);
  return parts;
}

bool clang_c_adjust::lower_complex_binary_arithmetic(exprt &expr)
{
  exprt &op0 = expr.op0();
  exprt &op1 = expr.op1();
  const bool real0 = op0.type().id() != "complex";
  const bool real1 = op1.type().id() != "complex";
  if (real0 && real1)
    return false;

  const irep_idt &op = expr.id();
  if (op != "+" && op != "-" && op != "*" && op != "/")
  {
    log_error("unsupported complex arithmetic operator: {}", op);
    abort();
  }

  code_blockt bind_block;
  bind_sideeffect_operands(expr, bind_block, op == "*" || op == "/");

  const typet &complex_t = real0 ? op1.type() : op0.type();
  const typet &elem_t = to_complex_type(complex_t).base_type();

  std::pair<exprt, exprt> parts;
  if (real1)
    parts = lower_real_complex(op, op1, op0, false, elem_t);
  else if (real0 && op != "/")
    parts = lower_real_complex(op, op0, op1, true, elem_t);
  else
  {
    if (real0)
    {
      // x / (u + iv) divides {x, 0} by the complex divisor.
      struct_exprt promoted(complex_t);
      promoted.operands().push_back(op0);
      promoted.operands().push_back(gen_zero(elem_t));
      op0 = std::move(promoted);
    }
    parts = lower_complex_complex(op, op0, op1, elem_t);
  }

  struct_exprt result(complex_t);
  result.operands().push_back(parts.first);
  result.operands().push_back(parts.second);
  finish_complex_lowering(expr, result, bind_block);
  return true;
}

/// adjust_address_of rewrites &a to &a[0], so a pointer-to-array operand has
/// the element pointer type and an offset or a difference would be scaled by
/// the element, not by the array. Restore the type clang gave the operand
/// (#12691, #14088).
static void
restore_array_pointer(const namespacet &ns, exprt &op, const typet &type)
{
  const typet t = ns.follow(type);
  if (t.is_pointer() && ns.follow(t.subtype()).is_array() && op.type() != type)
    gen_typecast(ns, op, type);
}

void clang_c_adjust::adjust_expr_binary_arithmetic(exprt &expr)
{
  const typet clang_type0 = expr.op0().type();
  const typet clang_type1 = expr.op1().type();
  adjust_operands(expr);

  if (lower_complex_binary_arithmetic(expr))
    return;

  exprt &op0 = expr.op0();
  exprt &op1 = expr.op1();

  const typet o_type0 = ns.follow(op0.type());
  const typet o_type1 = ns.follow(op1.type());

  restore_array_pointer(ns, op0, clang_type0);
  restore_array_pointer(ns, op1, clang_type1);

  if (!is_bit_precise_operation(expr.type(), op0, op1, ns))
    gen_typecast_arithmetic(ns, op0, op1);

  const typet &type0 = op0.type();
  const typet &type1 = op1.type();

  if (type0 == type1 && is_number(type0))
    expr.type() = type0;

  if (
    expr.id() == "+" || expr.id() == "-" || expr.id() == "*" ||
    expr.id() == "/")
  {
    adjust_float_arith(expr);
  }
}

void clang_c_adjust::adjust_expr_unary_complex(exprt &expr)
{
  adjust_operands(expr);

  code_blockt bind_block;
  bind_sideeffect_operands(expr, bind_block);

  // -z negates both components; ~z is GNU complex conjugation (negate the
  // imaginary part only). Lowered component-wise like the binary arithmetic
  // above -- there is no complex negation/conjugation in the SMT layer.
  // No ieee_ rewrite is needed: negation is a sign-bit flip (fp.neg), exact
  // and rounding-mode-free, unlike the binary ops.
  const typet &complex_t = expr.type();
  const typet &elem_t = to_complex_type(complex_t).base_type();
  const exprt &op = expr.op0();

  auto negate = [&elem_t](const exprt &e) {
    exprt neg("unary-", elem_t);
    neg.copy_to_operands(e);
    return neg;
  };

  exprt re = member_exprt(op, "real", elem_t);
  struct_exprt result(complex_t);
  result.operands().push_back(expr.id() == "unary-" ? negate(re) : re);
  result.operands().push_back(negate(member_exprt(op, "imag", elem_t)));
  finish_complex_lowering(expr, result, bind_block);
}

void clang_c_adjust::adjust_index(index_exprt &index)
{
  adjust_operands(index);

  // The recursion above stays here whatever happens; only the rewrite below
  // moves (scope-clang-c-irep2.md §19.2), so gating the whole arm would skip
  // the subtree rather than hand over one transformation.
  if (irep2_owns_arms)
    return;

  exprt &array_expr = index.op0();
  exprt &index_expr = index.op1();

  // we might have to swap them

  {
    const typet &array_full_type = ns.follow(array_expr.type());
    const typet &index_full_type = ns.follow(index_expr.type());

    if (
      !array_full_type.is_array() && !array_full_type.is_pointer() &&
      (index_full_type.is_array() || index_full_type.is_pointer()))
      std::swap(array_expr, index_expr);
  }

  gen_typecast(ns, index_expr, index_type());

  const typet &final_array_type = ns.follow(array_expr.type());
  if (final_array_type.id() == "pointer")
  {
    // p[i] is syntactic sugar for *(p+i)

    exprt addition("+", array_expr.type());
    addition.operands().swap(index.operands());
    index.move_to_operands(addition);
    index.id("dereference");
  }
  else if (!final_array_type.is_array() && !final_array_type.is_vector())
  {
    // The base isn't array, vector, or pointer — typically a struct that
    // appears in array context because two TUs declared the same external
    // symbol with conflicting types (e.g. `extern int JJ[]` in one TU,
    // `struct complete JJ` in another). After AST merging the symbol's
    // type follows the more-complete declaration but the indexing
    // reference in the other TU's body is still typed as the array's
    // element type. Rewrite `base[i]` as `*((T*)&base + i)` where `T` is
    // the index expression's declared element type so the byte-level
    // access reaches dereferencet's well-tested path.
    typet elem_type = index.type();
    typet ptr_type = pointer_typet(elem_type);

    exprt addr_of("address_of", pointer_typet(array_expr.type()));
    addr_of.move_to_operands(array_expr);

    exprt cast = addr_of;
    gen_typecast(ns, cast, ptr_type);

    exprt addition("+", ptr_type);
    addition.copy_to_operands(cast, index_expr);

    index.operands().clear();
    index.move_to_operands(addition);
    index.id("dereference");
  }
}

void clang_c_adjust::adjust_expr_rel(exprt &expr)
{
  adjust_operands(expr);

  expr.type() = bool_type();

  if (lower_complex_equality(expr))
    return;

  exprt &op0 = expr.op0();
  exprt &op1 = expr.op1();

  gen_typecast_arithmetic(ns, op0, op1);
}

// C17 6.5.9p4: complex values are equal iff their real parts and their
// imaginary parts are equal, each compared as a real (so +0 == -0 and a NaN
// part is unequal), not by representation.
bool clang_c_adjust::lower_complex_equality(exprt &expr)
{
  if (
    (expr.id() != "=" && expr.id() != "notequal") ||
    (expr.op0().type().id() != "complex" &&
     expr.op1().type().id() != "complex"))
    return false;

  code_blockt bind_block;
  bind_sideeffect_operands(expr, bind_block);

  auto part = [this](const exprt &e, const irep_idt &name) -> exprt {
    if (e.type().id() == "complex")
      return member_exprt(e, name, to_complex_type(e.type()).base_type());
    if (name == "imag")
      return gen_zero(e.type());
    return e;
  };

  auto part_equal = [&](const irep_idt &name) {
    exprt eq("=", bool_type());
    eq.copy_to_operands(part(expr.op0(), name), part(expr.op1(), name));
    gen_typecast_arithmetic(ns, eq.op0(), eq.op1());
    return eq;
  };

  exprt result = and_exprt(part_equal("real"), part_equal("imag"));
  if (expr.id() == "notequal")
    result = not_exprt(result);

  finish_complex_lowering(expr, result, bind_block);
  return true;
}

void clang_c_adjust::adjust_float_arith(exprt &expr)
{
  assert(expr.operands().size() == 2);
  auto t = ns.follow(expr.type());

  // first we should check if the type itself is a float
  bool need_float_adjust = t.is_floatbv();

  /** if type is not a float then we should check if it is a vector
   * this is needed because a operation such as {0.1, 0.2} + 1
   * needs to use the float version
   */
  if (!need_float_adjust && t.is_vector())
    need_float_adjust = to_vector_type(t).subtype().is_floatbv();

  if (need_float_adjust)
  {
    // And change id
    if (expr.id() == "+")
    {
      expr.id("ieee_add");
    }
    else if (expr.id() == "-")
    {
      expr.id("ieee_sub");
    }
    else if (expr.id() == "*")
    {
      expr.id("ieee_mul");
    }
    else if (expr.id() == "/")
    {
      expr.id("ieee_div");
    }

    // BUG: setting rounding_mode breaks migration
    if (t.is_vector())
      return;

    // Add rounding mode
    expr.set(
      "rounding_mode",
      symbol_exprt(CPROVER_PREFIX "rounding_mode", int_type()));
  }
}

void clang_c_adjust::adjust_address_of(exprt &expr)
{
  const bool is_function = expr.op0().type().is_code();
  adjust_operands(expr);

  exprt &op = expr.op0();

  // Adjusting a function, be it `f`, `*p` or `c ? f : g`, has already made it a
  // pointer to the function, which is its address (C17 6.3.2.1p4).
  if (is_function && op.type().is_pointer())
  {
    exprt tmp;
    tmp.swap(op);
    tmp.implicit(false);
    expr.swap(tmp);
    return;
  }

  // &(cond ? a : b) is (cond ? &a : &b). In C++ a conditional whose arms are
  // lvalues of the same type is itself an lvalue ([expr.cond]), so its address
  // may be taken or a reference bound to it. Distributing the address-of over
  // the branches lets the resulting pointer alias the selected operand; left
  // as address_of(if(...)) the pointer analysis fails to resolve either arm
  // (#6291). Clang only emits address_of(if) for a genuine lvalue conditional,
  // whose arms already share a type (adjust_if has also typecast them to the
  // conditional's type by now); the equal-type check is a defensive guard so a
  // hypothetical mismatched if never yields an if with divergent pointer arms.
  if (
    op.id() == "if" && op.operands().size() == 3 &&
    op.op1().type() == op.op2().type())
  {
    // An arm that binds a plain lvalue to the reference type is already
    // address_of(lvalue); adjusting address_of(address_of(lvalue)) again
    // would take the address of a pointer value (#11183).
    auto arm_address = [&](const exprt &arm) {
      exprt addr;
      if (arm.is_address_of() && is_lvalue_or_rvalue_reference(arm.type()))
      {
        addr = arm;
        addr.type().remove("#reference");
        addr.type().remove("#rvalue_reference");
        return addr;
      }
      addr = exprt("address_of");
      addr.copy_to_operands(arm);
      addr.location() = expr.location();
      adjust_address_of(addr);
      return addr;
    };
    exprt addr_true = arm_address(op.op1());
    exprt addr_false = arm_address(op.op2());

    exprt new_if("if", addr_true.type());
    new_if.copy_to_operands(op.op0(), addr_true, addr_false);
    new_if.location() = expr.location();
    expr.swap(new_if);
    return;
  }

  // A call returning T& or T&&, or a reference member, converts to a pointer
  // flagged as a reference. Its address is that of the referenced object,
  // not of the call's temporary or the member (#11179). A named reference
  // already arrives dereferenced.
  if (is_lvalue_or_rvalue_reference(op.type()) && !op.is_dereference())
  {
    exprt referent = dereference_exprt(op, op.type());
    referent.location() = op.location();
    op.swap(referent);
  }

  expr.type() = typet("pointer");

  // turn &array into &(array[0]); a vector is a value, not an array (#7907)
  if (op.type().is_array() || op.type().is_incomplete_array())
  {
    index_exprt index;
    index.array() = op;
    index.index() = gen_zero(index_type());
    index.type() = op.type().subtype();
    index.location() = expr.location();
    op.swap(index);
  }

  expr.type().subtype() = op.type();
}

// adjust_address_of makes &row, and a decayed matrix, a pointer to the first
// element of the row. An element of an array initializer is read with its own
// type, so cast it back to the pointer to a row it was declared as.
void clang_c_adjust::adjust_row_pointer_elements(exprt &init)
{
  if (!init.is_constant() || !init.type().is_array())
    return;

  const typet elem_type = init.type().subtype();
  if (elem_type.is_pointer() && elem_type.subtype().is_array())
    for (exprt &elem : init.operands())
      gen_typecast(ns, elem, elem_type);
}

void clang_c_adjust::adjust_dereference(exprt &deref)
{
  adjust_operands(deref);

  exprt &op = deref.op0();

  const typet op_type = ns.follow(op.type());

  if (is_array_like(op_type))
  {
    // *a is the same as a[0]
    deref.id("index");
    deref.type() = op_type.subtype();
    deref.copy_to_operands(gen_zero(index_type()));
    assert(deref.operands().size() == 2);
  }
  else if (op_type.id() == "pointer")
  {
    deref.type() = op_type.subtype();
  }

  // if you dereference a pointer pointing to
  // a function, you get a pointer again
  // allowing ******...*p
  if (deref.type().is_code())
  {
    exprt tmp("address_of", pointer_typet());
    tmp.implicit(true);
    tmp.type().subtype() = deref.type();
    tmp.location() = deref.location();
    tmp.move_to_operands(deref);
    deref.swap(tmp);
  }
}

// Byte size of a VLA type, built from its size expressions as written:
// c_sizeof goes through migrate_type, which simplifies them, so `0 & n / 0`
// folds to 0 and `0 * n++` loses its side effect before goto_check and
// goto_convert ever see them (C17 6.5.3.4p2 evaluates them; #10786).
static exprt vla_sizeof(const typet &type, const namespacet &ns)
{
  const typet &t = ns.follow(type);
  if (!t.is_array())
    return c_sizeof(t, ns);

  exprt n = to_array_type(t).size();
  if (n.type() != size_type())
    n = typecast_exprt(n, size_type());
  exprt size = mult_exprt(n, vla_sizeof(t.subtype(), ns));
  size.type() = size_type();
  return size;
}

void clang_c_adjust::adjust_sizeof(exprt &expr)
{
  // op0 is a type_exprt carrying the measured type T; op1, when present, is
  // clang's authoritative byte-size value. Adjust T in place and, for the VLA
  // case where clang could not evaluate the size, compute the byte-size
  // expression here with a namespace (esbmc/esbmc#5337).
  if (expr.operands().empty())
  {
    log_error("sizeof node is missing its type-carrying operand");
    abort();
  }

  typet measured = expr.op0().type();
  adjust_type(measured);
  expr.op0().type() = measured;

  // Clang's value describes its own layout; an object using "@vbaseoff@"
  // storage is allocated at ESBMC's size, which is larger.
  if (expr.operands().size() == 2 && has_vbase_offset_layout(ns, measured))
    expr.operands().pop_back();

  if (expr.operands().size() == 1)
  {
    exprt value = vla_sizeof(measured, ns);
    if (value.is_nil())
    {
      log_error("type has no size, {}", measured.name());
      abort();
    }
    expr.copy_to_operands(value);
  }
  else
    adjust_expr(expr.op1());
}

void clang_c_adjust::adjust_type(typet &type)
{
  if (type.is_symbol())
  {
    const irep_idt &identifier = type.identifier();

    // look it up
    symbolt *s = context.find_symbol(identifier);

    if (s == nullptr)
    {
      log_error("{}: type symbol `{}' not found", __func__, identifier);
      abort();
    }

    const symbolt &symbol = *s;

    if (!symbol.is_type)
    {
      log_error("expected type symbol, but got\n{}", symbol);
      abort();
    }

    if (symbol.is_macro)
    {
      type = symbol.get_type(); // overwrite
      adjust_type(type);
    }
  }
  else if (is_array_like(type))
  {
    const irept &size = type.size_irep();
    if (size.is_not_nil() && size.id() != "infinity")
    {
      /* adjust the size expression for VLAs */
      adjust_expr((exprt &)size);
    }
    adjust_type(type.subtype());
  }
  else if (type.is_struct() || type.is_union())
  {
    /* A type that is only declared has another id. One marked incomplete here
     * is a copy that a method made of the class it is defined in: the fields
     * are converted before the methods, so the copy has them all. */
    type.remove(irept::a_incomplete);

    for (auto &f : to_struct_union_type(type).components())
      adjust_expr(f);

    add_padding(type, ns);

#ifndef NDEBUG
    if (!type.get_bool("packed"))
    {
      type2tc t2 = migrate_type(type);
      BigInt sz = type_byte_size(t2, &ns);
      BigInt a = alignment(type, ns);
      assert(sz % a == 0);
    }
    typet copy = type;
    add_padding(copy, ns);
    assert(copy == type);
#endif
  }
}

/// A compound assignment over a complex operand has to be expanded here.
/// goto_convert's remove_assignment rebuilds `a op b` long after adjustment, so
/// the component-level lowering would never see it and the SMT layer would be
/// handed a raw complex operator (#6713). An lvalue with its own side effect is
/// left alone: expanding it would evaluate that effect twice, and a loud
/// failure downstream beats a wrong answer.
bool clang_c_adjust::lower_complex_compound_assignment(exprt &expr)
{
  exprt &op0 = expr.op0();
  exprt &op1 = expr.op1();
  const typet type0 = op0.type();

  if (
    (type0.id() != "complex" && op1.type().id() != "complex") ||
    contains_sideeffect(op0))
    return false;

  static const std::map<irep_idt, irep_idt> complex_compound_ops = {
    {"assign+", "+"}, {"assign-", "-"}, {"assign*", "*"}, {"assign_div", "/"}};

  auto it = complex_compound_ops.find(expr.statement());
  if (it == complex_compound_ops.end())
    return false;

  exprt rhs(it->second, type0);
  rhs.location() = expr.location();
  rhs.copy_to_operands(op0, op1);
  if (!lower_complex_binary_arithmetic(rhs))
    return false;

  expr.statement("assign");
  expr.op1().swap(rhs);
  return true;
}

/// An E1 wider than int with no rank (rank_integer) misses the usual
/// conversions, and the IREP2 round trip drops computation_type before
/// remove_assignment.
static void promote_to_computation_type(exprt &expr, const namespacet &ns)
{
  const typet &computation_type =
    static_cast<const typet &>(expr.find("computation_type"));
  exprt &op0 = expr.op0();
  if (
    computation_type.is_not_nil() &&
    (op0.type().is_unsignedbv() || op0.type().is_signedbv()) &&
    op0.type() != computation_type)
    gen_typecast(ns, op0, computation_type);
}

void clang_c_adjust::adjust_side_effect_assignment(exprt &expr)
{
  const irep_idt &statement = expr.statement();

  exprt &op0 = expr.op0();
  exprt &op1 = expr.op1();

  const typet type0 = op0.type();
  if (!is_narrower_integer(type0, expr.type()))
    expr.type() = type0;

  if (statement == "assign")
  {
    gen_typecast(ns, op1, type0);
    return;
  }

  if (lower_complex_compound_assignment(expr))
    return;

  if (
    statement == "assign_shl" || statement == "assign_shr" ||
    statement == "assign_lshr" || statement == "assign_ashr")
  {
    promote_shift_operands(ns, type0, op0, op1);

    if (is_number(op1.type()))
    {
      // The C converter now picks the kind (§76); Solidity still emits the
      // untyped assign_shr, so the rewrite below stays for it.
      if (
        statement == "assign_shl" || statement == "assign_lshr" ||
        statement == "assign_ashr")
        return;

      if (type0.id() == "unsignedbv")
      {
        expr.statement("assign_lshr");
        return;
      }

      if (type0.id() == "signedbv")
      {
        expr.statement("assign_ashr");
        return;
      }
    }
  }

  const typet &computation_type =
    static_cast<const typet &>(expr.find("computation_type"));
  if (!is_bit_precise_operation(computation_type, op0, op1, ns))
    gen_typecast_arithmetic(ns, op0, op1);
  promote_to_computation_type(expr, ns);
}

void clang_c_adjust::adjust_side_effect_function_call(
  side_effect_expr_function_callt &expr)
{
  exprt &f_op = expr.function();

  if (f_op.is_symbol())
  {
    const irep_idt &identifier = f_op.identifier();
    if (
      exprt poly = declare_gcc_polymorphic_builtin(
        to_symbol_expr(f_op), expr.arguments(), expr.location(), context);
      poly.is_not_nil())
    {
      f_op = std::move(poly);
    }
    else
    {
      symbolt *function_symbol = context.find_symbol(identifier);
      if (function_symbol)
      {
        // Pull symbol informations, like parameter types and location

        // Save previous location
        locationt location = f_op.location();

        const symbolt &symbol = *function_symbol;
        f_op = symbol_expr(symbol);

        // Restore location
        f_op.location() = std::move(location);

        align_se_function_call_return_type(f_op, expr);
      }
      else
      {
        // clang will complain about this already, no need for us to do the
        // same!

        // maybe this is an undeclared function
        // let's just add it
        symbolt new_symbol;

        new_symbol.id = identifier;
        new_symbol.name = f_op.name();
        new_symbol.location = expr.location();
        new_symbol.set_type(f_op.type());
        new_symbol.mode = "C";

        // Adjust type
        {
          typet t = new_symbol.get_type();
          to_code_type(t).make_ellipsis();
          new_symbol.set_type(std::move(t));
        }
        to_code_type(f_op.type()).make_ellipsis();
        context.add(new_symbol);
      }
    }
  }
  else
  {
    align_se_function_call_return_type(f_op, expr);
    adjust_expr(f_op);
  }

  // do implicit dereference
  if (f_op.is_address_of() && f_op.implicit() && (f_op.operands().size() == 1))
  {
    exprt tmp;
    tmp.swap(f_op.op0());
    f_op.swap(tmp);
  }
  else if (f_op.type().is_pointer())
  {
    exprt tmp("dereference", f_op.type().subtype());
    tmp.implicit(true);
    tmp.location() = f_op.location();
    tmp.move_to_operands(f_op);
    f_op.swap(tmp);
  }

  adjust_function_call_arguments(expr);

  do_special_functions(expr);
}

// The expression a chain of typecasts wraps, which is where the address the
// caller wrote actually sits.
static exprt *strip_typecasts(exprt &e)
{
  exprt *p = &e;
  while (p->id() == "typecast" && p->operands().size() == 1)
    p = &p->op0();
  return p;
}

static bool is_address_of_array(exprt &arg, const namespacet &ns)
{
  const exprt *addr = strip_typecasts(arg);
  return addr->is_address_of() && addr->operands().size() == 1 &&
         is_array_like(ns.follow(addr->op0().type()));
}

// Undo the `&a` -> `&a[0]` rewrite adjust_address_of applies to every array.
static void restore_array_lvalue(exprt &arg)
{
  exprt *addr = strip_typecasts(arg);
  if (
    !addr->is_address_of() || addr->operands().size() != 1 ||
    !addr->op0().is_index() || addr->op0().operands().size() != 2)
    return;

  exprt array = addr->op0().op0();
  addr->type() = pointer_typet(array.type());
  addr->op0().swap(array);
}

void clang_c_adjust::adjust_function_call_arguments(
  side_effect_expr_function_callt &expr)
{
  exprt &f_op = expr.function();
  const code_typet &code_type = to_code_type(f_op.type());
  exprt::operandst &arguments = expr.arguments();
  const code_typet::argumentst &argument_types = code_type.arguments();

  // An assigns clause names an lvalue, and array-to-pointer decay is the one
  // conversion that loses which lvalue it was: adjust_address_of rewrites `&a`
  // to `&a[0]`, after which the clause is indistinguishable from one that
  // named the first element, and the frame silently shrinks to it (#7010).
  // `__ESBMC_old(a)` hits the same rewrite through its `&(x)` and would
  // snapshot `a[0]` alone. Keep the pointer-to-array `&a` C already gave us
  // for these callees alone.
  const bool keeps_array_lvalues =
    f_op.is_symbol() &&
    (f_op.identifier() == "c:@F@__ESBMC_assigns_impl" ||
     f_op.identifier() == "c:@F@__ESBMC_loop_assigns_impl" ||
     f_op.identifier() == "c:@F@__ESBMC_old_raw");

  for (unsigned i = 0; i < arguments.size(); i++)
  {
    exprt &op = arguments[i];
    const bool was_array_lvalue =
      keeps_array_lvalues && is_address_of_array(op, ns);

    adjust_expr(op);

    if (was_array_lvalue)
      restore_array_lvalue(op);

    if (i < argument_types.size())
    {
      const code_typet::argumentt &argument_type = argument_types[i];
      const typet &op_type = argument_type.type();
      gen_typecast(ns, op, op_type);
    }
    else
    {
      // don't know type, just do standard conversion

      const typet &type = ns.follow(op.type());
      if (is_array_like(type))
        gen_typecast(ns, op, pointer_typet(empty_typet()));
    }
  }
}

/// The float functions that lower to a node taking the call's arguments
/// unchanged, keyed by base name; null when `expr` is not such a call.
///
/// The match is on the callee's base name, which a program is free to reuse --
/// `int remainder(int, int)` is an ordinary definition, and the nodes below are
/// floating-point only (`ieee_rem2t::do_simplify` asserts on the type). Lower
/// only when the call is actually shaped like the C library function, so a
/// same-named integer function keeps its body.
static const char *float_lowering_id(
  const irep_idt &identifier,
  const side_effect_expr_function_callt &expr)
{
  // The fixedbv model build has no floatbv operands to give these nodes; its
  // calls keep the C bodies, as a program's fixedbv calls do (#10774).
  if (config.ansi_c.use_fixed_for_float)
    return nullptr;

  /* c2goto compiles the models with this same binary, and libm/remainder.c's
   * own call is what puts ieee_rem into the model. The shape test would strip
   * it there, so only a program's call is checked -- which is where a
   * same-named integer definition can appear. */
  if (!config.options.get_bool_option("building-c-library"))
  {
    if (!expr.type().is_floatbv())
      return nullptr;

    for (const exprt &arg : expr.arguments())
      if (!arg.type().is_floatbv())
        return nullptr;
  }

  // C17 7.12.10.2: remainder() is IEEE 754 remainder, exactly SMT-LIB's
  // fp.rem. The fmod/remquo models are built on top of it (libm/fmod.c).
  // The nodes are fixed-arity; a declaration with another arity stays a call.
  const std::size_t arity = expr.arguments().size();
  switch (ieee_float_builtin_of(identifier))
  {
  case ieee_float_builtin::nearbyint:
    return arity == 1 ? "nearbyint" : nullptr;
  case ieee_float_builtin::remainder:
    return arity == 2 ? "ieee_rem" : nullptr;
  case ieee_float_builtin::fma:
    return arity == 3 ? "ieee_fma" : nullptr;
  case ieee_float_builtin::none:
    return nullptr;
  }

  return nullptr;
}

/// The `abs` node lowers to `(x >= 0) ? x : -x`, which is ill-typed for
/// anything else -- std::abs(complex) is why <complex> ships without it.
bool clang_c_adjust::has_single_arithmetic_argument(
  const side_effect_expr_function_callt &expr) const
{
  return expr.arguments().size() == 1 && is_number(expr.arguments()[0].type());
}

/// True when lowering this call would throw away a definition the program
/// supplies. Libc's own declarations are bodiless and the <cmath> overloads
/// forward to their `__builtin_` spelling, so both still lower.
bool clang_c_adjust::shadows_user_definition(
  const irep_idt &identifier,
  const exprt &f_op) const
{
  return builtin_shadows_user_definition(
    context, identifier, to_symbol_expr(f_op).get_identifier());
}

static bool is_popcount_builtin(const irep_idt &identifier)
{
  static const std::unordered_set<std::string> names = {
    "__popcnt16",
    "__popcnt",
    "__popcnt64",
    "__builtin_popcount",
    "__builtin_popcountl",
    "__builtin_popcountll",
    "__builtin_popcountg"};
  return names.contains(identifier.as_string());
}

void clang_c_adjust::do_special_functions(side_effect_expr_function_callt &expr)
{
  const exprt &f_op = expr.function();
  const locationt location = expr.location();

  // some built-in functions
  if (f_op.is_symbol())
  {
    const irep_idt &identifier = to_symbol_expr(f_op).name();

    // A definition the program supplies wins over every name-matched lowering
    // below; see shadows_user_definition (#6904).
    if (shadows_user_definition(identifier, f_op))
      return;

    if (identifier == CPROVER_PREFIX "same_object")
    {
      if (expr.arguments().size() != 2)
      {
        log_error("same_object expects two operands\n{}", expr);
        abort();
      }

      exprt same_object_expr("same-object", bool_typet());
      same_object_expr.operands() = expr.arguments();
      expr.swap(same_object_expr);
    }
    else if (identifier == CPROVER_PREFIX "POINTER_OFFSET")
    {
      if (expr.arguments().size() != 1)
      {
        log_error("pointer_offset expects one argument\n{}", expr);
        abort();
      }

      exprt pointer_offset_expr = exprt("pointer_offset", expr.type());
      pointer_offset_expr.operands() = expr.arguments();
      expr.swap(pointer_offset_expr);
    }
    else if (identifier == CPROVER_PREFIX "POINTER_OBJECT")
    {
      if (expr.arguments().size() != 1)
      {
        log_error("pointer_object expects one argument\n{}", expr);
        abort();
      }

      exprt pointer_object_expr = exprt("pointer_object", expr.type());
      pointer_object_expr.operands() = expr.arguments();
      expr.swap(pointer_object_expr);
    }
    else if (compare_unscore_builtin(identifier, "isnan"))
    {
      exprt isnan_expr("isnan", bool_typet());
      isnan_expr.operands() = expr.arguments();
      expr.swap(isnan_expr);
    }
    else if (
      compare_float_suffix(identifier, "finite") ||
      compare_unscore_builtin(identifier, "isfinite") ||
      compare_unscore_builtin(identifier, "finite"))
    {
      exprt isfinite_expr("isfinite", bool_typet());
      isfinite_expr.operands() = expr.arguments();
      expr.swap(isfinite_expr);
    }
    else if (
      compare_unscore_builtin(identifier, "inf") ||
      compare_unscore_builtin(identifier, "huge_val"))
    {
      typet t = expr.type();

      constant_exprt infl_expr;
      if (config.ansi_c.use_fixed_for_float)
      {
        // We saturate to the biggest value
        BigInt value = power(2, bv_width(t) - 1) - 1;
        infl_expr = constant_exprt(
          integer2binary(value, bv_width(t)), integer2string(value, 10), t);
      }
      else
      {
        infl_expr =
          ieee_floatt::plus_infinity(ieee_float_spect(to_floatbv_type(t)))
            .to_expr();
      }

      expr.swap(infl_expr);
    }
    else if (
      (identifier != "nan") && compare_unscore_builtin(identifier, "nan"))
    {
      typet t = expr.type();

      constant_exprt nan_expr;
      if (config.ansi_c.use_fixed_for_float)
      {
        BigInt value = 0;
        nan_expr = constant_exprt(
          integer2binary(value, bv_width(t)), integer2string(value, 10), t);
      }
      else
      {
        nan_expr =
          ieee_floatt::NaN(ieee_float_spect(to_floatbv_type(t))).to_expr();
      }

      expr.swap(nan_expr);
    }
    else if (is_abs_builtin_name(identifier))
    {
      if (has_single_arithmetic_argument(expr))
      {
        exprt abs_expr("abs", expr.type());
        abs_expr.operands() = expr.arguments();
        expr.swap(abs_expr);
      }
    }
    else if (compare_unscore_builtin(identifier, "isinf"))
    {
      exprt isinf_expr("isinf", bool_typet());
      isinf_expr.operands() = expr.arguments();
      expr.swap(isinf_expr);
    }
    else if (compare_unscore_builtin(identifier, "isnormal"))
    {
      exprt isnormal_expr("isnormal", bool_typet());
      isnormal_expr.operands() = expr.arguments();
      expr.swap(isnormal_expr);
    }
    else if (is_signbit_name(identifier))
    {
      exprt sign_expr("signbit", int_type());
      sign_expr.operands() = expr.arguments();
      expr.swap(sign_expr);
    }
    else if (is_popcount_builtin(identifier))
    {
      exprt popcount_expr("popcount", int_type());
      popcount_expr.operands() = expr.arguments();
      expr.swap(popcount_expr);
    }
    else if (
      identifier == "__builtin_parity" || identifier == "__builtin_parityl" ||
      identifier == "__builtin_parityll")
    {
      // parity(x) = popcount(x) & 1: number of set bits, modulo two. See #4606.
      exprt popcount_expr("popcount", int_type());
      popcount_expr.operands() = expr.arguments();

      exprt parity_expr("bitand", int_type());
      parity_expr.copy_to_operands(popcount_expr, from_integer(1, int_type()));
      expr.swap(parity_expr);
    }
    else if (
      identifier == "__builtin_bswap16" || identifier == "__builtin_bswap32" ||
      identifier == "__builtin_bswap64")
    {
      exprt bswap_expr("bswap", expr.type());
      bswap_expr.operands() = expr.arguments();
      expr.swap(bswap_expr);
    }
    else if (identifier == "__builtin_expect")
    {
      // this is a gcc extension to provide branch prediction
      exprt tmp = expr.arguments()[0];
      expr.swap(tmp);
    }
    else if (identifier == "__builtin_isgreater")
    {
      exprt op(">", bool_typet());
      op.copy_to_operands(expr.arguments()[0], expr.arguments()[1]);
      expr.swap(op);
    }
    else if (identifier == "__builtin_isgreaterequal")
    {
      exprt op(">=", bool_typet());
      op.copy_to_operands(expr.arguments()[0], expr.arguments()[1]);
      expr.swap(op);
    }
    else if (identifier == "__builtin_isless")
    {
      exprt op("<", bool_typet());
      op.copy_to_operands(expr.arguments()[0], expr.arguments()[1]);
      expr.swap(op);
    }
    else if (identifier == "__builtin_islessequal")
    {
      exprt op("<=", bool_typet());
      op.copy_to_operands(expr.arguments()[0], expr.arguments()[1]);
      expr.swap(op);
    }
    else if (identifier == "__builtin_islessgreater")
    {
      exprt op1("<", bool_typet());
      op1.copy_to_operands(expr.arguments()[0], expr.arguments()[1]);

      exprt op2(">", bool_typet());
      op2.copy_to_operands(expr.arguments()[0], expr.arguments()[1]);

      exprt op("or", bool_typet());
      op.copy_to_operands(op1, op2);

      expr.swap(op);
    }
    else if (identifier == "__builtin_isunordered")
    {
      exprt op1("isnan", bool_typet());
      op1.copy_to_operands(expr.arguments()[0]);

      exprt op2("isnan", bool_typet());
      op2.copy_to_operands(expr.arguments()[1]);

      exprt op("or", bool_typet());
      op.copy_to_operands(op1, op2);

      expr.swap(op);
    }
    else if (const char *node_id = float_lowering_id(identifier, expr))
    {
      exprt new_expr(node_id, expr.type());
      new_expr.operands() = expr.arguments();
      expr.swap(new_expr);
    }
    else if (identifier == "__builtin_isinf_sign")
    {
      exprt isinf_expr("isinf", bool_typet());
      isinf_expr.operands() = expr.arguments();

      exprt sign_expr("signbit", int_type());
      sign_expr.operands() = expr.arguments();

      if_exprt new_expr(
        isinf_expr,
        if_exprt(
          typecast_exprt(sign_expr, bool_typet()),
          from_integer(-1, expr.type()),
          from_integer(1, expr.type())),
        from_integer(0, expr.type()));
      expr.swap(new_expr);
    }
    else if (identifier == "__builtin_fpclassify")
    {
      // This gets 5 integers followed by a float or double.
      // The five integers are the return values for the cases
      // FP_NAN, FP_INFINITE, FP_NORMAL, FP_SUBNORMAL and FP_ZERO.
      // gcc expects this to be able to produce compile-time constants.

      const exprt &fp_value = expr.arguments()[5];

      exprt isnan_expr("isnan", bool_typet());
      isnan_expr.copy_to_operands(fp_value);

      exprt isinf_expr("isinf", bool_typet());
      isinf_expr.copy_to_operands(fp_value);

      exprt isnormal_expr("isnormal", bool_typet());
      isnormal_expr.copy_to_operands(fp_value);

      const auto &arguments = expr.arguments();
      if_exprt new_expr(
        isnan_expr,
        arguments[0],
        if_exprt(
          isinf_expr,
          arguments[1],
          if_exprt(
            isnormal_expr,
            arguments[2],
            if_exprt(
              equality_exprt(fp_value, gen_zero(fp_value.type())),
              arguments[4],
              arguments[3])))); // subnormal

      expr.swap(new_expr);
    }
    else if (compare_float_suffix(identifier, "sqrt"))
    {
      // Skip Python user-defined functions. Under --fixedbv the call keeps
      // the Babylonian body in libm/sqrt.c: ieee_sqrt needs a floatbv operand.
      if (
        !config.ansi_c.use_fixed_for_float &&
        !has_prefix(id2string(to_symbol_expr(f_op).identifier()), "py:"))
      {
        exprt new_expr("ieee_sqrt", expr.type());
        new_expr.operands() = expr.arguments();
        expr.swap(new_expr);
      }
    }
    else if (identifier == "__builtin_nontemporal_load")
    {
      // T __builtin_nontemporal_load(T *addr);
      assert(expr.arguments().front().type().is_pointer());
      typet t = to_pointer_type(expr.arguments().front().type()).subtype();
      assert(
        t.is_floatbv() || t.is_vector() || t.is_signedbv() ||
        t.is_unsignedbv());
      expr.type() = std::move(t);
    }
    else if (identifier == "__builtin_is_constant_evaluated")
    {
      exprt new_expr = false_exprt();
      expr.swap(new_expr);
    }
    // intrinsics headers
    else if (
      (identifier == "__builtin_elementwise_add_sat" ||
       identifier == "__builtin_elementwise_sub_sat" ||
       identifier == "__builtin_elementwise_max" ||
       identifier == "__builtin_elementwise_min" ||
       identifier == "__builtin_elementwise_abs" ||
       identifier == "__builtin_elementwise_popcount" ||
       identifier == "__builtin_reduce_add" ||
       identifier == "__builtin_reduce_mul" ||
       identifier == "__builtin_reduce_and" ||
       identifier == "__builtin_reduce_or" ||
       identifier == "__builtin_reduce_max" ||
       identifier == "__builtin_reduce_min") &&
      config.options.get_bool_option("dont-care-about-missing-extensions"))
    {
      auto nondet = sideeffect2tc(
        migrate_type(expr.type()),
        expr2tc(),
        expr2tc(),
        std::vector<expr2tc>(),
        type2tc(),
        sideeffect2t::allockind::nondet);
      exprt new_expr = migrate_expr_back(nondet);
      expr.swap(new_expr);
    }
  }
  // Restore location
  expr.location() = location;
}

void clang_c_adjust::adjust_side_effect_statement_expression(
  side_effect_exprt &expr)
{
  codet &code = to_code(expr.op0());
  assert(code.statement() == "block");

  // the type is the type of the last statement in the
  // block
  codet &last = to_code(code.operands().back());

  irep_idt last_statement = last.get_statement();

  if (last_statement == "expression")
  {
    assert(last.operands().size() == 1);
    expr.type() = last.op0().type();
  }
  else if (last_statement == "function_call")
  {
    // make the last statement an expression

    code_function_callt &fc = to_code_function_call(last);

    side_effect_expr_function_callt sideeffect;

    sideeffect.function() = fc.function();
    sideeffect.arguments() = fc.arguments();
    sideeffect.location() = fc.location();

    sideeffect.type() =
      static_cast<const typet &>(fc.function().type().return_type());

    expr.type() = sideeffect.type();

    if (fc.lhs().is_nil())
    {
      codet code_expr("expression");
      code_expr.location() = fc.location();
      code_expr.move_to_operands(sideeffect);
      last.swap(code_expr);
    }
    else
    {
      codet code_expr("expression");
      code_expr.location() = fc.location();

      exprt assign("sideeffect");
      assign.statement("assign");
      assign.location() = fc.location();
      assign.move_to_operands(fc.lhs(), sideeffect);
      assign.type() = assign.op1().type();

      code_expr.move_to_operands(assign);
      last.swap(code_expr);
    }
  }
  else
    expr.type() = typet("empty");
}

void clang_c_adjust::adjust_expr_unary_boolean(exprt &expr)
{
  adjust_operands(expr);

  expr.type() = bool_type();

  exprt &operand = expr.op0();
  gen_typecast_bool(ns, operand);
}

void clang_c_adjust::adjust_expr_binary_boolean(exprt &expr)
{
  adjust_operands(expr);

  expr.type() = bool_type();

  gen_typecast_bool(ns, expr.op0());
  gen_typecast_bool(ns, expr.op1());
}

void declare_envp(
  contextt &context,
  const type2tc &count_type,
  const type2tc &string_type)
{
  symbolt envp_size_symbol;
  envp_size_symbol.name = "envp_size";
  envp_size_symbol.id = "envp_size'";
  envp_size_symbol.set_type(count_type);
  envp_size_symbol.static_lifetime = true;

  symbolt *envp_new_size_symbol;
  context.move(envp_size_symbol, envp_new_size_symbol);

  symbolt envp_symbol;
  envp_symbol.name = "envp";
  envp_symbol.id = "envp'";
  envp_symbol.set_type(
    array_type2tc(string_type, symbol_expr2tc(*envp_new_size_symbol), false));
  envp_symbol.static_lifetime = true;

  symbolt *envp_new_symbol;
  context.move(envp_symbol, envp_new_symbol);
}

void declare_argc_argv(contextt &context, const symbolt &main_symbol)
{
  // Both call sites match a *prefix* of `main`, so `main_loop(int, int)` and a
  // bodyless `mainq(double, char **)` arrive here too, and neither has the
  // entry point's shape. clang_c_main reads argc'/argv' only for `name ==
  // "main"`, so narrowing to that loses nothing and stops this building a
  // symbol out of another function's parameters.
  if (main_symbol.name != "main")
    return;

  // C11 5.1.2.2.1 fixes what is left: `int main(void)`, the two-argument form
  // and the common `char **` third parameter. Clang rejects anything else
  // before the frontend runs, so the pointer shape below is guaranteed.
  const std::vector<type2tc> &arguments =
    to_code_type(main_symbol.get_type2()).arguments;

  if (arguments.size() != 2 && arguments.size() != 3)
    return;

  symbolt argc_symbol;
  argc_symbol.name = "argc";
  argc_symbol.id = "argc'";
  argc_symbol.set_type(arguments[0]);
  argc_symbol.static_lifetime = true;
  argc_symbol.lvalue = true;

  symbolt *argc_new_symbol;
  context.move(argc_symbol, argc_new_symbol);

  const type2tc &argc_type = argc_new_symbol->get_type2();
  // The array is NULL-terminated, hence argc + 1 elements.
  const expr2tc argv_size = add2tc(
    argc_type,
    symbol_expr2tc(*argc_new_symbol),
    constant_int2tc(argc_type, BigInt(1)));

  symbolt argv_symbol;
  argv_symbol.name = "argv";
  argv_symbol.id = "argv'";
  argv_symbol.set_type(
    array_type2tc(to_pointer_type(arguments[1]).subtype, argv_size, false));
  argv_symbol.static_lifetime = true;
  argv_symbol.lvalue = true;

  symbolt *argv_new_symbol;
  context.move(argv_symbol, argv_new_symbol);

  if (arguments.size() == 3)
    declare_envp(context, arguments[0], to_pointer_type(arguments[2]).subtype);
}

void clang_c_adjust::adjust_comma(exprt &expr)
{
  adjust_operands(expr);

  assert(expr.operands().size() == 2);

  // Shape-2 probe: the same rewrite, run natively at this dispatch point
  // instead of in the trailing IREP2 pass (scope-clang-c-irep2.md §57).
  if (irep2_owns_arms)
  {
    adjust_comma_at_dispatch(expr, ns);
    return;
  }

  expr.type() = expr.op1().type();
}

void clang_c_adjust::adjust_builtin_va_arg(exprt &expr)
{
  // The first parameter is the va_list, and the second
  // is the type, which will need to be fixed and checked.
  // The type is given by the parser as type of the expression.

  typet arg_type = expr.type();

  code_typet new_type;
  new_type.return_type().swap(arg_type);
  new_type.arguments().resize(1);
  new_type.arguments()[0].type() = pointer_typet(empty_typet());

  assert(expr.operands().size() == 1);
  exprt arg = expr.op0();

  gen_typecast(ns, arg, pointer_typet(empty_typet()));

  // turn into function call
  side_effect_expr_function_callt result;
  result.location() = expr.location();
  result.function() = symbol_exprt("__ESBMC_va_arg");
  result.function().location() = expr.location();
  result.function().type() = new_type;
  result.arguments().push_back(arg);
  result.type() = new_type.return_type();

  expr.swap(result);

  // Make sure symbol exists, but we have it return void
  // to avoid collisions of the same symbol with different
  // types.

  code_typet symbol_type = new_type;
  symbol_type.return_type() = empty_typet();

  symbolt symbol;
  symbol.name = "__ESBMC_va_arg";
  symbol.id = "__ESBMC_va_arg";
  symbol.set_type(symbol_type);

  context.move(symbol);
}

void clang_c_adjust::adjust_operands(exprt &expr)
{
  if (!expr.has_operands())
    return;

  for (auto &op : expr.operands())
    adjust_expr(op);
}

void clang_c_adjust::adjust_if(exprt &expr)
{
  // Check all operands
  adjust_operands(expr);

  // In C++, `c ? f : g` is a function too, and the arms are now pointers.
  if (expr.type().is_code())
    expr.type() = expr.op1().type();

  // If the condition is not of boolean type, it must be casted
  gen_typecast(ns, expr.op0(), bool_type());

  // Typecast both the true and false results
  // If the types are inconsistent
  if (expr.type() != expr.op1().type() || expr.type() != expr.op2().type())
  {
    gen_typecast(ns, expr.op1(), expr.type());
    gen_typecast(ns, expr.op2(), expr.type());
  }
}

void clang_c_adjust::align_se_function_call_return_type(
  exprt &,
  side_effect_expr_function_callt &)
{
  // nothing to be aligned for C
}

void clang_c_adjust::adjust_reference(exprt &)
{
  // nothing to adjust for C
}
