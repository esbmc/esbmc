#include <python-frontend/python_expr_builder.h>

#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/irep/migrate.h>
#include <util/irep/std_expr.h>
#include <util/irep/std_types.h>
#include <util/irep/std_code.h>
#include <util/expr/expr_util.h>
#include <util/lang/python_types.h>

namespace python_expr
{
type2tc scalar_probe_type(const typet &t)
{
  return t.is_nil() ? get_empty_type() : migrate_type(t);
}

bool is_void_pointer(const type2tc &t)
{
  return !is_nil_type(t) && is_pointer_type(t) &&
         is_empty_type(to_pointer_type(t).subtype);
}

bool is_void_pointer(const typet &t)
{
  if (!t.is_pointer())
    return false;
  // migrate_type reads a missing pointee as the empty type, and crashes on an
  // array without a size.
  const typet &pointee = t.subtype();
  if (
    pointee.id().empty() || pointee.is_nil() || pointee.is_array() ||
    pointee.is_pointer() || pointee.is_struct() || pointee.is_code())
    return false;
  return is_void_pointer(migrate_type(t));
}

BigInt constant_int_value(const exprt &c)
{
  return binary2integer(
    c.value().as_string(), is_signedbv_type(scalar_probe_type(c.type())));
}

bool contains_dyn_array(const typet &t)
{
  if (t.is_array())
  {
    const array_typet &at = to_array_type(t);
    if (at.size().is_nil() || !at.size().is_constant())
      return true;
    return contains_dyn_array(at.subtype());
  }
  if (t.is_pointer())
    return contains_dyn_array(t.subtype());
  return false;
}

void set_symbol_type(symbolt &sym, const typet &t)
{
  // symbolt::set_type(const typet&) caches t as the legacy type directly; the
  // type2tc overload stores it as an IREP2 type instead, so a later
  // sym.get_type() re-derives the legacy type via migrate_type_back, which
  // drops #cpp_type (the `bytes` tag). Always use the legacy overload so the
  // exact type, tag included, is what a later read sees.
  sym.set_type(t);
}

void set_symbol_type_if_carried(symbolt &sym, const typet &t)
{
  if (t.is_nil() || contains_dyn_array(t))
    sym.set_type(t);
  else
    sym.set_type(migrate_type(t));
}

void set_function_type(symbolt &sym, const typet &t)
{
  type2tc t2 = migrate_type(t);
  typet expected = t;
  typet &code = expected.is_pointer() ? expected.subtype() : expected;
  for (code_typet::argumentt &arg : to_code_type(code).arguments())
  {
    arg.remove("identifier");
    arg.remove("#location");
  }
  if (full_eq(migrate_type_back(t2), expected))
    sym.set_type(t2);
  else
    sym.set_type(t);
}

exprt build_symbol(const symbolt &sym)
{
  if (contains_dyn_array(sym.get_type()))
    return symbol_expr(sym);
  exprt result = migrate_expr_back(symbol_expr2tc(sym));
  // migrate_type drops #cpp_type (e.g. the `bytes` tag on an otherwise-plain
  // array type). Restore the symbol's declared type exactly, matching
  // build_typecast below.
  result.type() = sym.get_type();
  return result;
}

expr2tc build_typecast2(const exprt &from, const type2tc &t)
{
  expr2tc from2;
  migrate_expr(from, from2);
  return typecast2tc(t, from2);
}

exprt build_typecast(const exprt &from, const typet &t)
{
  if (contains_dyn_array(t) || contains_dyn_array(from.type()))
    return typecast_exprt(from, t);
  exprt result = migrate_expr_back(build_typecast2(from, migrate_type(t)));
  // migrate_type carries #cpp_type (§10) but not every attribute; restore the
  // exact target type
  // so legacy typecast_exprt(from, t) is reproduced faithfully.
  result.type() = t;
  return result;
}

exprt build_plain_typecast(const exprt &from, const typet &t)
{
  return migrate_expr_back(build_typecast2(from, migrate_type(t)));
}

// address_of2t's sources here are lvalues (symbols/members/indices), so no
// guard is needed beyond dyn-array.
exprt build_address_of(const exprt &obj)
{
  if (contains_dyn_array(obj.type()))
    return address_of_exprt(obj);
  expr2tc obj2;
  migrate_expr(obj, obj2);
  return migrate_expr_back(address_of2tc(obj2->type, obj2));
}

exprt cast_to(const exprt &value, const typet &type)
{
  return value.type() == type ? value : exprt(typecast_exprt(value, type));
}

exprt decay_function_to_pointer(const exprt &value)
{
  if (!value.type().is_code() || !value.is_symbol())
    return value;
  return build_address_of(value);
}

expr2tc build_dereference2(const exprt &ptr, const type2tc &t)
{
  expr2tc ptr2;
  migrate_expr(ptr, ptr2);
  return dereference2tc(t, ptr2);
}

exprt build_dereference(const exprt &ptr, const typet &t)
{
  if (contains_dyn_array(t))
    return dereference_exprt(ptr, t);
  exprt result = migrate_expr_back(build_dereference2(ptr, migrate_type(t)));
  // migrate_type carries #cpp_type (§10) but not every attribute; restore the
  // exact target type
  // so legacy dereference_exprt(t)+op0=ptr is reproduced faithfully.
  result.type() = t;
  return result;
}

// member2t needs a struct/union/symbol source.
expr2tc build_member2(const exprt &base, const irep_idt &name, const typet &t)
{
  expr2tc base2;
  migrate_expr(base, base2);
  if (
    is_struct_type(base2->type) || is_union_type(base2->type) ||
    is_symbol_type(base2->type))
    return member2tc(migrate_type(t), base2, name);
  return expr2tc();
}

// Fall back to the legacy node for another source, and for dyn-array
// result/base types.
exprt build_member(const exprt &base, const irep_idt &name, const typet &t)
{
  if (contains_dyn_array(t) || contains_dyn_array(base.type()))
    return member_exprt(base, name, t);
  const expr2tc member2 = build_member2(base, name, t);
  if (is_nil_expr(member2))
    return member_exprt(base, name, t);
  exprt result = migrate_expr_back(member2);
  // migrate_type carries #cpp_type (§10) but not every attribute; restore the
  // exact member type.
  result.type() = t;
  return result;
}

// Build (*obj).field : field_type. `obj` is a pointer to a struct, so the
// dereferenced struct is the resolved member source.
expr2tc build_deref_member2(
  const exprt &obj,
  const irep_idt &field,
  const type2tc &field_type)
{
  expr2tc obj2;
  migrate_expr(obj, obj2);
  expr2tc deref2 = dereference2tc(migrate_type(obj.type().subtype()), obj2);
  return member2tc(field_type, deref2, field);
}

exprt build_deref_member(
  const exprt &obj,
  const irep_idt &field,
  const typet &field_type)
{
  return migrate_expr_back(
    build_deref_member2(obj, field, migrate_type(field_type)));
}

// index2t needs an array/vector/symbol source; fall back to the legacy node
// otherwise (and for dyn-array source/result types -- string indexing relies on
// attributes migrate_type drops, hence result.type() = t).
exprt build_index(const exprt &arr, const exprt &idx, const typet &t)
{
  if (contains_dyn_array(arr.type()) || contains_dyn_array(t))
    return index_exprt(arr, idx, t);
  expr2tc arr2;
  expr2tc idx2;
  migrate_expr(arr, arr2);
  migrate_expr(idx, idx2);
  if (
    is_array_type(arr2->type) || is_vector_type(arr2->type) ||
    is_symbol_type(arr2->type))
  {
    exprt result = migrate_expr_back(index2tc(migrate_type(t), arr2, idx2));
    result.type() = t;
    return result;
  }
  // A pointer source (e.g. a numpy-array function parameter, decayed the
  // same way a C array parameter decays to a pointer to its element type)
  // indexes like plain C pointer arithmetic: `arr[idx]` is `*(arr + idx)`,
  // not a direct array index over the pointer itself. Build the `arr + idx`
  // natively in IREP2: add2t over a pointer lhs is exactly the round-trip of
  // the legacy plus_exprt whose result type was the pointer type (the pointer
  // operand short-circuits the mismatched-width consistency check, so no
  // reconciliation is needed).
  if (is_pointer_type(arr2->type))
  {
    exprt ptr_plus_idx = migrate_expr_back(add2tc(arr2->type, arr2, idx2));
    return build_dereference(ptr_plus_idx, t);
  }
  return index_exprt(arr, idx, t);
}

exprt build_index(const exprt &arr, const exprt &idx)
{
  return build_index(arr, idx, arr.type().subtype());
}

// `not op`, `op` a bool-typed value. migrate lowers a legacy "not" node to
// not2tc(migrate(op)) (util/migrate.cpp i_not path), so this is the
// byte-identical round-trip.
exprt build_not(const exprt &op)
{
  expr2tc op2;
  migrate_expr(op, op2);
  return migrate_expr_back(not2tc(op2));
}

// Shared round-trip for the binary builders below: migrate both legacy operands
// to IREP2, build the node via `make`, and back-migrate. migrate lowers each
// legacy binary node (`<`, `<=`, `>`, `>=`, `or`, `+`, `-`) to the matching
// *2tc over the migrated operands with no coercion, so every builder is the
// byte-identical round-trip of the node goto-convert would produce.
namespace
{
template <typename Make>
exprt migrate_binary(const exprt &a, const exprt &b, Make make)
{
  expr2tc a2;
  expr2tc b2;
  migrate_expr(a, a2);
  migrate_expr(b, b2);
  return migrate_expr_back(make(a2, b2));
}

// As migrate_binary, for a typed node make(migrate_type(t), a, b). Also
// restores the exact result type, whose attributes migrate_type may drop.
template <typename Make>
exprt migrate_typed_binary(
  const exprt &a,
  const exprt &b,
  const typet &t,
  Make make)
{
  exprt result = migrate_binary(a, b, [&](const expr2tc &x, const expr2tc &y) {
    return make(migrate_type(t), x, y);
  });
  result.type() = t;
  return result;
}
} // namespace

exprt build_less_than(const exprt &a, const exprt &b)
{
  return migrate_binary(
    a, b, [](const expr2tc &x, const expr2tc &y) { return lessthan2tc(x, y); });
}

exprt build_less_equal(const exprt &a, const exprt &b)
{
  return migrate_binary(a, b, [](const expr2tc &x, const expr2tc &y) {
    return lessthanequal2tc(x, y);
  });
}

exprt build_greater_than(const exprt &a, const exprt &b)
{
  return migrate_binary(a, b, [](const expr2tc &x, const expr2tc &y) {
    return greaterthan2tc(x, y);
  });
}

exprt build_greater_equal(const exprt &a, const exprt &b)
{
  return migrate_binary(a, b, [](const expr2tc &x, const expr2tc &y) {
    return greaterthanequal2tc(x, y);
  });
}

// `a || b`, both operands bool-typed.
exprt build_or(const exprt &a, const exprt &b)
{
  return migrate_binary(
    a, b, [](const expr2tc &x, const expr2tc &y) { return or2tc(x, y); });
}

// `a && b`, both operands bool-typed.
exprt build_and(const exprt &a, const exprt &b)
{
  return migrate_binary(
    a, b, [](const expr2tc &x, const expr2tc &y) { return and2tc(x, y); });
}

// `a ^ b`, both operands bool-typed (see header: not `bitxor`, GitHub #4548).
exprt build_xor(const exprt &a, const exprt &b)
{
  return migrate_binary(
    a, b, [](const expr2tc &x, const expr2tc &y) { return xor2tc(x, y); });
}

// Float arithmetic is built as the IEEE node in the program's rounding mode,
// c:@__ESBMC_rounding_mode (0, round to nearest). Left as a plain add, the C
// adjuster names the mode `__ESBMC_rounding_mode` (CPROVER_PREFIX), which no
// assignment reaches, so the solver could pick any rounding.
expr2tc rounding_mode()
{
  return symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode");
}

exprt build_add(const exprt &a, const exprt &b, const typet &t)
{
  return migrate_typed_binary(
    a, b, t, [](const type2tc &ty, const expr2tc &x, const expr2tc &y) {
      return is_floatbv_type(ty) ? ieee_add2tc(ty, x, y, rounding_mode())
                                 : add2tc(ty, x, y);
    });
}

exprt build_sub(const exprt &a, const exprt &b, const typet &t)
{
  return migrate_typed_binary(
    a, b, t, [](const type2tc &ty, const expr2tc &x, const expr2tc &y) {
      return is_floatbv_type(ty) ? ieee_sub2tc(ty, x, y, rounding_mode())
                                 : sub2tc(ty, x, y);
    });
}

exprt build_mul(const exprt &a, const exprt &b, const typet &t)
{
  return migrate_typed_binary(
    a, b, t, [](const type2tc &ty, const expr2tc &x, const expr2tc &y) {
      return is_floatbv_type(ty) ? ieee_mul2tc(ty, x, y, rounding_mode())
                                 : mul2tc(ty, x, y);
    });
}

exprt build_mod(const exprt &a, const exprt &b, const typet &t)
{
  return migrate_typed_binary(
    a, b, t, [](const type2tc &ty, const expr2tc &x, const expr2tc &y) {
      return modulus2tc(ty, x, y);
    });
}

expr2tc build_out_of_range2(const expr2tc &index, const expr2tc &length)
{
  return or2tc(
    lessthan2tc(index, gen_zero(index->type)),
    greaterthanequal2tc(index, length));
}

// `a == b` over same-typed operands. migrate lowers a legacy "=" node to
// equality2tc(migrate(a), migrate(b)) (util/migrate.cpp equality path), so this
// is the byte-identical round-trip.
exprt build_equal(const exprt &a, const exprt &b)
{
  expr2tc a2;
  expr2tc b2;
  migrate_expr(a, a2);
  migrate_expr(b, b2);
  return migrate_expr_back(equality2tc(a2, b2));
}

// `a != b` over same-typed operands. migrate lowers a legacy "notequal" node to
// notequal2tc(migrate(a), migrate(b)) (util/migrate.cpp notequal path), so this
// is the byte-identical round-trip.
exprt build_notequal(const exprt &a, const exprt &b)
{
  expr2tc a2;
  expr2tc b2;
  migrate_expr(a, a2);
  migrate_expr(b, b2);
  return migrate_expr_back(notequal2tc(a2, b2));
}

// `cond ? then_ : else_`. migrate lowers a legacy "if" node to
// if2tc(type, migrate(cond), migrate(then_), migrate(else_)) (util/migrate.cpp
// if path); if2t asserts both branches share the result type kind, so fall back
// to the legacy node when the branch types diverge. The legacy if_exprt infers
// its type from the true branch, so the result type is then_'s type.
exprt build_if(const exprt &cond, const exprt &then_, const exprt &else_)
{
  if (
    contains_dyn_array(then_.type()) || contains_dyn_array(else_.type()) ||
    contains_dyn_array(cond.type()))
    return if_exprt(cond, then_, else_);
  expr2tc cond2;
  expr2tc then2;
  expr2tc else2;
  migrate_expr(cond, cond2);
  migrate_expr(then_, then2);
  migrate_expr(else_, else2);
  if (then2->type->type_id != else2->type->type_id)
    return if_exprt(cond, then_, else_);
  exprt result = migrate_expr_back(if2tc(then2->type, cond2, then2, else2));
  // migrate_type drops some type attributes; restore the exact type.
  result.type() = then_.type();
  return result;
}

static std::vector<expr2tc> migrate_args(const std::vector<exprt> &args)
{
  std::vector<expr2tc> args2;
  args2.reserve(args.size());
  for (const exprt &a : args)
  {
    expr2tc a2;
    migrate_expr(a, a2);
    args2.push_back(std::move(a2));
  }
  return args2;
}

exprt build_or(const std::vector<exprt> &ops)
{
  assert(!ops.empty());
  return migrate_expr_back(disjunction(migrate_args(ops)));
}

exprt build_and(const std::vector<exprt> &ops)
{
  assert(!ops.empty());
  return migrate_expr_back(conjunction(migrate_args(ops)));
}

exprt build_struct(const typet &t, const std::vector<exprt> &members)
{
  return migrate_expr_back(
    constant_struct2tc(migrate_type(t), migrate_args(members)));
}

expr2tc build_call_expr2(
  const symbolt &fn,
  const type2tc &return_type,
  const std::vector<exprt> &args)
{
  return side_effect_function_call2tc(
    return_type, symbol_expr2tc(fn), migrate_args(args));
}

// Expression-context call `fn(args...)` returning return_type. If the return
// type or any argument type contains a dyn-sized array (which does not
// round-trip), build the legacy side_effect_expr_function_callt instead.
exprt build_call_expr(
  const symbolt &fn,
  const typet &return_type,
  const std::vector<exprt> &args)
{
  bool dyn = contains_dyn_array(return_type);
  for (const exprt &a : args)
    dyn = dyn || contains_dyn_array(a.type());
  if (dyn)
  {
    side_effect_expr_function_callt call;
    call.function() = build_symbol(fn);
    for (const exprt &a : args)
      call.arguments().push_back(a);
    call.type() = return_type;
    return call;
  }
  return migrate_expr_back(
    build_call_expr2(fn, migrate_type(return_type), args));
}

exprt build_call_expr(
  const irep_idt &fn_id,
  const typet &return_type,
  const std::vector<exprt> &args)
{
  return build_call(symbol_exprt(fn_id, code_typet()), return_type, args);
}

expr2tc build_call2(
  const exprt &callee,
  const type2tc &return_type,
  const std::vector<exprt> &args)
{
  expr2tc callee2;
  migrate_expr(callee, callee2);
  return side_effect_function_call2tc(return_type, callee2, migrate_args(args));
}

expr2tc build_call2(
  const expr2tc &callee,
  const type2tc &return_type,
  const std::vector<expr2tc> &args,
  const locationt &location)
{
  expr2tc call = side_effect_function_call2tc(return_type, callee, args);
  to_sideeffect2t(call).location = location;
  return call;
}

exprt build_call(
  const exprt &callee,
  const typet &return_type,
  const std::vector<exprt> &args)
{
  bool dyn = contains_dyn_array(return_type);
  for (const exprt &a : args)
    dyn = dyn || contains_dyn_array(a.type());
  if (dyn)
  {
    side_effect_expr_function_callt call(return_type);
    call.function() = callee;
    for (const exprt &a : args)
      call.arguments().push_back(a);
    return call;
  }
  return migrate_expr_back(
    build_call2(callee, migrate_type(return_type), args));
}
} // namespace python_expr
