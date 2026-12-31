#include <clang-c-frontend/clang_c_adjust.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/base/prefix.h>
#include <util/expr/type2name.h>
#include <util/arith/arith_tools.h>

#include <algorithm>
#include <initializer_list>

static bool is_overflow_builtin(const irep_idt &identifier)
{
  const std::string &id = identifier.as_string();
  return has_prefix(id, "c:@F@__builtin_add_overflow") ||
         has_prefix(id, "c:@F@__builtin_sub_overflow") ||
         has_prefix(id, "c:@F@__builtin_mul_overflow");
}

/* One prefix per family: the suffixes (addcb, addcs, addc, addcl, addcll) all
 * follow. */
static bool is_carry_builtin(const irep_idt &identifier)
{
  const std::string &id = identifier.as_string();
  return has_prefix(id, "c:@F@__builtin_addc") ||
         has_prefix(id, "c:@F@__builtin_subc");
}

static bool has_any_prefix(
  const irep_idt &identifier,
  std::initializer_list<const char *> names)
{
  const std::string &id = identifier.as_string();
  for (const char *name : names)
    if (has_prefix(id, name))
      return true;
  return false;
}

/* Every __sync name that reads a word, applies one binary op and writes it
 * back: the fetch-then-op and op-then-fetch spellings, plus the lock variant
 * that takes the same (pointer, value) shape. */
static bool is_sync_read_modify_write_builtin(const irep_idt &identifier)
{
  return has_any_prefix(
    identifier,
    {"c:@F@__sync_fetch_and_add",
     "c:@F@__sync_fetch_and_sub",
     "c:@F@__sync_fetch_and_or",
     "c:@F@__sync_fetch_and_and",
     "c:@F@__sync_fetch_and_xor",
     "c:@F@__sync_fetch_and_nand",
     "c:@F@__sync_add_and_fetch",
     "c:@F@__sync_sub_and_fetch",
     "c:@F@__sync_or_and_fetch",
     "c:@F@__sync_and_and_fetch",
     "c:@F@__sync_xor_and_fetch",
     "c:@F@__sync_nand_and_fetch",
     "c:@F@__sync_lock_test_and_set"});
}

/* The three families spelling "read the old value, apply <op>, store it back,
 * return the old value". __c11_atomic has no nand, so this is not a plain
 * product of the families and the operations. */
static bool is_fetch_then_op_builtin(const irep_idt &identifier)
{
  return has_any_prefix(
    identifier,
    {"c:@F@__sync_fetch_and_add",
     "c:@F@__sync_fetch_and_sub",
     "c:@F@__sync_fetch_and_or",
     "c:@F@__sync_fetch_and_and",
     "c:@F@__sync_fetch_and_xor",
     "c:@F@__sync_fetch_and_nand",
     "c:@F@__atomic_fetch_add",
     "c:@F@__atomic_fetch_sub",
     "c:@F@__atomic_fetch_or",
     "c:@F@__atomic_fetch_and",
     "c:@F@__atomic_fetch_xor",
     "c:@F@__atomic_fetch_nand",
     "c:@F@__c11_atomic_fetch_add",
     "c:@F@__c11_atomic_fetch_sub",
     "c:@F@__c11_atomic_fetch_or",
     "c:@F@__c11_atomic_fetch_and",
     "c:@F@__c11_atomic_fetch_xor"});
}

/* The same operations, returning the value stored rather than the old one. */
static bool is_op_then_fetch_builtin(const irep_idt &identifier)
{
  return has_any_prefix(
    identifier,
    {"c:@F@__sync_add_and_fetch",
     "c:@F@__sync_sub_and_fetch",
     "c:@F@__sync_or_and_fetch",
     "c:@F@__sync_and_and_fetch",
     "c:@F@__sync_xor_and_fetch",
     "c:@F@__sync_nand_and_fetch",
     "c:@F@__atomic_add_fetch",
     "c:@F@__atomic_sub_fetch",
     "c:@F@__atomic_and_fetch",
     "c:@F@__atomic_xor_fetch",
     "c:@F@__atomic_or_fetch",
     "c:@F@__atomic_nand_fetch"});
}

/* bool __atomic_test_and_set(void *, int) and void __atomic_clear(bool *, int):
 * the only two that name the byte they write instead of taking it. */
static bool is_atomic_flag_builtin(const irep_idt &identifier)
{
  return has_any_prefix(
    identifier, {"c:@F@__atomic_test_and_set", "c:@F@__atomic_clear"});
}

/* The byte both of them act on. Before clang 20 their pointer parameter is
 * `volatile void *`, and a void pointer is valid with any clang. */
static exprt atomic_flag_byte(const code_typet::argumentt &arg)
{
  exprt ptr = symbol_exprt(arg.cmt_identifier(), arg.type());
  if (to_pointer_type(ptr.type()).subtype().id() == "empty")
    ptr = typecast_exprt(ptr, pointer_typet(unsigned_char_type()));
  return dereference_exprt(ptr, ptr.type());
}

/* These two families differ from every other name handled here: they take their
 * result pointer last rather than first, are pure computation rather than
 * shared-memory access, and their parameters do not all share one type. */
static bool is_overflow_or_carry_builtin(const irep_idt &identifier)
{
  return is_overflow_builtin(identifier) || is_carry_builtin(identifier);
}

/* _Bool __builtin_<op>_overflow(T1 a, T2 b, T3 *res): the operands and the
 * result may all differ in type, and clang leaves these generic -- unlike the
 * typed __builtin_sadd_overflow family, which it lowers itself.
 * https://gcc.gnu.org/onlinedocs/gcc/Integer-Overflow-Builtins.html
 *
 * Each operand keeps its own type: the operation is performed as if in
 * infinite precision, so converting them to the result type up front would
 * wrap away the very overflow being reported. */
static exprt overflow_builtin_signature(
  const irep_idt &identifier,
  const exprt::operandst &arguments)
{
  code_typet t{
    {code_typet::argumentt(arguments[0].type()),
     code_typet::argumentt(arguments[1].type()),
     code_typet::argumentt(arguments.back().type())},
    bool_type()};
  t.make_ellipsis();
  return symbol_exprt{identifier, std::move(t)};
}

/* T __builtin_addc<suffix>(T a, T b, T carry_in, T *carry_out): all four share
 * one type, fixed by the suffix. Returns the modular sum; stores whether
 * either partial addition wrapped.
 * clang.llvm.org/docs/LanguageExtensions.html
 * #multiprecision-arithmetic-builtins */
static exprt carry_builtin_signature(
  const irep_idt &identifier,
  const exprt::operandst &arguments)
{
  const exprt &carry_arg = arguments.back();
  const typet &value_type = to_pointer_type(carry_arg.type()).subtype();

  code_typet t{
    {code_typet::argumentt(value_type),
     code_typet::argumentt(value_type),
     code_typet::argumentt(value_type),
     code_typet::argumentt(carry_arg.type())},
    value_type};
  t.make_ellipsis();
  return symbol_exprt{identifier, std::move(t)};
}

/* The C11 <stdatomic.h> builtins are polymorphic in the atomic object's value
 * type, so they need per-type bodies like the GCC family (issue #2174). Their
 * names share no prefix with that family, so the two are matched
 * independently. */
static exprt c11_atomic_signature(
  const irep_idt &identifier,
  const exprt::operandst &arguments)
{
  // C11 7.17.7.4: `expected` is passed by pointer, `desired` by value.
  if (has_prefix(identifier.as_string(), "c:@F@__c11_atomic_compare_exchange"))
  {
    const exprt &ptr_arg = arguments.front();
    const typet &value_type = to_pointer_type(ptr_arg.type()).subtype();

    code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(pointer_typet(value_type)),
       code_typet::argumentt(value_type),
       code_typet::argumentt(int_type()),
       code_typet::argumentt(int_type())},
      bool_type());
    symbol_exprt result(identifier, std::move(t));
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__c11_atomic_load"))
  {
    const exprt &ptr_arg = arguments.front();

    code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(int_type())},
      to_pointer_type(ptr_arg.type()).subtype());
    symbol_exprt result(identifier, std::move(t));
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__c11_atomic_store"))
  {
    const exprt &ptr_arg = arguments.front();

    code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(to_pointer_type(ptr_arg.type()).subtype()),
       code_typet::argumentt(int_type())},
      empty_typet());
    symbol_exprt result(identifier, std::move(t));
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__c11_atomic_init"))
  {
    // C11 7.17.2.2: atomic_init takes no memory-order operand.
    const exprt &ptr_arg = arguments.front();

    code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(to_pointer_type(ptr_arg.type()).subtype())},
      empty_typet());
    symbol_exprt result(identifier, std::move(t));
    return result;
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_exchange") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_fetch_add") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_fetch_sub") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_fetch_and") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_fetch_or") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_fetch_xor"))
  {
    const exprt &ptr_arg = arguments.front();

    code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(to_pointer_type(ptr_arg.type()).subtype()),
       code_typet::argumentt(int_type())},
      to_pointer_type(ptr_arg.type()).subtype());
    symbol_exprt result(identifier, std::move(t));
    return result;
  }

  return nil_exprt();
}

exprt clang_c_adjust::is_gcc_polymorphic_builtin(
  const irep_idt &identifier,
  const exprt::operandst &arguments)
{
  if (is_sync_read_modify_write_builtin(identifier))
  {
    // These are polymorphic, see
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fsync-Builtins.html
    const exprt &ptr_arg = arguments.front();
    const auto &pointer_type = to_pointer_type(ptr_arg.type());

    code_typet t{
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(pointer_type.subtype())},
      pointer_type.subtype()};
    t.make_ellipsis();
    symbol_exprt result{identifier, std::move(t)};
    return result;
  }
  else if (is_overflow_builtin(identifier))
    return overflow_builtin_signature(identifier, arguments);

  else if (is_carry_builtin(identifier))
    return carry_builtin_signature(identifier, arguments);

  else if (
    has_prefix(identifier.as_string(), "c:@F@__sync_bool_compare_and_swap") ||
    has_prefix(identifier.as_string(), "c:@F@__sync_val_compare_and_swap"))
  {
    // These are polymorphic, see
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fsync-Builtins.html
    const exprt &ptr_arg = arguments.front();

    const typet &base_type = to_pointer_type(ptr_arg.type()).subtype();
    typet sync_return_type = base_type;
    if (has_prefix(identifier.as_string(), "c:@F@__sync_bool_compare_and_swap"))
      sync_return_type = bool_type();

    code_typet t{
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(base_type),
       code_typet::argumentt(base_type)},
      sync_return_type};
    t.make_ellipsis();
    symbol_exprt result{identifier, std::move(t)};
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__sync_lock_release"))
  {
    // This is polymorphic, see
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fsync-Builtins.html
    const exprt &ptr_arg = arguments.front();

    code_typet t{{code_typet::argumentt(ptr_arg.type())}, empty_typet()};
    t.make_ellipsis();
    symbol_exprt result{identifier, std::move(t)};
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__atomic_load_n"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    const code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(int_type())},
      to_pointer_type(ptr_arg.type()).subtype());
    symbol_exprt result(identifier, t);
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__atomic_store_n"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    const auto &base_type = to_pointer_type(ptr_arg.type()).subtype();

    const code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(base_type),
       code_typet::argumentt(int_type())},
      empty_typet());
    symbol_exprt result(identifier, t);
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__atomic_exchange_n"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();
    const auto &base_type = to_pointer_type(ptr_arg.type()).subtype();

    const code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(base_type),
       code_typet::argumentt(int_type())},
      base_type);
    symbol_exprt result(identifier, t);
    return result;
  }
  else if (is_atomic_flag_builtin(identifier))
  {
    // bool __atomic_test_and_set (void *ptr, int memorder)
    // void __atomic_clear (bool *ptr, int memorder)
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    typet return_type = empty_typet();
    if (has_prefix(identifier.as_string(), "c:@F@__atomic_test_and_set"))
      return_type = bool_type();

    const code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(int_type())},
      return_type);
    symbol_exprt result(identifier, t);
    return result;
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_load") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_store"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    const code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(int_type())},
      empty_typet());
    symbol_exprt result(identifier, t);
    return result;
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__atomic_exchange"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    const code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(int_type())},
      empty_typet());
    symbol_exprt result(identifier, t);
    return result;
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_compare_exchange_n") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_compare_exchange"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    code_typet::argumentst parameters;
    parameters.emplace_back(ptr_arg.type());
    parameters.emplace_back(ptr_arg.type());

    // __atomic_compare_exchange_n takes `desired` by value; the non-_n variant
    // takes a pointer. has_prefix("__atomic_compare_exchange") also matches
    // the _n suffix, so check the more specific name first.
    if (has_prefix(identifier.as_string(), "c:@F@__atomic_compare_exchange_n"))
      parameters.emplace_back(to_pointer_type(ptr_arg.type()).subtype());
    else
      parameters.emplace_back(ptr_arg.type());

    parameters.emplace_back(bool_type());
    parameters.emplace_back(int_type());
    parameters.emplace_back(int_type());
    code_typet t(std::move(parameters), bool_type());
    symbol_exprt result(identifier, t);
    return result;
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_add_fetch") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_sub_fetch") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_and_fetch") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_xor_fetch") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_or_fetch") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_nand_fetch"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(to_pointer_type(ptr_arg.type()).subtype()),
       code_typet::argumentt(int_type())},
      to_pointer_type(ptr_arg.type()).subtype());
    symbol_exprt result(identifier, std::move(t));
    return result;
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_fetch_add") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_fetch_sub") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_fetch_and") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_fetch_xor") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_fetch_or") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_fetch_nand"))
  {
    // These are polymorphic
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html
    const exprt &ptr_arg = arguments.front();

    code_typet t(
      {code_typet::argumentt(ptr_arg.type()),
       code_typet::argumentt(to_pointer_type(ptr_arg.type()).subtype()),
       code_typet::argumentt(int_type())},
      to_pointer_type(ptr_arg.type()).subtype());
    symbol_exprt result(identifier, std::move(t));
    return result;
  }

  return c11_atomic_signature(identifier, arguments);
}

static symbolt
result_symbol(const irep_idt &identifier, const typet &type, contextt &context)
{
  symbolt symbol;
  symbol.id = id2string(identifier) + "::1::result";
  symbol.name = "result";
  symbol.set_type(migrate_type(type));

  context.add(symbol);

  return symbol;
}

/* __sync_bool_compare_and_swap(ptr, old, new) and
 * __sync_val_compare_and_swap(ptr, old, new): store new if *ptr == old, and
 * return whether it did or the value *ptr held before. */
static void instantiate_sync_compare_and_swap(
  const irep_idt &identifier,
  const irep_idt &identifier_with_type,
  const code_typet &code_type,
  const locationt &new_loc,
  code_blockt &block,
  contextt &context)
{
  const exprt &result = symbol_expr(
    result_symbol(identifier_with_type, code_type.return_type(), context));
  block.operands().push_back(code_declt(result));

  const code_typet::argumentt &arg0 = code_type.arguments()[0];
  const code_typet::argumentt &arg1 = code_type.arguments()[1];
  const code_typet::argumentt &arg2 = code_type.arguments()[2];
  const exprt ptr_deref = dereference_exprt(
    symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type());

  exprt matches("=", bool_type());
  matches.copy_to_operands(
    ptr_deref, symbol_exprt(arg1.cmt_identifier(), arg1.type()));

  const bool returns_bool =
    has_prefix(identifier.as_string(), "c:@F@__sync_bool_compare_and_swap");
  code_assignt assign_result(result, returns_bool ? matches : ptr_deref);
  assign_result.location() = new_loc;
  block.operands().push_back(assign_result);

  code_assignt assign_ptr(
    ptr_deref, symbol_exprt(arg2.cmt_identifier(), arg2.type()));
  assign_ptr.location() = new_loc;
  code_ifthenelset swap;
  swap.cond() = std::move(matches);
  swap.then_case() = std::move(assign_ptr);
  block.operands().push_back(swap);

  side_effect_expr_function_callt atomic_end;
  atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
  convert_expression_to_code(atomic_end);
  block.operands().push_back(atomic_end);

  code_returnt ret;
  ret.return_value() = result;
  ret.location() = new_loc;
  block.operands().push_back(ret);
}

/* The exact result of `a <op> b`, stored truncated to the result type, plus a
 * flag that is true when it did not fit. */
static void instantiate_overflow_builtin(
  const irep_idt &identifier,
  const code_typet &code_type,
  const locationt &new_loc,
  code_blockt &block)
{
  /* GCC performs the operation "as if" in infinite precision and reports
   * whether the exact result fits the type *res points at; *res always
   * receives that exact result truncated to its own type. So the operation
   * happens in a type wide enough for it to be exact, and only the fit into
   * the result type is the overflow being reported -- not any wrapping of
   * the operands.
   * https://gcc.gnu.org/onlinedocs/gcc/Integer-Overflow-Builtins.html */
  const code_typet::argumentst &args = code_type.arguments();
  const typet &res_type = to_pointer_type(args[2].type()).subtype();

  const exprt a(symbol_exprt(args[0].cmt_identifier(), args[0].type()));
  const exprt b(symbol_exprt(args[1].cmt_identifier(), args[1].type()));
  const exprt res_ptr(symbol_exprt(args[2].cmt_identifier(), args[2].type()));

  std::string op = "+";
  if (has_prefix(identifier.as_string(), "c:@F@__builtin_sub_overflow"))
    op = "-";
  else if (has_prefix(identifier.as_string(), "c:@F@__builtin_mul_overflow"))
    op = "*";

  /* Signed, and wide enough that neither the operands nor the exact result
   * can wrap: a product needs the two operand widths summed, a sum or
   * difference one more than the wider operand. The result type joins the
   * max so that truncating to it is the only narrowing, and the final +1
   * carries an unsigned value's top bit into the signed type. */
  const std::size_t w0 = bv_width(args[0].type());
  const std::size_t w1 = bv_width(args[1].type());
  const std::size_t operand_width = op == "*" ? w0 + w1 : std::max(w0, w1) + 1;
  const std::size_t exact_width =
    std::max(operand_width, std::size_t(bv_width(res_type))) + 1;

  const typet exact_type = signedbv_typet(exact_width);

  exprt wide_a("typecast", exact_type);
  wide_a.copy_to_operands(a);
  exprt wide_b("typecast", exact_type);
  wide_b.copy_to_operands(b);

  exprt exact(op, exact_type);
  exact.copy_to_operands(wide_a, wide_b);
  exact.location() = new_loc;

  /* clang accepts a `_Bool *` result, and stores the exact value truncated
   * to one bit: 1 + 1 stores 0, not the 1 a C cast to _Bool would give. Go
   * through a 1-bit unsigned to reproduce that -- casting straight to bool
   * tests against zero instead. */
  const bool res_is_bool = res_type.id() == typet::t_bool;

  exprt value("typecast", res_type);
  if (res_is_bool)
  {
    exprt one_bit("typecast", unsignedbv_typet(1));
    one_bit.copy_to_operands(exact);
    one_bit.location() = new_loc;
    value.copy_to_operands(one_bit);
  }
  else
    value.copy_to_operands(exact);
  value.location() = new_loc;

  code_assignt store(dereference_exprt(res_ptr, args[2].type()), value);
  store.location() = new_loc;
  block.operands().push_back(store);

  /* The reported condition is exactly "the exact result is outside the
   * range of the result type". overflow-typecast- cannot express it: its
   * lowering tests [0, 2^N) regardless of the destination's signedness.
   * bool_typet carries no width, so bv_width would report 0 here and make
   * the range [0, 0] -- every non-zero result an overflow. */
  const std::size_t res_width = res_is_bool ? 1 : bv_width(res_type);
  const bool res_signed = res_type.id() == typet::t_signedbv;
  const BigInt lo = res_signed ? -BigInt::power2(res_width - 1) : BigInt(0);
  const BigInt hi =
    (res_signed ? BigInt::power2(res_width - 1) : BigInt::power2(res_width)) -
    1;

  exprt below("<", bool_type());
  below.copy_to_operands(exact, from_integer(lo, exact_type));
  exprt above(">", bool_type());
  above.copy_to_operands(exact, from_integer(hi, exact_type));

  exprt did_overflow("or", bool_type());
  did_overflow.copy_to_operands(below, above);
  did_overflow.location() = new_loc;

  code_returnt ret;
  ret.return_value() = std::move(did_overflow);
  ret.location() = new_loc;
  block.operands().push_back(ret);
}

/* The modular sum and the carry it produced. */
static void instantiate_carry_builtin(
  const irep_idt &identifier,
  const code_typet &code_type,
  const locationt &new_loc,
  code_blockt &block)
{
  /* sum = (a <op> b) <op> carry_in, wrapping; *carry_out is set when either
   * partial step wrapped. Both steps need their own predicate: a+b may fit
   * and adding the carry then overflow, or the reverse for subtraction. */
  const code_typet::argumentst &args = code_type.arguments();
  const typet &value_type = args[0].type();
  const bool is_add = has_prefix(identifier.as_string(), "c:@F@__builtin_addc");
  const std::string op = is_add ? "+" : "-";

  const exprt a(symbol_exprt(args[0].cmt_identifier(), value_type));
  const exprt b(symbol_exprt(args[1].cmt_identifier(), value_type));
  const exprt cin(symbol_exprt(args[2].cmt_identifier(), value_type));
  const exprt cout_ptr(symbol_exprt(args[3].cmt_identifier(), args[3].type()));

  exprt partial(op, value_type);
  partial.copy_to_operands(a, b);
  partial.location() = new_loc;

  exprt sum(op, value_type);
  sum.copy_to_operands(partial, cin);
  sum.location() = new_loc;

  exprt ov1("overflow-" + op, bool_type());
  ov1.copy_to_operands(a, b);
  exprt ov2("overflow-" + op, bool_type());
  ov2.copy_to_operands(partial, cin);

  exprt carry("or", bool_type());
  carry.copy_to_operands(ov1, ov2);
  carry.location() = new_loc;

  /* The carry is 1 or 0 in the operand type, not a _Bool. */
  exprt carry_value("typecast", value_type);
  carry_value.copy_to_operands(carry);
  carry_value.location() = new_loc;

  code_assignt store(dereference_exprt(cout_ptr, args[3].type()), carry_value);
  store.location() = new_loc;
  block.operands().push_back(store);

  code_returnt ret;
  ret.return_value() = std::move(sum);
  ret.location() = new_loc;
  block.operands().push_back(ret);
}

/* The value a `fetch_and_<op>` / `fetch_<op>` / `<op>_fetch` name stores at
 * *ptr, given its old value. The __sync, __atomic and __c11_atomic families
 * spell the same set of operations, and a name may carry a width suffix,
 * hence the prefix match. nand is ~(old & val), as GCC has defined it since
 * 4.4. The table is uniform over the families, so it also names
 * __c11_atomic_fetch_nand, which the caller's guard does not admit and
 * clang_c_convert rejects earlier. */
static exprt
fetch_op_expr(const irep_idt &identifier, const exprt &old, const exprt &val)
{
  static const struct
  {
    const char *op;
    const char *expr_id;
    const char *float_expr_id;
  } ops[] = {
    {"add", "+", "ieee_add"},
    {"sub", "-", "ieee_sub"},
    {"or", "bitor", nullptr},
    {"and", "bitand", nullptr},
    {"xor", "bitxor", nullptr},
    {"nand", "bitand", nullptr}};

  const std::string &id = identifier.as_string();
  const typet &type = old.type();
  for (const auto &entry : ops)
  {
    const std::string op = entry.op;
    const std::string spellings[] = {
      "c:@F@__sync_fetch_and_" + op,
      "c:@F@__atomic_fetch_" + op,
      "c:@F@__c11_atomic_fetch_" + op,
      "c:@F@__sync_" + op + "_and_fetch",
      "c:@F@__atomic_" + op + "_fetch"};
    if (
      std::none_of(
        std::begin(spellings),
        std::end(spellings),
        [&id](const std::string &name) { return has_prefix(id, name); }))
      continue;

    const bool is_float = entry.float_expr_id && type.is_floatbv();
    exprt result(is_float ? entry.float_expr_id : entry.expr_id, type);
    result.copy_to_operands(old, val);
    if (op != "nand")
      return result;

    exprt negated("bitnot", type);
    negated.move_to_operands(result);
    return negated;
  }

  return exprt();
}

/* old = *ptr; *ptr = old <op> val; return old, or the value stored for an
 * <op>_fetch name. */
static void instantiate_read_modify_write(
  const irep_idt &identifier,
  const irep_idt &identifier_with_type,
  const code_typet &code_type,
  const locationt &new_loc,
  code_blockt &block,
  contextt &context)
{
  const typet &type = code_type.return_type();
  const exprt &result =
    symbol_expr(result_symbol(identifier_with_type, type, context));
  block.operands().push_back(code_declt(result));

  const code_typet::argumentt &arg0 = code_type.arguments()[0];
  const code_typet::argumentt &arg1 = code_type.arguments()[1];
  const dereference_exprt ptr_deref(
    symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type());
  const exprt new_value = fetch_op_expr(
    identifier, ptr_deref, symbol_exprt(arg1.cmt_identifier(), arg1.type()));

  code_assignt assign_result(result, ptr_deref);
  code_assignt assign_ptr(ptr_deref, new_value);
  if (is_op_then_fetch_builtin(identifier))
  {
    assign_result.rhs() = new_value;
    assign_ptr.rhs() = result;
  }
  assign_result.location() = new_loc;
  assign_ptr.location() = new_loc;
  block.operands().push_back(assign_result);
  block.operands().push_back(assign_ptr);

  side_effect_expr_function_callt atomic_end;
  atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
  convert_expression_to_code(atomic_end);
  block.operands().push_back(atomic_end);

  code_returnt ret;
  ret.return_value() = result;
  ret.location() = new_loc;
  block.operands().push_back(ret);
}

/* A weak compare-and-exchange may fail spuriously: return false even though
 * *ptr equals *expected (C17 7.17.7.4p4). The failure branch then stores back
 * into *expected the value it already holds. C11 names the weak form; GCC
 * passes `weak` as the fourth argument. */
static void add_spurious_cas_failure(
  const irep_idt &identifier,
  const code_typet &code_type,
  const exprt &result,
  const locationt &new_loc,
  code_blockt &block)
{
  const bool is_c11 =
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_compare_exchange");
  if (
    is_c11 &&
    !has_prefix(
      identifier.as_string(), "c:@F@__c11_atomic_compare_exchange_weak"))
    return;

  exprt may_fail = result;
  if (!is_c11)
  {
    const code_typet::argumentt &weak = code_type.arguments()[3];
    may_fail =
      and_exprt(result, symbol_exprt(weak.cmt_identifier(), weak.type()));
  }

  code_assignt assign_failure(result, side_effect_expr_nondett(result.type()));
  assign_failure.location() = new_loc;
  code_ifthenelset spurious;
  spurious.cond() = std::move(may_fail);
  spurious.then_case() = std::move(assign_failure);
  block.operands().push_back(spurious);
}

code_blockt clang_c_adjust::instantiate_gcc_polymorphic_builtin(
  const irep_idt &identifier,
  const symbol_exprt &function_symbol,
  contextt &context)
{
  const irep_idt &identifier_with_type = function_symbol.get_identifier();
  const code_typet &code_type = to_code_type(function_symbol.type());

  code_blockt block;

  code_labelt label;
  label.set_label("__ESBMC_HIDE");
  label.code() = code_skipt();
  block.operands().push_back(label);

  /* The overflow and carry builtins are pure computation on their arguments:
   * nothing is shared, so wrapping them in an atomic scope would only add an
   * unmatched ATOMIC_BEGIN (their arms emit no atomic_end). Every other arm
   * here reads and writes memory another thread can observe. */
  if (!is_overflow_or_carry_builtin(identifier))
  {
    // atomic scope begin
    side_effect_expr_function_callt atomic_begin;
    atomic_begin.function() = symbol_exprt("c:@F@__ESBMC_atomic_begin");
    convert_expression_to_code(atomic_begin);
    block.operands().push_back(atomic_begin);
  }

  // Change the cex to show that these code comes from the atomic/sync
  locationt new_loc = function_symbol.location();
  new_loc.set_function(function_symbol.name());

  if (
    is_fetch_then_op_builtin(identifier) ||
    is_op_then_fetch_builtin(identifier))
    instantiate_read_modify_write(
      identifier, identifier_with_type, code_type, new_loc, block, context);
  else if (is_overflow_builtin(identifier))
    instantiate_overflow_builtin(identifier, code_type, new_loc, block);
  else if (is_carry_builtin(identifier))
    instantiate_carry_builtin(identifier, code_type, new_loc, block);
  else if (
    has_prefix(identifier.as_string(), "c:@F@__sync_bool_compare_and_swap") ||
    has_prefix(identifier.as_string(), "c:@F@__sync_val_compare_and_swap"))
    instantiate_sync_compare_and_swap(
      identifier, identifier_with_type, code_type, new_loc, block, context);
  else if (has_prefix(identifier.as_string(), "c:@F@__sync_lock_release"))
  {
    code_typet::argumentt arg0 = code_type.arguments()[0];
    dereference_exprt arg0_deref(
      symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type());
    code_assignt assign_clear(
      arg0_deref, gen_zero(to_pointer_type(arg0.type()).subtype()));
    assign_clear.location() = std::move(new_loc);
    block.operands().push_back(assign_clear);

    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);
  }
  else if (is_atomic_flag_builtin(identifier))
  {
    const exprt byte = atomic_flag_byte(code_type.arguments()[0]);
    const typet &byte_type = byte.type();

    const bool test_and_set =
      has_prefix(identifier.as_string(), "c:@F@__atomic_test_and_set");

    if (test_and_set)
    {
      // The return is true iff the byte was already set, so the old value has
      // to be read before the store. GCC leaves the "set" value
      // implementation-defined and both gcc and clang store 1.
      const exprt &result = symbol_expr(
        result_symbol(identifier_with_type, code_type.return_type(), context));
      block.operands().push_back(code_declt(result));

      exprt was_set("notequal", bool_type());
      was_set.copy_to_operands(byte, gen_zero(byte_type));

      code_assignt assign_old(result, was_set);
      assign_old.location() = new_loc;
      block.operands().push_back(assign_old);

      code_assignt assign_set(byte, from_integer(1, byte_type));
      assign_set.location() = new_loc;
      block.operands().push_back(assign_set);

      side_effect_expr_function_callt atomic_end;
      atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
      convert_expression_to_code(atomic_end);
      block.operands().push_back(atomic_end);

      code_returnt ret;
      ret.return_value() = result;
      ret.location() = std::move(new_loc);
      block.operands().push_back(ret);
    }
    else
    {
      code_assignt assign_clear(byte, gen_zero(byte_type));
      assign_clear.location() = std::move(new_loc);
      block.operands().push_back(assign_clear);

      side_effect_expr_function_callt atomic_end;
      atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
      convert_expression_to_code(atomic_end);
      block.operands().push_back(atomic_end);
    }
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_load_n") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_load"))
  {
    const typet &type = code_type.return_type();

    const exprt &result =
      symbol_expr(result_symbol(identifier_with_type, type, context));

    code_declt decl(result);
    block.operands().push_back(decl);

    code_typet::argumentt arg0 = code_type.arguments()[0];
    code_assignt assign(
      result,
      dereference_exprt(
        symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type()));
    assign.location() = new_loc;
    block.operands().push_back(assign);

    // atomic scope end
    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);

    code_returnt ret;
    ret.return_value() = result;
    ret.location() = std::move(new_loc);
    block.operands().push_back(ret);
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_store_n") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_store") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_init"))
  {
    // atomic_init is non-atomic per C11 7.17.2.2, but racing on the object
    // being initialised is UB, so the atomic lock masks no defined behaviour.
    code_typet::argumentt arg0 = code_type.arguments()[0];
    code_typet::argumentt arg1 = code_type.arguments()[1];
    code_assignt assign(
      dereference_exprt(
        symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type()),
      symbol_exprt(arg1.cmt_identifier(), arg1.type()));
    assign.location() = std::move(new_loc);
    block.operands().push_back(assign);

    // atomic scope end
    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_exchange_n") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_exchange") ||
    has_prefix(identifier.as_string(), "c:@F@__sync_lock_test_and_set"))
  {
    // This atomic builtin follows GCC's __atomic built-in functions
    // specification. See
    // https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html.
    const typet &type = code_type.return_type();

    const exprt &result =
      symbol_expr(result_symbol(identifier_with_type, type, context));

    code_declt decl(result);
    block.operands().push_back(decl);

    code_typet::argumentt arg0 = code_type.arguments()[0];
    code_typet::argumentt arg1 = code_type.arguments()[1];

    dereference_exprt arg0_deref(
      symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type());

    // Store old value in result
    code_assignt assign_old(result, arg0_deref);
    assign_old.location() = new_loc;
    block.operands().push_back(assign_old);

    // Store new value at pointer location
    code_assignt assign_new(
      arg0_deref, symbol_exprt(arg1.cmt_identifier(), arg1.type()));
    assign_new.location() = new_loc;
    block.operands().push_back(assign_new);

    // atomic scope end
    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);

    // Return old value
    code_returnt ret;
    ret.return_value() = result;
    ret.location() = std::move(new_loc);
    block.operands().push_back(ret);
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__atomic_load"))
  {
    code_typet::argumentt arg0 = code_type.arguments()[0];
    code_typet::argumentt arg1 = code_type.arguments()[1];
    code_assignt assign(
      dereference_exprt(
        symbol_exprt(arg1.cmt_identifier(), arg1.type()), arg1.type()),
      dereference_exprt(
        symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type()));
    assign.location() = std::move(new_loc);
    block.operands().push_back(assign);

    // atomic scope end
    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__atomic_store"))
  {
    code_typet::argumentt arg0 = code_type.arguments()[0];
    code_typet::argumentt arg1 = code_type.arguments()[1];
    code_assignt assign(
      dereference_exprt(
        symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type()),
      dereference_exprt(
        symbol_exprt(arg1.cmt_identifier(), arg1.type()), arg1.type()));
    assign.location() = std::move(new_loc);
    block.operands().push_back(assign);

    // atomic scope end
    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);
  }
  else if (has_prefix(identifier.as_string(), "c:@F@__atomic_exchange"))
  {
    // *ptr is read before the store, as ret may alias val or ptr.
    code_typet::argumentt arg0 = code_type.arguments()[0];
    code_typet::argumentt arg1 = code_type.arguments()[1];
    code_typet::argumentt arg2 = code_type.arguments()[2];
    dereference_exprt ptr_deref(
      symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type());

    const exprt &old = symbol_expr(result_symbol(
      identifier_with_type, to_pointer_type(arg0.type()).subtype(), context));
    block.operands().push_back(code_declt(old));

    code_assignt assign_old(old, ptr_deref);
    assign_old.location() = new_loc;
    block.operands().push_back(assign_old);

    code_assignt assign_new(
      ptr_deref,
      dereference_exprt(
        symbol_exprt(arg1.cmt_identifier(), arg1.type()), arg1.type()));
    assign_new.location() = new_loc;
    block.operands().push_back(assign_new);

    code_assignt assign_ret(
      dereference_exprt(
        symbol_exprt(arg2.cmt_identifier(), arg2.type()), arg2.type()),
      old);
    assign_ret.location() = std::move(new_loc);
    block.operands().push_back(assign_ret);

    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);
  }
  else if (
    has_prefix(identifier.as_string(), "c:@F@__atomic_compare_exchange_n") ||
    has_prefix(identifier.as_string(), "c:@F@__atomic_compare_exchange") ||
    has_prefix(identifier.as_string(), "c:@F@__c11_atomic_compare_exchange"))
  {
    // GCC __atomic_compare_exchange{,_n} - strong CAS modelled atomically.
    // See https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html.
    //
    //   bool __atomic_compare_exchange_n(T *ptr, T *expected, T desired,
    //                                    bool weak, int success_mo,
    //                                    int failure_mo);
    //   bool __atomic_compare_exchange  (T *ptr, T *expected, T *desired,
    //                                    bool weak, int success_mo,
    //                                    int failure_mo);
    //
    // Modelled (under __ESBMC_atomic_begin/_end) as:
    //   result = (*ptr == *expected);
    //   if (result) *ptr = desired_value; else *expected = *ptr;
    //   return result;
    //
    // A weak CAS (GCC's `weak` argument, or C11's compare_exchange_weak) may
    // also fail when the values are equal; see below. C11's compare_exchange
    // passes `desired` by value like the GCC _n variant.
    const bool desired_by_value =
      has_prefix(identifier.as_string(), "c:@F@__atomic_compare_exchange_n") ||
      has_prefix(identifier.as_string(), "c:@F@__c11_atomic_compare_exchange");

    const typet &ret_type = code_type.return_type();
    const exprt &result =
      symbol_expr(result_symbol(identifier_with_type, ret_type, context));

    code_declt decl(result);
    block.operands().push_back(decl);

    code_typet::argumentt arg0 = code_type.arguments()[0];
    code_typet::argumentt arg1 = code_type.arguments()[1];
    code_typet::argumentt arg2 = code_type.arguments()[2];

    dereference_exprt ptr_deref(
      symbol_exprt(arg0.cmt_identifier(), arg0.type()), arg0.type());
    dereference_exprt exp_deref(
      symbol_exprt(arg1.cmt_identifier(), arg1.type()), arg1.type());

    exprt desired = symbol_exprt(arg2.cmt_identifier(), arg2.type());
    if (!desired_by_value)
      desired = dereference_exprt(desired, arg2.type());

    exprt eq("=", ret_type);
    eq.copy_to_operands(ptr_deref, exp_deref);
    code_assignt assign_result(result, eq);
    assign_result.location() = new_loc;
    block.operands().push_back(assign_result);

    add_spurious_cas_failure(identifier, code_type, result, new_loc, block);

    code_ifthenelset cond;
    cond.cond() = result;

    code_assignt assign_ptr(ptr_deref, desired);
    assign_ptr.location() = new_loc;
    cond.then_case() = std::move(assign_ptr);

    code_assignt assign_exp(exp_deref, ptr_deref);
    assign_exp.location() = new_loc;
    cond.else_case() = std::move(assign_exp);

    block.operands().push_back(cond);

    // atomic scope end
    side_effect_expr_function_callt atomic_end;
    atomic_end.function() = symbol_exprt("c:@F@__ESBMC_atomic_end");
    convert_expression_to_code(atomic_end);
    block.operands().push_back(atomic_end);

    code_returnt ret;
    ret.return_value() = result;
    ret.location() = std::move(new_loc);
    block.operands().push_back(ret);
  }

  return block;
}

exprt clang_c_adjust::declare_gcc_polymorphic_builtin(
  const symbol_exprt &callee,
  const exprt::operandst &arguments,
  const locationt &call_location,
  contextt &context)
{
  const irep_idt &identifier = callee.identifier();
  // The prefix these names are matched on is not reserved to the builtin, so
  // an ordinary user function reaches here. Every arm binds a pointer argument
  // and dereferences it, which such a call need not supply: with no argument
  // this segfaulted, and with a non-pointer one it tripped to_pointer_type's
  // assertion -- and under NDEBUG cast a non-pointer instead.
  //
  // The atomic/sync arms take that pointer first; the overflow and carry
  // builtins take it last, so require whichever the name implies rather than
  // only the front one.
  if (arguments.empty())
    return nil_exprt();

  // The arms below index their parameters directly, so the arity each name
  // implies is a precondition, not something to discover mid-arm. A user
  // function whose name merely shares one of these prefixes -- which compiles
  // without a diagnostic -- reaches here with whatever arity it was declared
  // with, and master got this floor for free by having no arm to fall into.
  const std::size_t required_arity = is_overflow_builtin(identifier) ? 3
                                     : is_carry_builtin(identifier)  ? 4
                                                                     : 1;
  if (arguments.size() < required_arity)
    return nil_exprt();

  const exprt &pointer_arg = is_overflow_or_carry_builtin(identifier)
                               ? arguments.back()
                               : arguments.front();
  if (!pointer_arg.type().is_pointer())
    return nil_exprt();

  exprt poly = is_gcc_polymorphic_builtin(identifier, arguments);
  if (poly.is_nil())
    return nil_exprt();

  auto &poly_args = to_code_type(poly.type()).arguments();

  // Every parameter type goes into the name. For the atomic/sync built-ins
  // the first one would suffice -- they share a single type -- but the
  // overflow builtins take three independently-typed parameters, and keying
  // on the first alone would hand every call the first instantiation's
  // result type.
  std::string identifier_with_type = id2string(identifier);
  for (const auto &arg : poly_args)
  {
    const typet &t = arg.type();
    identifier_with_type +=
      "_" + type2name(t.is_pointer() ? to_pointer_type(t).subtype() : t);
  }

  poly.identifier(identifier_with_type);
  poly.name(callee.name());
  poly.location() = call_location;

  if (!context.find_symbol(identifier_with_type))
  {
    for (std::size_t i = 0; i < poly_args.size(); ++i)
    {
      const std::string param_name = "p_" + std::to_string(i);

      // TODO: Just like the function parameter symbols in
      // clang_c_convertert::get_function_param, adding this symbol to the
      // context is only necessary for the migrate code.
      symbolt param_symbol;
      param_symbol.id = id2string(identifier_with_type) + "::" + param_name;
      param_symbol.name = param_name;
      param_symbol.location = callee.location();
      param_symbol.set_type(migrate_type(poly_args[i].type()));
      param_symbol.lvalue = true;
      param_symbol.is_parameter = true;
      param_symbol.file_local = true;

      poly_args[i].cmt_identifier(param_symbol.id);
      poly_args[i].cmt_base_name(param_symbol.name);

      context.add(param_symbol);
    }

    symbolt new_symbol;
    new_symbol.id = identifier_with_type;
    new_symbol.name = callee.name();
    new_symbol.location = call_location;
    new_symbol.set_type(migrate_type(poly.type()));
    new_symbol.set_value(migrate_expr(instantiate_gcc_polymorphic_builtin(
      identifier, to_symbol_expr(poly), context)));

    context.add(new_symbol);
  }

  return poly;
}
