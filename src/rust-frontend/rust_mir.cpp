#include <rust-frontend/rust_mir.h>

#include <irep2/irep2_utils.h>
#include <util/arith/mp_arith.h>
#include <util/symtab/context.h>

#include <rust-frontend/rust_ffi.h>

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
[[noreturn]] void invalid(const std::string &message)
{
  throw std::runtime_error("invalid Rust MIR: " + message);
}

template <typename T>
void validate_slice(const rust_slicet<T> &slice)
{
  if (slice.size && !slice.data)
    invalid("null slice");
}

std::string text(const rust_textt &value)
{
  validate_slice(value);
  return value.size ? std::string(value.data, value.size) : std::string();
}

size_t index(size_t value, size_t bound)
{
  if (value >= bound)
    invalid("index out of range");
  return value;
}

std::string
local_id(const std::string &function, size_t local, const std::string &name)
{
  return function + "::" + std::to_string(local) + "@" + name;
}

bool is_signed(rust_typet kind)
{
  switch (kind)
  {
  case rust_typet::i8:
  case rust_typet::i16:
  case rust_typet::i32:
  case rust_typet::i64:
    return true;
  default:
    return false;
  }
}

bool is_integer(rust_typet kind)
{
  switch (kind)
  {
  case rust_typet::u8:
  case rust_typet::u16:
  case rust_typet::u32:
  case rust_typet::u64:
    return true;
  default:
    return is_signed(kind);
  }
}

// MIR shifts by the amount modulo the width of the left operand; overflow
// checks are separate Assert terminators.
expr2tc
shift(rust_opt op, const expr2tc &value, const expr2tc &amount, bool arithmetic)
{
  const type2tc &t = value->type;
  const type2tc bits = unsignedbv_type2tc(amount->type->get_width());
  const expr2tc masked = typecast2tc(
    t,
    bitand2tc(
      bits,
      typecast2tc(bits, amount),
      constant_int2tc(bits, BigInt(t->get_width() - 1))));
  if (op == rust_opt::shl)
    return shl2tc(t, value, masked);
  if (arithmetic)
    return ashr2tc(t, value, masked);
  return lshr2tc(t, value, masked);
}

// A value of a pointer type has kind `reference`; its IREP2 type tells the
// pointee.
constexpr rust_typet reference = static_cast<rust_typet>(~0u);

struct localt
{
  rust_typet scalar;
  uint32_t references;
  expr2tc symbol;
};

class convertert
{
public:
  convertert(const rust_mirt &input, const std::string &file, contextt &symbols)
    : mir(input), source(file), context(symbols)
  {
  }

  void convert();

private:
  const rust_mirt &mir;
  const std::string &source;
  contextt &context;
  std::vector<std::string> ids;
  std::vector<type2tc> signatures;
  std::string function_id;
  std::vector<localt> locals;
  size_t block_count = 0;
  std::vector<expr2tc> body;

  type2tc type(rust_typet kind) const;
  type2tc type(const rust_localt &local) const;
  std::pair<expr2tc, rust_typet> place(size_t local, uint32_t deref) const;
  expr2tc constant(rust_typet kind, uint64_t value) const;
  std::pair<expr2tc, rust_typet> operand(const rust_operandt &value) const;
  std::pair<expr2tc, rust_typet>
  expression(const rust_statementt &value, rust_typet destination) const;
  locationt location(size_t line) const;
  void branch(size_t destination, const expr2tc &guard, size_t line);
  void statement(const rust_statementt &object);
  void terminator(const rust_terminatort &object);
  void call(const rust_terminatort &object);
  void declare(const rust_functiont &input);
  void function(size_t which);
  void add_function_symbol(
    const std::string &id,
    const type2tc &type,
    const expr2tc &value);
  void add_allocation_arrays();
};

type2tc convertert::type(rust_typet kind) const
{
  switch (kind)
  {
  case rust_typet::boolean:
    return get_bool_type();
  case rust_typet::unit:
  case rust_typet::u8:
    return unsignedbv_type2tc(8);
  case rust_typet::u16:
    return unsignedbv_type2tc(16);
  case rust_typet::u32:
    return unsignedbv_type2tc(32);
  case rust_typet::u64:
    return unsignedbv_type2tc(64);
  case rust_typet::i8:
    return signedbv_type2tc(8);
  case rust_typet::i16:
    return signedbv_type2tc(16);
  case rust_typet::i32:
    return signedbv_type2tc(32);
  case rust_typet::i64:
    return signedbv_type2tc(64);
  }
  invalid("unknown scalar type");
}

type2tc convertert::type(const rust_localt &local) const
{
  type2tc t = type(local.type);
  for (uint32_t i = 0; i < local.references; ++i)
    t = pointer_type2tc(t);
  return t;
}

rust_typet kind(const rust_localt &local)
{
  return local.references ? reference : local.type;
}

std::pair<expr2tc, rust_typet>
convertert::place(size_t local, uint32_t deref) const
{
  const auto &value = locals[index(local, locals.size())];
  if (deref > value.references)
    invalid("dereference of a non-reference");
  expr2tc result = value.symbol;
  for (uint32_t i = 0; i < deref; ++i)
    result = dereference2tc(to_pointer_type(result->type).subtype, result);
  return {result, deref == value.references ? value.scalar : reference};
}

// MIR passes integer constants as their two's-complement bits.
expr2tc convertert::constant(rust_typet kind, uint64_t value) const
{
  const type2tc t = type(kind);
  if (kind == rust_typet::boolean)
  {
    if (value > 1)
      invalid("invalid boolean constant");
    return value ? gen_true_expr() : gen_false_expr();
  }
  const unsigned width = t->get_width();
  if (
    (kind == rust_typet::unit && value != 0) ||
    (width < 64 && value >= (uint64_t(1) << width)))
    invalid("integer constant out of range");
  BigInt number(value);
  if (is_signed(kind) && (value >> (width - 1)))
    number -= BigInt::power2(width);
  return constant_int2tc(t, number);
}

std::pair<expr2tc, rust_typet>
convertert::operand(const rust_operandt &value) const
{
  if (value.is_local > 1)
    invalid("invalid operand tag");
  if (value.is_local)
  {
    if (value.value >= locals.size())
      invalid("local index out of range");
    return place(static_cast<size_t>(value.value), value.deref);
  }
  if (value.deref)
    invalid("dereference of a constant");
  return {constant(value.type, value.value), value.type};
}

std::pair<expr2tc, rust_typet>
unary(rust_opt op, const expr2tc &value, rust_typet kind)
{
  if (op == rust_opt::not_ && kind == rust_typet::boolean)
    return {not2tc(value), kind};
  if (op == rust_opt::not_ && is_integer(kind))
    return {bitnot2tc(value->type, value), kind};
  if (op == rust_opt::neg && is_signed(kind))
    return {neg2tc(value->type, value), kind};
  invalid("unsupported unary operand");
}

expr2tc logical(rust_opt op, const expr2tc &lhs, const expr2tc &rhs)
{
  switch (op)
  {
  case rust_opt::bitand_:
    return and2tc(lhs, rhs);
  case rust_opt::bitor_:
    return or2tc(lhs, rhs);
  case rust_opt::bitxor_:
    return xor2tc(lhs, rhs);
  case rust_opt::eq:
    return equality2tc(lhs, rhs);
  case rust_opt::ne:
    return notequal2tc(lhs, rhs);
  default:
    invalid("unsupported boolean operation");
  }
}

// Both operands have the same integer type.
std::pair<expr2tc, rust_typet>
arithmetic(rust_opt op, const expr2tc &lhs, const expr2tc &rhs, rust_typet kind)
{
  const type2tc &t = lhs->type;
  const auto boolean = rust_typet::boolean;
  switch (op)
  {
  case rust_opt::add:
    return {add2tc(t, lhs, rhs), kind};
  case rust_opt::sub:
    return {sub2tc(t, lhs, rhs), kind};
  case rust_opt::mul:
    return {mul2tc(t, lhs, rhs), kind};
  case rust_opt::div:
    return {div2tc(t, lhs, rhs), kind};
  case rust_opt::rem:
    return {modulus2tc(t, lhs, rhs), kind};
  case rust_opt::bitand_:
    return {bitand2tc(t, lhs, rhs), kind};
  case rust_opt::bitor_:
    return {bitor2tc(t, lhs, rhs), kind};
  case rust_opt::bitxor_:
    return {bitxor2tc(t, lhs, rhs), kind};
  case rust_opt::eq:
    return {equality2tc(lhs, rhs), boolean};
  case rust_opt::ne:
    return {notequal2tc(lhs, rhs), boolean};
  case rust_opt::lt:
    return {lessthan2tc(lhs, rhs), boolean};
  case rust_opt::le:
    return {lessthanequal2tc(lhs, rhs), boolean};
  case rust_opt::gt:
    return {greaterthan2tc(lhs, rhs), boolean};
  case rust_opt::ge:
    return {greaterthanequal2tc(lhs, rhs), boolean};
  default:
    invalid("unsupported integer operation");
  }
}

std::pair<expr2tc, rust_typet> convertert::expression(
  const rust_statementt &value,
  rust_typet destination) const
{
  const auto [lhs, kind] = operand(value.lhs);
  const auto [rhs, rhs_kind] = operand(value.rhs);
  const auto boolean = rust_typet::boolean;
  switch (value.op)
  {
  case rust_opt::use:
    return {lhs, kind};
  case rust_opt::ref:
    if (!value.lhs.is_local)
      invalid("borrow of a constant");
    return {address_of2tc(lhs->type, lhs), reference};
  case rust_opt::cast:
    if (
      kind == rust_typet::unit || kind == reference ||
      destination == rust_typet::unit || destination == boolean)
      invalid("unsupported cast");
    return {typecast2tc(type(destination), lhs), destination};
  case rust_opt::shl:
  case rust_opt::shr:
    if (!is_integer(kind) || !is_integer(rhs_kind))
      break;
    return {shift(value.op, lhs, rhs, is_signed(kind)), kind};
  case rust_opt::neg:
  case rust_opt::not_:
    return unary(value.op, lhs, kind);
  default:
    if (kind != rhs_kind)
      break;
    if (kind == boolean)
      return {logical(value.op, lhs, rhs), boolean};
    if (is_integer(kind))
      return arithmetic(value.op, lhs, rhs, kind);
  }
  invalid("operand type mismatch");
}

locationt convertert::location(size_t line) const
{
  if (line > std::numeric_limits<unsigned>::max())
    invalid("line out of range");
  locationt loc;
  loc.set_file(source);
  loc.set_function(function_id);
  loc.set_line(static_cast<unsigned>(line));
  return loc;
}

void convertert::branch(size_t destination, const expr2tc &guard, size_t line)
{
  index(destination, block_count);
  const auto loc = location(line);
  expr2tc jump = code_goto2tc("bb" + std::to_string(destination), loc);
  body.push_back(
    is_true(guard) ? jump : code_ifthenelse2tc(guard, jump, expr2tc(), loc));
}

void convertert::statement(const rust_statementt &object)
{
  const auto [dst, dst_kind] = place(object.dst, object.dst_deref);
  const auto loc = location(object.line);
  rust_statementt value = object;
  std::pair<expr2tc, rust_typet> overflow;
  switch (object.op)
  {
  case rust_opt::checked_add:
    value.op = rust_opt::add;
    break;
  case rust_opt::checked_sub:
    value.op = rust_opt::sub;
    break;
  case rust_opt::checked_mul:
    value.op = rust_opt::mul;
    break;
  default:
    break;
  }
  if (value.op != object.op)
    overflow = place(object.overflow, 0);
  const auto [rhs, kind] = expression(value, dst_kind);
  if (
    kind != dst_kind || rhs->type != dst->type ||
    (overflow.first && overflow.second != rust_typet::boolean))
    invalid("assignment type mismatch");
  if (overflow.first)
    body.push_back(code_assign2tc(overflow.first, overflow2tc(rhs), loc));
  body.push_back(code_assign2tc(dst, rhs, loc));
}

void convertert::terminator(const rust_terminatort &object)
{
  const auto op = object.op;
  switch (op)
  {
  case rust_opt::return_:
  {
    const auto [result, kind] = place(0, 0);
    body.push_back(code_return2tc(
      kind == rust_typet::unit ? expr2tc() : result, location(object.line)));
    return;
  }
  case rust_opt::panic:
  {
    auto loc = location(object.line);
    loc.user_provided(true);
    loc.comment(text(object.message));
    body.push_back(code_assert2tc(gen_false_expr(), loc));
    body.push_back(code_assume2tc(gen_false_expr(), loc));
    return;
  }
  case rust_opt::switch_:
  {
    const auto arg = operand(object.arg);
    if (arg.second == rust_typet::unit || arg.second == reference)
      invalid("unit or reference switch");
    validate_slice(object.targets);
    for (size_t i = 0; i < object.targets.size; ++i)
    {
      const auto &target = object.targets.data[i];
      branch(
        target.target,
        equality2tc(arg.first, constant(arg.second, target.value)),
        object.line);
    }
    branch(object.otherwise, gen_true_expr(), object.line);
    return;
  }
  case rust_opt::goto_:
    break;
  case rust_opt::nondet:
  {
    const auto [dst, kind] = place(object.dst, object.dst_deref);
    if (kind == rust_typet::unit || kind == reference)
      invalid("nondet unit or reference");
    body.push_back(
      code_assign2tc(dst, gen_nondet(dst->type), location(object.line)));
    break;
  }
  case rust_opt::assert_:
  case rust_opt::assume:
  {
    const auto arg = operand(object.arg);
    if (arg.second != rust_typet::boolean)
      invalid("condition must be bool");
    expr2tc condition = arg.first;
    if (op == rust_opt::assert_)
    {
      if (object.expected > 1)
        invalid("assert expected must be bool");
      if (!object.expected)
        condition = not2tc(condition);
      auto loc = location(object.line);
      loc.comment(text(object.message));
      body.push_back(code_assert2tc(condition, loc));
    }
    body.push_back(code_assume2tc(condition, location(object.line)));
    break;
  }
  case rust_opt::call:
    call(object);
    break;
  default:
    invalid("unknown terminator");
  }
  branch(object.target, gen_true_expr(), object.line);
}

void convertert::call(const rust_terminatort &object)
{
  const size_t callee = index(object.callee, mir.functions.size);
  const auto &input = mir.functions.data[callee];
  validate_slice(object.args);
  if (object.args.size != input.arg_count)
    invalid("argument count mismatch");
  std::vector<expr2tc> args;
  for (size_t i = 0; i < object.args.size; ++i)
  {
    const auto [arg, arg_kind] = operand(object.args.data[i]);
    const auto &parameter = input.locals.data[i + 1];
    if (arg_kind != kind(parameter) || arg->type != type(parameter))
      invalid("argument type mismatch");
    args.push_back(arg);
  }
  const auto [dst, dst_kind] = place(object.dst, object.dst_deref);
  const auto &result = input.locals.data[0];
  if (dst_kind != kind(result) || dst->type != type(result))
    invalid("call result type mismatch");
  body.push_back(code_function_call2tc(
    dst_kind == rust_typet::unit ? expr2tc() : dst,
    symbol2tc(signatures[callee], ids[callee]),
    args,
    location(object.line)));
}

void convertert::add_function_symbol(
  const std::string &id,
  const type2tc &function_type,
  const expr2tc &value)
{
  symbolt symbol;
  symbol.id = id;
  symbol.name = id;
  symbol.mode = "C";
  symbol.module = "rust";
  symbol.set_type(function_type);
  symbol.set_value(value);
  if (context.move(symbol))
    invalid("duplicate function symbol " + id);
}

// Symbolic execution reads these when a dereference may hit an invalid
// pointer, as with references havocked by the k-induction step.
void convertert::add_allocation_arrays()
{
  const type2tc flags = array_type2tc(get_bool_type(), expr2tc(), true);
  const type2tc sizes = array_type2tc(size_type2(), expr2tc(), true);
  for (const auto &[name, array] :
       {std::pair{"__ESBMC_alloc", flags},
        {"__ESBMC_is_dynamic", flags},
        {"__ESBMC_alloc_size", sizes}})
  {
    symbolt symbol;
    symbol.id = std::string("c:@") + name;
    symbol.name = name;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.lvalue = true;
    symbol.static_lifetime = true;
    symbol.set_type(array);
    symbol.set_value(gen_zero(array, true));
    if (context.move(symbol))
      invalid("duplicate allocation array");
  }
}

void convertert::declare(const rust_functiont &input)
{
  validate_slice(input.locals);
  validate_slice(input.blocks);
  if (!input.blocks.size)
    invalid("expected nonempty blocks");
  if (input.arg_count >= input.locals.size)
    invalid("missing return place or parameter");
  ids.push_back("rust::" + text(input.name));
  std::vector<type2tc> parameters;
  std::vector<irep_idt> names;
  for (size_t i = 1; i <= input.arg_count; ++i)
  {
    const auto &local = input.locals.data[i];
    parameters.push_back(type(local));
    names.push_back(local_id(ids.back(), i, text(local.name)));
  }
  const auto &result = input.locals.data[0];
  signatures.push_back(code_type2tc(
    parameters,
    kind(result) == rust_typet::unit ? get_empty_type() : type(result),
    names,
    false));
}

void convertert::function(size_t which)
{
  const auto &input = mir.functions.data[which];
  function_id = ids[which];
  locals.clear();
  body.clear();
  for (size_t i = 0; i < input.locals.size; ++i)
  {
    const auto &local = input.locals.data[i];
    const auto name = text(local.name);
    const auto local_type = type(local);
    const auto id = local_id(function_id, i, name);
    symbolt symbol;
    symbol.id = id;
    symbol.name = name.empty() ? id : name;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.lvalue = true;
    symbol.is_parameter = i >= 1 && i <= input.arg_count;
    symbol.set_type(local_type);
    symbol.location.set_file(source);
    symbol.location.set_function(function_id);
    if (context.move(symbol))
      invalid("duplicate local symbol");
    locals.push_back({local.type, local.references, symbol2tc(local_type, id)});
    // Symbolic execution declares parameters when it binds the arguments.
    if (i == 0 || i > input.arg_count)
      body.push_back(code_decl2tc(local_type, id));
  }

  block_count = input.blocks.size;
  for (size_t i = 0; i < input.blocks.size; ++i)
  {
    const auto &block = input.blocks.data[i];
    validate_slice(block.statements);
    const auto loc = location(block.terminator.line);
    body.push_back(code_label2tc(
      "bb" + std::to_string(i), code_block2tc(std::vector<expr2tc>{}), loc));
    for (size_t j = 0; j < block.statements.size; ++j)
      statement(block.statements.data[j]);
    terminator(block.terminator);
  }
  add_function_symbol(function_id, signatures[which], code_block2tc(body));
}

void convertert::convert()
{
  validate_slice(mir.functions);
  if (!mir.functions.size || mir.functions.data[0].arg_count)
    invalid("expected an entry point without parameters");
  for (size_t i = 0; i < mir.functions.size; ++i)
    declare(mir.functions.data[i]);
  for (size_t i = 0; i < mir.functions.size; ++i)
    function(i);
  add_allocation_arrays();
  add_function_symbol(
    "__ESBMC_main",
    code_type2tc(
      std::vector<type2tc>(), get_empty_type(), std::vector<irep_idt>(), false),
    code_block2tc(
      std::vector<expr2tc>{code_function_call2tc(
        expr2tc(),
        symbol2tc(signatures.front(), ids.front()),
        std::vector<expr2tc>())}));
}
} // namespace

void convert_rust_mir(
  const rust_mirt &mir,
  const std::string &source,
  contextt &context)
{
  convertert(mir, source, context).convert();
}
