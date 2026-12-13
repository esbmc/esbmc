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

bool is_integer(rust_typet kind)
{
  return kind != rust_typet::unit && kind != rust_typet::boolean;
}

struct localt
{
  rust_typet kind;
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
  std::vector<localt> locals;
  size_t block_count = 0;
  std::vector<expr2tc> body;

  type2tc type(rust_typet kind) const;
  expr2tc constant(rust_typet kind, uint64_t value) const;
  std::pair<expr2tc, rust_typet> operand(const rust_operandt &value) const;
  std::pair<expr2tc, rust_typet>
  expression(const rust_statementt &value, rust_typet destination) const;
  std::pair<expr2tc, rust_typet>
  unary(rust_opt op, const expr2tc &value, rust_typet kind) const;
  std::pair<expr2tc, rust_typet> binary(
    rust_opt op,
    const std::pair<expr2tc, rust_typet> &lhs,
    const std::pair<expr2tc, rust_typet> &rhs) const;
  std::pair<expr2tc, rust_typet> shift(
    rust_opt op,
    const std::pair<expr2tc, rust_typet> &lhs,
    const std::pair<expr2tc, rust_typet> &rhs) const;
  locationt location(size_t line) const;
  void branch(size_t destination, const expr2tc &guard, size_t line);
  void statement(const rust_statementt &object);
  void terminator(const rust_terminatort &object);
  void add_function_symbol(
    const std::string &id,
    const type2tc &type,
    const expr2tc &value);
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
  // MIR passes the constant's two's-complement bits.
  BigInt number(value);
  if (is_signedbv_type(t) && value >> (width - 1))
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
    const auto &local = locals[static_cast<size_t>(value.value)];
    return {local.symbol, local.kind};
  }
  return {constant(value.type, value.value), value.type};
}

std::pair<expr2tc, rust_typet> convertert::expression(
  const rust_statementt &value,
  rust_typet destination) const
{
  const auto lhs = operand(value.lhs);
  switch (value.op)
  {
  case rust_opt::use:
    return lhs;
  case rust_opt::cast:
    if (lhs.second == rust_typet::unit || !is_integer(destination))
      invalid("unsupported cast");
    return {typecast2tc(type(destination), lhs.first), destination};
  case rust_opt::neg:
  case rust_opt::not_:
    return unary(value.op, lhs.first, lhs.second);
  case rust_opt::shl:
  case rust_opt::shr:
    return shift(value.op, lhs, operand(value.rhs));
  default:
    return binary(value.op, lhs, operand(value.rhs));
  }
}

std::pair<expr2tc, rust_typet>
convertert::unary(rust_opt op, const expr2tc &value, rust_typet kind) const
{
  if (op == rust_opt::not_ && kind == rust_typet::boolean)
    return {not2tc(value), kind};
  if (!is_integer(kind))
    invalid("unary operand type mismatch");
  if (op == rust_opt::neg)
    return {neg2tc(value->type, value), kind};
  return {bitnot2tc(value->type, value), kind};
}

std::pair<expr2tc, rust_typet> convertert::shift(
  rust_opt op,
  const std::pair<expr2tc, rust_typet> &left,
  const std::pair<expr2tc, rust_typet> &right) const
{
  const auto &[lhs, kind] = left;
  const type2tc &t = lhs->type;
  if (!is_integer(kind) || !is_integer(right.second))
    invalid("shift operand type mismatch");
  // MIR shifts take the amount modulo the width (the overflow check is a
  // separate assertion); the widths are powers of two, so mask.
  const expr2tc amount = bitand2tc(
    t,
    typecast2tc(t, right.first),
    constant_int2tc(t, BigInt(t->get_width() - 1)));
  if (op == rust_opt::shl)
    return {shl2tc(t, lhs, amount), kind};
  if (is_signedbv_type(t))
    return {ashr2tc(t, lhs, amount), kind};
  return {lshr2tc(t, lhs, amount), kind};
}

std::pair<expr2tc, rust_typet> convertert::binary(
  rust_opt op,
  const std::pair<expr2tc, rust_typet> &left,
  const std::pair<expr2tc, rust_typet> &right) const
{
  const auto &[lhs, kind] = left;
  const auto &rhs = right.first;
  const type2tc &t = lhs->type;
  if (kind != right.second || kind == rust_typet::unit)
    invalid("binary operand type mismatch");
  const auto boolean = rust_typet::boolean;
  switch (op)
  {
  case rust_opt::eq:
    return {equality2tc(lhs, rhs), boolean};
  case rust_opt::ne:
    return {notequal2tc(lhs, rhs), boolean};
  case rust_opt::bitand_:
    if (kind == boolean)
      return {and2tc(lhs, rhs), kind};
    return {bitand2tc(t, lhs, rhs), kind};
  case rust_opt::bitor_:
    if (kind == boolean)
      return {or2tc(lhs, rhs), kind};
    return {bitor2tc(t, lhs, rhs), kind};
  case rust_opt::bitxor_:
    if (kind == boolean)
      return {xor2tc(lhs, rhs), kind};
    return {bitxor2tc(t, lhs, rhs), kind};
  default:
    break;
  }
  if (kind == boolean)
    invalid("binary operand type mismatch");
  switch (op)
  {
  case rust_opt::add:
    return {add2tc(t, lhs, rhs), kind};
  case rust_opt::sub:
    return {sub2tc(t, lhs, rhs), kind};
  case rust_opt::mul:
    return {mul2tc(t, lhs, rhs), kind};
  // SMT bvsdiv/bvsrem truncate towards zero, as Rust's / and % do.
  case rust_opt::div:
    return {div2tc(t, lhs, rhs), kind};
  case rust_opt::rem:
    return {modulus2tc(t, lhs, rhs), kind};
  case rust_opt::lt:
    return {lessthan2tc(lhs, rhs), boolean};
  case rust_opt::le:
    return {lessthanequal2tc(lhs, rhs), boolean};
  case rust_opt::gt:
    return {greaterthan2tc(lhs, rhs), boolean};
  case rust_opt::ge:
    return {greaterthanequal2tc(lhs, rhs), boolean};
  default:
    invalid("unknown statement");
  }
}

locationt convertert::location(size_t line) const
{
  if (line > std::numeric_limits<unsigned>::max())
    invalid("line out of range");
  locationt loc;
  loc.set_file(source);
  loc.set_function("rust::main");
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
  const auto &dst = locals[index(object.dst, locals.size())];
  const auto loc = location(object.line);
  rust_statementt value = object;
  const localt *overflow = nullptr;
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
    overflow = &locals[index(object.overflow, locals.size())];
  const auto [rhs, kind] = expression(value, dst.kind);
  if (kind != dst.kind || (overflow && overflow->kind != rust_typet::boolean))
    invalid("assignment type mismatch");
  if (overflow)
    body.push_back(code_assign2tc(overflow->symbol, overflow2tc(rhs), loc));
  body.push_back(code_assign2tc(dst.symbol, rhs, loc));
}

void convertert::terminator(const rust_terminatort &object)
{
  const auto op = object.op;
  if (op == rust_opt::return_)
  {
    body.push_back(code_return2tc(expr2tc(), location(object.line)));
    return;
  }
  if (op == rust_opt::panic)
  {
    auto loc = location(object.line);
    loc.user_provided(true);
    loc.comment(text(object.message));
    body.push_back(code_assert2tc(gen_false_expr(), loc));
    body.push_back(code_assume2tc(gen_false_expr(), loc));
    return;
  }
  if (op == rust_opt::switch_)
  {
    const auto arg = operand(object.arg);
    if (arg.second == rust_typet::unit)
      invalid("unit switch");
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
  if (op == rust_opt::goto_)
  {
    branch(object.target, gen_true_expr(), object.line);
    return;
  }
  if (op == rust_opt::nondet)
  {
    const auto dst = index(object.dst, locals.size());
    if (locals[dst].kind == rust_typet::unit)
      invalid("nondet unit");
    body.push_back(code_assign2tc(
      locals[dst].symbol,
      gen_nondet(locals[dst].symbol->type),
      location(object.line)));
  }
  else if (op == rust_opt::assert_ || op == rust_opt::assume)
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
  }
  else
    invalid("unknown terminator");
  branch(object.target, gen_true_expr(), object.line);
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

void convertert::convert()
{
  validate_slice(mir.locals);
  validate_slice(mir.blocks);
  if (!mir.blocks.size)
    invalid("expected nonempty blocks");

  const type2tc fn_type = code_type2tc(
    std::vector<type2tc>(), get_empty_type(), std::vector<irep_idt>(), false);
  size_t n = 0;
  for (size_t i = 0; i < mir.locals.size; ++i)
  {
    const auto &input = mir.locals.data[i];
    const auto kind = input.type;
    const auto name = text(input.name);
    const auto local_type = type(kind);
    const auto id = "rust::main::" + std::to_string(n++) + "@" + name;
    symbolt symbol;
    symbol.id = id;
    symbol.name = name.empty() ? id : name;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.lvalue = true;
    symbol.set_type(local_type);
    symbol.location.set_file(source);
    symbol.location.set_function("rust::main");
    if (context.move(symbol))
      invalid("duplicate local symbol");
    locals.push_back({kind, symbol2tc(local_type, id)});
    body.push_back(code_decl2tc(local_type, id));
  }

  block_count = mir.blocks.size;
  for (size_t i = 0; i < mir.blocks.size; ++i)
  {
    const auto &block = mir.blocks.data[i];
    validate_slice(block.statements);
    const auto loc = location(block.terminator.line);
    body.push_back(code_label2tc(
      "bb" + std::to_string(i), code_block2tc(std::vector<expr2tc>{}), loc));
    for (size_t j = 0; j < block.statements.size; ++j)
      statement(block.statements.data[j]);
    terminator(block.terminator);
  }
  add_function_symbol("rust::main", fn_type, code_block2tc(body));
  add_function_symbol(
    "__ESBMC_main",
    fn_type,
    code_block2tc(
      std::vector<expr2tc>{code_function_call2tc(
        expr2tc(), symbol2tc(fn_type, "rust::main"), std::vector<expr2tc>())}));
}
} // namespace

void convert_rust_mir(
  const rust_mirt &mir,
  const std::string &source,
  contextt &context)
{
  convertert(mir, source, context).convert();
}
