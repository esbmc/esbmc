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
  expr2tc
  expression(const rust_statementt &value, rust_typet destination) const;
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
  const unsigned width = to_unsignedbv_type(t).width;
  if (
    (kind == rust_typet::unit && value != 0) ||
    (width < 64 && value >= (uint64_t(1) << width)))
    invalid("integer constant out of range");
  return constant_int2tc(t, BigInt(value));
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

expr2tc convertert::expression(
  const rust_statementt &value,
  rust_typet destination) const
{
  const auto op = value.op;
  if (op == rust_opt::use || op == rust_opt::cast)
  {
    const auto arg = operand(value.lhs);
    if (op == rust_opt::use)
    {
      if (arg.second != destination)
        invalid("assignment type mismatch");
      return arg.first;
    }
    if (
      arg.second == rust_typet::unit || destination == rust_typet::unit ||
      destination == rust_typet::boolean)
      invalid("unsupported cast");
    return typecast2tc(type(destination), arg.first);
  }
  if (op < rust_opt::add || op > rust_opt::ge)
    invalid("unknown expression");
  const auto lhs = operand(value.lhs);
  const auto rhs = operand(value.rhs);
  if (lhs.second != rhs.second || lhs.second == rust_typet::unit)
    invalid("binary operand type mismatch");
  if (op == rust_opt::add || op == rust_opt::sub)
  {
    if (lhs.second == rust_typet::boolean || destination != lhs.second)
      invalid("arithmetic type mismatch");
    return op == rust_opt::add ? add2tc(lhs.first->type, lhs.first, rhs.first)
                               : sub2tc(lhs.first->type, lhs.first, rhs.first);
  }
  if (destination != rust_typet::boolean)
    invalid("comparison destination must be bool");
  if (op == rust_opt::eq)
    return equality2tc(lhs.first, rhs.first);
  if (op == rust_opt::ne)
    return notequal2tc(lhs.first, rhs.first);
  if (lhs.second == rust_typet::boolean)
    invalid("unsupported ordered boolean comparison");
  if (op == rust_opt::lt)
    return lessthan2tc(lhs.first, rhs.first);
  if (op == rust_opt::le)
    return lessthanequal2tc(lhs.first, rhs.first);
  if (op == rust_opt::gt)
    return greaterthan2tc(lhs.first, rhs.first);
  if (op == rust_opt::ge)
    return greaterthanequal2tc(lhs.first, rhs.first);
  invalid("unknown expression");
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
  const auto op = object.op;
  const auto dst = index(object.dst, locals.size());
  if (op >= rust_opt::use && op <= rust_opt::ge)
  {
    const auto rhs = expression(object, locals[dst].kind);
    body.push_back(
      code_assign2tc(locals[dst].symbol, rhs, location(object.line)));
    return;
  }
  if (op == rust_opt::checked_add || op == rust_opt::checked_sub)
  {
    const auto overflow = index(object.overflow, locals.size());
    const auto lhs = operand(object.lhs);
    const auto rhs = operand(object.rhs);
    if (
      lhs.second != rhs.second || lhs.second != locals[dst].kind ||
      lhs.second == rust_typet::unit || lhs.second == rust_typet::boolean ||
      locals[overflow].kind != rust_typet::boolean)
      invalid("checked arithmetic type mismatch");
    const expr2tc result = op == rust_opt::checked_add
                             ? add2tc(lhs.first->type, lhs.first, rhs.first)
                             : sub2tc(lhs.first->type, lhs.first, rhs.first);
    body.push_back(code_assign2tc(
      locals[overflow].symbol, overflow2tc(result), location(object.line)));
    body.push_back(
      code_assign2tc(locals[dst].symbol, result, location(object.line)));
    return;
  }
  invalid("unknown statement");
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
