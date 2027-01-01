#include <goto2lean/goto2lean_helpers.h>
#include <goto2lean/goto2lean_program.h>
#include <goto-programs/goto_inline.h>
#include <util/arith/mp_arith.h>
#include <util/config/options.h>

#include <cassert>
#include <sstream>

// The inliner leaves a call to a noexcept function in place and gives a
// bodiless function a nondeterministic result, which is wrong for an intrinsic.
void goto2lean_programt::check_call(const instructiont &i) const
{
  const code_function_call2t &call = to_code_function_call2t(i.code);
  const expr2tc &f = call.function;
  if (!is_symbol2t(f))
    unsupported("indirect function call", i.location);
  const irep_idt &id = to_symbol2t(f).thename;
  const std::string name = shorthand(id.as_string());
  if (fn_names.contains(id.as_string()))
  {
    if (goto_functions.function_map.at(id).exception_spec.is_restrictive())
      unsupported("call to noexcept function " + name, i.location);
    // The inliner aborts on an argument it cannot cast to its parameter.
    for (const expr2tc &arg : call.operands)
      if (!is_nil_expr(arg))
        type(arg->type);
  }
  else if (name.starts_with("__ESBMC") || name.starts_with("__VERIFIER"))
    unsupported("call to intrinsic " + name, i.location);
}

goto_programt goto2lean_programt::inlined_entry() const
{
  goto_functionst functions;
  // collect() rejected recursion, which the inliner would skip. A callee cannot
  // fall off its end and leave the call's result unassigned: goto_convert's
  // add_return ends it with a nondeterministic return.
  for (const std::string &id : order)
  {
    const goto_functiont &fn = goto_functions.function_map.at(id);
    goto_functiont &copy = functions.function_map[id];
    copy.type = fn.type;
    copy.body_available = true;
    copy.body.copy_from(fn.body);
    for (const instructiont &i : fn.body.instructions)
      if (i.is_function_call())
      {
        check_call(i);
        // The inliner expects an entry for a bodiless function too.
        functions.function_map
          [to_symbol2t(to_code_function_call2t(i.code).function).thename];
      }
  }

  goto_programt body;
  body.copy_from(functions.function_map.at(entry_id).body);
  optionst options;
  goto_inlinet(functions, options, ns).goto_inline_rec(body, true);
  return body;
}

std::string goto2lean_programt::type(const type2tc &t) const
{
  if (is_bool_type(t))
    return ".bool";
  if (is_bitvector(t))
    return "(.bv " + std::to_string(t->get_width()) + ")";
  unsupported("type " + get_type_id(t));
}

// The semantics keys a variable by its type as well, so two types for one
// symbol would be two variables.
std::size_t goto2lean_programt::variable(const irep_idt &id, const type2tc &t)
{
  auto [it, added] = index_of.emplace(id, vars.size());
  if (added)
  {
    const symbolt *s = ns.lookup(id);
    if (s && s->static_lifetime)
      unsupported("global variable " + id.as_string(), s->location);
    vars.emplace_back(id, t);
  }
  else if (type(vars[it->second].second) != type(t))
    unsupported("variable " + id.as_string() + " used with two types");
  return it->second;
}

std::string goto2lean_programt::literal(const BigInt &v, const type2tc &t) const
{
  const std::string w = std::to_string(t->get_width());
  if (v.is_negative())
    return "(.lit (BitVec.ofInt " + w + " (" + integer2string(v) + ")))";
  return "(.lit " + integer2string(v) + "#" + w + ")";
}

std::string goto2lean_programt::binary(
  const std::string &head,
  const expr2tc &a,
  const expr2tc &b)
{
  return "(" + head + " " + expr(a) + " " + expr(b) + ")";
}

std::string
goto2lean_programt::binary(const std::string &head, const expr2tc &e)
{
  return binary(head, operand(e, 0), operand(e, 1));
}

std::string goto2lean_programt::expr(const expr2tc &e)
{
  if (mixes_widths(e))
    unsupported(get_expr_id(e) + " with an operand of another width");
  switch (e->expr_id)
  {
  case expr2t::symbol_id:
    return "x" + std::to_string(variable(to_symbol2t(e).thename, e->type));
  case expr2t::constant_bool_id:
    return to_constant_bool2t(e).value ? "(.blit true)" : "(.blit false)";
  case expr2t::constant_int_id:
    return literal(to_constant_int2t(e).value, e->type);
  case expr2t::add_id:
    return binary(".bin .add", e);
  case expr2t::sub_id:
    return binary(".bin .sub", e);
  case expr2t::mul_id:
    return binary(".bin .mul", e);
  case expr2t::div_id:
    return binary(both_unsigned(e) ? ".bin .udiv" : ".bin .sdiv", e);
  case expr2t::modulus_id:
    return binary(both_unsigned(e) ? ".bin .urem" : ".bin .srem", e);
  case expr2t::bitand_id:
    return binary(".bin .and", e);
  case expr2t::bitor_id:
    return binary(".bin .or", e);
  case expr2t::bitxor_id:
    return binary(".bin .xor", e);
  case expr2t::shl_id:
  case expr2t::lshr_id:
  case expr2t::ashr_id:
  {
    const char *op = is_shl2t(e)    ? ".bin .shl"
                     : is_lshr2t(e) ? ".bin .lshr"
                                    : ".bin .ashr";
    const expr2tc &a = operand(e, 0);
    const expr2tc &b = operand(e, 1);
    const bool same = a->type->get_width() == b->type->get_width();
    return binary(op, a, same ? b : shift_count(a, b));
  }
  case expr2t::neg_id:
    return "(.neg " + expr(to_neg2t(e).value) + ")";
  case expr2t::bitnot_id:
    return "(.bitnot " + expr(to_bitnot2t(e).value) + ")";
  case expr2t::if_id:
  {
    const if2t &i = to_if2t(e);
    return "(.ite " + expr(i.cond) + " " + expr(i.true_value) + " " +
           expr(i.false_value) + ")";
  }
  case expr2t::typecast_id:
    return typecast(e);
  case expr2t::equality_id:
    return binary(".cmp .eq", e);
  case expr2t::notequal_id:
    return binary(".cmp .ne", e);
  case expr2t::lessthan_id:
  case expr2t::lessthanequal_id:
  case expr2t::greaterthan_id:
  case expr2t::greaterthanequal_id:
    return comparison(e);
  case expr2t::not_id:
    return "(.not " + expr(to_not2t(e).value) + ")";
  case expr2t::and_id:
    return binary(".and", e);
  case expr2t::or_id:
    return binary(".or", e);
  case expr2t::implies_id:
    return binary(".implies", e);
  case expr2t::overflow_id:
    return overflow(e);
  case expr2t::overflow_neg_id:
    return overflow_neg(e);
  case expr2t::sizeof_id:
    return expr(typecast2tc(e->type, to_sizeof2t(e).value));
  default:
    unsupported("expression " + get_expr_id(e));
  }
}

std::string goto2lean_programt::typecast(const expr2tc &e)
{
  const type2tc &t = e->type;
  const expr2tc &from = to_typecast2t(e).from;
  const std::string a = expr(from);
  if (type(t) == type(from->type))
    return a;
  if (is_bool_type(t))
    return "(.cmp .ne " + a + " " + literal(0, from->type) + ")";
  const std::string w = std::to_string(t->get_width());
  if (is_bool_type(from->type))
    return "(.ofBool (w := " + w + ") " + a + ")";
  // zext truncates when the target is narrower.
  const bool sign =
    is_signedbv_type(from->type) && t->get_width() > from->type->get_width();
  return std::string(sign ? "(.sext " : "(.zext ") + w + " " + a + ")";
}

std::string goto2lean_programt::comparison(const expr2tc &e)
{
  const comparisont c = ordered(e);
  const char *op = both_unsigned(e) ? (c.strict ? ".cmp .ult" : ".cmp .ule")
                                    : (c.strict ? ".cmp .slt" : ".cmp .sle");
  return binary(op, c.l, c.r);
}

// The signedness and the zero divisor follow overflow_arith
// (smt_overflow.cpp).
std::string goto2lean_programt::overflow(const expr2tc &e)
{
  const expr2tc &op = to_overflow2t(e).operand;
  switch (op->expr_id)
  {
  case expr2t::add_id:
    return binary(both_unsigned(op) ? ".ovf .uadd" : ".ovf .sadd", op);
  case expr2t::sub_id:
    return binary(both_unsigned(op) ? ".ovf .usub" : ".ovf .ssub", op);
  case expr2t::mul_id:
    return binary(both_unsigned(op) ? ".ovf .umul" : ".ovf .smul", op);
  case expr2t::div_id:
  case expr2t::modulus_id:
  {
    if (!both_unsigned(op))
      return binary(".ovf .sdiv", op);
    const expr2tc &b = operand(op, 1);
    return "(.cmp .eq " + expr(b) + " " + literal(0, b->type) + ")";
  }
  default:
    unsupported("overflow check on " + get_expr_id(op));
  }
}

std::string goto2lean_programt::overflow_neg(const expr2tc &e)
{
  const expr2tc &a = to_overflow_neg2t(e).operand;
  if (is_unsignedbv_type(a->type))
    return "(.cmp .ne " + expr(a) + " " + literal(0, a->type) + ")";
  return "(.negOvfS " + expr(a) + ")";
}

std::string goto2lean_programt::havoc(const irep_idt &id, const type2tc &t)
{
  return ".havoc " + type(t) + " " + std::to_string(variable(id, t));
}

std::string goto2lean_programt::assign(const instructiont &i)
{
  const code_assign2t &a = to_code_assign2t(i.code);
  if (!is_symbol2t(a.target))
    unsupported("assignment to " + get_expr_id(a.target), i.location);
  const irep_idt &id = to_symbol2t(a.target).thename;
  const type2tc &t = a.target->type;
  if (is_nondet(a.source))
    return havoc(id, t);
  // Lean rejects the instruction if `e` does not have the type `t`.
  const std::string e = expr(a.source);
  return ".assign (t := " + type(t) + ") " + std::to_string(variable(id, t)) +
         " " + e;
}

std::string goto2lean_programt::instruction(const instructiont &i)
{
  switch (i.type)
  {
  case SKIP:
  case LOCATION:
  case DEAD:
    return ".skip";
  case OTHER:
  {
    if (!is_code_expression2t(i.code))
      unsupported("statement " + get_expr_id(i.code), i.location);
    // As in goto2leant::trans: only the checks matter, and expr() rejects
    // whatever symex would check. glibc's assert leaves an unevaluated sizeof.
    const expr2tc &e = to_code_expression2t(i.code).operand;
    if (!is_sizeof2t(e) && !is_nondet(e))
      expr(e);
    return ".skip";
  }
  case DECL:
  {
    const code_decl2t &d = to_code_decl2t(i.code);
    assert(is_nil_expr(d.init));
    return havoc(d.value, d.type);
  }
  case ASSIGN:
    return assign(i);
  case ASSUME:
    return ".assume " + expr(i.guard);
  case ASSERT:
    return ".assert " + expr(i.guard);
  case GOTO:
    return ".goto " + expr(i.guard) + " " +
           std::to_string(pc_of.at(&*i.targets.front()));
  case RETURN:
  {
    const expr2tc &r = to_code_return2t(i.code).operand;
    if (!is_nil_expr(r) && !is_nondet(r))
      expr(r);
    return ".halt";
  }
  case END_FUNCTION:
    return ".halt";
  default:
    unsupported(
      "instruction type " + std::to_string(static_cast<int>(i.type)),
      i.location);
  }
}

std::string goto2lean_programt::translate()
{
  if (int_mode)
    unsupported("--ir: the Lean semantics covers bit-vectors only");
  collect_entry();
  const goto_programt body = inlined_entry();

  // An argument can have any value; `havoc` says so in a form the proof reads.
  std::vector<std::string> lines;
  const code_type2t &entry_type =
    to_code_type(goto_functions.function_map.at(entry_id).type);
  lines.reserve(entry_type.arguments.size());
  for (std::size_t k = 0; k < entry_type.arguments.size(); ++k)
    lines.push_back(
      havoc(entry_type.argument_names[k], entry_type.arguments[k]));

  bool backward = false;
  for (const instructiont &i : body.instructions)
  {
    pc_of.emplace(&i, lines.size() + pc_of.size());
    backward |= i.is_backwards_goto();
  }

  std::vector<std::string> comments(lines.size());
  for (const instructiont &i : body.instructions)
  {
    lines.push_back(instruction(i));
    comments.push_back(i.is_assert() ? ": " + comment_text(i.location) : "");
  }

  std::ostringstream out;
  out << "-- Generated by ESBMC --goto2lean --goto2lean-program.\n"
      << "-- Check it with `lake env lean <file>` in src/goto2lean/lean.\n"
      << "import Goto\n"
      << "open Goto\n\n"
      << "set_option maxRecDepth 100000\n\n"
      << "namespace Prog\n\n";
  for (std::size_t x = 0; x < vars.size(); ++x)
    out << "abbrev x" << x << " : Expr " << type(vars[x].second) << " := .var "
        << x << " -- " << vars[x].first << "\n";
  out << "\ndef prog : Program :=\n";
  for (std::size_t pc = 0; pc < lines.size(); ++pc)
    out << (pc ? "    " : "  [ ") << lines[pc]
        << (pc + 1 < lines.size() ? "," : " ]") << " -- " << pc << comments[pc]
        << "\n";
  out << "\nend Prog\n\n"
      << "/-- No execution of `" << entry << "` fails an assertion. -/\n"
      << "theorem prog_safe : Safe Prog.prog := by\n"
      << (backward ? "  -- `wp` does not support loops yet.\n  sorry\n"
                   : "  goto_decide Prog.prog\n");
  return out.str();
}
