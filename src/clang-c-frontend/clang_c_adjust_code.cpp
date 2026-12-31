#include <clang-c-frontend/clang_c_adjust.h>
#include <clang-c-frontend/typecast.h>
#include <util/arith/bitvector.h>
#include <util/lang/c_types.h>
#include <util/symtab/cprover_prefix.h>
#include <util/expr/expr_util.h>
#include <util/base/prefix.h>
#include <util/irep/std_code.h>

// A base-subobject `this` -- a base constructor's or destructor's, or a
// thunk's -- is an argument here that still needs expression adjustment:
// it carries a base-adjustment marker, which only clang_c_adjust::adjust_expr
// resolves. Search the whole argument rather than the typecast chain
// gen_typecast happens to wrap today's producers in: an unresolved marker
// leaves the pointer on the wrong subobject silently, so the test must not
// depend on where in the expression it sits. See #7025, #3894.
// A statement expression needs it too: a throw in it gets its exception list
// from the adjustment (#12751).
static bool needs_argument_adjustment(const exprt &arg)
{
  if (
    !arg.get("#derived_to_base").empty() || arg.get_bool("#base_to_derived") ||
    arg.statement() == "statement_expression")
    return true;

  for (const exprt &op : arg.operands())
    if (needs_argument_adjustment(op))
      return true;

  return false;
}

void clang_c_adjust::adjust_call_argument(exprt &arg)
{
  if (arg.is_index())
    adjust_index(to_index_expr(arg));
  else if (needs_argument_adjustment(arg))
    adjust_expr(arg);
}

void clang_c_adjust::adjust_code(codet &code)
{
  const irep_idt &statement = code.statement();

  if (statement == "ifthenelse")
  {
    adjust_ifthenelse(code);
  }
  else if (statement == "while" || statement == "dowhile")
  {
    adjust_while(code);
  }
  else if (statement == "for")
  {
    adjust_for(code);
  }
  else if (statement == "switch")
  {
    adjust_switch(code);
  }
  else if (statement == "assign")
  {
    adjust_assign(code);
  }
  else if (statement == "decl")
  {
    adjust_decl(code);
  }
  else if (statement == "function_call")
  {
    for (auto &op : code.operands())
    {
      if (op.is_index())
        adjust_index(to_index_expr(op));
      else if (op.id() == "arguments")
        for (auto &arg : op.operands())
          adjust_call_argument(arg);
    }
  }
  else if (statement == "decl-block")
    adjust_decl_block(code);
  else
  {
    /* Only an array decays (C11 6.3.2.1p3): a vector is a value, and the last
     * statement of a statement expression is the one whose value is used, so
     * decaying one there loses it (#7906). Keep the statement test first --
     * other kinds reach here with no operand. */
    if (statement == "expression" && is_decaying_array(code.op0().type()))
    {
      /* An array-type'd statement like "y->ss;" where y is a pointer to
       *
       *   struct { int ss[128]; }
       *
       * is not assumed to not exist by the dereference code. Thus, convert it
       * to
       *
       *   &y->ss[0];
       *
       * instead. This is fine, because the value of the expression statement is
       * unused.
       */
      exprt &op = code.op0();
      if (op.statement() != "assign")
        op = address_of_exprt(index_exprt(op, constant_exprt(0, index_type())));
    }
    adjust_operands(code);
  }
}

void clang_c_adjust::adjust_decl_block(codet &code)
{
  Forall_operands (it, code)
    adjust_expr(*it);
}

void clang_c_adjust::adjust_decl(codet &code)
{
  if (code.operands().size() == 1)
  {
    adjust_type(code.op0().type());
    return;
  }

  assert(code.operands().size() == 2);

  // Check assignment
  adjust_expr(code.op1());

  // Check type
  adjust_type(code.op0().type());

  // Create typecast on assignments, if needed
  gen_typecast(ns, code.op1(), code.op0().type());
}

void clang_c_adjust::adjust_ifthenelse(codet &code)
{
  adjust_operands(code);

  // If the condition is not of boolean type, it must be casted
  gen_typecast_bool(ns, code.op0());
}

void clang_c_adjust::adjust_while(codet &code)
{
  adjust_operands(code);

  // If the condition is not of boolean type, it must be casted
  gen_typecast_bool(ns, code.op0());
}

void clang_c_adjust::adjust_for(codet &code)
{
  adjust_operands(code);

  // If the condition is not of boolean type, it must be casted
  gen_typecast_bool(ns, code.op1());

  // the "for" statement has an implicit block around it,
  // since code.op0() may contain declarations
  //
  // we therefore transform
  //
  //   for(a;b;c) d;
  //
  // to
  //
  //   { a; for(;b;c) d; }
  //
  // A nil init means there is nothing to hoist, so the wrap is unnecessary.
  // Skipping it keeps adjust_for idempotent: when more than one language
  // frontend adjusts the same context (e.g. c2goto registers both the C and
  // C++ frontends, and language_uit::typecheck runs every module's adjust over
  // the shared context), a re-run would otherwise move the now-nil init into a
  // fresh block as a stray non-code operand and break goto_convert with
  // "non-code operand in this block" (esbmc/esbmc#5298).
  //
  // adjust_for is the only structurally-mutating adjust_* method: the siblings
  // (adjust_while/adjust_switch/adjust_ifthenelse/adjust_assign) merely insert
  // idempotent typecasts, so re-application is harmless and they need no guard.
  // This hoist is the sole non-idempotent transform, hence the only one fenced.
  if (code.op0().is_nil())
    return;

  code_blockt code_block;
  code_block.location() = code.location();
  if (to_code(code.op3()).get_statement() == "block")
    code_block.end_location(to_code(code.op3()).end_location());

  code_block.reserve_operands(2);
  code_block.move_to_operands(code.op0());
  code.op0().make_nil();
  code_block.move_to_operands(code);
  code.swap(code_block);
}

void clang_c_adjust::adjust_switch(codet &code)
{
  adjust_operands(code);

  // If the condition is not of int type, it must be casted
  gen_typecast_arithmetic(ns, code.op0());
}

void clang_c_adjust::adjust_assign(codet &code)
{
  adjust_operands(code);

  // Create typecast on assignments, if needed
  gen_typecast(ns, code.op1(), code.op0().type());
}
