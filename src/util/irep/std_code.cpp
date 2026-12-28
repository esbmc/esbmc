#include <util/irep/std_code.h>

void convert_expression_to_code(exprt &expr)
{
  if (expr.is_code())
    return;

  codet code("expression");
  code.location() = expr.location();
  code.move_to_operands(expr);

  expr.swap(code);
}

code_blockt &codet::make_block()
{
  if (get_statement() == "block")
    return (code_blockt &)*this;

  exprt tmp;
  tmp.swap(*this);

  *this = codet("block");
  set_statement("block");
  move_to_operands(tmp);

  return (code_blockt &)*this;
}
