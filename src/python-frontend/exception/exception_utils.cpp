#include <python-frontend/exception/exception_utils.h>
#include <python-frontend/python_expr_builder.h>

#include <util/lang/c_types.h>

namespace python_exception_utils
{
exprt make_exception_raise(
  const type_handler &type_handler,
  const std::string &exc,
  const std::string &message,
  const locationt *location)
{
  if (!type_utils::is_python_exceptions(exc))
  {
    log_error("This exception type is not supported: {}", exc);
    abort();
  }

  typet type = type_handler.get_typet(exc);

  exprt sym("struct", type);
  // V.3: build the address-of in IREP2 (operand is a string constant).
  sym.copy_to_operands(
    python_expr::build_address_of(string_constantt(message)));

  exprt raise = side_effect_exprt("cpp-throw", type);
  raise.move_to_operands(sym);
  if (location != nullptr)
  {
    raise.location() = *location;
    raise.location().user_provided(true);
  }

  return raise;
}
} // namespace python_exception_utils
