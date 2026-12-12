#include <util/base/i2string.h>
#include <util/symtab/symbol_generator.h>

template <typename Type>
static symbolt &new_symbol_impl(
  symbol_generator &gen,
  contextt &context,
  const Type &type,
  const std::string &name_prefix)
{
  symbolt new_symbol;
  symbolt *symbol_ptr;

  do
  {
    new_symbol.name = name_prefix + i2string(++gen.counter);
    new_symbol.id = gen.prefix + id2string(new_symbol.name);
    new_symbol.lvalue = true;
    new_symbol.set_type(type);
  } while (context.move(new_symbol, symbol_ptr));

  return *symbol_ptr;
}

symbolt &symbol_generator::new_symbol(
  contextt &context,
  const typet &type,
  const std::string &name_prefix)
{
  return new_symbol_impl(*this, context, type, name_prefix);
}

symbolt &symbol_generator::new_symbol(
  contextt &context,
  const type2tc &type,
  const std::string &name_prefix)
{
  return new_symbol_impl(*this, context, type, name_prefix);
}
