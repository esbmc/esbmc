#include <util/irep/irep_serialization.h>
#include <util/symtab/symbol_serialization.h>

void symbol_serializationt::convert(const symbolt &sym, std::ostream &out)
{
  irepcache.emplace_back();
  sym.to_irep(irepcache.back());
  irepconverter.reference_convert(irepcache.back(), out);
}
