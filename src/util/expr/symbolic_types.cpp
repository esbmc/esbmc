#include "symbolic_types.h"

/* TODO: this is basically thrash_type_symbols() modulo pointers in slow */
static void complete_type(typet &type, const namespacet &ns)
{
  if (type.is_struct() || type.is_union())
  {
    for (auto &comp : to_struct_union_type(type).components())
      complete_type(comp.type(), ns);
    return;
  }

  if (type.is_array())
  {
    complete_type(type.subtype(), ns);
    return;
  }

  if (type.is_symbol())
  {
    const symbolt *sym = ns.lookup(type.identifier());
    assert(sym);
    assert(sym->is_type);
    assert(!sym->get_type().is_symbol());
    type = sym->get_type();
    complete_type(type, ns);
    return;
  }
}

typet get_complete_type(typet type, const namespacet &ns)
{
  complete_type(type, ns);
  return type;
}
