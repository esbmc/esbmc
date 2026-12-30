#include <stdexcept>
#include <solvers/smt/smt_solver.h>
#include <solvers/smt/tuple/smt_tuple.h>
#include <irep2/irep2_type.h>
#include <util/message/message.h>
#include <string>

void check_tuple_field(
  unsigned int idx,
  std::size_t size,
  const type2tc &tuple_type)
{
  if (idx < size)
    return;

  log_error(
    "Tuple field {} is out of range: the tuple for {} holds {} field(s), so "
    "it disagrees with the expression type this index came from",
    idx,
    struct_union_name(tuple_type),
    size);
  throw std::runtime_error("tuple field out of range");
}

smt_sortt
tuple_iface::flattened_struct_sort(smt_solver_baset &ctx, const type2tc &type)
{
  if (is_array_type(type))
  {
    const array_type2t &arrtype = to_array_type(type);
    assert(
      !is_array_type(arrtype.subtype) &&
      "Arrays dimensions should be flattened by the time they reach tuple "
      "interface");
    unsigned int dom_width = array_domain_width_or_word_size(arrtype);
    return own_sort(new smt_sort(
      SMT_SORT_ARRAY, type, dom_width, ctx.convert_sort(arrtype.subtype)));
  }

  return own_sort(new smt_sort(SMT_SORT_STRUCT, type));
}
