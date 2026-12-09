#include <util/irep/expr.h>
#include <util/irep/std_types.h>
#include <util/symtab/symbol.h>
#include <set>

//
// WARNING: The following functions are depreciated, and will
//          eventually be removed
//
// Look at std_expr.h instead.
//

exprt gen_zero(const typet &type, bool array_as_array_of);
exprt gen_zero(const typet &type);
exprt gen_one(const typet &type);
exprt gen_not(const exprt &op);
exprt gen_binary(
  const std::string &id,
  const typet &type,
  const exprt &op1,
  const exprt &op2);
exprt gen_binary(
  irep_idt &id,
  const typet &type,
  const exprt &op1,
  const exprt &op2);
exprt gen_and(const exprt &op1, const exprt &op2);
exprt gen_and(const exprt &op1, const exprt &op2, const exprt &op3);
exprt gen_or(const exprt &op1, const exprt &op2);
exprt gen_or(const exprt &op1, const exprt &op2, const exprt &op3);
exprt gen_address_of(const exprt &op);
exprt gen_boolean(bool value);

exprt boolean_negate(const exprt &);

pointer_typet gen_pointer_type(const typet &subtype);

void gen_and(exprt &expr);
void gen_or(exprt &expr);

exprt symbol_expr(const symbolt &symbol);

bool expr_has_floatbv(const exprt &src);

/// Whether a "sideeffect" expression occurs in @p expr.
bool has_side_effect(const exprt &expr);

/// Whether a symbol named in @p ids occurs in @p e.
bool mentions_symbol(const exprt &e, const std::set<irep_idt> &ids);

/// The constructor-call side effect in @p e, looking into the initializer of
/// a `temporary_object`; nullptr if there is none.
const exprt *find_constructor_call(const exprt &e);
