#include <cassert>
#include <goto-symex/engine/goto_symex.h>
#include <string>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/expr/type_byte_size.h>
#include <util/base/i2string.h>
#include <irep2/irep2.h>
#include <util/irep/migrate.h>
#include <util/irep/std_types.h>

void goto_symext::symex_cpp_new(
  const expr2tc &lhs,
  const sideeffect2t &code,
  const guard2tc &guard)
{
  // The object's type outlives the variables its size is written in.
  expr2tc size = code.size;
  cur_state->rename(size);
  do_simplify(size);

  bool do_array = (code.kind == sideeffect2t::allockind::cpp_new_arr);

  unsigned int &dynamic_counter = get_dynamic_counter();
  dynamic_counter++;

  const std::string count_string(i2string(dynamic_counter));

  // value
  symbolt symbol;
  symbol.name = do_array ? "dynamic_" + count_string + "_array"
                         : "dynamic_" + count_string + "_value";
  symbol.id = "symex_dynamic::" + id2string(symbol.name);
  symbol.lvalue = true;
  symbol.mode = "C++";

  const pointer_type2t &ptr_ref = to_pointer_type(code.type);
  // Resolve every level, not only the outermost: dereference sees a class
  // element of `new S[2][2]` as a struct only if it is spelled as one.
  type2tc renamedtype2 = ptr_ref.subtype;
  base_type(renamedtype2, ns);

  type2tc newtype =
    do_array ? type2tc(array_type2tc(renamedtype2, size, false)) : renamedtype2;

  {
    typet t = migrate_type_back(newtype);
    t.dynamic(true);
    // Before C++17, new ignores an extended alignment (P0035R4). A goto binary
    // does not record the standard.
    const cxx_stdt std_version = config.language.cpp_std;
    if (
      std_version != cxx_stdt::unknown && std_version < cxx_stdt::cpp17 &&
      alignment(t, ns) > config.ansi_c.max_alignment())
      t.set(
        "alignment",
        constant_exprt(config.ansi_c.max_alignment(), size_type()));
    // Storage from new is aligned for any object of its size
    // ([basic.stc.dynamic.allocation]), also when its type is packed.
    const type2tc element =
      is_array_type(newtype) ? get_base_array_subtype(newtype) : newtype;
    if (is_structure_type(element) && struct_union_packed(element))
    {
      const BigInt a = object_base_alignment(
        char_type(), type_byte_size_expr(newtype, &ns), ns);
      if (alignment(t, ns) < a)
        t.set("alignment", constant_exprt(a, size_type()));
    }
    symbol.set_type(std::move(t));
  }

  new_context.add(symbol);
  declare_dynamic_object(symbol.id);
  // References rebuilt from the context carry its type, as in symex_mem.
  newtype = migrate_symbol_type(symbol);

  // make symbol expression
  expr2tc rhs_ptr_obj;
  if (do_array)
  {
    expr2tc sym = symbol2tc(newtype, symbol.id);
    expr2tc idx = index2tc(renamedtype2, sym, gen_ulong(0));
    rhs_ptr_obj = idx;
  }
  else
    rhs_ptr_obj = symbol2tc(newtype, symbol.id);

  expr2tc rhs = address_of2tc(renamedtype2, rhs_ptr_obj);

  cur_state->rename(rhs);
  expr2tc rhs_copy(rhs);
  expr2tc ptr_rhs(rhs);

  symex_assign(code_assign2tc(lhs, rhs), true);

  expr2tc ptr_obj = pointer_object2tc(pointer_type2(), ptr_rhs);
  track_new_pointer(ptr_obj, newtype, guard, size);

  guard2tc g(cur_state->guard);
  g.append(guard);
  dynamic_memory.emplace_back(
    rhs_copy, g, false, symbol.name.as_string(), cur_state->instance_key());
}

void goto_symext::symex_cpp_delete(const expr2tc &expr)
{
  // expr is code_cpp_delete or code_cpp_del_array; both have exactly
  // one sub-expression — the pointer being deleted.
  assert(is_code_cpp_delete2t(expr) || is_code_cpp_del_array2t(expr));
  expr2tc tmp = *expr->get_sub_expr(0);

  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), tmp);
  dereference(deref, dereferencet::INTERNAL);

  // we need to check the memory deallocation operator:
  // new and delete, new[] and delete[]
  if (internal_deref_items.size())
  {
    bool is_arr = is_array_type(internal_deref_items.front().object->type);
    bool is_del_arr = is_code_cpp_del_array2t(expr);

    if (is_arr != is_del_arr)
    {
      const std::string &msg =
        "Mismatched memory deallocation operators: " + get_expr_id(expr);
      claim(gen_false_expr(), msg);
    }
  }
  // implement delete as a call to free
  symex_free(expr);
}
